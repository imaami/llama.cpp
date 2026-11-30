#include "llama-loop-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {

int64_t require_key(const gguf_context * meta, const std::string & name, gguf_type type) {
    const int64_t id = gguf_find_key(meta, name.c_str());
    if (id < 0 || gguf_get_kv_type(meta, id) != type) {
        throw std::runtime_error("missing or invalid loop adapter field: " + name);
    }
    return id;
}

void require_string(const gguf_context * meta, const char * name, const std::string & value) {
    if (gguf_get_val_str(meta, require_key(meta, name, GGUF_TYPE_STRING)) != value) {
        throw std::runtime_error(std::string("loop adapter requires ") + name + "=" + value);
    }
}

struct sidecar_source {
    ggml_tensor * tensor = nullptr;
    size_t offset = 0;
};

struct sidecar_tensor {
    std::string name;
    ggml_backend_buffer_type_t buft;
    sidecar_source src, rem, base;
    float scale = 1.0f;
    float bias = 0.0f;
    bool tanh_gate = false;
};

} // namespace

void llama_loop_adapter_load(llama_model & model, const llama_model_params & params) {
    if (!params.loop_adapter) {
        if (params.loop_passes || params.loop_cd_ref_first || params.loop_cd_omega > 0) {
            throw std::runtime_error("loop settings require a loop adapter");
        }
        return;
    }
    if (model.arch != LLM_ARCH_QWEN35) {
        throw std::runtime_error("the Qwen3.8 loop adapter requires a qwen35 base model");
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        throw std::runtime_error("the Qwen3.8 loop adapter supports layer offload; tensor split is unsupported");
    }
    auto close_file = [](FILE * f) { std::fclose(f); };
    std::unique_ptr<FILE, decltype(close_file)> fp(ggml_fopen(params.loop_adapter, "rb"), close_file);
    if (!fp) {
        throw std::runtime_error(std::string("cannot open loop adapter: ") + params.loop_adapter);
    }
    ggml_context * raw = nullptr;
    gguf_context_ptr meta(gguf_init_from_file_ptr(fp.get(), { true, &raw }));
    ggml_context_ptr header(raw);
    if (!meta || !header) {
        throw std::runtime_error("cannot read loop adapter GGUF header");
    }
    llama_file file(fp.get());
    auto adapter = std::make_unique<llama_loop_adapter>();
    const auto & hp = model.hparams;
    require_string(meta.get(), "general.type", "adapter");
    require_string(meta.get(), "general.architecture", "qwen35");
    require_string(meta.get(), "adapter.type", "looped_qwen38");
    auto field = [&](const char * name) {
        return gguf_get_val_u32(meta.get(), require_key(meta.get(), std::string("adapter.loop.") + name, GGUF_TYPE_UINT32));
    };
    if (field("version") != 1) {
        throw std::runtime_error("unsupported loop adapter GGUF schema version");
    }
    adapter->core_start       = field("core_start");
    adapter->core_end         = field("core_end");
    adapter->entry_rank       = field("entry_rank");
    adapter->mixer_rank       = field("mixer_rank");
    adapter->lora_rank        = field("lora_rank");
    adapter->coda_lora_rank   = field("coda_lora_rank");
    adapter->coda_lora_layers = field("coda_lora_layers");
    adapter->max_passes       = field("max_passes");
    adapter->trained_passes   = field("trained_passes");
    adapter->lora_alpha       = gguf_get_val_f32(meta.get(), require_key(meta.get(), "adapter.loop.lora_alpha", GGUF_TYPE_FLOAT32));
    if (field("gdn_key_heads") != hp.ssm_n_group || field("gdn_value_heads") != hp.ssm_dt_rank ||
        field("gdn_head_dim") != hp.ssm_d_state) {
        throw std::runtime_error("loop adapter Gated DeltaNet head geometry differs from the base");
    }
    if (adapter->core_start >= adapter->core_end || adapter->core_end > hp.n_layer() ||
        adapter->coda_lora_layers > hp.n_layer() - adapter->core_end ||
        !adapter->entry_rank || !adapter->mixer_rank || !adapter->lora_rank || !adapter->coda_lora_rank ||
        adapter->max_passes < 2 || !adapter->trained_passes || adapter->trained_passes > adapter->max_passes ||
        !std::isfinite(adapter->lora_alpha) || adapter->lora_alpha <= 0) {
        throw std::runtime_error("incompatible core, coda, rank or pass configuration in loop adapter");
    }
    const int32_t passes = params.loop_passes == 0 ? 3 : params.loop_passes;
    if (passes < 1 || uint32_t(passes) > adapter->trained_passes ||
        uint64_t(passes - 1) * (adapter->core_end - adapter->core_start) + hp.n_layer_all > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("requested %d loop passes, but this adapter supports 1 through %u trained passes within the model layer limit",
                                        passes, adapter->trained_passes));
    }
    if (params.loop_cd_omega != -1 && (!std::isfinite(params.loop_cd_omega) || params.loop_cd_omega < 0)) {
        throw std::runtime_error("loop contrast weight must be finite and nonnegative");
    }
    adapter->cd_omega = params.loop_cd_omega == -1 ? (passes >= 3 ? 0.15f : 0.0f) : params.loop_cd_omega;
    if (passes == 1) {
        adapter->cd_omega = 0;
    }
    adapter->cd_ref_first = params.loop_cd_ref_first;

    const int64_t n_tensors = gguf_get_n_tensors(meta.get());
    const uint32_t n_core = adapter->core_end - adapter->core_start;
    // 10 workspace tensors, 9 mixers and 6 four-tensor projections per core block,
    // 6 two-tensor projections per adapted coda block.
    if (n_tensors != 10 + 33 * n_core + 12 * adapter->coda_lora_layers) {
        throw std::runtime_error("unexpected tensor count in loop adapter");
    }
    std::vector<sidecar_tensor> tensors;
    std::map<ggml_backend_buffer_type_t, size_t> counts;
    const size_t data_offset = gguf_get_data_offset(meta.get());
    const size_t file_size = file.size();
    const int64_t d = hp.n_embd;
    const int64_t slots = adapter->max_passes - 1;
    auto source = [&](const std::string & name, int64_t n0, int64_t n1) -> sidecar_source {
        const int64_t id = gguf_find_tensor(meta.get(), name.c_str());
        auto * t = ggml_get_tensor(header.get(), name.c_str());
        if (id < 0 || !t || t->type != GGML_TYPE_F32 ||
            t->ne[0] != n0 || t->ne[1] != n1 || t->ne[2] != 1 || t->ne[3] != 1) {
            throw std::runtime_error(format("expected loop tensor '%s' with type f32 and shape [%lld,%lld]",
                    name.c_str(), (long long) n0, (long long) n1));
        }
        const size_t offset = gguf_get_tensor_offset(meta.get(), id);
        if (data_offset > file_size || offset > file_size - data_offset || ggml_nbytes(t) > file_size - data_offset - offset) {
            throw std::runtime_error("truncated loop adapter tensor: " + name);
        }
        return {t, data_offset + offset};
    };
    const auto require_tensor = [&](uint32_t il, const std::string & name, int64_t n0, int64_t n1 = 1, float scale = 1.0f) {
        auto buft = ggml_backend_dev_buffer_type(model.dev_layer(il));
        tensors.push_back({name, buft, source(name, n0, n1), {}, {}, scale});
        ++counts[buft];
    };

    // A model's depth is fixed at load time. Store only the effective vector for each visit.
    const auto require_gate = [&](uint32_t il, const std::string & name, int64_t width,
                                  const std::string & pass, const std::string & rem, const std::string & base,
                                  float bias = 0.0f, bool tanh_gate = false) {
        auto buft = ggml_backend_dev_buffer_type(model.dev_layer(il));
        const auto base_src = base.empty() ? sidecar_source{} : source(base, width, 1);
        tensors.push_back({name, buft, source(pass, width, slots), source(rem, width, slots), base_src, 1.0f, bias, tanh_gate});
        ++counts[buft];
    };

    const std::string ws = "workspace_entry.";
    const uint32_t start = adapter->core_start, end = adapter->core_end;
    require_tensor(start, ws + "norm_s.weight", d);
    require_tensor(start, ws + "norm_a.weight", d);
    require_gate(start, ws + "g_mix",   d, ws + "g_mix_pass",   ws + "g_mix_rem",   ws + "g_mix_base");
    require_gate(start, ws + "g_state", d, ws + "g_state_pass", ws + "g_state_rem", ws + "g_state_base", 0.0f, true);
    require_tensor(start, ws + "entry_a", 2*d, adapter->entry_rank);
    require_tensor(start, ws + "entry_b", adapter->entry_rank, d);
    for (uint32_t il = start; il < end + adapter->coda_lora_layers; ++il) {
        const bool core = il < end;
        const std::string block = core ? "core_steps." + std::to_string(il - start) + "." :
                                         "coda." + std::to_string(il - end) + ".";
        if (core) {
            const std::string mix = block + "mixer.";
            require_tensor(il, mix + "norm.weight", d);
            require_gate(il, mix + "gamma_gate", d, mix + "gamma_pass", mix + "gamma_rem", mix + "gamma");
            require_gate(il, mix + "kappa_gate", d, mix + "dkappa_pass", mix + "dkappa_rem", mix + "delta_kappa", 1.0f);
            require_tensor(il, mix + "mix_a", d, adapter->mixer_rank);
            require_tensor(il, mix + "mix_b", adapter->mixer_rank, d);
        }
        auto projection = [&](const char * name, int64_t n_in, int64_t n_out) {
            const auto proj = block + (core ? "layer." : "") + name + ".";
            const uint32_t rank = core ? adapter->lora_rank : adapter->coda_lora_rank;
            require_tensor(il, proj + "lora_a", n_in, rank);
            require_tensor(il, proj + "lora_b", rank, n_out, adapter->lora_alpha / rank);
            if (core) {
                require_gate(il, proj + "rank_gate", rank, proj + "pass_delta", proj + "rem_delta", "", 1.0f);
            }
        };
        projection("mlp.up_proj", d, hp.n_ff(il));
        projection("mlp.down_proj", hp.n_ff(il), d);
        if (hp.is_recr(il)) {
            const int64_t k = int64_t(hp.ssm_d_state) * hp.ssm_n_group;
            const int64_t v = int64_t(hp.ssm_d_state) * hp.ssm_dt_rank;
            projection("linear_attn.in_proj_a", d, hp.ssm_dt_rank);
            projection("linear_attn.in_proj_b", d, hp.ssm_dt_rank);
            projection("linear_attn.in_proj_qkv", d, 2*k + v);
            projection("linear_attn.out_proj", v, d);
        } else {
            const int64_t q = int64_t(hp.n_embd_head_k(il)) * hp.n_head(il);
            projection("self_attn.q_proj", d, 2*q);
            projection("self_attn.k_proj", d, hp.n_embd_k_gqa(il));
            projection("self_attn.v_proj", d, hp.n_embd_v_gqa(il));
            projection("self_attn.o_proj", q, d);
        }
    }
    // Fingerprint the actual named tensor bytes as they are read, before folding.
    // FNV-1a is used only as a compatibility checksum for serialized state.
    const auto fingerprint = [&](const void * data, size_t size) {
        const auto * bytes = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < size; ++i) {
            adapter->state_fingerprint ^= bytes[i];
            adapter->state_fingerprint *= UINT64_C(1099511628211);
        }
    };
    for (const uint32_t value : { uint32_t(passes), adapter->core_start, adapter->core_end, adapter->coda_lora_layers,
                                  adapter->max_passes, adapter->trained_passes, uint32_t(adapter->cd_ref_first) }) {
        fingerprint(&value, sizeof(value));
    }
    fingerprint(&adapter->lora_alpha, sizeof(adapter->lora_alpha));
    fingerprint(&adapter->cd_omega,   sizeof(adapter->cd_omega));

    const auto read = [&](const sidecar_source & src, std::vector<float> & values) {
        values.resize(ggml_nelements(src.tensor));
        file.seek(src.offset, SEEK_SET);
        file.read_raw(values.data(), ggml_nbytes(src.tensor));
        if (passes > 1) {
            fingerprint(src.tensor->name, std::strlen(src.tensor->name) + 1);
            fingerprint(values.data(), ggml_nbytes(src.tensor));
        }
        if (params.check_tensors && !ggml_validate_row_data(GGML_TYPE_F32, values.data(), ggml_nbytes(src.tensor))) {
            throw std::runtime_error(std::string("invalid loop tensor data: ") + src.tensor->name);
        }
    };

    // One pass is an exact base-model ablation. It does not need any device-side adapter weights.
    if (passes == 1) {
        if (params.check_tensors && !model.no_alloc()) {
            std::vector<float> data;
            for (const auto & item : tensors) {
                for (const auto & src : { item.src, item.rem, item.base }) {
                    if (src.tensor) {
                        read(src, data);
                    }
                }
            }
        }
        model.loop = std::move(adapter);
        model.expand_loop_layers(start, end, passes);
        return;
    }
    for (const auto & [buft, count] : counts) {
        ggml_context_ptr ctx(ggml_init({ count * ggml_tensor_overhead(), nullptr, true }));
        if (!ctx) {
            throw std::runtime_error("failed to allocate loop adapter tensor metadata");
        }
        adapter->contexts.emplace(buft, std::move(ctx));
    }
    for (const auto & item : tensors) {
        auto * ctx = adapter->contexts.at(item.buft).get();
        ggml_tensor * dst = item.rem.tensor ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, item.src.tensor->ne[0], passes - 1) :
                                              ggml_dup_tensor(ctx, item.src.tensor);
        ggml_set_name(dst, item.name.c_str());
        adapter->tensors.emplace(dst->name, dst);
    }
    for (const auto & [buft, ctx] : adapter->contexts) {
        ggml_backend_buffer_ptr buf(model.no_alloc() ? ggml_backend_buft_alloc_buffer(buft, 0) :
                                                       ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            throw std::runtime_error("failed to allocate loop adapter weights");
        }
        if (model.no_alloc()) {
            for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf.get();
            }
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t bytes = model.no_alloc() ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft) :
                                                ggml_backend_buffer_get_size(buf.get());
        adapter->buffer_sizes[buft] = bytes;
        LLAMA_LOG_INFO("%s: %s adapter weights = %.2f MiB\n", __func__, ggml_backend_buft_name(buft), bytes/1048576.);
        adapter->buffers.emplace_back(std::move(buf));
    }
    if (!model.no_alloc()) {
        std::vector<float> data, remaining, base;
        for (const auto & item : tensors) {
            read(item.src, data);
            if (item.rem.tensor) {
                read(item.rem, remaining);
                if (item.base.tensor) {
                    read(item.base, base);
                }
                const int64_t width = item.src.tensor->ne[0];
                const int cap = std::max(0, (int) std::min<uint32_t>(passes, adapter->trained_passes) - 2);
                // Write backwards: deeper extrapolated visits can reuse an earlier unmodified slot.
                for (int p = passes - 2; p >= 0; --p) {
                    const int src_p = std::min(p, cap);
                    const int src_r = std::min(passes - 2 - p, cap);
                    for (int64_t k = 0; k < width; ++k) {
                        const float b = item.base.tensor ? base[k] : 0.0f;
                        const float gate = (b + data[src_p*width + k]) + remaining[src_r*width + k] + item.bias;
                        data[p*width + k] = item.tanh_gate ? std::tanh(gate) : gate;
                    }
                }
            } else if (item.scale != 1.0f) {
                // Fold alpha/rank into B. A and B remain shared across all logical visits.
                for (auto & x : data) {
                    x *= item.scale;
                }
            }
            ggml_tensor * dst = adapter->tensor(item.name);
            ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
        }
    }
    LLAMA_LOG_INFO("%s: core [%u,%u), %d passes, trained to %u, contrast %.3f (%s)\n",
                   __func__, start, end, passes, adapter->trained_passes, adapter->cd_omega,
                   adapter->cd_ref_first ? "first" : "prev");
    model.loop = std::move(adapter);
    model.expand_loop_layers(start, end, passes);
}
