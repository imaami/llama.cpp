#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_model_params;

// Recurrent Qwen3.8 v3.1 sidecar. All tensors use GGML dimension order.
struct llama_loop_adapter {
    uint32_t core_start, core_end, max_passes, trained_passes;
    uint32_t entry_rank, mixer_rank, lora_rank, coda_lora_rank, coda_lora_layers;
    float lora_alpha, cd_omega;
    bool cd_ref_first;
    uint64_t state_fingerprint = UINT64_C(14695981039346656037);

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> contexts;
    std::vector<ggml_backend_buffer_ptr> buffers;
    std::map<ggml_backend_buffer_type_t, size_t> buffer_sizes;
    std::unordered_map<std::string, ggml_tensor *> tensors;

    ggml_tensor * tensor(const std::string & name) const {
        return tensors.at(name);
    }
};

void llama_loop_adapter_load(llama_model & model, const llama_model_params & params);
