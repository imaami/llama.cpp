#include "ggml-vulkan-common.h"

// The FA K/V copies are read with 16-byte and cooperative matrix loads, which need more than the
// minStorageBufferOffsetAlignment that the tensor in front of the scratch is placed at (4 on RADV).
static size_t ggml_vk_scratch_align(const vk_device & device) {
    return std::max<size_t>(16, device->properties.limits.minStorageBufferOffsetAlignment);
}

size_t ggml_vk_scratch_offset(const vk_device & device, size_t nbytes) {
    return ggml_vk_align_size(nbytes, ggml_vk_scratch_align(device));
}

vk_fa_dequant_kv ggml_vk_fa_dequant_kv(const vk_device & device, const ggml_tensor * dst) {
    // Row-list gathers use shared scratch sized for the logical rows and query batch count.
    if (dst->src[5]) {
        return {};
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    // Read long quantized caches directly in RDNA4 indexed attention. Expanding Inkling's
    // full-context K/V at 128K requires 512 MiB per operation; compact windows keep the copy path.
    if (device->architecture == AMD_RDNA4 && k->ne[1] > 4096 && ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return { false, false, 0 };
    }

    auto is_dense_kv_cache = [](const ggml_tensor * t) {
        return t->nb[0] == ggml_type_size(t->type) &&
               t->nb[2] == ggml_row_size(t->type, t->ne[0]) &&
               t->nb[1] == t->nb[2] * t->ne[2] &&
               (t->ne[3] == 1 || t->nb[3] == t->nb[1] * t->ne[1]);
    };

    const uint32_t HSK  = (uint32_t)k->ne[0];
    const uint32_t HSV  = (uint32_t)v->ne[0];
    const int64_t  neq1 = q->ne[1];

    const bool k_quant = k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_BF16 && k->type != GGML_TYPE_F32;
    const bool v_quant = v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_BF16 && v->type != GGML_TYPE_F32;
    const bool kv_raw  = (k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_BF16) && k->type == v->type;
    // gated to AMD, except RDNA4, which regressed in benchmarks
    const bool kv_raw_strided = device->vendor_id == VK_VENDOR_ID_AMD &&
                                device->architecture != vk_device_architecture::AMD_RDNA4 &&
                                neq1 >= 256 &&
                                kv_raw &&
                                (k->nb[1] != (uint64_t)HSK * ggml_type_size(k->type) ||
                                 v->nb[1] != (uint64_t)HSV * ggml_type_size(v->type)) &&
                                (HSK % 8) == 0 && (HSV % 8) == 0;
    // CM2 benefits from conversion only when enough query heads reuse each converted KV row.
    const int64_t kv = k->ne[1];
    const int64_t qk_ratio = k->ne[2] > 0 ? q->ne[2] / k->ne[2] : 0;
    const bool cm2_dequant_kv = kv >= 4096 && neq1 >= (kv >= 8192 ? 512 : 1024) &&
                                neq1 * qk_ratio >= (kv >= 8192 ? 4096 : 8192);
    // Q4_0 transpose regresses at head size 512 on the proprietary RDNA4 driver with 32 KiB of LDS.
    const bool q4_wide_head = (k->type == GGML_TYPE_Q4_0 || v->type == GGML_TYPE_Q4_0) &&
                              (HSK > 256 || HSV > 256) && device->architecture == AMD_RDNA4 &&
                              device->driver_id == vk::DriverId::eAmdProprietary &&
                              device->properties.limits.maxComputeSharedMemorySize <= 32 * 1024;
    const size_t scratch_ts = kv_raw_strided ? ggml_type_size(k->type) : sizeof(ggml_fp16_t);
    auto pack_fits = [&](const ggml_tensor * t) {
        const vk_pipeline & pipeline = device->pipeline_dequant_transpose[t->type];
        return pipeline && CEIL_DIV((uint64_t)ggml_nelements(t), pipeline->wg_denoms[0]) <= device->properties.limits.maxComputeWorkGroupCount[0];
    };
    const bool use = ((k_quant && v_quant) || kv_raw_strided) && neq1 >= 64 && !q4_wide_head &&
                     is_dense_kv_cache(k) && is_dense_kv_cache(v) &&
                     (uint64_t)ggml_nelements(k) * scratch_ts <= device->properties.limits.maxStorageBufferRange &&
                     (uint64_t)ggml_nelements(v) * scratch_ts <= device->properties.limits.maxStorageBufferRange &&
                     (kv_raw_strided || (pack_fits(k) && pack_fits(v))) &&
                     (!device->coopmat2 || cm2_dequant_kv) &&
                     // Intel Xe1 regresses, see PR 25494
                     (device->vendor_id != VK_VENDOR_ID_INTEL ||
                      (device->coopmat_support && device->architecture != vk_device_architecture::INTEL_XE1));

    return { use, kv_raw_strided, scratch_ts };
}

size_t ggml_vk_op_scratch_size(const vk_device & device, const ggml_tensor * dst) {
    size_t scratch = 0;
    switch (dst->op) {
        case GGML_OP_FLASH_ATTN_EXT: {
            const vk_fa_dequant_kv dkv = ggml_vk_fa_dequant_kv(device, dst);
            if (dkv.use) {
                const size_t k_sz = (size_t)ggml_nelements(dst->src[1]) * dkv.scratch_ts;
                const size_t v_sz = (size_t)ggml_nelements(dst->src[2]) * dkv.scratch_ts;
                // the leading slack lets ggml_vk_scratch_subbuffer() round the start up to the alignment
                scratch = ggml_vk_scratch_align(device) + ggml_vk_scratch_offset(device, k_sz) + v_sz;
            }
        } break;
        default:
            break;
    }
    if (scratch != 0) {
        // Both scratch slices and the output share a single Vulkan allocation.
        const uint64_t limit = std::min(device->max_buffer_size, device->max_memory_allocation_size);
        const size_t output = ggml_vk_scratch_offset(device, ggml_nbytes(dst));
        if (output > limit || scratch > limit - output) {
            return 0;
        }
    }
    return scratch;
}

size_t ggml_vk_tensor_alloc_size(const vk_device & device, const ggml_tensor * dst) {
    const size_t nbytes = ggml_nbytes(dst);
    if (dst->view_src != nullptr) {
        return nbytes;
    }
    const size_t scratch = ggml_vk_op_scratch_size(device, dst);
    if (scratch == 0) {
        return nbytes;
    }
    return ggml_vk_scratch_offset(device, nbytes) + scratch;
}

bool ggml_vk_scratch_available(const ggml_backend_vk_context * ctx, const ggml_tensor * dst) {
    if (dst->view_src != nullptr) {
        return false;
    }
    if (dst->buffer == nullptr || !ggml_backend_buffer_is_vk(dst->buffer)) {
        return false;
    }
    const size_t scratch = ggml_vk_op_scratch_size(ctx->device, dst);
    if (scratch == 0) {
        return false;
    }
    // The backing VkBuffer may also contain other live tensors. Only the bytes reserved
    // for this tensor at allocation time belong to it.
    const uintptr_t capacity = reinterpret_cast<uintptr_t>(dst->extra);
    const size_t output = ggml_vk_scratch_offset(ctx->device, ggml_nbytes(dst));
    return output <= capacity && scratch <= capacity - output;
}

vk_subbuffer ggml_vk_scratch_subbuffer(const ggml_backend_vk_context * ctx, const ggml_tensor * dst, size_t offset, size_t size) {
    ggml_backend_vk_buffer_context * buf_ctx = (ggml_backend_vk_buffer_context *)dst->buffer->context;
    const size_t start = vk_tensor_offset(dst) + ggml_vk_scratch_offset(ctx->device, ggml_nbytes(dst));
    const size_t base  = ggml_vk_align_size(start, ggml_vk_scratch_align(ctx->device));
    return { buf_ctx->dev_buffer, base + offset, size };
}
