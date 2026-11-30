// PyTorch C++/HIP Extension Bindings for vLLM HYV4 Flash AMD RDNA4 (`gfx1200`/`gfx1201`)
// Zero-copy 64-bit strided handling on all BF16 KV & planar-page IndexPool caches!

#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>

namespace hy4_rdna4 {

void launch_hy4_mla_bf16_prefill_wmma(
    const uint16_t* q_bf16, const uint16_t* kv_bf16,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q, int out_dim,
    int64_t num_kv_slots, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_kv_slot,
    int64_t stride_ot, int64_t stride_oh, bool has_sink, hipStream_t stream
);

void launch_hy4_mono_mla_bf16_decode(
    const uint16_t* q_bf16, const uint16_t* kv_bf16,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int out_dim, int num_splits,
    int64_t num_kv_slots, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_kv_slot,
    int64_t stride_ot, int64_t stride_oh, bool has_sink, hipStream_t stream
);

void launch_hy4_fwht128_quantize_w32(
    const uint16_t* in_bf16, uint8_t* out_fp8, float* out_scales,
    int num_rows, int64_t in_stride, hipStream_t stream
);

void launch_hy4_gated_pool_rmsnorm128_w32(
    const float* values, const float* gates, const float* ape, const float* norm_w,
    uint16_t* out_bf16, int num_groups, int ratio, float eps, hipStream_t stream
);

void launch_hy4_flash_window_indices_1launch_w32(
    const int32_t* query_start_loc, const int32_t* seq_lens, int32_t* out_indices,
    int num_rows, int num_actual_tokens, int num_reqs, int window, int width,
    int64_t out_stride, hipStream_t stream
);

void launch_hy4_indexpool_planar_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* upper_bounds, float* out_logits,
    int num_rows, int h_idx, int width, int max_pages_per_row,
    int64_t num_pages, int64_t page_size, int64_t page_stride_bytes, hipStream_t stream
);

void launch_hy4_indexpool_select_expand_w32(
    const float* logits, const int32_t* upper_arr, const int32_t* logical_arr,
    const bool* live_arr, int32_t* out_indices,
    int num_rows, int width, int group_budget, int ratio, int out_width,
    int64_t out_stride, hipStream_t stream
);

void launch_hy4_mono_latent_moe_bf16_decode_w32(
    const uint16_t* x_latent, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* w13_bf16, const uint16_t* w2_bf16, float* out_latent_f32,
    int batch_size, int top_k, int d_latent, int d_ff, hipStream_t stream
);

void launch_hy4_mla_fp8_wmma_prefill(
    const uint16_t* q_bf16, const uint8_t* kv_u8,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q, int out_dim,
    int64_t num_kv_slots, int64_t kv_bs, int64_t kv_sblk, int64_t kv_stok,
    int kv_layout, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_sink, hipStream_t stream
);

void launch_hy4_mono_mla_fp8_decode(
    const uint16_t* q_bf16, const uint8_t* kv_u8,
    const int32_t* ragged_indices, const int32_t* ragged_indptr, const float* attn_sink,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int out_dim, int num_splits,
    int64_t num_kv_slots, int64_t kv_bs, int64_t kv_sblk, int64_t kv_stok,
    int kv_layout, int indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_sink, hipStream_t stream
);

void launch_hy4_mono_latent_moe_fp8_gemv_w32(
    const uint16_t* x_latent, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_fp8, const void* w13_scales,
    const uint8_t* w2_fp8, const void* w2_scales,
    float* out_latent_f32, int batch_size, int top_k, int d_latent, int d_ff,
    int64_t w13_scale_expert_stride, int64_t w2_scale_expert_stride,
    int w13_k_blocks, int w2_k_blocks, int scale_mode, hipStream_t stream
);

void launch_hy4_fp8_linear_w32(
    const void* x_ptr, const float* x_scales, bool input_is_fp8,
    const uint8_t* w_fp8, const void* w_scales, uint16_t* out_bf16,
    int M, int N, int K, int k_blocks_stride, int scale_mode, int skinny_max_m, hipStream_t stream
);

void launch_hy4_rmsnorm_fp8_quant128_w32(
    const uint16_t* x_bf16, const uint16_t* norm_w, uint8_t* out_fp8, float* out_scales,
    int num_tokens, int hidden_size, float eps, hipStream_t stream
);

void launch_hy4_sigmoid_gate_mul_fp8_quant128_w32(
    const uint16_t* x_bf16, const uint16_t* gate_bf16, uint8_t* out_fp8, float* out_scales,
    int num_tokens, int dim, hipStream_t stream
);

void launch_hy4_mono_indexpool_planar_wmma_select_expand_w32(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* upper_arr, const int32_t* logical_arr,
    const bool* live_arr, float* scratch_logits, int32_t* out_indices,
    int num_rows, int h_idx, int width, int max_pages_per_row,
    int64_t num_pages, int64_t page_size, int64_t page_stride_bytes,
    int group_budget, int ratio, int out_width, int64_t out_stride, hipStream_t stream
);

}  // namespace hy4_rdna4

static void hy4_mla_bf16_prefill_wmma_op(
    torch::Tensor q,
    torch::Tensor kv,               // ZERO-COPY strided BF16 [skv, (1,) 576]
    torch::Tensor ragged_indices,
    torch::Tensor ragged_indptr,
    c10::optional<torch::Tensor> attn_sink,
    torch::Tensor output,
    double sm_scale,
    int64_t num_kv_slots,
    int64_t stride_kv_slot
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto idx_c = ragged_indices.to(torch::kInt32).contiguous();
    auto ind_c = ragged_indptr.to(torch::kInt32).contiguous();
    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }
    hy4_rdna4::launch_hy4_mla_bf16_prefill_wmma(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(kv.data_ptr<at::BFloat16>()),
        idx_c.data_ptr<int32_t>(), ind_c.data_ptr<int32_t>(), sink_ptr,
        reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)), static_cast<int>(output.size(2)),
        num_kv_slots, static_cast<int>(idx_c.numel()),
        q_c.stride(0), q_c.stride(1), stride_kv_slot,
        output.stride(0), output.stride(1), has_sink, at::hip::getCurrentHIPStream()
    );
}

static void hy4_mono_mla_bf16_decode_op(
    torch::Tensor q,
    torch::Tensor kv,               // ZERO-COPY strided BF16 [skv, (1,) 576]
    torch::Tensor ragged_indices,
    torch::Tensor ragged_indptr,
    c10::optional<torch::Tensor> attn_sink,
    c10::optional<torch::Tensor> partial_out,
    c10::optional<torch::Tensor> partial_lse,
    torch::Tensor output,
    double sm_scale,
    int64_t num_splits,
    int64_t num_kv_slots,
    int64_t stride_kv_slot
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto idx_c = ragged_indices.to(torch::kInt32).contiguous();
    auto ind_c = ragged_indptr.to(torch::kInt32).contiguous();
    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }
    float* po_ptr = (num_splits > 1 && partial_out.has_value()) ? partial_out.value().data_ptr<float>() : nullptr;
    float* pl_ptr = (num_splits > 1 && partial_lse.has_value()) ? partial_lse.value().data_ptr<float>() : nullptr;
    hy4_rdna4::launch_hy4_mono_mla_bf16_decode(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(kv.data_ptr<at::BFloat16>()),
        idx_c.data_ptr<int32_t>(), ind_c.data_ptr<int32_t>(), sink_ptr,
        po_ptr, pl_ptr, reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)), static_cast<int>(output.size(2)),
        static_cast<int>(num_splits), num_kv_slots, static_cast<int>(idx_c.numel()),
        q_c.stride(0), q_c.stride(1), stride_kv_slot,
        output.stride(0), output.stride(1), has_sink, at::hip::getCurrentHIPStream()
    );
}

static std::tuple<torch::Tensor, torch::Tensor> hy4_fwht128_quantize_w32_op(torch::Tensor x_bf16) {
    auto x = x_bf16.to(torch::kBFloat16).contiguous();
    int num_rows = static_cast<int>(x.size(0));
    auto out_u8 = torch::empty({num_rows, 128}, x.options().dtype(torch::kUInt8));
    auto out_sc = torch::empty({num_rows}, x.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_fwht128_quantize_w32(
        reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()),
        out_u8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
        num_rows, x.stride(0), at::hip::getCurrentHIPStream()
    );
    return {out_u8.view(torch::kFloat8_e4m3fn), out_sc};
}

static torch::Tensor hy4_gated_pool_rmsnorm128_w32_op(
    torch::Tensor values, torch::Tensor gates, torch::Tensor ape, torch::Tensor norm_w, double eps
) {
    auto v = values.to(torch::kFloat32).contiguous();
    auto g = gates.to(torch::kFloat32).contiguous();
    auto a = ape.to(torch::kFloat32).contiguous();
    auto nw = norm_w.to(torch::kFloat32).contiguous();
    int num_groups = static_cast<int>(v.size(0));
    int ratio = static_cast<int>(v.size(1));
    auto out = torch::empty({num_groups, 128}, v.options().dtype(torch::kBFloat16));
    hy4_rdna4::launch_hy4_gated_pool_rmsnorm128_w32(
        v.data_ptr<float>(), g.data_ptr<float>(), a.data_ptr<float>(), nw.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()),
        num_groups, ratio, static_cast<float>(eps), at::hip::getCurrentHIPStream()
    );
    return out;
}

static void hy4_flash_window_indices_1launch_w32_op(
    torch::Tensor query_start_loc, torch::Tensor seq_lens, torch::Tensor out_indices,
    int64_t num_actual_tokens, int64_t window
) {
    auto qs = query_start_loc.to(torch::kInt32).contiguous();
    auto sl = seq_lens.to(torch::kInt32).contiguous();
    hy4_rdna4::launch_hy4_flash_window_indices_1launch_w32(
        qs.data_ptr<int32_t>(), sl.data_ptr<int32_t>(), out_indices.data_ptr<int32_t>(),
        static_cast<int>(out_indices.size(0)), static_cast<int>(num_actual_tokens),
        static_cast<int>(sl.numel()), static_cast<int>(window),
        static_cast<int>(out_indices.size(1)), out_indices.stride(0),
        at::hip::getCurrentHIPStream()
    );
}

static torch::Tensor hy4_indexpool_planar_wmma_fp8_op(
    torch::Tensor q_fp8,
    torch::Tensor k_cache_u8,       // ZERO-COPY planar-page uint8 cache!
    torch::Tensor weights,
    torch::Tensor block_table,
    torch::Tensor upper_bounds,
    int64_t width,
    int64_t num_pages,
    int64_t page_size,
    int64_t page_stride_bytes
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto ub_c = upper_bounds.to(torch::kInt32).contiguous();
    int num_rows = static_cast<int>(q_u8.size(0));
    int h_idx = static_cast<int>(q_u8.size(1));
    auto out = torch::empty({num_rows, width}, weights.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_indexpool_planar_wmma_fp8(
        q_u8.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(k_cache_u8.data_ptr()),
        w_f32.data_ptr<float>(), bt_c.data_ptr<int32_t>(), ub_c.data_ptr<int32_t>(),
        out.data_ptr<float>(), num_rows, h_idx, static_cast<int>(width),
        static_cast<int>(bt_c.size(1)), num_pages, page_size, page_stride_bytes,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static void hy4_indexpool_select_expand_w32_op(
    torch::Tensor logits, torch::Tensor upper_arr, torch::Tensor logical_arr,
    torch::Tensor live_arr, torch::Tensor out_indices, int64_t group_budget, int64_t ratio
) {
    auto lf = logits.to(torch::kFloat32).contiguous();
    auto ua = upper_arr.to(torch::kInt32).contiguous();
    auto la = logical_arr.to(torch::kInt32).contiguous();
    auto lv = live_arr.to(torch::kBool).contiguous();
    hy4_rdna4::launch_hy4_indexpool_select_expand_w32(
        lf.data_ptr<float>(), ua.data_ptr<int32_t>(), la.data_ptr<int32_t>(), lv.data_ptr<bool>(),
        out_indices.data_ptr<int32_t>(), static_cast<int>(lf.size(0)), static_cast<int>(lf.size(1)),
        static_cast<int>(group_budget), static_cast<int>(ratio),
        static_cast<int>(out_indices.size(1)), out_indices.stride(0),
        at::hip::getCurrentHIPStream()
    );
}

static torch::Tensor hy4_mono_latent_moe_bf16_decode_w32_op(
    torch::Tensor x_latent, torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor w13_bf16, torch::Tensor w2_bf16
) {
    auto x = x_latent.to(torch::kBFloat16).contiguous();
    auto ids = topk_ids.to(torch::kInt32).contiguous();
    auto wts = topk_weights.to(torch::kFloat32).contiguous();
    auto out_f32 = torch::zeros({x.size(0), x.size(1)}, x.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_mono_latent_moe_bf16_decode_w32(
        reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()),
        ids.data_ptr<int32_t>(), wts.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(w13_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(w2_bf16.data_ptr<at::BFloat16>()),
        out_f32.data_ptr<float>(),
        static_cast<int>(x.size(0)), static_cast<int>(ids.size(1)),
        static_cast<int>(x.size(1)), static_cast<int>(w2_bf16.size(2)),
        at::hip::getCurrentHIPStream()
    );
    return out_f32.to(x.dtype());
}

static void hy4_mla_fp8_wmma_prefill_op(
    torch::Tensor q,
    torch::Tensor kv_u8,            // ZERO-COPY 3D/2D strided 648B or 656B uint8!
    torch::Tensor ragged_indices,
    torch::Tensor ragged_indptr,
    c10::optional<torch::Tensor> attn_sink,
    torch::Tensor output,
    double sm_scale,
    int64_t num_kv_slots,
    int64_t kv_block_size,
    int64_t kv_stride_blk,
    int64_t kv_stride_tok,
    int64_t kv_layout
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto idx_c = ragged_indices.to(torch::kInt32).contiguous();
    auto ind_c = ragged_indptr.to(torch::kInt32).contiguous();
    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }
    hy4_rdna4::launch_hy4_mla_fp8_wmma_prefill(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        static_cast<const uint8_t*>(kv_u8.data_ptr()),
        idx_c.data_ptr<int32_t>(), ind_c.data_ptr<int32_t>(), sink_ptr,
        reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)), static_cast<int>(output.size(2)),
        num_kv_slots, kv_block_size, kv_stride_blk, kv_stride_tok, static_cast<int>(kv_layout),
        static_cast<int>(idx_c.numel()),
        q_c.stride(0), q_c.stride(1), output.stride(0), output.stride(1),
        has_sink, at::hip::getCurrentHIPStream()
    );
}

static void hy4_mono_mla_fp8_decode_op(
    torch::Tensor q,
    torch::Tensor kv_u8,            // ZERO-COPY 3D/2D strided 648B or 656B uint8!
    torch::Tensor ragged_indices,
    torch::Tensor ragged_indptr,
    c10::optional<torch::Tensor> attn_sink,
    c10::optional<torch::Tensor> partial_out,
    c10::optional<torch::Tensor> partial_lse,
    torch::Tensor output,
    double sm_scale,
    int64_t num_splits,
    int64_t num_kv_slots,
    int64_t kv_block_size,
    int64_t kv_stride_blk,
    int64_t kv_stride_tok,
    int64_t kv_layout
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto idx_c = ragged_indices.to(torch::kInt32).contiguous();
    auto ind_c = ragged_indptr.to(torch::kInt32).contiguous();
    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }
    float* po_ptr = (num_splits > 1 && partial_out.has_value()) ? partial_out.value().data_ptr<float>() : nullptr;
    float* pl_ptr = (num_splits > 1 && partial_lse.has_value()) ? partial_lse.value().data_ptr<float>() : nullptr;
    hy4_rdna4::launch_hy4_mono_mla_fp8_decode(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        static_cast<const uint8_t*>(kv_u8.data_ptr()),
        idx_c.data_ptr<int32_t>(), ind_c.data_ptr<int32_t>(), sink_ptr,
        po_ptr, pl_ptr, reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)), static_cast<int>(output.size(2)),
        static_cast<int>(num_splits), num_kv_slots, kv_block_size, kv_stride_blk, kv_stride_tok,
        static_cast<int>(kv_layout), static_cast<int>(idx_c.numel()),
        q_c.stride(0), q_c.stride(1), output.stride(0), output.stride(1),
        has_sink, at::hip::getCurrentHIPStream()
    );
}

static torch::Tensor hy4_mono_latent_moe_fp8_decode_w32_op(
    torch::Tensor x_latent,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_fp8,
    torch::Tensor w13_scales,
    torch::Tensor w2_fp8,
    torch::Tensor w2_scales,
    int64_t scale_mode
) {
    auto x = x_latent.to(torch::kBFloat16).contiguous();
    auto ids = topk_ids.to(torch::kInt32).contiguous();
    auto wts = topk_weights.to(torch::kFloat32).contiguous();
    auto w13_u8 = w13_fp8.view(torch::kUInt8).contiguous();
    auto w2_u8 = w2_fp8.view(torch::kUInt8).contiguous();
    auto sc13 = (scale_mode == 3) ? w13_scales.view(torch::kUInt8).contiguous() : w13_scales.to(torch::kFloat32).contiguous();
    auto sc2  = (scale_mode == 3) ? w2_scales.view(torch::kUInt8).contiguous()  : w2_scales.to(torch::kFloat32).contiguous();

    int B = static_cast<int>(x.size(0));
    int d_latent = static_cast<int>(x.size(1));
    int d_ff = static_cast<int>(w2_u8.size(2));
    int64_t sc13_stride = (sc13.dim() > 1) ? sc13.stride(0) : 0;
    int64_t sc2_stride  = (sc2.dim() > 1) ? sc2.stride(0) : 0;
    int w13_kb = (d_latent + 127) / 128;
    int w2_kb  = (d_ff + 127) / 128;

    auto out_f32 = torch::zeros({B, d_latent}, x.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_mono_latent_moe_fp8_gemv_w32(
        reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()),
        ids.data_ptr<int32_t>(), wts.data_ptr<float>(),
        w13_u8.data_ptr<uint8_t>(), sc13.data_ptr(),
        w2_u8.data_ptr<uint8_t>(), sc2.data_ptr(),
        out_f32.data_ptr<float>(), B, static_cast<int>(ids.size(1)), d_latent, d_ff,
        sc13_stride, sc2_stride, w13_kb, w2_kb, static_cast<int>(scale_mode),
        at::hip::getCurrentHIPStream()
    );
    return out_f32.to(x.dtype());
}

static torch::Tensor hy4_fp8_linear_w32_op(
    torch::Tensor x,
    c10::optional<torch::Tensor> x_scales,
    torch::Tensor w_fp8,
    torch::Tensor w_scales,
    int64_t scale_mode,
    int64_t skinny_max_m
) {
    bool in_fp8 = x_scales.has_value() && (x.dtype() != torch::kBFloat16);
    torch::Tensor x_c = in_fp8 ? x.view(torch::kUInt8).contiguous() : x.to(torch::kBFloat16).contiguous();
    torch::Tensor x_sc_c;
    const float* x_sc_ptr = nullptr;
    if (in_fp8) {
        x_sc_c = x_scales.value().to(torch::kFloat32).contiguous();
        x_sc_ptr = x_sc_c.data_ptr<float>();
    }
    auto w = w_fp8.view(torch::kUInt8).contiguous();
    auto sc = (scale_mode == 3) ? w_scales.view(torch::kUInt8).contiguous() : w_scales.to(torch::kFloat32).contiguous();
    int M = static_cast<int>(x_c.size(0)), K = static_cast<int>(x_c.size(1)), N = static_cast<int>(w.size(0));
    auto out = torch::empty({M, N}, w_fp8.options().dtype(torch::kBFloat16));
    hy4_rdna4::launch_hy4_fp8_linear_w32(
        x_c.data_ptr(), x_sc_ptr, in_fp8,
        w.data_ptr<uint8_t>(), sc.data_ptr(),
        reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()),
        M, N, K, (K + 127) / 128, static_cast<int>(scale_mode), static_cast<int>(skinny_max_m),
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> hy4_rmsnorm_fp8_quant128_w32_op(
    torch::Tensor x_bf16, torch::Tensor norm_w, double eps
) {
    auto x = x_bf16.to(torch::kBFloat16).contiguous();
    auto nw = norm_w.to(torch::kBFloat16).contiguous();
    int T = static_cast<int>(x.size(0)), H = static_cast<int>(x.size(1));
    auto out_u8 = torch::empty({T, H}, x.options().dtype(torch::kUInt8));
    auto out_sc = torch::empty({T, H / 128}, x.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_rmsnorm_fp8_quant128_w32(
        reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(nw.data_ptr<at::BFloat16>()),
        out_u8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
        T, H, static_cast<float>(eps), at::hip::getCurrentHIPStream()
    );
    return {out_u8.view(torch::kFloat8_e4m3fn), out_sc};
}

static std::tuple<torch::Tensor, torch::Tensor> hy4_sigmoid_gate_mul_fp8_quant128_w32_op(
    torch::Tensor x_bf16, torch::Tensor gate_bf16
) {
    auto x = x_bf16.to(torch::kBFloat16).contiguous();
    auto g = gate_bf16.to(torch::kBFloat16).contiguous();
    int T = static_cast<int>(x.size(0)), D = static_cast<int>(x.size(1));
    auto out_u8 = torch::empty({T, D}, x.options().dtype(torch::kUInt8));
    auto out_sc = torch::empty({T, D / 128}, x.options().dtype(torch::kFloat32));
    hy4_rdna4::launch_hy4_sigmoid_gate_mul_fp8_quant128_w32(
        reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const uint16_t*>(g.data_ptr<at::BFloat16>()),
        out_u8.data_ptr<uint8_t>(), out_sc.data_ptr<float>(),
        T, D, at::hip::getCurrentHIPStream()
    );
    return {out_u8.view(torch::kFloat8_e4m3fn), out_sc};
}

static void hy4_mono_indexpool_planar_wmma_select_expand_w32_op(
    torch::Tensor q_fp8,
    torch::Tensor k_cache_u8,
    torch::Tensor weights,
    torch::Tensor block_table,
    torch::Tensor upper_arr,
    torch::Tensor logical_arr,
    torch::Tensor live_arr,
    torch::Tensor scratch_logits,
    torch::Tensor out_indices,
    int64_t width,
    int64_t num_pages,
    int64_t page_size,
    int64_t page_stride_bytes,
    int64_t group_budget,
    int64_t ratio
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto ua = upper_arr.to(torch::kInt32).contiguous();
    auto la = logical_arr.to(torch::kInt32).contiguous();
    auto lv = live_arr.to(torch::kBool).contiguous();
    hy4_rdna4::launch_hy4_mono_indexpool_planar_wmma_select_expand_w32(
        q_u8.data_ptr<uint8_t>(), static_cast<const uint8_t*>(k_cache_u8.data_ptr()),
        w_f32.data_ptr<float>(), bt_c.data_ptr<int32_t>(),
        ua.data_ptr<int32_t>(), la.data_ptr<int32_t>(), lv.data_ptr<bool>(),
        scratch_logits.data_ptr<float>(), out_indices.data_ptr<int32_t>(),
        static_cast<int>(q_u8.size(0)), static_cast<int>(q_u8.size(1)), static_cast<int>(width),
        static_cast<int>(bt_c.size(1)), num_pages, page_size, page_stride_bytes,
        static_cast<int>(group_budget), static_cast<int>(ratio),
        static_cast<int>(out_indices.size(1)), out_indices.stride(0),
        at::hip::getCurrentHIPStream()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hy4_mla_bf16_prefill_wmma", &hy4_mla_bf16_prefill_wmma_op,
          "HYV4 Flash RDNA4 gfx12 BF16 WMMA Sparse MLA Prefill (512+64=576 + learnable sink)");
    m.def("hy4_mono_mla_bf16_decode", &hy4_mono_mla_bf16_decode_op,
          "HYV4 Flash RDNA4 Persistent 64-CTA Wave32 BF16 Sparse MLA Decode MonoKernel");
    m.def("hy4_fwht128_quantize_w32", &hy4_fwht128_quantize_w32_op,
          "HYV4 Flash RDNA4 1-launch Wave32 Butterfly FWHT-128 + Pow2 OCP FP8 Quantize");
    m.def("hy4_gated_pool_rmsnorm128_w32", &hy4_gated_pool_rmsnorm128_w32_op,
          "HYV4 Flash RDNA4 1-launch Wave32 Gated Pool + RMSNorm-128");
    m.def("hy4_flash_window_indices_1launch_w32", &hy4_flash_window_indices_1launch_w32_op,
          "HYV4 Flash RDNA4 1-launch Wave32 FlashWindowIndexer causal front-packer");
    m.def("hy4_indexpool_planar_wmma_fp8", &hy4_indexpool_planar_wmma_fp8_op,
          "HYV4 Flash RDNA4 gfx12 FP8 WMMA Planar-Page IndexPool Scorer");
    m.def("hy4_indexpool_select_expand_w32", &hy4_indexpool_select_expand_w32_op,
          "HYV4 Flash RDNA4 1-launch Zero-(-inf) Radix Top-K + Bitonic Sort + Group Expand");
    m.def("hy4_mono_latent_moe_bf16_decode_w32", &hy4_mono_latent_moe_bf16_decode_w32_op,
          "HYV4 Flash RDNA4 Persistent 64-CTA Wave32 BF16 LatentMoE Decode MonoKernel");
    m.def("hy4_mla_fp8_wmma_prefill", &hy4_mla_fp8_wmma_prefill_op,
          "HYV4 Flash RDNA4 Native gfx12 FP8xFP8 WMMA Prefill WITH Learnable Sinks (648B/656B)");
    m.def("hy4_mono_mla_fp8_decode", &hy4_mono_mla_fp8_decode_op,
          "HYV4 Flash RDNA4 Persistent 64-CTA Wave32 FP8 KV Decode MonoKernel WITH Learnable Sinks");
    m.def("hy4_mono_latent_moe_fp8_decode_w32", &hy4_mono_latent_moe_fp8_decode_w32_op,
          "HYV4 Flash RDNA4 Persistent 64-CTA Vectorized Wave32 FP8 LatentMoE Decode MonoKernel");
    m.def("hy4_fp8_linear_w32", &hy4_fp8_linear_w32_op,
          "HYV4 Flash RDNA4 Dual-Regime FP8 Skinny-GEMV (M<=8) + gfx12 FP8xFP8 WMMA (M>8, BF16 or FP8 input)");
    m.def("hy4_rmsnorm_fp8_quant128_w32", &hy4_rmsnorm_fp8_quant128_w32_op,
          "HYV4 Flash RDNA4 Fused RMSNorm + Per-1x128 Dynamic OCP FP8 Quantize");
    m.def("hy4_sigmoid_gate_mul_fp8_quant128_w32", &hy4_sigmoid_gate_mul_fp8_quant128_w32_op,
          "HYV4 Flash RDNA4 Fused SigmoidGateMul + Per-1x128 Dynamic OCP FP8 Quantize");
    m.def("hy4_mono_indexpool_planar_wmma_select_expand_w32", &hy4_mono_indexpool_planar_wmma_select_expand_w32_op,
          "HYV4 Flash RDNA4 1-Launch Fused Planar FP8 WMMA + Radix SelectGroups + Sort + Expand");
}
