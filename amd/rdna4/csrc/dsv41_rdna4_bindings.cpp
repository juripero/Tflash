// PyTorch C++/HIP Extension Bindings for vLLM v0.34 DeepSeek-V4.1 RDNA4 Phase 2A + 2B
// Zero-copy 3D strided handling on all KV & indexer caches (never reshapes/clones >4 GB slabs!).

#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>

namespace dsv41_rdna4_p2 {

void launch_dsv41_unified_mla_prefill_wmma(
    const uint16_t* q_bf16,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink, const int64_t* inv_rope_pos, const float* cos_sin_cache,
    uint16_t* out_bf16, float sm_scale, int num_tokens, int h_q,
    int64_t num_swa_slots, int64_t swa_bs, int64_t swa_sblk, int64_t swa_stok,
    int swa_scale_off, bool swa_is_fp8_ds, bool swa_is_fnuz,
    int64_t num_ex_slots, int64_t ex_bs, int64_t ex_sblk, int64_t ex_stok,
    int ex_scale_off, bool ex_is_fp8_ds,
    int swa_indices_len, int ex_indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_extra, bool has_sink, int inv_rope_mode, hipStream_t stream
);

void launch_dsv41_indexer_dense_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, float* out_logits,
    int num_rows, int next_n, int h_idx, int d_idx, int max_seq_len,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t stride_out_r, bool seq_lens_is_2d, hipStream_t stream
);

void launch_dsv41_indexer_candidate_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, const int32_t* cand_blocks,
    float* out_compact_logits, int32_t* out_compact_tok_ids,
    int num_rows, int next_n, int h_idx, int d_idx, int num_cand_blocks, int cand_block_size,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, bool seq_lens_is_2d, hipStream_t stream
);

void launch_dsv41_radix_top512_w32(
    const float* logits, const int32_t* tok_id_map, const int32_t* seq_lens,
    int32_t* out_indices, int num_rows, int next_n, int num_items,
    int64_t logits_stride, int64_t out_stride, int k, bool seq_lens_is_2d, hipStream_t stream
);

void launch_dsv41_select_candidate_blocks_w32(
    const float* logits, const int32_t* seq_lens, float* scratch_block_scores,
    int32_t* out_cand_blocks, int num_rows, int next_n, int num_items,
    int64_t logits_stride, int cand_block_size, int max_coarse_blocks,
    int num_cand_blocks, int64_t out_cand_stride, bool seq_lens_is_2d, hipStream_t stream
);

void launch_dsv41_topk_pack_1launch_w32(
    const int32_t* topk_indices, const int32_t* token_to_req,
    const int32_t* block_table, const bool* is_valid_token,
    int32_t* out_ragged, int32_t* out_indptr, int32_t* out_lens,
    int num_tokens, int topk, int64_t topk_stride, int64_t bt_stride,
    int max_blocks, int block_size, hipStream_t stream
);

void launch_dsv41_swa_dense_to_ragged_1launch_w32(
    const int32_t* dense_indices, const int32_t* lens,
    int32_t* out_ragged_buf, int32_t* out_indptr_buf,
    int num_tokens, int row_width, int64_t dense_stride, hipStream_t stream
);

void launch_dsv41_mono_attn_decode_persistent_w32(
    const uint16_t* q_bf16,
    const void* swa_cache, const int32_t* swa_indices, const int32_t* swa_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink, const int64_t* inv_rope_pos, const float* cos_sin_cache,
    float* partial_out_f32, float* partial_lse_f32, uint16_t* out_bf16,
    float sm_scale, int batch_size, int h_q, int num_splits,
    int64_t num_swa_slots, int64_t swa_bs, int64_t swa_sblk, int64_t swa_stok,
    int swa_scale_off, bool swa_is_fp8_ds, bool swa_is_fnuz,
    int64_t num_ex_slots, int64_t ex_bs, int64_t ex_sblk, int64_t ex_stok,
    int ex_scale_off, bool ex_is_fp8_ds,
    int swa_indices_len, int ex_indices_len,
    int64_t stride_qt, int64_t stride_qh, int64_t stride_ot, int64_t stride_oh,
    bool has_extra, bool has_sink, int inv_rope_mode, hipStream_t stream
);

void launch_dsv41_mono_cand_indexer_top512_w32(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* seq_lens, const int32_t* cand_blocks,
    float* scratch_logits, int32_t* scratch_tok_ids, int32_t* out_topk,
    int num_rows, int next_n, int h_idx, int d_idx, int num_cand_blocks, int cand_block_size,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t out_stride, int k_top, bool seq_lens_is_2d, hipStream_t stream
);

void launch_dsv41_indexer_k_quant_and_cache_w32(
    const void* k_in, uint8_t* k_cache_u8, const int64_t* slot_map,
    int num_tokens, int64_t k_stride_tok_in, int64_t k_num_blocks, int64_t k_block_size,
    int64_t k_stride_blk, int64_t k_stride_tok, bool input_is_f32, bool ue8m0_scale,
    hipStream_t stream
);

void launch_dsv41_fp8_linear_gfx12(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const void* w_scale,
    const uint16_t* bias_bf16, uint16_t* out_bf16,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, int gemv_max_m, hipStream_t stream
);

void launch_dsv41_moe_mxfp4_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t out_stride_m, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);

void launch_dsv41_moe_fp8_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8,  const void* w2_scale,
    const int32_t* topk_ids, const float* topk_weights,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t out_stride_m, int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);

void launch_dsv41_ipc_allreduce_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int N, int64_t in_stride_m, int64_t out_stride_m,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    hipStream_t stream
);

void launch_dsv41_fp8_gemv_ipc_allreduce_w32(
    const uint16_t* x_bf16, const uint8_t* w_fp8, const void* w_scale,
    const uint16_t* bias_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int N, int K,
    int64_t x_stride_m, int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m,
    int scale_mode, int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    hipStream_t stream
);

void launch_dsv41_moe_mxfp4_ipc_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* shared_out,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t shared_stride_m, int64_t out_stride_m, float swiglu_limit, bool gate_up_interleaved,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes, hipStream_t stream
);

void launch_dsv41_moe_fp8_ipc_decode_w32(
    const uint16_t* x_bf16,
    const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8,  const void* w2_scale,
    const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* shared_out,
    float* mid_f32,
    int32_t* unique_experts, int32_t* expert_offsets, int32_t* sorted_picks, int32_t* num_unique,
    uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* cta_epochs,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    int64_t shared_stride_m, int64_t out_stride_m, int scale_mode, float swiglu_limit, bool gate_up_interleaved,
    int rank, int tp_size, int64_t slot_elems, int64_t flag_offset_bytes, hipStream_t stream
);

void launch_dsv41_ipc_allreduce_hier_4x2_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* hier_peer_ptrs, uint32_t* hier_cta_epochs,
    int64_t total_elems, int island_id, int local_r, bool has_bridge,
    int64_t hier_chunk_elems, int64_t hier_quarter_elems,
    int64_t hier_rs4_off, int64_t hier_bridge_off, int64_t hier_ag4_off, int64_t hier_flag_off,
    hipStream_t stream
);

void launch_dsv41_ipc_allreduce_flat8_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* flat8_cta_epochs,
    int64_t total_elems, int rank,
    int64_t chunk_elems_cap, int64_t eighth_elems,
    int64_t rs8_off, int64_t ag8_off, int64_t flag_off,
    hipStream_t stream
);

void launch_dsv41_ipc_allreduce_flat8_fp8_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* flat8_cta_epochs,
    int64_t total_elems, int rank,
    int64_t chunk_elems_cap, int64_t eighth_elems,
    int64_t rs8_off, int64_t ag8_off, int64_t flag_off,
    hipStream_t stream
);

void launch_dsv41_ipc_allgather_bf16_w32(
    const uint16_t* in_bf16, uint16_t* out_bf16,
    const int64_t* peer_ptrs, uint32_t* ag_cta_epochs,
    int64_t M, int64_t C, int gather_dim, int rank, int tp_size,
    int64_t ag_base_off, int64_t per_rank_slot_elems, int64_t flag_off,
    hipStream_t stream
);

void launch_dsv41_quant_bf16_to_fp8_128_w32(
    const uint16_t* x_bf16, uint8_t* out_fp8, float* out_scale, int M, int K, int64_t x_stride_m, hipStream_t stream
);
void launch_dsv41_fp8_gemm_wmma_128x128_gfx12(
    const uint8_t* a_fp8, const float* a_scale, const uint8_t* w_fp8, const void* w_scale,
    const uint16_t* bias_bf16, uint16_t* out_bf16, int M, int N, int K,
    int64_t w_stride_n, int64_t scale_stride_row, int64_t out_stride_m, int scale_mode, hipStream_t stream
);
void launch_dsv41_moe_fp8_prefill_wmma_gfx12(
    const uint16_t* x_bf16, const uint8_t* w13_fp8, const void* w13_scale,
    const uint8_t* w2_fp8, const void* w2_scale, const int32_t* topk_ids, const float* topk_weights,
    uint8_t* x_fp8, float* x_scale, uint16_t* mid_bf16, uint8_t* mid_fp8, float* mid_scale,
    int32_t* sorted_picks, int32_t* tile_expert, int32_t* tile_start, int32_t* tile_len,
    int32_t* total_tiles_buf, float* out_f32, uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts, int max_tiles,
    int64_t x_stride_m, int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e, int64_t w2_stride_row, int64_t s2_stride_e, int64_t s2_stride_row,
    int scale_mode, float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);
void launch_dsv41_indexer_prefill_paged_wmma_fp8(
    const uint8_t* q_fp8, const uint8_t* k_cache_u8, const float* weights,
    const int32_t* block_table, const int32_t* token_to_req,
    const int32_t* cu_seqlen_ks, const int32_t* cu_seqlen_ke,
    float* out_logits, int num_rows, int h_idx, int d_idx, int max_k_len,
    int max_blocks_per_seq, int64_t k_block_size, int64_t k_stride_blk,
    int64_t k_stride_tok, int64_t num_k_blocks, int64_t stride_out_r, hipStream_t stream
);

void launch_dsv41_moe_mxfp4_prefill_wmma_gfx12(
    const uint16_t* x_bf16,
    const uint8_t* w13_u8, const uint8_t* w13_scale_u8,
    const uint8_t* w2_u8,  const uint8_t* w2_scale_u8,
    const int32_t* topk_ids, const float* topk_weights,
    uint8_t* x_fp8, float* x_scale,
    uint16_t* mid_bf16, uint8_t* mid_fp8, float* mid_scale,
    int32_t* sorted_picks, int32_t* tile_expert, int32_t* tile_start, int32_t* tile_len,
    int32_t* total_tiles_buf, float* out_f32, uint16_t* out_bf16,
    int M, int H, int topk, int inter_real, int inter_stride, int num_experts, int max_tiles,
    int64_t x_stride_m,
    int64_t w13_stride_e, int64_t w13_stride_row, int64_t s13_stride_e, int64_t s13_stride_row,
    int64_t w2_stride_e,  int64_t w2_stride_row,  int64_t s2_stride_e,  int64_t s2_stride_row,
    float swiglu_limit, bool gate_up_interleaved, hipStream_t stream
);

void launch_dsv41_gather_trimmed_mxfp4_slots_w32(
    const uint8_t* w13_src, uint8_t* w13_dst,
    const uint8_t* s13_src, uint8_t* s13_dst,
    const uint8_t* w2_src,  uint8_t* w2_dst,
    const uint8_t* s2_src,  uint8_t* s2_dst,
    const int32_t* miss, const int32_t* n_miss_ptr, const int32_t* miss_slots,
    int H, int inter_real, int inter_stride, bool gate_up_interleaved,
    int64_t w13_se, int64_t w13_sr, int64_t w13_sc,
    int64_t s13_se, int64_t s13_sr, int64_t s13_sc,
    int64_t w2_se,  int64_t w2_sr,  int64_t w2_sc,
    int64_t s2_se,  int64_t s2_sr,  int64_t s2_sc,
    hipStream_t stream
);

void launch_dsv41_manage_slots_i32_w32(
    const int32_t* ids, int32_t* out,
    int32_t* table, int32_t* slot_expert, int64_t* scores, int64_t* clock_ptr,
    int32_t* miss, int32_t* n_miss_ptr, int32_t* miss_slots,
    int E, int S, int R, int policy, int decay, hipStream_t stream
);

void launch_dsv41_manage_slots_i64_w32(
    const int64_t* ids, int64_t* out,
    int32_t* table, int32_t* slot_expert, int64_t* scores, int64_t* clock_ptr,
    int32_t* miss, int32_t* n_miss_ptr, int32_t* miss_slots,
    int E, int S, int R, int policy, int decay, hipStream_t stream
);

int ipc_alloc_uncached_raw(int64_t nbytes, int64_t& out_ptr, uint8_t out_handle[64]);
int ipc_open_handle_raw(const uint8_t in_handle[64], int64_t& out_peer_ptr);
int ipc_enable_p2p_raw(int peer_device);
void ipc_close_handle_raw(int64_t peer_ptr);
void ipc_free_uncached_raw(int64_t local_ptr);

}  // namespace dsv41_rdna4_p2

static void unified_mla_prefill_wmma_op(
    torch::Tensor q,
    torch::Tensor swa_cache,          // ZERO-COPY: never call .contiguous() on KV cache!
    torch::Tensor swa_indices,
    torch::Tensor swa_indptr,
    c10::optional<torch::Tensor> extra_cache,
    c10::optional<torch::Tensor> extra_indices,
    c10::optional<torch::Tensor> extra_indptr,
    c10::optional<torch::Tensor> attn_sink,
    c10::optional<torch::Tensor> inv_rope_positions,
    c10::optional<torch::Tensor> inv_rope_cos_sin_cache,
    torch::Tensor output,
    double sm_scale,
    int64_t swa_num_blocks,
    int64_t swa_block_size,
    int64_t swa_stride_blk,
    int64_t swa_stride_tok,
    int64_t swa_scale_off,
    bool swa_is_fp8_ds,
    bool swa_is_fnuz,
    int64_t ex_num_blocks,
    int64_t ex_block_size,
    int64_t ex_stride_blk,
    int64_t ex_stride_tok,
    int64_t ex_scale_off,
    bool ex_is_fp8_ds,
    int64_t inv_rope_mode
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto swa_idx_c = swa_indices.to(torch::kInt32).contiguous();
    auto swa_ind_c = swa_indptr.to(torch::kInt32).contiguous();

    bool has_extra = extra_cache.has_value() && extra_indices.has_value() && extra_indptr.has_value();
    torch::Tensor ex_idx_c, ex_ind_c;
    const void* ex_ptr = swa_cache.data_ptr();
    const int32_t* ex_idx_ptr = swa_idx_c.data_ptr<int32_t>();
    const int32_t* ex_ind_ptr = swa_ind_c.data_ptr<int32_t>();
    int ex_idx_len = static_cast<int>(swa_idx_c.numel());
    if (has_extra) {
        ex_ptr = extra_cache.value().data_ptr();
        ex_idx_c = extra_indices.value().to(torch::kInt32).contiguous();
        ex_ind_c = extra_indptr.value().to(torch::kInt32).contiguous();
        ex_idx_ptr = ex_idx_c.data_ptr<int32_t>();
        ex_ind_ptr = ex_ind_c.data_ptr<int32_t>();
        ex_idx_len = static_cast<int>(ex_idx_c.numel());
    }

    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }

    torch::Tensor pos_c, cs_c;
    const int64_t* pos_ptr = nullptr;
    const float* cs_ptr = nullptr;
    int rope_mode = static_cast<int>(inv_rope_mode);
    if (rope_mode != 0 && inv_rope_positions.has_value() && inv_rope_cos_sin_cache.has_value()) {
        pos_c = inv_rope_positions.value().to(torch::kInt64).contiguous();
        cs_c = inv_rope_cos_sin_cache.value().to(torch::kFloat32).contiguous();
        pos_ptr = pos_c.data_ptr<int64_t>();
        cs_ptr = cs_c.data_ptr<float>();
    } else {
        rope_mode = 0;
    }

    TORCH_CHECK(output.dtype() == torch::kBFloat16 && output.stride(-1) == 1,
                "unified_mla_prefill_wmma expects BF16 output with contiguous last dim");

    dsv41_rdna4_p2::launch_dsv41_unified_mla_prefill_wmma(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        swa_cache.data_ptr(), swa_idx_c.data_ptr<int32_t>(), swa_ind_c.data_ptr<int32_t>(),
        ex_ptr, ex_idx_ptr, ex_ind_ptr, sink_ptr, pos_ptr, cs_ptr,
        reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)),
        swa_num_blocks * swa_block_size, swa_block_size, swa_stride_blk, swa_stride_tok,
        static_cast<int>(swa_scale_off), swa_is_fp8_ds, swa_is_fnuz,
        ex_num_blocks * ex_block_size, ex_block_size, ex_stride_blk, ex_stride_tok,
        static_cast<int>(ex_scale_off), ex_is_fp8_ds,
        static_cast<int>(swa_idx_c.numel()), ex_idx_len,
        q_c.stride(0), q_c.stride(1), output.stride(0), output.stride(1),
        has_extra, has_sink, rope_mode, at::hip::getCurrentHIPStream()
    );
}

static torch::Tensor indexer_dense_paged_wmma_fp8_op(
    torch::Tensor q_fp8,
    torch::Tensor k_cache_u8,         // ZERO-COPY: 3D strided uint8 cache!
    torch::Tensor weights,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    int64_t next_n,
    int64_t max_seq_len,
    int64_t k_num_blocks,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto sl_c = seq_lens.to(torch::kInt32).contiguous();

    int num_rows = static_cast<int>(q_u8.size(0));
    int h_idx = static_cast<int>(q_u8.size(1));
    int d_idx = static_cast<int>(q_u8.size(2));
    auto out = torch::empty({num_rows, max_seq_len}, weights.options().dtype(torch::kFloat32));

    dsv41_rdna4_p2::launch_dsv41_indexer_dense_paged_wmma_fp8(
        q_u8.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(k_cache_u8.data_ptr()),
        w_f32.data_ptr<float>(),
        bt_c.data_ptr<int32_t>(),
        sl_c.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        num_rows, static_cast<int>(next_n), h_idx, d_idx, static_cast<int>(max_seq_len),
        static_cast<int>(bt_c.size(1)), k_block_size, k_stride_blk, k_stride_tok,
        k_num_blocks, out.stride(0), (seq_lens.dim() == 2), at::hip::getCurrentHIPStream()
    );
    return out;
}

static std::tuple<torch::Tensor, torch::Tensor> indexer_candidate_paged_wmma_fp8_op(
    torch::Tensor q_fp8,
    torch::Tensor k_cache_u8,
    torch::Tensor weights,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    torch::Tensor cand_blocks,
    int64_t next_n,
    int64_t cand_block_size,
    int64_t k_num_blocks,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto sl_c = seq_lens.to(torch::kInt32).contiguous();
    auto cb_c = cand_blocks.to(torch::kInt32).contiguous();

    int num_rows = static_cast<int>(q_u8.size(0));
    int h_idx = static_cast<int>(q_u8.size(1));
    int d_idx = static_cast<int>(q_u8.size(2));
    int num_cand_blocks = static_cast<int>(cb_c.size(1));
    int num_cands = num_cand_blocks * static_cast<int>(cand_block_size);

    auto out_logits = torch::empty({num_rows, num_cands}, weights.options().dtype(torch::kFloat32));
    auto out_toks = torch::empty({num_rows, num_cands}, cb_c.options().dtype(torch::kInt32));

    dsv41_rdna4_p2::launch_dsv41_indexer_candidate_paged_wmma_fp8(
        q_u8.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(k_cache_u8.data_ptr()),
        w_f32.data_ptr<float>(),
        bt_c.data_ptr<int32_t>(),
        sl_c.data_ptr<int32_t>(),
        cb_c.data_ptr<int32_t>(),
        out_logits.data_ptr<float>(),
        out_toks.data_ptr<int32_t>(),
        num_rows, static_cast<int>(next_n), h_idx, d_idx,
        num_cand_blocks, static_cast<int>(cand_block_size),
        static_cast<int>(bt_c.size(1)), k_block_size, k_stride_blk, k_stride_tok,
        k_num_blocks, (seq_lens.dim() == 2), at::hip::getCurrentHIPStream()
    );
    return {out_logits, out_toks};
}

static void radix_top512_w32_op(
    torch::Tensor logits,
    c10::optional<torch::Tensor> tok_id_map,
    c10::optional<torch::Tensor> seq_lens,
    torch::Tensor out_indices,
    int64_t next_n,
    int64_t k
) {
    auto lf = logits.to(torch::kFloat32).contiguous();
    torch::Tensor map_c, sl_c;
    const int32_t* map_ptr = nullptr;
    const int32_t* sl_ptr = nullptr;
    if (tok_id_map.has_value()) {
        map_c = tok_id_map.value().to(torch::kInt32).contiguous();
        map_ptr = map_c.data_ptr<int32_t>();
    }
    if (seq_lens.has_value()) {
        sl_c = seq_lens.value().to(torch::kInt32).contiguous();
        sl_ptr = sl_c.data_ptr<int32_t>();
    }
    TORCH_CHECK(out_indices.dtype() == torch::kInt32 && out_indices.stride(-1) == 1,
                "out_indices must be int32 with contiguous last dim");

    dsv41_rdna4_p2::launch_dsv41_radix_top512_w32(
        lf.data_ptr<float>(), map_ptr, sl_ptr,
        out_indices.data_ptr<int32_t>(),
        static_cast<int>(lf.size(0)), static_cast<int>(next_n), static_cast<int>(lf.size(1)),
        lf.stride(0), out_indices.stride(0), static_cast<int>(k),
        (seq_lens.has_value() && seq_lens.value().dim() == 2), at::hip::getCurrentHIPStream()
    );
}

static void select_candidate_blocks_w32_op(
    torch::Tensor logits,
    torch::Tensor seq_lens,
    torch::Tensor out_cand_blocks,
    int64_t next_n,
    int64_t cand_block_size
) {
    auto lf = logits.to(torch::kFloat32).contiguous();
    auto sl_c = seq_lens.to(torch::kInt32).contiguous();
    int num_rows = static_cast<int>(lf.size(0));
    int num_items = static_cast<int>(lf.size(1));
    int max_coarse = (num_items + static_cast<int>(cand_block_size) - 1) / static_cast<int>(cand_block_size);
    auto scratch = torch::empty({num_rows, max_coarse}, lf.options());

    dsv41_rdna4_p2::launch_dsv41_select_candidate_blocks_w32(
        lf.data_ptr<float>(), sl_c.data_ptr<int32_t>(),
        scratch.data_ptr<float>(), out_cand_blocks.data_ptr<int32_t>(),
        num_rows, static_cast<int>(next_n), num_items, lf.stride(0),
        static_cast<int>(cand_block_size), max_coarse,
        static_cast<int>(out_cand_blocks.size(1)), out_cand_blocks.stride(0),
        (seq_lens.dim() == 2), at::hip::getCurrentHIPStream()
    );
}

static void topk_pack_1launch_w32_op(
    torch::Tensor topk_indices,
    torch::Tensor token_to_req,
    torch::Tensor block_table,
    torch::Tensor is_valid_token,
    torch::Tensor out_ragged,
    torch::Tensor out_indptr,
    torch::Tensor out_lens,
    int64_t block_size
) {
    auto tk = topk_indices.to(torch::kInt32);
    auto t2r = token_to_req.to(torch::kInt32).contiguous();
    auto bt = block_table.to(torch::kInt32);
    auto iv = is_valid_token.to(torch::kBool).contiguous();
    dsv41_rdna4_p2::launch_dsv41_topk_pack_1launch_w32(
        tk.data_ptr<int32_t>(), t2r.data_ptr<int32_t>(),
        bt.data_ptr<int32_t>(), iv.data_ptr<bool>(),
        out_ragged.data_ptr<int32_t>(), out_indptr.data_ptr<int32_t>(), out_lens.data_ptr<int32_t>(),
        static_cast<int>(tk.size(0)), static_cast<int>(tk.size(1)),
        tk.stride(0), bt.stride(0), static_cast<int>(bt.size(1)),
        static_cast<int>(block_size), at::hip::getCurrentHIPStream()
    );
}

static void swa_dense_to_ragged_1launch_w32_op(
    torch::Tensor dense_indices,
    torch::Tensor lens,
    torch::Tensor out_ragged_buf,
    torch::Tensor out_indptr_buf
) {
    auto di = dense_indices.to(torch::kInt32);
    auto ln = lens.to(torch::kInt32).contiguous();
    dsv41_rdna4_p2::launch_dsv41_swa_dense_to_ragged_1launch_w32(
        di.data_ptr<int32_t>(), ln.data_ptr<int32_t>(),
        out_ragged_buf.data_ptr<int32_t>(), out_indptr_buf.data_ptr<int32_t>(),
        static_cast<int>(di.size(0)), static_cast<int>(di.size(1)),
        di.stride(0), at::hip::getCurrentHIPStream()
    );
}

static void mono_attn_decode_persistent_w32_op(
    torch::Tensor q,
    torch::Tensor swa_cache,          // ZERO-COPY 3D strided!
    torch::Tensor swa_indices,
    torch::Tensor swa_indptr,
    c10::optional<torch::Tensor> extra_cache,
    c10::optional<torch::Tensor> extra_indices,
    c10::optional<torch::Tensor> extra_indptr,
    c10::optional<torch::Tensor> attn_sink,
    c10::optional<torch::Tensor> inv_rope_positions,
    c10::optional<torch::Tensor> inv_rope_cos_sin_cache,
    c10::optional<torch::Tensor> partial_out,
    c10::optional<torch::Tensor> partial_lse,
    torch::Tensor output,
    double sm_scale,
    int64_t num_splits,
    int64_t swa_num_blocks,
    int64_t swa_block_size,
    int64_t swa_stride_blk,
    int64_t swa_stride_tok,
    int64_t swa_scale_off,
    bool swa_is_fp8_ds,
    bool swa_is_fnuz,
    int64_t ex_num_blocks,
    int64_t ex_block_size,
    int64_t ex_stride_blk,
    int64_t ex_stride_tok,
    int64_t ex_scale_off,
    bool ex_is_fp8_ds,
    int64_t inv_rope_mode
) {
    auto q_c = q.to(torch::kBFloat16).contiguous();
    auto swa_idx_c = swa_indices.to(torch::kInt32).contiguous();
    auto swa_ind_c = swa_indptr.to(torch::kInt32).contiguous();

    bool has_extra = extra_cache.has_value() && extra_indices.has_value() && extra_indptr.has_value();
    torch::Tensor ex_idx_c, ex_ind_c;
    const void* ex_ptr = swa_cache.data_ptr();
    const int32_t* ex_idx_ptr = swa_idx_c.data_ptr<int32_t>();
    const int32_t* ex_ind_ptr = swa_ind_c.data_ptr<int32_t>();
    int ex_idx_len = static_cast<int>(swa_idx_c.numel());
    if (has_extra) {
        ex_ptr = extra_cache.value().data_ptr();
        ex_idx_c = extra_indices.value().to(torch::kInt32).contiguous();
        ex_ind_c = extra_indptr.value().to(torch::kInt32).contiguous();
        ex_idx_ptr = ex_idx_c.data_ptr<int32_t>();
        ex_ind_ptr = ex_ind_c.data_ptr<int32_t>();
        ex_idx_len = static_cast<int>(ex_idx_c.numel());
    }

    bool has_sink = attn_sink.has_value();
    torch::Tensor sink_c;
    const float* sink_ptr = nullptr;
    if (has_sink) {
        sink_c = attn_sink.value().to(torch::kFloat32).contiguous();
        sink_ptr = sink_c.data_ptr<float>();
    }

    torch::Tensor pos_c, cs_c;
    const int64_t* pos_ptr = nullptr;
    const float* cs_ptr = nullptr;
    int rope_mode = static_cast<int>(inv_rope_mode);
    if (rope_mode != 0 && inv_rope_positions.has_value() && inv_rope_cos_sin_cache.has_value()) {
        pos_c = inv_rope_positions.value().to(torch::kInt64).contiguous();
        cs_c = inv_rope_cos_sin_cache.value().to(torch::kFloat32).contiguous();
        pos_ptr = pos_c.data_ptr<int64_t>();
        cs_ptr = cs_c.data_ptr<float>();
    } else {
        rope_mode = 0;
    }

    float* po_ptr = (num_splits > 1 && partial_out.has_value()) ? partial_out.value().data_ptr<float>() : nullptr;
    float* pl_ptr = (num_splits > 1 && partial_lse.has_value()) ? partial_lse.value().data_ptr<float>() : nullptr;

    dsv41_rdna4_p2::launch_dsv41_mono_attn_decode_persistent_w32(
        reinterpret_cast<const uint16_t*>(q_c.data_ptr<at::BFloat16>()),
        swa_cache.data_ptr(), swa_idx_c.data_ptr<int32_t>(), swa_ind_c.data_ptr<int32_t>(),
        ex_ptr, ex_idx_ptr, ex_ind_ptr, sink_ptr, pos_ptr, cs_ptr,
        po_ptr, pl_ptr, reinterpret_cast<uint16_t*>(output.data_ptr<at::BFloat16>()),
        static_cast<float>(sm_scale),
        static_cast<int>(q_c.size(0)), static_cast<int>(q_c.size(1)), static_cast<int>(num_splits),
        swa_num_blocks * swa_block_size, swa_block_size, swa_stride_blk, swa_stride_tok,
        static_cast<int>(swa_scale_off), swa_is_fp8_ds, swa_is_fnuz,
        ex_num_blocks * ex_block_size, ex_block_size, ex_stride_blk, ex_stride_tok,
        static_cast<int>(ex_scale_off), ex_is_fp8_ds,
        static_cast<int>(swa_idx_c.numel()), ex_idx_len,
        q_c.stride(0), q_c.stride(1), output.stride(0), output.stride(1),
        has_extra, has_sink, rope_mode, at::hip::getCurrentHIPStream()
    );
}

static void mono_cand_indexer_top512_w32_op(
    torch::Tensor q_fp8,
    torch::Tensor k_cache_u8,
    torch::Tensor weights,
    torch::Tensor block_table,
    torch::Tensor seq_lens,
    torch::Tensor cand_blocks,
    torch::Tensor scratch_logits,
    torch::Tensor scratch_tok_ids,
    torch::Tensor out_topk,
    int64_t next_n,
    int64_t cand_block_size,
    int64_t k_num_blocks,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    int64_t k_top
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto sl_c = seq_lens.to(torch::kInt32).contiguous();
    auto cb_c = cand_blocks.to(torch::kInt32).contiguous();

    dsv41_rdna4_p2::launch_dsv41_mono_cand_indexer_top512_w32(
        q_u8.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(k_cache_u8.data_ptr()),
        w_f32.data_ptr<float>(),
        bt_c.data_ptr<int32_t>(),
        sl_c.data_ptr<int32_t>(),
        cb_c.data_ptr<int32_t>(),
        scratch_logits.data_ptr<float>(),
        scratch_tok_ids.data_ptr<int32_t>(),
        out_topk.data_ptr<int32_t>(),
        static_cast<int>(q_u8.size(0)), static_cast<int>(next_n),
        static_cast<int>(q_u8.size(1)), static_cast<int>(q_u8.size(2)),
        static_cast<int>(cb_c.size(1)), static_cast<int>(cand_block_size),
        static_cast<int>(bt_c.size(1)), k_block_size, k_stride_blk, k_stride_tok,
        k_num_blocks, out_topk.stride(0), static_cast<int>(k_top),
        (seq_lens.dim() == 2), at::hip::getCurrentHIPStream()
    );
}

static void indexer_k_quant_and_cache_w32_op(
    torch::Tensor k_in,
    torch::Tensor k_cache_u8,
    torch::Tensor slot_mapping,
    int64_t k_num_blocks,
    int64_t k_block_size,
    int64_t k_stride_blk,
    int64_t k_stride_tok,
    bool ue8m0_scale
) {
    TORCH_CHECK(k_in.dim() == 2 && k_in.size(1) == 128, "k_in must be [T, 128]");
    TORCH_CHECK(k_in.stride(1) == 1, "k_in last dim must be contiguous");
    bool is_f32 = (k_in.scalar_type() == torch::kFloat32);
    auto k_src = is_f32 ? k_in : k_in.to(torch::kBFloat16);
    if (k_src.stride(1) != 1) k_src = k_src.contiguous();
    auto sm_i64 = (slot_mapping.scalar_type() == torch::kInt64 && slot_mapping.is_contiguous())
                      ? slot_mapping
                      : slot_mapping.to(torch::kInt64).contiguous();
    dsv41_rdna4_p2::launch_dsv41_indexer_k_quant_and_cache_w32(
        k_src.data_ptr(),
        static_cast<uint8_t*>(k_cache_u8.data_ptr()),
        sm_i64.data_ptr<int64_t>(),
        static_cast<int>(k_src.size(0)),
        k_src.stride(0),
        k_num_blocks,
        k_block_size,
        k_stride_blk,
        k_stride_tok,
        is_f32,
        ue8m0_scale,
        at::hip::getCurrentHIPStream()
    );
}

static torch::Tensor fp8_linear_gfx12_op(
    torch::Tensor x_bf16,
    torch::Tensor w_fp8,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_bf16,
    int64_t scale_mode,
    int64_t gemv_max_m
) {
    TORCH_CHECK(x_bf16.dim() == 2 && w_fp8.dim() == 2, "x and w must be 2D");
    TORCH_CHECK(x_bf16.size(1) == w_fp8.size(1), "K dimension mismatch between x and w");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16
                   : x_bf16.to(torch::kBFloat16).contiguous();
    auto w_u8 = w_fp8.view(torch::kUInt8);
    if (w_u8.stride(1) != 1) w_u8 = w_u8.contiguous();

    bool is_e8m0 = (scale_mode == 1 || scale_mode == 2);
    torch::Tensor ws_c;
    if (is_e8m0) {
        ws_c = w_scale.view(torch::kUInt8).contiguous();
    } else {
        ws_c = (w_scale.scalar_type() == torch::kFloat32 && w_scale.is_contiguous())
                   ? w_scale
                   : w_scale.to(torch::kFloat32).contiguous();
    }
    int64_t scale_stride_row = (ws_c.dim() >= 2) ? ws_c.stride(0) : 1;

    torch::Tensor b_c;
    const uint16_t* b_ptr = nullptr;
    if (bias_bf16.has_value() && bias_bf16->defined()) {
        b_c = (bias_bf16->scalar_type() == torch::kBFloat16 && bias_bf16->is_contiguous())
                  ? *bias_bf16
                  : bias_bf16->to(torch::kBFloat16).contiguous();
        b_ptr = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }

    const int M = static_cast<int>(x_c.size(0));
    const int N = static_cast<int>(w_u8.size(0));
    const int K = static_cast<int>(w_u8.size(1));
    auto out = torch::empty({M, N}, x_c.options().dtype(torch::kBFloat16));

    dsv41_rdna4_p2::launch_dsv41_fp8_linear_gfx12(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w_u8.data_ptr<uint8_t>(),
        ws_c.data_ptr(),
        b_ptr,
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, N, K,
        x_c.stride(0), w_u8.stride(0), scale_stride_row, out.stride(0),
        static_cast<int>(scale_mode), static_cast<int>(gemv_max_m),
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor moe_mxfp4_decode_w32_op(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor w13_scale_u8,
    torch::Tensor w2_u8,
    torch::Tensor w2_scale_u8,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor mid_f32,
    torch::Tensor unique_experts,
    torch::Tensor expert_offsets,
    torch::Tensor sorted_picks,
    torch::Tensor num_unique,
    int64_t inter_real,
    double swiglu_limit,
    bool gate_up_interleaved = false
) {
    TORCH_CHECK(x_bf16.dim() == 2 && w13_u8.dim() == 3 && w2_u8.dim() == 3, "Invalid MoE tensor dims");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_u8.view(torch::kUInt8);
    if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto s13_c = w13_scale_u8.view(torch::kUInt8);
    if (s13_c.stride(2) != 1) s13_c = s13_c.contiguous();
    auto w2_c = w2_u8.view(torch::kUInt8);
    if (w2_c.stride(2) != 1) w2_c = w2_c.contiguous();
    auto s2_c = w2_scale_u8.view(torch::kUInt8);
    if (s2_c.stride(2) != 1) s2_c = s2_c.contiguous();

    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                     ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                     ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();

    const int M = static_cast<int>(x_c.size(0));
    const int H = static_cast<int>(x_c.size(1));
    const int topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0));
    const int inter_stride = static_cast<int>(w13_c.size(1) / 2);

    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_mxfp4_decode_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w13_c.data_ptr<uint8_t>(), s13_c.data_ptr<uint8_t>(),
        w2_c.data_ptr<uint8_t>(),  s2_c.data_ptr<uint8_t>(),
        ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        mid_f32.data_ptr<float>(),
        unique_experts.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
        sorted_picks.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, H, topk, static_cast<int>(inter_real), inter_stride, E,
        x_c.stride(0),
        w13_c.stride(0), w13_c.stride(1), s13_c.stride(0), s13_c.stride(1),
        w2_c.stride(0),  w2_c.stride(1),  s2_c.stride(0),  s2_c.stride(1),
        out.stride(0), static_cast<float>(swiglu_limit), gate_up_interleaved,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor moe_fp8_decode_w32_op(
    torch::Tensor x_bf16,
    torch::Tensor w13_fp8,
    torch::Tensor w13_scale,
    torch::Tensor w2_fp8,
    torch::Tensor w2_scale,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor mid_f32,
    torch::Tensor unique_experts,
    torch::Tensor expert_offsets,
    torch::Tensor sorted_picks,
    torch::Tensor num_unique,
    int64_t inter_real,
    int64_t scale_mode,
    double swiglu_limit,
    bool gate_up_interleaved = false
) {
    TORCH_CHECK(x_bf16.dim() == 2 && w13_fp8.dim() == 3 && w2_fp8.dim() == 3, "Invalid FP8 MoE tensor dims");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_fp8.view(torch::kUInt8);
    if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto w2_c = w2_fp8.view(torch::kUInt8);
    if (w2_c.stride(2) != 1) w2_c = w2_c.contiguous();

    bool is_e8m0 = (scale_mode == 1 || scale_mode == 2);
    auto prep_scale = [&](torch::Tensor s) -> torch::Tensor {
        if (is_e8m0) return s.view(torch::kUInt8).contiguous();
        return (s.scalar_type() == torch::kFloat32 && s.is_contiguous()) ? s : s.to(torch::kFloat32).contiguous();
    };
    auto s13_c = prep_scale(w13_scale);
    auto s2_c  = prep_scale(w2_scale);

    int64_t s13_se = (s13_c.dim() >= 2 || s13_c.numel() > 1) ? s13_c.stride(0) : 0;
    int64_t s13_sr = (s13_c.dim() >= 3) ? s13_c.stride(1) : 1;
    int64_t s2_se  = (s2_c.dim() >= 2 || s2_c.numel() > 1) ? s2_c.stride(0) : 0;
    int64_t s2_sr  = (s2_c.dim() >= 3) ? s2_c.stride(1) : 1;

    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                     ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                     ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();

    const int M = static_cast<int>(x_c.size(0));
    const int H = static_cast<int>(x_c.size(1));
    const int topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0));
    const int inter_stride = static_cast<int>(w13_c.size(1) / 2);

    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_fp8_decode_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w13_c.data_ptr<uint8_t>(), s13_c.data_ptr(),
        w2_c.data_ptr<uint8_t>(),  s2_c.data_ptr(),
        ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        mid_f32.data_ptr<float>(),
        unique_experts.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
        sorted_picks.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, H, topk, static_cast<int>(inter_real), inter_stride, E,
        x_c.stride(0),
        w13_c.stride(0), w13_c.stride(1), s13_se, s13_sr,
        w2_c.stride(0),  w2_c.stride(1),  s2_se,  s2_sr,
        out.stride(0), static_cast<int>(scale_mode), static_cast<float>(swiglu_limit), gate_up_interleaved,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static py::tuple ipc_alloc_uncached_op(int64_t nbytes) {
    int64_t ptr = 0;
    uint8_t handle[64] = {};
    int rc = dsv41_rdna4_p2::ipc_alloc_uncached_raw(nbytes, ptr, handle);
    TORCH_CHECK(rc == 0, "hipExtMallocWithFlags(Uncached) / hipIpcGetMemHandle failed with rc=", rc);
    return py::make_tuple(ptr, py::bytes(reinterpret_cast<const char*>(handle), 64));
}

static int64_t ipc_open_handle_op(const std::string& handle_bytes) {
    TORCH_CHECK(handle_bytes.size() == 64, "Expected 64-byte HIP IPC handle");
    int64_t peer_ptr = 0;
    int rc = dsv41_rdna4_p2::ipc_open_handle_raw(
        reinterpret_cast<const uint8_t*>(handle_bytes.data()), peer_ptr
    );
    TORCH_CHECK(rc == 0, "hipIpcOpenMemHandle failed with rc=", rc);
    return peer_ptr;
}

static bool ipc_enable_p2p_op(int64_t peer_device) {
    return dsv41_rdna4_p2::ipc_enable_p2p_raw(static_cast<int>(peer_device)) == 0;
}

static void ipc_close_handle_op(int64_t peer_ptr) {
    dsv41_rdna4_p2::ipc_close_handle_raw(peer_ptr);
}

static void ipc_free_uncached_op(int64_t local_ptr) {
    dsv41_rdna4_p2::ipc_free_uncached_raw(local_ptr);
}

static torch::Tensor ipc_allreduce_bf16_w32_op(
    torch::Tensor in_bf16,
    torch::Tensor peer_ptrs,
    torch::Tensor cta_epochs,
    int64_t rank,
    int64_t tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes,
    bool inplace = false
) {
    TORCH_CHECK(in_bf16.dim() >= 1, "in_bf16 must have >= 1 dim");
    auto x_c = (in_bf16.scalar_type() == torch::kBFloat16 && in_bf16.is_contiguous())
                   ? in_bf16 : in_bf16.to(torch::kBFloat16).contiguous();
    int M, N;
    if (x_c.dim() == 2) {
        M = static_cast<int>(x_c.size(0));
        N = static_cast<int>(x_c.size(1));
    } else {
        M = 1;
        N = static_cast<int>(x_c.numel());
    }
    TORCH_CHECK(static_cast<int64_t>(M) * N <= slot_elems, "IPC all-reduce payload exceeds slot_elems");
    auto out = (inplace && x_c.data_ptr() == in_bf16.data_ptr())
                   ? in_bf16
                   : torch::empty_like(x_c);
    dsv41_rdna4_p2::launch_dsv41_ipc_allreduce_bf16_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        M, N, static_cast<int64_t>(N), static_cast<int64_t>(N),
        static_cast<int>(rank), static_cast<int>(tp_size), slot_elems, flag_offset_bytes,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor ipc_allreduce_hier_4x2_bf16_w32_op(
    torch::Tensor in_bf16,
    torch::Tensor hier_peer_ptrs,
    torch::Tensor hier_cta_epochs,
    int64_t island_id,
    int64_t local_r,
    bool has_bridge,
    int64_t hier_chunk_elems,
    int64_t hier_quarter_elems,
    int64_t hier_rs4_off,
    int64_t hier_bridge_off,
    int64_t hier_ag4_off,
    int64_t hier_flag_off,
    bool inplace = true
) {
    TORCH_CHECK(in_bf16.dim() >= 1, "in_bf16 must have >= 1 dim");
    auto x_c = (in_bf16.scalar_type() == torch::kBFloat16 && in_bf16.is_contiguous())
                   ? in_bf16 : in_bf16.to(torch::kBFloat16).contiguous();
    const int64_t total_elems = x_c.numel();
    auto out = (inplace && x_c.data_ptr() == in_bf16.data_ptr())
                   ? in_bf16
                   : torch::empty_like(x_c);
    dsv41_rdna4_p2::launch_dsv41_ipc_allreduce_hier_4x2_bf16_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        hier_peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(hier_cta_epochs.data_ptr()),
        total_elems,
        static_cast<int>(island_id),
        static_cast<int>(local_r),
        has_bridge,
        hier_chunk_elems,
        hier_quarter_elems,
        hier_rs4_off,
        hier_bridge_off,
        hier_ag4_off,
        hier_flag_off,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor fp8_gemv_ipc_allreduce_w32_op(
    torch::Tensor x_bf16,
    torch::Tensor w_fp8,
    torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_bf16,
    torch::Tensor peer_ptrs,
    torch::Tensor cta_epochs,
    int64_t scale_mode,
    int64_t rank,
    int64_t tp_size,
    int64_t slot_elems,
    int64_t flag_offset_bytes
) {
    TORCH_CHECK(x_bf16.dim() == 2 && w_fp8.dim() == 2, "x and w must be 2D");
    TORCH_CHECK(x_bf16.size(0) <= 16, "Fused FP8 GEMV + IPC AR requires M <= 16");
    TORCH_CHECK(x_bf16.size(1) == w_fp8.size(1), "K dimension mismatch");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w_u8 = w_fp8.view(torch::kUInt8);
    if (w_u8.stride(1) != 1) w_u8 = w_u8.contiguous();

    bool is_e8m0 = (scale_mode == 1 || scale_mode == 2);
    torch::Tensor ws_c = is_e8m0
        ? w_scale.view(torch::kUInt8).contiguous()
        : ((w_scale.scalar_type() == torch::kFloat32 && w_scale.is_contiguous())
               ? w_scale : w_scale.to(torch::kFloat32).contiguous());
    int64_t scale_stride_row = (ws_c.dim() >= 2) ? ws_c.stride(0) : 1;

    torch::Tensor b_c;
    const uint16_t* b_ptr = nullptr;
    if (bias_bf16.has_value() && bias_bf16->defined()) {
        b_c = (bias_bf16->scalar_type() == torch::kBFloat16 && bias_bf16->is_contiguous())
                  ? *bias_bf16 : bias_bf16->to(torch::kBFloat16).contiguous();
        b_ptr = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }

    const int M = static_cast<int>(x_c.size(0));
    const int N = static_cast<int>(w_u8.size(0));
    const int K = static_cast<int>(w_u8.size(1));
    TORCH_CHECK(static_cast<int64_t>(M) * N <= slot_elems, "Fused GEMV+IPC AR exceeds slot_elems");
    auto out = torch::empty({M, N}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_fp8_gemv_ipc_allreduce_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w_u8.data_ptr<uint8_t>(), ws_c.data_ptr(), b_ptr,
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        M, N, K, x_c.stride(0), w_u8.stride(0), scale_stride_row, out.stride(0),
        static_cast<int>(scale_mode), static_cast<int>(rank), static_cast<int>(tp_size),
        slot_elems, flag_offset_bytes, at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor moe_mxfp4_ipc_decode_w32_op(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8, torch::Tensor w13_scale_u8,
    torch::Tensor w2_u8,  torch::Tensor w2_scale_u8,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor mid_f32,
    torch::Tensor unique_experts, torch::Tensor expert_offsets,
    torch::Tensor sorted_picks, torch::Tensor num_unique,
    torch::Tensor peer_ptrs, torch::Tensor cta_epochs,
    int64_t inter_real, double swiglu_limit,
    int64_t rank, int64_t tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    bool gate_up_interleaved = false
) {
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) <= 16, "Fused MoE+IPC AR requires M <= 16");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_u8.view(torch::kUInt8); if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto s13_c = w13_scale_u8.view(torch::kUInt8); if (s13_c.stride(2) != 1) s13_c = s13_c.contiguous();
    auto w2_c  = w2_u8.view(torch::kUInt8);  if (w2_c.stride(2) != 1)  w2_c  = w2_c.contiguous();
    auto s2_c  = w2_scale_u8.view(torch::kUInt8);  if (s2_c.stride(2) != 1)  s2_c  = s2_c.contiguous();
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                     ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                     ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();

    torch::Tensor sh_c;
    const uint16_t* sh_ptr = nullptr;
    int64_t sh_stride = 0;
    if (shared_out.has_value() && shared_out->defined()) {
        sh_c = (shared_out->scalar_type() == torch::kBFloat16 && shared_out->stride(1) == 1)
                   ? *shared_out : shared_out->to(torch::kBFloat16).contiguous();
        sh_ptr = reinterpret_cast<const uint16_t*>(sh_c.data_ptr());
        sh_stride = sh_c.stride(0);
    }

    const int M = static_cast<int>(x_c.size(0));
    const int H = static_cast<int>(x_c.size(1));
    const int topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0));
    const int inter_stride = static_cast<int>(w13_c.size(1) / 2);
    TORCH_CHECK(static_cast<int64_t>(M) * H <= slot_elems, "Fused MoE+IPC AR exceeds slot_elems");

    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_mxfp4_ipc_decode_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w13_c.data_ptr<uint8_t>(), s13_c.data_ptr<uint8_t>(),
        w2_c.data_ptr<uint8_t>(),  s2_c.data_ptr<uint8_t>(),
        ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        sh_ptr, mid_f32.data_ptr<float>(),
        unique_experts.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
        sorted_picks.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(), reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        M, H, topk, static_cast<int>(inter_real), inter_stride, E,
        x_c.stride(0),
        w13_c.stride(0), w13_c.stride(1), s13_c.stride(0), s13_c.stride(1),
        w2_c.stride(0),  w2_c.stride(1),  s2_c.stride(0),  s2_c.stride(1),
        sh_stride, out.stride(0), static_cast<float>(swiglu_limit), gate_up_interleaved,
        static_cast<int>(rank), static_cast<int>(tp_size), slot_elems, flag_offset_bytes,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor moe_fp8_ipc_decode_w32_op(
    torch::Tensor x_bf16,
    torch::Tensor w13_fp8, torch::Tensor w13_scale,
    torch::Tensor w2_fp8,  torch::Tensor w2_scale,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    c10::optional<torch::Tensor> shared_out,
    torch::Tensor mid_f32,
    torch::Tensor unique_experts, torch::Tensor expert_offsets,
    torch::Tensor sorted_picks, torch::Tensor num_unique,
    torch::Tensor peer_ptrs, torch::Tensor cta_epochs,
    int64_t inter_real, int64_t scale_mode, double swiglu_limit,
    int64_t rank, int64_t tp_size, int64_t slot_elems, int64_t flag_offset_bytes,
    bool gate_up_interleaved = false
) {
    TORCH_CHECK(x_bf16.dim() == 2 && x_bf16.size(0) <= 16, "Fused FP8 MoE+IPC AR requires M <= 16");
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1)
                   ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_fp8.view(torch::kUInt8); if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto w2_c  = w2_fp8.view(torch::kUInt8);  if (w2_c.stride(2) != 1)  w2_c  = w2_c.contiguous();
    bool is_e8m0 = (scale_mode == 1 || scale_mode == 2);
    auto prep_scale = [&](torch::Tensor s) -> torch::Tensor {
        if (is_e8m0) return s.view(torch::kUInt8).contiguous();
        return (s.scalar_type() == torch::kFloat32 && s.is_contiguous()) ? s : s.to(torch::kFloat32).contiguous();
    };
    auto s13_c = prep_scale(w13_scale);
    auto s2_c  = prep_scale(w2_scale);
    int64_t s13_se = (s13_c.dim() >= 2 || s13_c.numel() > 1) ? s13_c.stride(0) : 0;
    int64_t s13_sr = (s13_c.dim() >= 3) ? s13_c.stride(1) : 1;
    int64_t s2_se  = (s2_c.dim() >= 2 || s2_c.numel() > 1) ? s2_c.stride(0) : 0;
    int64_t s2_sr  = (s2_c.dim() >= 3) ? s2_c.stride(1) : 1;

    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                     ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                     ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();

    torch::Tensor sh_c;
    const uint16_t* sh_ptr = nullptr;
    int64_t sh_stride = 0;
    if (shared_out.has_value() && shared_out->defined()) {
        sh_c = (shared_out->scalar_type() == torch::kBFloat16 && shared_out->stride(1) == 1)
                   ? *shared_out : shared_out->to(torch::kBFloat16).contiguous();
        sh_ptr = reinterpret_cast<const uint16_t*>(sh_c.data_ptr());
        sh_stride = sh_c.stride(0);
    }

    const int M = static_cast<int>(x_c.size(0));
    const int H = static_cast<int>(x_c.size(1));
    const int topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0));
    const int inter_stride = static_cast<int>(w13_c.size(1) / 2);
    TORCH_CHECK(static_cast<int64_t>(M) * H <= slot_elems, "Fused FP8 MoE+IPC AR exceeds slot_elems");

    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_fp8_ipc_decode_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w13_c.data_ptr<uint8_t>(), s13_c.data_ptr(),
        w2_c.data_ptr<uint8_t>(),  s2_c.data_ptr(),
        ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        sh_ptr, mid_f32.data_ptr<float>(),
        unique_experts.data_ptr<int32_t>(), expert_offsets.data_ptr<int32_t>(),
        sorted_picks.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(), reinterpret_cast<uint32_t*>(cta_epochs.data_ptr()),
        M, H, topk, static_cast<int>(inter_real), inter_stride, E,
        x_c.stride(0),
        w13_c.stride(0), w13_c.stride(1), s13_se, s13_sr,
        w2_c.stride(0),  w2_c.stride(1),  s2_se,  s2_sr,
        sh_stride, out.stride(0), static_cast<int>(scale_mode), static_cast<float>(swiglu_limit), gate_up_interleaved,
        static_cast<int>(rank), static_cast<int>(tp_size), slot_elems, flag_offset_bytes,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor ipc_allreduce_flat8_bf16_w32_op(
    torch::Tensor in_bf16,
    torch::Tensor peer_ptrs,
    torch::Tensor flat8_cta_epochs,
    int64_t rank,
    int64_t chunk_elems_cap,
    int64_t eighth_elems,
    int64_t rs8_off,
    int64_t ag8_off,
    int64_t flag_off,
    bool inplace = true
) {
    TORCH_CHECK(in_bf16.dim() >= 1, "in_bf16 must have >= 1 dim");
    auto x_c = (in_bf16.scalar_type() == torch::kBFloat16 && in_bf16.is_contiguous())
                   ? in_bf16 : in_bf16.to(torch::kBFloat16).contiguous();
    auto out = (inplace && x_c.data_ptr() == in_bf16.data_ptr())
                   ? in_bf16 : torch::empty_like(x_c);
    dsv41_rdna4_p2::launch_dsv41_ipc_allreduce_flat8_bf16_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(flat8_cta_epochs.data_ptr()),
        x_c.numel(), static_cast<int>(rank),
        chunk_elems_cap, eighth_elems, rs8_off, ag8_off, flag_off,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor ipc_allreduce_flat8_fp8_w32_op(
    torch::Tensor in_bf16,
    torch::Tensor peer_ptrs,
    torch::Tensor flat8_cta_epochs,
    int64_t rank,
    int64_t chunk_elems_cap,
    int64_t eighth_elems,
    int64_t rs8_off,
    int64_t ag8_off,
    int64_t flag_off,
    bool inplace = true
) {
    TORCH_CHECK(in_bf16.dim() >= 1, "in_bf16 must have >= 1 dim");
    auto x_c = (in_bf16.scalar_type() == torch::kBFloat16 && in_bf16.is_contiguous())
                   ? in_bf16 : in_bf16.to(torch::kBFloat16).contiguous();
    auto out = (inplace && x_c.data_ptr() == in_bf16.data_ptr())
                   ? in_bf16 : torch::empty_like(x_c);
    dsv41_rdna4_p2::launch_dsv41_ipc_allreduce_flat8_fp8_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(flat8_cta_epochs.data_ptr()),
        x_c.numel(), static_cast<int>(rank),
        chunk_elems_cap, eighth_elems, rs8_off, ag8_off, flag_off,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor ipc_allgather_bf16_w32_op(
    torch::Tensor in_bf16,
    torch::Tensor peer_ptrs,
    torch::Tensor ag_cta_epochs,
    int64_t gather_dim,
    int64_t rank,
    int64_t tp_size,
    int64_t ag_base_off,
    int64_t per_rank_slot_elems,
    int64_t flag_off
) {
    TORCH_CHECK(in_bf16.dim() >= 1, "in_bf16 must have >= 1 dim");
    TORCH_CHECK(gather_dim == 0 || gather_dim == 1, "gather_dim must be 0 (dim=0) or 1 (dim=-1)");
    auto x_c = (in_bf16.scalar_type() == torch::kBFloat16 && in_bf16.is_contiguous())
                   ? in_bf16 : in_bf16.to(torch::kBFloat16).contiguous();
    std::vector<int64_t> out_shape(x_c.sizes().begin(), x_c.sizes().end());
    int64_t M, C;
    if (gather_dim == 0) {
        out_shape[0] *= tp_size;
        M = x_c.size(0);
        C = (x_c.dim() == 1) ? 1 : (x_c.numel() / M);
    } else {
        out_shape.back() *= tp_size;
        C = x_c.size(-1);
        M = x_c.numel() / C;
    }
    auto out = torch::empty(out_shape, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_ipc_allgather_bf16_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        peer_ptrs.data_ptr<int64_t>(),
        reinterpret_cast<uint32_t*>(ag_cta_epochs.data_ptr()),
        M, C, static_cast<int>(gather_dim), static_cast<int>(rank), static_cast<int>(tp_size),
        ag_base_off, per_rank_slot_elems, flag_off,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static torch::Tensor fp8_linear_prefill_128x128_gfx12_op(
    torch::Tensor x_bf16, torch::Tensor w_fp8, torch::Tensor w_scale,
    c10::optional<torch::Tensor> bias_bf16, torch::Tensor a_fp8_buf, torch::Tensor a_scale_buf, int64_t scale_mode
) {
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1) ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w_u8 = w_fp8.view(torch::kUInt8); if (w_u8.stride(1) != 1) w_u8 = w_u8.contiguous();
    auto ws_c = (w_scale.scalar_type() == torch::kFloat32 && w_scale.is_contiguous()) ? w_scale : w_scale.to(torch::kFloat32).contiguous();
    int64_t scale_stride_row = (ws_c.dim() >= 2) ? ws_c.stride(0) : 1;
    torch::Tensor b_c; const uint16_t* b_ptr = nullptr;
    if (bias_bf16.has_value() && bias_bf16->defined()) {
        b_c = (bias_bf16->scalar_type() == torch::kBFloat16 && bias_bf16->is_contiguous()) ? *bias_bf16 : bias_bf16->to(torch::kBFloat16).contiguous();
        b_ptr = reinterpret_cast<const uint16_t*>(b_c.data_ptr());
    }
    const int M = static_cast<int>(x_c.size(0)), N = static_cast<int>(w_u8.size(0)), K = static_cast<int>(w_u8.size(1));
    auto out = torch::empty({M, N}, x_c.options().dtype(torch::kBFloat16));
    auto stream = at::hip::getCurrentHIPStream();
    dsv41_rdna4_p2::launch_dsv41_quant_bf16_to_fp8_128_w32(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), a_fp8_buf.data_ptr<uint8_t>(), a_scale_buf.data_ptr<float>(), M, K, x_c.stride(0), stream);
    dsv41_rdna4_p2::launch_dsv41_fp8_gemm_wmma_128x128_gfx12(
        a_fp8_buf.data_ptr<uint8_t>(), a_scale_buf.data_ptr<float>(), w_u8.data_ptr<uint8_t>(), ws_c.data_ptr(),
        b_ptr, reinterpret_cast<uint16_t*>(out.data_ptr()), M, N, K, w_u8.stride(0), scale_stride_row, out.stride(0), static_cast<int>(scale_mode), stream);
    return out;
}

static torch::Tensor moe_fp8_prefill_wmma_gfx12_op(
    torch::Tensor x_bf16, torch::Tensor w13_fp8, torch::Tensor w13_scale, torch::Tensor w2_fp8, torch::Tensor w2_scale,
    torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor x_fp8_buf, torch::Tensor x_scale_buf,
    torch::Tensor mid_bf16_buf, torch::Tensor mid_fp8_buf, torch::Tensor mid_scale_buf,
    torch::Tensor sorted_picks_buf, torch::Tensor tile_expert_buf, torch::Tensor tile_start_buf,
    torch::Tensor tile_len_buf, torch::Tensor total_tiles_buf, torch::Tensor out_f32_buf,
    int64_t inter_real, int64_t scale_mode, double swiglu_limit, bool gate_up_interleaved = false
) {
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1) ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_fp8.view(torch::kUInt8); if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto w2_c  = w2_fp8.view(torch::kUInt8);  if (w2_c.stride(2) != 1)  w2_c  = w2_c.contiguous();
    bool is_e8m0 = (scale_mode == 1 || scale_mode == 2);
    auto prep_scale = [&](torch::Tensor s) -> torch::Tensor {
        return is_e8m0 ? s.view(torch::kUInt8).contiguous() : ((s.scalar_type() == torch::kFloat32 && s.is_contiguous()) ? s : s.to(torch::kFloat32).contiguous());
    };
    auto s13_c = prep_scale(w13_scale), s2_c = prep_scale(w2_scale);
    int64_t s13_se = (s13_c.dim() >= 2 || s13_c.numel() > 1) ? s13_c.stride(0) : 0, s13_sr = (s13_c.dim() >= 3) ? s13_c.stride(1) : 1;
    int64_t s2_se  = (s2_c.dim() >= 2  || s2_c.numel() > 1)  ? s2_c.stride(0)  : 0, s2_sr  = (s2_c.dim() >= 3)  ? s2_c.stride(1)  : 1;
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous()) ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous()) ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();
    const int M = static_cast<int>(x_c.size(0)), H = static_cast<int>(x_c.size(1)), topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0)), inter_stride = static_cast<int>(w13_c.size(1) / 2), max_tiles = static_cast<int>(tile_expert_buf.size(0));
    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_fp8_prefill_wmma_gfx12(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()), w13_c.data_ptr<uint8_t>(), s13_c.data_ptr(),
        w2_c.data_ptr<uint8_t>(), s2_c.data_ptr(), ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        x_fp8_buf.data_ptr<uint8_t>(), x_scale_buf.data_ptr<float>(), reinterpret_cast<uint16_t*>(mid_bf16_buf.data_ptr()),
        mid_fp8_buf.data_ptr<uint8_t>(), mid_scale_buf.data_ptr<float>(),
        sorted_picks_buf.data_ptr<int32_t>(), tile_expert_buf.data_ptr<int32_t>(), tile_start_buf.data_ptr<int32_t>(),
        tile_len_buf.data_ptr<int32_t>(), total_tiles_buf.data_ptr<int32_t>(), out_f32_buf.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()), M, H, topk, static_cast<int>(inter_real), inter_stride, E, max_tiles,
        x_c.stride(0), w13_c.stride(0), w13_c.stride(1), s13_se, s13_sr, w2_c.stride(0), w2_c.stride(1), s2_se, s2_sr,
        static_cast<int>(scale_mode), static_cast<float>(swiglu_limit), gate_up_interleaved, at::hip::getCurrentHIPStream());
    return out;
}

static torch::Tensor indexer_prefill_paged_wmma_fp8_op(
    torch::Tensor q_fp8, torch::Tensor k_cache_u8, torch::Tensor weights, torch::Tensor block_table,
    torch::Tensor token_to_req, torch::Tensor cu_seqlen_ks, torch::Tensor cu_seqlen_ke,
    int64_t max_k_len, int64_t k_num_blocks, int64_t k_block_size, int64_t k_stride_blk, int64_t k_stride_tok
) {
    auto q_u8 = q_fp8.view(torch::kUInt8).contiguous();
    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    auto bt_c = block_table.to(torch::kInt32).contiguous();
    auto t2r_c = token_to_req.to(torch::kInt32).contiguous();
    auto ks_c = cu_seqlen_ks.to(torch::kInt32).contiguous();
    auto ke_c = cu_seqlen_ke.to(torch::kInt32).contiguous();
    auto out = torch::empty({q_u8.size(0), max_k_len}, weights.options().dtype(torch::kFloat32));
    dsv41_rdna4_p2::launch_dsv41_indexer_prefill_paged_wmma_fp8(
        q_u8.data_ptr<uint8_t>(), static_cast<const uint8_t*>(k_cache_u8.data_ptr()), w_f32.data_ptr<float>(),
        bt_c.data_ptr<int32_t>(), t2r_c.data_ptr<int32_t>(), ks_c.data_ptr<int32_t>(), ke_c.data_ptr<int32_t>(),
        out.data_ptr<float>(), static_cast<int>(q_u8.size(0)), static_cast<int>(q_u8.size(1)), static_cast<int>(q_u8.size(2)),
        static_cast<int>(max_k_len), static_cast<int>(bt_c.size(1)), k_block_size, k_stride_blk, k_stride_tok,
        k_num_blocks, out.stride(0), at::hip::getCurrentHIPStream());
    return out;
}

static torch::Tensor moe_mxfp4_prefill_wmma_gfx12_op(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8, torch::Tensor w13_scale_u8,
    torch::Tensor w2_u8,  torch::Tensor w2_scale_u8,
    torch::Tensor topk_ids, torch::Tensor topk_weights,
    torch::Tensor x_fp8_buf, torch::Tensor x_scale_buf,
    torch::Tensor mid_bf16_buf, torch::Tensor mid_fp8_buf, torch::Tensor mid_scale_buf,
    torch::Tensor sorted_picks_buf, torch::Tensor tile_expert_buf,
    torch::Tensor tile_start_buf, torch::Tensor tile_len_buf,
    torch::Tensor total_tiles_buf, torch::Tensor out_f32_buf,
    int64_t inter_real, double swiglu_limit, bool gate_up_interleaved = false
) {
    auto x_c = (x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.stride(1) == 1) ? x_bf16 : x_bf16.to(torch::kBFloat16).contiguous();
    auto w13_c = w13_u8.view(torch::kUInt8); if (w13_c.stride(2) != 1) w13_c = w13_c.contiguous();
    auto s13_c = w13_scale_u8.view(torch::kUInt8); if (s13_c.stride(2) != 1) s13_c = s13_c.contiguous();
    auto w2_c  = w2_u8.view(torch::kUInt8);  if (w2_c.stride(2) != 1)  w2_c  = w2_c.contiguous();
    auto s2_c  = w2_scale_u8.view(torch::kUInt8);  if (s2_c.stride(2) != 1)  s2_c  = s2_c.contiguous();
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous()) ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous()) ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();
    const int M = static_cast<int>(x_c.size(0)), H = static_cast<int>(x_c.size(1)), topk = static_cast<int>(ids_c.size(1));
    const int E = static_cast<int>(w13_c.size(0)), inter_stride = static_cast<int>(w13_c.size(1) / 2), max_tiles = static_cast<int>(tile_expert_buf.size(0));
    auto out = torch::empty({M, H}, x_c.options().dtype(torch::kBFloat16));
    dsv41_rdna4_p2::launch_dsv41_moe_mxfp4_prefill_wmma_gfx12(
        reinterpret_cast<const uint16_t*>(x_c.data_ptr()),
        w13_c.data_ptr<uint8_t>(), s13_c.data_ptr<uint8_t>(),
        w2_c.data_ptr<uint8_t>(),  s2_c.data_ptr<uint8_t>(),
        ids_c.data_ptr<int32_t>(), wts_c.data_ptr<float>(),
        x_fp8_buf.data_ptr<uint8_t>(), x_scale_buf.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(mid_bf16_buf.data_ptr()),
        mid_fp8_buf.data_ptr<uint8_t>(), mid_scale_buf.data_ptr<float>(),
        sorted_picks_buf.data_ptr<int32_t>(), tile_expert_buf.data_ptr<int32_t>(),
        tile_start_buf.data_ptr<int32_t>(), tile_len_buf.data_ptr<int32_t>(),
        total_tiles_buf.data_ptr<int32_t>(), out_f32_buf.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        M, H, topk, static_cast<int>(inter_real), inter_stride, E, max_tiles,
        x_c.stride(0),
        w13_c.stride(0), w13_c.stride(1), s13_c.stride(0), s13_c.stride(1),
        w2_c.stride(0),  w2_c.stride(1),  s2_c.stride(0),  s2_c.stride(1),
        static_cast<float>(swiglu_limit), gate_up_interleaved,
        at::hip::getCurrentHIPStream()
    );
    return out;
}

static void gather_trimmed_mxfp4_slots_w32_op(
    torch::Tensor w13_src, torch::Tensor w13_dst,
    torch::Tensor s13_src, torch::Tensor s13_dst,
    torch::Tensor w2_src,  torch::Tensor w2_dst,
    torch::Tensor s2_src,  torch::Tensor s2_dst,
    torch::Tensor miss, torch::Tensor n_miss, torch::Tensor miss_slots,
    int64_t inter_real, int64_t inter_stride, bool gate_up_interleaved = false
) {
    // ZERO-COPY: never call .contiguous() on UVA host backing source tensors!
    auto w13s = w13_src.view(torch::kUInt8);
    auto s13s = s13_src.view(torch::kUInt8);
    auto w2s  = w2_src.view(torch::kUInt8);
    auto s2s  = s2_src.view(torch::kUInt8);
    auto w13d = w13_dst.view(torch::kUInt8);
    auto s13d = s13_dst.view(torch::kUInt8);
    auto w2d  = w2_dst.view(torch::kUInt8);
    auto s2d  = s2_dst.view(torch::kUInt8);
    TORCH_CHECK(w13d.is_contiguous() && s13d.is_contiguous() && w2d.is_contiguous() && s2d.is_contiguous(),
                "Trimmed VRAM slot destinations must be contiguous");
    const int H = static_cast<int>(w2d.size(1));
    dsv41_rdna4_p2::launch_dsv41_gather_trimmed_mxfp4_slots_w32(
        w13s.data_ptr<uint8_t>(), w13d.data_ptr<uint8_t>(),
        s13s.data_ptr<uint8_t>(), s13d.data_ptr<uint8_t>(),
        w2s.data_ptr<uint8_t>(),  w2d.data_ptr<uint8_t>(),
        s2s.data_ptr<uint8_t>(),  s2d.data_ptr<uint8_t>(),
        miss.data_ptr<int32_t>(), n_miss.data_ptr<int32_t>(), miss_slots.data_ptr<int32_t>(),
        H, static_cast<int>(inter_real), static_cast<int>(inter_stride), gate_up_interleaved,
        w13s.stride(0), w13s.stride(1), w13s.stride(2),
        s13s.stride(0), s13s.stride(1), s13s.stride(2),
        w2s.stride(0),  w2s.stride(1),  w2s.stride(2),
        s2s.stride(0),  s2s.stride(1),  s2s.stride(2),
        at::hip::getCurrentHIPStream()
    );
}

static void manage_slots_w32_op(
    torch::Tensor ids,
    torch::Tensor out,
    torch::Tensor table,
    torch::Tensor slot_expert,
    torch::Tensor scores,
    torch::Tensor clock_t,
    torch::Tensor miss,
    torch::Tensor n_miss,
    torch::Tensor miss_slots,
    int64_t E,
    int64_t S,
    int64_t R,
    int64_t policy,
    int64_t decay
) {
    TORCH_CHECK(S > 0 && S <= 512, "manage_slots_w32 supports 0 < S <= 512");
    TORCH_CHECK(ids.is_contiguous() && out.is_contiguous(), "ids and out must be contiguous");
    TORCH_CHECK(ids.scalar_type() == out.scalar_type(), "ids and out dtypes must match");
    auto stream = at::hip::getCurrentHIPStream();
    if (ids.scalar_type() == torch::kInt32) {
        dsv41_rdna4_p2::launch_dsv41_manage_slots_i32_w32(
            ids.data_ptr<int32_t>(), out.data_ptr<int32_t>(),
            table.data_ptr<int32_t>(), slot_expert.data_ptr<int32_t>(),
            scores.data_ptr<int64_t>(), clock_t.data_ptr<int64_t>(),
            miss.data_ptr<int32_t>(), n_miss.data_ptr<int32_t>(), miss_slots.data_ptr<int32_t>(),
            static_cast<int>(E), static_cast<int>(S), static_cast<int>(R),
            static_cast<int>(policy), static_cast<int>(decay), stream
        );
    } else if (ids.scalar_type() == torch::kInt64) {
        dsv41_rdna4_p2::launch_dsv41_manage_slots_i64_w32(
            ids.data_ptr<int64_t>(), out.data_ptr<int64_t>(),
            table.data_ptr<int32_t>(), slot_expert.data_ptr<int32_t>(),
            scores.data_ptr<int64_t>(), clock_t.data_ptr<int64_t>(),
            miss.data_ptr<int32_t>(), n_miss.data_ptr<int32_t>(), miss_slots.data_ptr<int32_t>(),
            static_cast<int>(E), static_cast<int>(S), static_cast<int>(R),
            static_cast<int>(policy), static_cast<int>(decay), stream
        );
    } else {
        TORCH_CHECK(false, "manage_slots_w32 expects int32 or int64 routing IDs");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unified_mla_prefill_wmma", &unified_mla_prefill_wmma_op,
          "RDNA4 gfx12 BF16 WMMA unified ragged MLA prefill (zero-copy 3D 584B E8M0 + inv-RoPE)");
    m.def("indexer_dense_paged_wmma_fp8", &indexer_dense_paged_wmma_fp8_op,
          "RDNA4 gfx12 FP8 WMMA dense paged MQA indexer logits (zero-copy 3D strided)");
    m.def("indexer_candidate_paged_wmma_fp8", &indexer_candidate_paged_wmma_fp8_op,
          "RDNA4 gfx12 FP8 WMMA candidate-only paged MQA indexer logits for layers 24..36");
    m.def("radix_top512_w32", &radix_top512_w32_op,
          "RDNA4 zero-(-inf)-contention Wave32 Adaptive Exact 32-bit Radix Top-512");
    m.def("select_candidate_blocks_w32", &select_candidate_blocks_w32_op,
          "RDNA4 Wave32 coarse candidate-block selector for anchor layer 20");
    m.def("topk_pack_1launch_w32", &topk_pack_1launch_w32_op,
          "Phase 3A: 1-launch Wave32 Top-K physical slot packer");
    m.def("swa_dense_to_ragged_1launch_w32", &swa_dense_to_ragged_1launch_w32_op,
          "Phase 3A: 1-launch Wave32 SWA dense-to-ragged persistent graph buffer packer");
    m.def("mono_attn_decode_persistent_w32", &mono_attn_decode_persistent_w32_op,
          "Phase 3B: Persistent 64-CTA Wave32 Unified Attention Decode MonoKernel + Inv-RoPE");
    m.def("mono_cand_indexer_top512_w32", &mono_cand_indexer_top512_w32_op,
          "Phase 3B: 1-launch Fused Candidate FP8 WMMA + Zero-(-inf) Radix Top-512 MonoKernel");
    m.def("indexer_k_quant_and_cache_w32", &indexer_k_quant_and_cache_w32_op,
          "Item 1: Zero-copy 3D strided Wave32 FP8 indexer K-cache quantize & insert");
    m.def("fp8_linear_gfx12", &fp8_linear_gfx12_op,
          "Item 3: Native gfx12 block-scaled FP8/MXFP8 Wave32 GEMV (M<=16) + WMMA GEMM (M>16)");
    m.def("moe_mxfp4_decode_w32", &moe_mxfp4_decode_w32_op,
          "Item 2: Native gfx12 Wave32 Fused MXFP4 MoE Decode (Stage1 Gate/Up/SwiGLU-Clamp + Stage2 Down/Combine)",
          py::arg("x_bf16"), py::arg("w13_u8"), py::arg("w13_scale_u8"), py::arg("w2_u8"), py::arg("w2_scale_u8"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("mid_f32"),
          py::arg("unique_experts"), py::arg("expert_offsets"), py::arg("sorted_picks"), py::arg("num_unique"),
          py::arg("inter_real"), py::arg("swiglu_limit"), py::arg("gate_up_interleaved") = false);
    m.def("moe_fp8_decode_w32", &moe_fp8_decode_w32_op,
          "Item 2: Native gfx12 Wave32 Fused FP8 MoE Decode (Stage1 Gate/Up/SwiGLU-Clamp + Stage2 Down/Combine)",
          py::arg("x_bf16"), py::arg("w13_fp8"), py::arg("w13_scale"), py::arg("w2_fp8"), py::arg("w2_scale"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("mid_f32"),
          py::arg("unique_experts"), py::arg("expert_offsets"), py::arg("sorted_picks"), py::arg("num_unique"),
          py::arg("inter_real"), py::arg("scale_mode"), py::arg("swiglu_limit"), py::arg("gate_up_interleaved") = false);
    m.def("ipc_alloc_uncached", &ipc_alloc_uncached_op,
          "Allocate uncached HIP IPC buffer and export 64-byte hipIpcMemHandle_t");
    m.def("ipc_open_handle", &ipc_open_handle_op,
          "Open 64-byte hipIpcMemHandle_t for peer P2P access");
    m.def("ipc_enable_p2p", &ipc_enable_p2p_op,
          "Enable HIP peer-to-peer access to peer_device");
    m.def("ipc_close_handle", &ipc_close_handle_op,
          "Close opened HIP IPC peer handle");
    m.def("ipc_free_uncached", &ipc_free_uncached_op,
          "Free uncached HIP IPC buffer");
    m.def("ipc_allreduce_bf16_w32", &ipc_allreduce_bf16_w32_op,
          "Design A: Persistent 64-CTA 1-shot gfx12 IPC All-Reduce (BF16)",
          py::arg("in_bf16"), py::arg("peer_ptrs"), py::arg("cta_epochs"),
          py::arg("rank"), py::arg("tp_size"), py::arg("slot_elems"),
          py::arg("flag_offset_bytes"), py::arg("inplace") = false);
    m.def("ipc_allreduce_hier_4x2_bf16_w32", &ipc_allreduce_hier_4x2_bf16_w32_op,
          "Prefill: Persistent 64-CTA Chunked 2-Level Hierarchical (4+4) Push-Based IPC All-Reduce (BF16)",
          py::arg("in_bf16"), py::arg("hier_peer_ptrs"), py::arg("hier_cta_epochs"),
          py::arg("island_id"), py::arg("local_r"), py::arg("has_bridge"),
          py::arg("hier_chunk_elems"), py::arg("hier_quarter_elems"),
          py::arg("hier_rs4_off"), py::arg("hier_bridge_off"),
          py::arg("hier_ag4_off"), py::arg("hier_flag_off"),
          py::arg("inplace") = true);
    m.def("ipc_allreduce_flat8_bf16_w32", &ipc_allreduce_flat8_bf16_w32_op,
          "Single-Switch Prefill: 2-Stage Chunk-Pipelined Flat 8-Way Staggered 2-Shot IPC AR (BF16)",
          py::arg("in_bf16"), py::arg("peer_ptrs"), py::arg("flat8_cta_epochs"),
          py::arg("rank"), py::arg("chunk_elems_cap"), py::arg("eighth_elems"),
          py::arg("rs8_off"), py::arg("ag8_off"), py::arg("flag_off"), py::arg("inplace") = true);
    m.def("ipc_allreduce_flat8_fp8_w32", &ipc_allreduce_flat8_fp8_w32_op,
          "Single-Switch Prefill (FP8-Only V4.1): 2-Stage Chunk-Pipelined Flat 8-Way Block-32 OCP FP8 IPC AR (1.88x BW)",
          py::arg("in_bf16"), py::arg("peer_ptrs"), py::arg("flat8_cta_epochs"),
          py::arg("rank"), py::arg("chunk_elems_cap"), py::arg("eighth_elems"),
          py::arg("rs8_off"), py::arg("ag8_off"), py::arg("flag_off"), py::arg("inplace") = true);
    m.def("fp8_gemv_ipc_allreduce_w32", &fp8_gemv_ipc_allreduce_w32_op,
          "Design A: Persistent 64-CTA Fused wo_b FP8/MXFP8 GEMV + 1-shot IPC All-Reduce");
    m.def("moe_mxfp4_ipc_decode_w32", &moe_mxfp4_ipc_decode_w32_op,
          "Design A: Persistent 64-CTA Fused MXFP4 MoE Stage-2 + shared_out Add + 1-shot IPC All-Reduce",
          py::arg("x_bf16"), py::arg("w13_u8"), py::arg("w13_scale_u8"), py::arg("w2_u8"), py::arg("w2_scale_u8"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("shared_out"), py::arg("mid_f32"),
          py::arg("unique_experts"), py::arg("expert_offsets"), py::arg("sorted_picks"), py::arg("num_unique"),
          py::arg("peer_ptrs"), py::arg("cta_epochs"), py::arg("inter_real"), py::arg("swiglu_limit"),
          py::arg("rank"), py::arg("tp_size"), py::arg("slot_elems"), py::arg("flag_offset_bytes"),
          py::arg("gate_up_interleaved") = false);
    m.def("moe_fp8_ipc_decode_w32", &moe_fp8_ipc_decode_w32_op,
          "Design A: Persistent 64-CTA Fused FP8 MoE Stage-2 + shared_out Add + 1-shot IPC All-Reduce",
          py::arg("x_bf16"), py::arg("w13_fp8"), py::arg("w13_scale"), py::arg("w2_fp8"), py::arg("w2_scale"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("shared_out"), py::arg("mid_f32"),
          py::arg("unique_experts"), py::arg("expert_offsets"), py::arg("sorted_picks"), py::arg("num_unique"),
          py::arg("peer_ptrs"), py::arg("cta_epochs"), py::arg("inter_real"), py::arg("scale_mode"), py::arg("swiglu_limit"),
          py::arg("rank"), py::arg("tp_size"), py::arg("slot_elems"), py::arg("flag_offset_bytes"),
          py::arg("gate_up_interleaved") = false);
    m.def("ipc_allgather_bf16_w32", &ipc_allgather_bf16_w32_op,
          "MTP/DSpark: Persistent 64-CTA 1-Shot Staggered IPC All-Gather (BF16, dim=0 or dim=-1, zero extra VRAM)",
          py::arg("in_bf16"), py::arg("peer_ptrs"), py::arg("ag_cta_epochs"),
          py::arg("gather_dim"), py::arg("rank"), py::arg("tp_size"),
          py::arg("ag_base_off"), py::arg("per_rank_slot_elems"), py::arg("flag_off"));
    m.def("fp8_linear_prefill_128x128_gfx12", &fp8_linear_prefill_128x128_gfx12_op,
          "v0.6.4 Priority 2: Pre-quantized 128x128x128 gfx12 FP8 WMMA GEMM");
    m.def("moe_fp8_prefill_wmma_gfx12", &moe_fp8_prefill_wmma_gfx12_op,
          "v0.6.4 Priority 1A: Grouped gfx12 FP8 WMMA Prefill/MTP MoE",
          py::arg("x_bf16"), py::arg("w13_fp8"), py::arg("w13_scale"), py::arg("w2_fp8"), py::arg("w2_scale"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("x_fp8_buf"), py::arg("x_scale_buf"),
          py::arg("mid_bf16_buf"), py::arg("mid_fp8_buf"), py::arg("mid_scale_buf"),
          py::arg("sorted_picks_buf"), py::arg("tile_expert_buf"), py::arg("tile_start_buf"),
          py::arg("tile_len_buf"), py::arg("total_tiles_buf"), py::arg("out_f32_buf"),
          py::arg("inter_real"), py::arg("scale_mode"), py::arg("swiglu_limit"),
          py::arg("gate_up_interleaved") = false);
    m.def("indexer_prefill_paged_wmma_fp8", &indexer_prefill_paged_wmma_fp8_op,
          "v0.6.4 Priority 1B: Causal prefill paged MQA FP8 WMMA indexer logits");
    m.def("moe_mxfp4_prefill_wmma_gfx12", &moe_mxfp4_prefill_wmma_gfx12_op,
          "v0.6.5 Upgrade 1: Grouped gfx12 MXFP4 -> exact OCP FP8 WMMA Prefill/MTP/Paged MoE",
          py::arg("x_bf16"), py::arg("w13_u8"), py::arg("w13_scale_u8"), py::arg("w2_u8"), py::arg("w2_scale_u8"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("x_fp8_buf"), py::arg("x_scale_buf"),
          py::arg("mid_bf16_buf"), py::arg("mid_fp8_buf"), py::arg("mid_scale_buf"),
          py::arg("sorted_picks_buf"), py::arg("tile_expert_buf"), py::arg("tile_start_buf"),
          py::arg("tile_len_buf"), py::arg("total_tiles_buf"), py::arg("out_f32_buf"),
          py::arg("inter_real"), py::arg("swiglu_limit"), py::arg("gate_up_interleaved") = false);
    m.def("gather_trimmed_mxfp4_slots_w32", &gather_trimmed_mxfp4_slots_w32_op,
          "v0.6.5 Upgrade 2: Persistent 64-CTA nontemporal UVA gather trimming TP8 384->288 zero-pad (-25% VRAM & miss bytes)",
          py::arg("w13_src"), py::arg("w13_dst"), py::arg("s13_src"), py::arg("s13_dst"),
          py::arg("w2_src"), py::arg("w2_dst"), py::arg("s2_src"), py::arg("s2_dst"),
          py::arg("miss"), py::arg("n_miss"), py::arg("miss_slots"),
          py::arg("inter_real"), py::arg("inter_stride"), py::arg("gate_up_interleaved") = false);
    m.def("manage_slots_w32", &manage_slots_w32_op,
          "v0.6.6: Single-Wave32 Zero-Barrier HIP Slot Manager (S <= 512, O(1) table lookup, LRU/LFU)");
}
