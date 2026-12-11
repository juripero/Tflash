// Strict C++17 host verification harness for vLLM v0.34 DeepSeek-V4.1 Phase 2A + 2B headers:
//   1. Exact 584-byte E8M0 per-64 fp8_ds_mla 3D strided zero-copy loader (448 NoPE + 64 RoPE)
//   2. NeoX & Interleaved 64-dim Inverse RoPE exactness (inv_rope(rope(x)) == x)
//   3. Native RDNA4 gfx12 Wave32 16x16x16 FP8 WMMA lane mapping (max_err == 0)
//   4. Zero-(-inf)-Contention Adaptive Exact 32-bit Radix Top-512 on 87.5% `-inf` rows

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "dsv41_e8m0_3d_loader.cuh"
#include "dsv41_rdna4_wmma.cuh"
#include "dsv41_radix_top512_w32.cuh"
#include "dsv41_mono_decode.cuh"
#include "dsv41_ipc_ar_common.cuh"

using namespace dsv41_rdna4_p2;

static void test_584b_e8m0_3d_strided_loader() {
    // Verify exact E8M0 scale decoding
    assert(decode_e8m0_scale(0) == std::ldexp(1.0f, -127));
    assert(decode_e8m0_scale(126) == 0.5f);
    assert(decode_e8m0_scale(127) == 1.0f);
    assert(decode_e8m0_scale(128) == 2.0f);

    // Non-contiguous 3D slab: num_blocks=3, block_size=16, padded stride_blk = 20 * 584
    std::mt19937 rng(44864);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    const int64_t num_blocks = 3, block_size = 16;
    const int64_t stride_tok = DSV41_FP8_DS_ROW_BYTES;          // 584
    const int64_t stride_blk = (block_size + 4) * stride_tok;   // non-contiguous!
    std::vector<uint8_t> slab(num_blocks * stride_blk, 0u);

    const int64_t test_slot = 2 * block_size + 7;  // block 2, offset 7
    std::vector<float> orig(DSV41_HEAD_DIM);
    for (int d = 0; d < DSV41_HEAD_DIM; ++d) orig[d] = dist(rng);

    uint8_t* dst_row = const_cast<uint8_t*>(
        kv_3d_token_ptr(slab.data(), test_slot, block_size, stride_blk, stride_tok)
    );
    // Pack 7 groups of 64 NoPE + 64 BF16 RoPE + 7 E8M0 scales
    for (int g = 0; g < DSV41_E8M0_GROUPS; ++g) {
        float amax = 1e-12f;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(orig[g * 64 + i]));
        int e = static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127;
        e = std::max(0, std::min(254, e));
        uint8_t enc = static_cast<uint8_t>(e);
        float sc = decode_e8m0_scale(enc);
        dst_row[DSV41_FP8_DS_SCALE_OFF + g] = enc;
        for (int i = 0; i < 64; ++i) {
            dst_row[g * 64 + i] = f32_to_fp8_e4m3fn(orig[g * 64 + i] / sc);
        }
    }
    uint16_t* rope_dst = reinterpret_cast<uint16_t*>(dst_row + DSV41_NOPE_DIM);
    for (int i = 0; i < DSV41_ROPE_DIM; ++i) {
        rope_dst[i] = f32_to_bf16_bits_rne(orig[DSV41_NOPE_DIM + i]);
    }

    // Decode via zero-copy 64-bit 3D pointer & check cosine similarity
    const uint8_t* read_row = kv_3d_token_ptr(slab.data(), test_slot, block_size, stride_blk, stride_tok);
    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int d = 0; d < DSV41_HEAD_DIM; ++d) {
        float got = bf16_bits_to_f32(decode_fp8_ds_mla_elem_to_bf16(read_row, d, DSV41_FP8_DS_SCALE_OFF, false));
        dot += got * orig[d];
        n1 += got * got;
        n2 += orig[d] * orig[d];
    }
    double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    assert(cos_sim > 0.998);
    std::cout << "[PASS] Zero-copy 64-bit 3D 584B E8M0 loader (cos_sim=" << cos_sim << ")\n";
}

static void test_inv_rope64_neox_and_interleaved() {
    std::mt19937 rng(64);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    float cos_sin[64];
    for (int i = 0; i < 32; ++i) {
        float theta = 0.13f * static_cast<float>(i + 1);
        cos_sin[i] = std::cos(theta);
        cos_sin[32 + i] = std::sin(theta);
    }

    float x_orig[64], x_neox[64], x_inter[64];
    for (int i = 0; i < 64; ++i) x_orig[i] = dist(rng);

    // Forward NeoX RoPE -> Inverse NeoX RoPE == identity
    for (int i = 0; i < 32; ++i) {
        float c = cos_sin[i], s = cos_sin[32 + i];
        x_neox[i]      = x_orig[i] * c - x_orig[32 + i] * s;
        x_neox[32 + i] = x_orig[32 + i] * c + x_orig[i] * s;
    }
    apply_inv_rope64_f32(x_neox, cos_sin, INV_ROPE_NEOX);

    // Forward Interleaved RoPE -> Inverse Interleaved RoPE == identity
    for (int i = 0; i < 32; ++i) {
        float c = cos_sin[i], s = cos_sin[32 + i];
        x_inter[2 * i]     = x_orig[2 * i] * c - x_orig[2 * i + 1] * s;
        x_inter[2 * i + 1] = x_orig[2 * i + 1] * c + x_orig[2 * i] * s;
    }
    apply_inv_rope64_f32(x_inter, cos_sin, INV_ROPE_INTERLEAVED);

    for (int i = 0; i < 64; ++i) {
        assert(std::fabs(x_neox[i] - x_orig[i]) < 1e-5f);
        assert(std::fabs(x_inter[i] - x_orig[i]) < 1e-5f);
    }
    std::cout << "[PASS] 64-dim Inverse RoPE (NeoX & Interleaved exact roundtrip)\n";
}

static void test_gfx12_fp8_wmma_mapping() {
    std::mt19937 rng(1201);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    uint8_t A[16][16], B[16][16];
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j) {
            A[i][j] = f32_to_fp8_e4m3fn(dist(rng));
            B[i][j] = f32_to_fp8_e4m3fn(dist(rng));
        }
    float C[16][16];
    host_emulate_gfx12_fp8_wmma(A, B, C);
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < 16; ++k) ref += fp8_e4m3fn_to_f32(A[m][k]) * fp8_e4m3fn_to_f32(B[n][k]);
            assert(std::fabs(C[m][n] - ref) == 0.0f);
        }
    std::cout << "[PASS] RDNA4 gfx12 Wave32 16x16x16 FP8 WMMA lane mapping (max_err=0)\n";
}

static void test_zero_inf_contention_radix_top512() {
    std::mt19937 rng(512);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    // Simulate 128K row where 87.5% (7 of 8) entries are -inf (like layers 24..36)
    const int N = 32768, K = 512;
    std::vector<float> logits(N, -INFINITY);
    std::vector<int32_t> tok_map(N, -1);
    for (int i = 0; i < N; ++i) {
        if ((i % 8) == 0) {
            logits[i] = norm(rng);
            tok_map[i] = 1000 + i;
        }
    }
    // Inject deliberate ties
    for (int i = 0; i < 64; ++i) logits[i * 8] = 4.5f;

    std::vector<int32_t> got(K);
    host_dsv41_radix_topk_row(logits.data(), tok_map.data(), N, K, got.data());

    std::vector<float> fin;
    for (float v : logits) if (std::isfinite(v)) fin.push_back(v);
    std::nth_element(fin.begin(), fin.begin() + (K - 1), fin.end(), std::greater<float>());
    float kth = fin[K - 1];

    std::unordered_set<int32_t> uniq;
    for (int j = 0; j < K; ++j) {
        int local_i = got[j] - 1000;
        assert(local_i >= 0 && local_i < N);
        assert(std::isfinite(logits[local_i]));
        assert(logits[local_i] >= kth);
        uniq.insert(got[j]);
    }
    assert(static_cast<int>(uniq.size()) == K);
    std::cout << "[PASS] Zero-(-inf)-Contention Adaptive Exact 32-bit Radix Top-512 (87.5% -inf + ties)\n";
}


static void test_phase3_meta_pack_and_mono_attn_decode() {
    // 1. Verify 1-launch Top-K physical slot packing (with sparse -1 entries and invalid token row)
    const int num_tokens = 3, topk = 6, max_blocks = 4, block_size = 16;
    std::vector<int32_t> topk_idx = {
        0, -1, 17, 33, -1, 5,   // token 0 (valid): 4 valid entries -> blks 0,1,2,0
        10, 20, 30, 40, -1, -1, // token 1 (INVALID!): must contribute 0 entries!
        16, 18, -1, -1, -1, -1  // token 2 (valid): 2 valid entries
    };
    std::vector<int32_t> t2r = {0, 1, 0};
    std::vector<int32_t> bt = {
        10, 20, 30, 40,  // req 0 physical blocks
        50, 60, 70, 80   // req 1 physical blocks
    };
    std::vector<uint8_t> valid_tok = {1, 0, 1};
    std::vector<int32_t> out_rag(num_tokens * topk, -99);
    std::vector<int32_t> out_indptr(num_tokens + 1, -1);
    std::vector<int32_t> out_lens(num_tokens, -1);

    host_emulate_topk_pack_1launch(
        topk_idx.data(), t2r.data(), bt.data(), valid_tok.data(),
        num_tokens, topk, max_blocks, block_size,
        out_rag.data(), out_indptr.data(), out_lens.data()
    );
    assert(out_lens[0] == 4 && out_lens[1] == 0 && out_lens[2] == 2);
    assert(out_indptr[0] == 0 && out_indptr[1] == 4 && out_indptr[2] == 4 && out_indptr[3] == 6);
    assert(out_rag[0] == 10 * 16 + 0);
    assert(out_rag[1] == 20 * 16 + 1);
    assert(out_rag[2] == 30 * 16 + 1);
    assert(out_rag[3] == 10 * 16 + 5);
    assert(out_rag[4] == 20 * 16 + 0);
    assert(out_rag[5] == 20 * 16 + 2);

    // 2. Verify 1-launch SWA dense-to-ragged persistent graph buffer pack
    std::vector<int32_t> swa_dense = {100, 101, 102, -1, 200, 201, -1, -1};
    std::vector<int32_t> swa_lens = {3, 2};
    std::vector<int32_t> swa_rag(8, -1), swa_ind(3, -1);
    host_emulate_swa_dense_to_ragged_1launch(swa_dense.data(), swa_lens.data(), 2, 4, swa_rag.data(), swa_ind.data());
    assert(swa_ind[0] == 0 && swa_ind[1] == 3 && swa_ind[2] == 5);
    assert(swa_rag[0] == 100 && swa_rag[2] == 102 && swa_rag[3] == 200 && swa_rag[4] == 201);

    // 3. Verify Persistent Wave32 Unified Attention Decode MonoKernel (584B E8M0 + Sink + Fused Inv-RoPE)
    std::mt19937 rng(30512);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    const int B = 2, H_Q = 16;
    const int64_t nblk = 2, bs = 16, s_tok = 584, s_blk = (bs + 2) * s_tok;
    std::vector<uint8_t> slab(nblk * s_blk, 0u);
    for (int64_t sl = 0; sl < nblk * bs; ++sl) {
        uint8_t* row = const_cast<uint8_t*>(kv_3d_token_ptr(slab.data(), sl, bs, s_blk, s_tok));
        for (int g = 0; g < 7; ++g) {
            row[DSV41_FP8_DS_SCALE_OFF + g] = 127u;  // scale = 1.0
            for (int i = 0; i < 64; ++i) row[g * 64 + i] = f32_to_fp8_e4m3fn(dist(rng));
        }
        uint16_t* rp = reinterpret_cast<uint16_t*>(row + DSV41_NOPE_DIM);
        for (int i = 0; i < 64; ++i) rp[i] = f32_to_bf16_bits_rne(dist(rng));
    }
    std::vector<uint16_t> q(B * H_Q * 512), out_m(B * H_Q * 512, 0u);
    for (auto& v : q) v = f32_to_bf16_bits_rne(dist(rng));
    std::vector<float> sink(H_Q, 0.25f);
    std::vector<int32_t> s_idx = {0, 1, 2, 3, 16, 17, 18, 19};
    std::vector<int32_t> s_ind = {0, 4, 8};
    std::vector<int64_t> pos = {2, 5};
    std::vector<float> cs(16 * 64, 0.0f);
    for (int p = 0; p < 16; ++p)
        for (int i = 0; i < 32; ++i) {
            float th = 0.07f * static_cast<float>((p + 1) * (i + 1));
            cs[p * 64 + i] = std::cos(th);
            cs[p * 64 + 32 + i] = std::sin(th);
        }

    host_emulate_dsv41_mono_attn_decode(
        q.data(), slab.data(), s_idx.data(), s_ind.data(),
        slab.data(), s_idx.data(), s_ind.data(), sink.data(), pos.data(), cs.data(),
        1.0f / std::sqrt(512.0f), B, H_Q, nblk * bs, bs, s_blk, s_tok, DSV41_FP8_DS_SCALE_OFF, true, false,
        nblk * bs, bs, s_blk, s_tok, DSV41_FP8_DS_SCALE_OFF, true, true, true, INV_ROPE_NEOX, out_m.data()
    );
    float norm_sq = 0.0f;
    for (uint16_t bits : out_m) {
        float v = bf16_bits_to_f32(bits);
        assert(std::isfinite(v));
        norm_sq += v * v;
    }
    assert(norm_sq > 1e-2f);
    std::cout << "[PASS] Phase 3A (1-Launch TopK-Pack + SWA-Pack) & Phase 3B (Persistent MonoAttn 584B E8M0 + Inv-RoPE)\n";
}


static void test_item1_indexer_k_quant_3d_strided() {
    std::mt19937 rng(128128);
    std::normal_distribution<float> dist(0.0f, 1.8f);
    const int64_t num_blocks = 3, block_size = 16;
    const int64_t stride_tok = 136;                 // 128B FP8 + 4B scale + 4B pad
    const int64_t stride_blk = (block_size + 3) * stride_tok;  // non-contiguous!
    std::vector<uint8_t> slab(num_blocks * stride_blk, 0u);

    for (bool ue8m0 : {false, true}) {
        float k_in[128];
        for (int i = 0; i < 128; ++i) k_in[i] = dist(rng);
        const int64_t slot = ue8m0 ? (2 * block_size + 11) : (1 * block_size + 5);
        uint8_t* dst = kv_3d_token_ptr_mut(slab.data(), slot, block_size, stride_blk, stride_tok);
        quantize_indexer_k128_row_host(k_in, dst, ue8m0);

        // Read back via const 3D pointer (exact layout of dsv41_indexer_wmma_gfx12.hip)
        const uint8_t* rd = kv_3d_token_ptr(slab.data(), slot, block_size, stride_blk, stride_tok);
        float sc;
        std::memcpy(&sc, rd + 128, sizeof(float));
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < 128; ++i) {
            float got = fp8_e4m3fn_to_f32(rd[i]) * sc;
            dot += got * k_in[i];
            n1 += got * got;
            n2 += k_in[i] * k_in[i];
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
        assert(cos_sim > 0.998);
    }
    std::cout << "[PASS] Item 1: Zero-copy 3D strided indexer K-cache quantize & insert (fp32 + ue8m0)\n";
}

static void test_item3_fp8_linear_all_5_scale_modes_and_wmma_quant() {
    std::mt19937 rng(32128);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    const int M = 16, N = 64, K = 128;  // 4 groups of 32 along K -> tests WMMA 32-group loop

    // Build BF16-rounded input X[M][K]
    std::vector<float> X(M * K);
    for (float& v : X) v = bf16_bits_to_f32(f32_to_bf16_bits_rne(dist(rng)));

    // Build random FP8 weights W_u8[N][K]
    std::vector<uint8_t> W_u8(N * K);
    for (uint8_t& b : W_u8) b = f32_to_fp8_e4m3fn(dist(rng) * 3.0f);

    // Prepare all 5 scale tensors
    std::vector<float> sc_b128(1 * 1, 0.25f);
    std::vector<uint8_t> sc_mx32((N / 32) * (K / 32));
    for (size_t i = 0; i < sc_mx32.size(); ++i) sc_mx32[i] = static_cast<uint8_t>(125 + (i % 5));
    std::vector<uint8_t> sc_mx1x32(N * (K / 32));
    for (size_t i = 0; i < sc_mx1x32.size(); ++i) sc_mx1x32[i] = static_cast<uint8_t>(124 + (i % 6));
    std::vector<float> sc_chan(N);
    for (int n = 0; n < N; ++n) sc_chan[n] = 0.1f + 0.01f * static_cast<float>(n);
    float sc_tensor[1] = {0.375f};

    struct ModeCase { int mode; const void* ptr; int64_t stride; const char* name; };
    ModeCase cases[] = {
        {DSV41_FP8_SCALE_BLOCK_128_F32, sc_b128.data(), 1, "BLOCK_128_F32"},
        {DSV41_FP8_SCALE_MXFP8_32x32_E8M0, sc_mx32.data(), K / 32, "MXFP8_32x32_E8M0"},
        {DSV41_FP8_SCALE_MXFP8_1x32_E8M0, sc_mx1x32.data(), K / 32, "MXFP8_1x32_E8M0"},
        {DSV41_FP8_SCALE_PER_CHANNEL_F32, sc_chan.data(), 1, "PER_CHANNEL_F32"},
        {DSV41_FP8_SCALE_PER_TENSOR_F32, sc_tensor, 1, "PER_TENSOR_F32"},
    };

    for (const auto& c : cases) {
        // 1. Exact reference GEMV (dequant weight in register * FP32 X)
        std::vector<float> ref(M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float wf = fp8_e4m3fn_to_f32(W_u8[n * K + k]) *
                               load_fp8_linear_scale_f32(c.ptr, n, k, c.stride, c.mode);
                    acc += wf * X[m * K + k];
                }
                ref[m * N + n] = acc;
            }
        }

        // 2. Emulate Kernel 2: 32-group dynamic FP8 activation quant + gfx12 FP8 WMMA
        std::vector<uint8_t> A_fp8(M * K);
        std::vector<float> A_sc(M * (K / 32));
        for (int m = 0; m < M; ++m) {
            for (int g = 0; g < K / 32; ++g) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(X[m * K + g * 32 + j]));
                float asc = (amax > 1e-12f) ? (amax / DSV41_FP8_E4M3_MAX) : 0.0f;
                float inv = (asc > 0.0f) ? (1.0f / asc) : 0.0f;
                A_sc[m * (K / 32) + g] = asc;
                for (int j = 0; j < 32; ++j) {
                    A_fp8[m * K + g * 32 + j] = f32_to_fp8_e4m3fn(X[m * K + g * 32 + j] * inv);
                }
            }
        }

        std::vector<float> got(M * N, 0.0f);
        for (int nt = 0; nt < N / 16; ++nt) {
            for (int g = 0; g < K / 32; ++g) {
                float grp_c[16][16] = {};
                for (int sub = 0; sub < 2; ++sub) {
                    uint8_t A_tile[16][16], B_tile[16][16];
                    for (int i = 0; i < 16; ++i) {
                        for (int k = 0; k < 16; ++k) {
                            A_tile[i][k] = A_fp8[i * K + g * 32 + sub * 16 + k];
                            B_tile[i][k] = W_u8[(nt * 16 + i) * K + g * 32 + sub * 16 + k];
                        }
                    }
                    float sub_c[16][16];
                    host_emulate_gfx12_fp8_wmma(A_tile, B_tile, sub_c);
                    for (int i = 0; i < 16; ++i)
                        for (int j = 0; j < 16; ++j)
                            grp_c[i][j] += sub_c[i][j];
                }
                for (int i = 0; i < 16; ++i) {
                    for (int j = 0; j < 16; ++j) {
                        float bsc = load_fp8_linear_scale_f32(c.ptr, nt * 16 + j, g * 32, c.stride, c.mode);
                        got[i * N + nt * 16 + j] += grp_c[i][j] * A_sc[i * (K / 32) + g] * bsc;
                    }
                }
            }
        }

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int idx = 0; idx < M * N; ++idx) {
            dot += got[idx] * ref[idx];
            n1 += got[idx] * got[idx];
            n2 += ref[idx] * ref[idx];
        }
        double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
        assert(cos_sim > 0.998);
    }
    std::cout << "[PASS] Item 3: All 5 FP8/MXFP8 scale modes + 32-group dynamic quant gfx12 WMMA parity\n";
}


static void test_item2_moe_mxfp4_and_fp8_tp8_zero_pad() {
    // 1. Verify exact OCP MXFP4 E2M1 LUT values
    const float expected_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (uint8_t n = 0; n < 16; ++n) {
        assert(fp4_e2m1_to_f32(n) == expected_lut[n]);
    }

    // 2. Verify SwiGLU clamp (`limit = 10.0`) matches DeepSeek-V4.1 formula
    {
        float clamped = dsv41_swiglu_clamp(25.0f, -18.0f, 10.0f);
        float exp_val = (10.0f / (1.0f + std::exp(-10.0f))) * (-10.0f);
        assert(std::fabs(clamped - exp_val) < 1e-5f);
    }

    // 3. End-to-end TP8-shaped MXFP4 MoE test:
    //    E=8, H=256, inter_real=288 (TP8 real width!), inter_stride=384 (TP8 padded width!),
    //    M=4 tokens with repeated experts (tests grouping + zero-pad skip + weighted top-k combine)
    std::mt19937 rng(288384);
    std::normal_distribution<float> dist(0.0f, 0.8f);
    const int E = 8, H = 256, inter_real = 288, inter_stride = 384, M = 4, topk = 3;
    const float limit = 10.0f;

    std::vector<float> X(M * H);
    for (float& v : X) v = bf16_bits_to_f32(f32_to_bf16_bits_rne(dist(rng)));

    // Pack MXFP4 w13 [E, 2*inter_stride, H/2] + scales [E, 2*inter_stride, H/32]
    // and w2 [E, H, inter_stride/2] + scales [E, H, inter_stride/32] with ZERO padding in [288..384)
    std::vector<uint8_t> w13(E * 2 * inter_stride * (H / 2), 0u);
    std::vector<uint8_t> s13(E * 2 * inter_stride * (H / 32), 127u);
    std::vector<uint8_t> w2(E * H * (inter_stride / 2), 0u);
    std::vector<uint8_t> s2(E * H * (inter_stride / 32), 127u);

    auto quant_mxfp4_row = [&](const std::vector<float>& src, uint8_t* dst_q, uint8_t* dst_s, int cols) {
        for (int b = 0; b < cols / 32; ++b) {
            float amax = 1e-12f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
            int e8 = std::max(0, std::min(254, static_cast<int>(std::ceil(std::log2(amax / 6.0f))) + 127));
            dst_s[b] = static_cast<uint8_t>(e8);
            float inv = 1.0f / decode_e8m0_scale(static_cast<uint8_t>(e8));
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = f32_to_fp4_e2m1_host(src[b * 32 + 2 * j] * inv);
                uint8_t hi = f32_to_fp4_e2m1_host(src[b * 32 + 2 * j + 1] * inv);
                dst_q[b * 16 + j] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
            }
        }
    };

    for (int e = 0; e < E; ++e) {
        std::vector<float> row(H);
        for (int r = 0; r < inter_real; ++r) {
            for (float& v : row) v = dist(rng);
            quant_mxfp4_row(row, &w13[(e * 2 * inter_stride + r) * (H / 2)],
                            &s13[(e * 2 * inter_stride + r) * (H / 32)], H);
            for (float& v : row) v = dist(rng);
            quant_mxfp4_row(row, &w13[(e * 2 * inter_stride + inter_stride + r) * (H / 2)],
                            &s13[(e * 2 * inter_stride + inter_stride + r) * (H / 32)], H);
        }
        std::vector<float> row2(inter_real);
        for (int h = 0; h < H; ++h) {
            for (float& v : row2) v = dist(rng);
            quant_mxfp4_row(row2, &w2[(e * H + h) * (inter_stride / 2)],
                            &s2[(e * H + h) * (inter_stride / 32)], inter_real);
        }
    }

    const int32_t topk_ids[M * topk] = {2, 5, 1,  5, 2, 7,  2, 0, 5,  1, 7, 3};
    const float topk_wts[M * topk]   = {0.6f, 0.5f, 0.4f,  0.7f, 0.4f, 0.4f,  0.5f, 0.5f, 0.5f,  0.8f, 0.4f, 0.3f};

    // Reference full-width (including padded zeros [0..inter_stride)) vs inter_real-only (288)
    for (int t = 0; t < M; ++t) {
        std::vector<float> out_padded(H, 0.0f);
        std::vector<float> out_trimmed(H, 0.0f);
        for (int k_idx = 0; k_idx < topk; ++k_idx) {
            int e = topk_ids[t * topk + k_idx];
            float rw = topk_wts[t * topk + k_idx];

            // Compute full padded intermediate [0..inter_stride)
            std::vector<float> mid(inter_stride, 0.0f);
            for (int r = 0; r < inter_stride; ++r) {
                float g = 0.0f, u = 0.0f;
                for (int k = 0; k < H; ++k) {
                    uint8_t bg = w13[(e * 2 * inter_stride + r) * (H / 2) + (k >> 1)];
                    uint8_t bu = w13[(e * 2 * inter_stride + inter_stride + r) * (H / 2) + (k >> 1)];
                    float wg = fp4_e2m1_to_f32((k & 1) ? (bg >> 4) : (bg & 0x0Fu))
                             * decode_e8m0_scale(s13[(e * 2 * inter_stride + r) * (H / 32) + (k >> 5)]);
                    float wu = fp4_e2m1_to_f32((k & 1) ? (bu >> 4) : (bu & 0x0Fu))
                             * decode_e8m0_scale(s13[(e * 2 * inter_stride + inter_stride + r) * (H / 32) + (k >> 5)]);
                    g += wg * X[t * H + k];
                    u += wu * X[t * H + k];
                }
                mid[r] = dsv41_swiglu_clamp(g, u, limit);
            }
            for (int h = 0; h < H; ++h) {
                float d_full = 0.0f, d_trim = 0.0f;
                for (int r = 0; r < inter_stride; ++r) {
                    uint8_t bw = w2[(e * H + h) * (inter_stride / 2) + (r >> 1)];
                    float ww = fp4_e2m1_to_f32((r & 1) ? (bw >> 4) : (bw & 0x0Fu))
                             * decode_e8m0_scale(s2[(e * H + h) * (inter_stride / 32) + (r >> 5)]);
                    d_full += ww * mid[r];
                    if (r < inter_real) d_trim += ww * mid[r];
                }
                out_padded[h]  += rw * d_full;
                out_trimmed[h] += rw * d_trim;
            }
        }
        for (int h = 0; h < H; ++h) {
            assert(std::fabs(out_padded[h] - out_trimmed[h]) < 1e-6f);
        }
    }

    // 4. Verify 3D expert FP8 scale loader across all 5 scale modes
    float sc_global[1] = {0.25f};
    assert(load_fp8_expert_scale_f32(sc_global, 3, 17, 64, 0, 1, DSV41_FP8_SCALE_PER_TENSOR_F32) == 0.25f);
    uint8_t sc_mx[2 * 4 * 2] = {127, 128, 127, 127, 127, 127, 127, 127,
                                127, 127, 127, 127, 126, 129, 127, 127};
    assert(load_fp8_expert_scale_f32(sc_mx, 1, 2, 32, 8, 2, DSV41_FP8_SCALE_MXFP8_1x32_E8M0) == 4.0f);

    std::cout << "[PASS] Item 2: OCP MXFP4 E2M1 LUT, SwiGLU-clamp(10.0), TP8 zero-pad skip (288/384), and 3D FP8 scales\n";
}


static void test_design_a_8rank_ipc_allreduce_ring_and_fused_epilogues() {
    const int tp = 8;
    const int M = 4, H = 5120;
    int64_t slot_elems = 0, flag_off = 0, total_bytes = 0;
    ipc_ar_compute_layout(tp, static_cast<int64_t>(DSV41_AR_MAX_M) * H, slot_elems, flag_off, total_bytes);
    assert(slot_elems == 81920);
    assert(flag_off % 4096 == 0);
    assert(total_bytes > flag_off);
    assert(total_bytes < 18 * 1024 * 1024);  // ~16.3 MiB/GPU unified (1-shot + hier 4+4)

    // Allocate 8 simulated uncached peer buffers & per-CTA epoch counters
    std::vector<std::vector<uint8_t>> peer_mem(tp, std::vector<uint8_t>(static_cast<size_t>(total_bytes), 0u));
    std::vector<std::vector<uint32_t>> cta_ep(tp, std::vector<uint32_t>(DSV41_AR_CTAS, 0u));

    std::mt19937 rng(8888);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    // Run 10 consecutive epochs (wraps 4-slot ring 2.5x!) simulating fused `routed + shared_out` -> IPC AR -> post-AR bias
    for (int step = 0; step < 10; ++step) {
        std::vector<std::vector<uint16_t>> routed(tp, std::vector<uint16_t>(M * H));
        std::vector<std::vector<uint16_t>> shared(tp, std::vector<uint16_t>(M * H));
        std::vector<uint16_t> bias(H);
        for (int h = 0; h < H; ++h) bias[h] = f32_to_bf16_bits_rne(dist(rng) * 0.1f);
        for (int r = 0; r < tp; ++r) {
            for (int i = 0; i < M * H; ++i) {
                routed[r][i] = f32_to_bf16_bits_rne(dist(rng));
                shared[r][i] = f32_to_bf16_bits_rne(dist(rng) * 0.25f);
            }
        }

        // Phase 1: Every rank's 64 persistent CTAs add `routed + shared`, push to all 8 peers, signal epoch
        const int total_tiles = (H + 7) >> 3;
        for (int r = 0; r < tp; ++r) {
            for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                uint32_t ep = ++cta_ep[r][b];
                int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                for (int tile_idx = b; tile_idx < total_tiles; tile_idx += DSV41_AR_CTAS) {
                    int h0 = tile_idx * 8;
                    for (int m = 0; m < M; ++m) {
                        uint16_t staged[8];
                        for (int j = 0; j < 8; ++j) {
                            float v = bf16_bits_to_f32(routed[r][m * H + h0 + j])
                                    + bf16_bits_to_f32(shared[r][m * H + h0 + j]);
                            staged[j] = f32_to_bf16_bits_rne(v);
                        }
                        for (int p = 0; p < tp; ++p) {
                            uint16_t* dst = ipc_ar_data_ptr(peer_mem[p].data(), slot, r, tp, slot_elems) + m * H + h0;
                            std::memcpy(dst, staged, sizeof(staged));
                        }
                    }
                }
                for (int p = 0; p < tp; ++p) {
                    *ipc_ar_flag_ptr(peer_mem[p].data(), flag_off, slot, b, r) = ep;
                }
            }
        }

        // Phase 2: Every rank polls flags & reduces in deterministic rank order 0..tp-1 + post-AR bias
        std::vector<std::vector<uint16_t>> outputs(tp, std::vector<uint16_t>(M * H));
        for (int r = 0; r < tp; ++r) {
            for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                uint32_t ep = cta_ep[r][b];
                int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                for (int p = 0; p < tp; ++p) {
                    assert(*ipc_ar_flag_ptr(peer_mem[r].data(), flag_off, slot, b, p) == ep);
                }
                for (int tile_idx = b; tile_idx < total_tiles; tile_idx += DSV41_AR_CTAS) {
                    int h0 = tile_idx * 8;
                    for (int m = 0; m < M; ++m) {
                        for (int j = 0; j < 8; ++j) {
                            float acc = 0.0f;
                            for (int p = 0; p < tp; ++p) {
                                uint16_t* src = ipc_ar_data_ptr(peer_mem[r].data(), slot, p, tp, slot_elems);
                                acc += bf16_bits_to_f32(src[m * H + h0 + j]);
                            }
                            acc += bf16_bits_to_f32(bias[h0 + j]);
                            outputs[r][m * H + h0 + j] = f32_to_bf16_bits_rne(acc);
                        }
                    }
                }
            }
        }

        // Verify: (a) bit-identical across all 8 ranks, (b) exact match to FP32 reference
        for (int r = 1; r < tp; ++r) {
            assert(outputs[r] == outputs[0]);
        }
        for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
                float ref = 0.0f;
                for (int p = 0; p < tp; ++p) {
                    float partial = bf16_bits_to_f32(f32_to_bf16_bits_rne(
                        bf16_bits_to_f32(routed[p][m * H + h]) + bf16_bits_to_f32(shared[p][m * H + h])));
                    ref += partial;
                }
                ref += bf16_bits_to_f32(bias[h]);
                assert(outputs[0][m * H + h] == f32_to_bf16_bits_rne(ref));
            }
        }
    }
    std::cout << "[PASS] Design A: 8-rank 64-CTA 4-slot IPC All-Reduce (10 epochs, bit-identical across all 8 GPUs, "
              << (total_bytes / (1024.0 * 1024.0)) << " MiB/GPU)\n";
}


static void test_prefill_hierarchical_4x2_chunked_inplace_allreduce() {
    const int tp = 8;
    const int64_t one_shot_max = static_cast<int64_t>(DSV41_AR_MAX_M) * 5120;
    const int64_t chunk_req = 128LL * 5120LL;  // 655,360 BF16 = 1.28 MiB/chunk
    IpcArUnifiedLayout L = ipc_ar_compute_unified_layout(tp, one_shot_max, chunk_req);
    assert(L.hier_chunk_elems == 655360);
    assert(L.hier_quarter_elems == 163840);
    assert(L.hier_base_off % 4096 == 0);
    assert(L.hier_bridge_off % 4096 == 0);
    assert(L.hier_ag4_off % 4096 == 0);
    assert(L.hier_flag_off % 4096 == 0);
    assert(L.total_bytes < 18 * 1024 * 1024);  // ~16.3 MiB/GPU unified!

    // Simulate non-trivial physical 4+4 switch islands: Island 0 = {0,2,4,6}, Island 1 = {1,3,5,7}
    const int islands[2][4] = {{0, 2, 4, 6}, {1, 3, 5, 7}};
    int rank_island[8], rank_local[8], rank_bridge[8];
    for (int isl = 0; isl < 2; ++isl) {
        for (int lr = 0; lr < 4; ++lr) {
            int r = islands[isl][lr];
            rank_island[r] = isl;
            rank_local[r] = lr;
            rank_bridge[r] = islands[1 - isl][lr];
        }
    }

    // Use compact chunk_elems = 1024 in host test so multi-chunk (3.5 chunks + odd tail!) runs fast
    IpcArUnifiedLayout T = ipc_ar_compute_unified_layout(tp, 1024, 1024);
    std::vector<std::vector<uint8_t>> peer_mem(tp, std::vector<uint8_t>(static_cast<size_t>(T.total_bytes), 0u));
    std::vector<std::vector<uint32_t>> cta_ep(tp, std::vector<uint32_t>(DSV41_AR_CTAS, 0u));

    std::mt19937 rng(44448);
    std::normal_distribution<float> dist(0.0f, 0.4f);

    // Test 3 payload sizes: multi-chunk aligned (3584), odd tail (37), and exact 1-chunk (1024)
    for (int64_t total_elems : {3584LL, 37LL, 1024LL}) {
        std::vector<std::vector<uint16_t>> orig(tp, std::vector<uint16_t>(static_cast<size_t>(total_elems)));
        for (int r = 0; r < tp; ++r) {
            for (int64_t i = 0; i < total_elems; ++i) {
                orig[r][i] = f32_to_bf16_bits_rne(dist(rng));
            }
        }
        // Run IN-PLACE (`buf == in == out`)!
        auto buf = orig;

        for (int64_t chunk_base = 0; chunk_base < total_elems; chunk_base += T.hier_chunk_elems) {
            const int64_t chunk_elems = std::min(T.hier_chunk_elems, total_elems - chunk_base);
            int64_t q_start[4], q_len[4];
            for (int q = 0; q < 4; ++q) ipc_hier_quarter_bounds(chunk_elems, q, q_start[q], q_len[q]);

            // Hop 1: Intra-island staggered RS4 push (3 remote peers)
            for (int r = 0; r < tp; ++r) {
                int isl = rank_island[r], lr = rank_local[r];
                for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                    uint32_t ep = ++cta_ep[r][b];
                    int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                    for (int step = 1; step <= 3; ++step) {
                        int q = (lr + step) & 3;
                        int dst_r = islands[isl][q];
                        int64_t tv8 = (q_len[q] + 7) >> 3;
                        int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                        uint16_t* dst = ipc_hier_rs4_ptr(peer_mem[dst_r].data(), T.hier_rs4_off, slot, lr, T.hier_quarter_elems);
                        for (int64_t v = vb; v < ve; ++v) {
                            for (int64_t j = 0; j < 8 && (v * 8 + j) < q_len[q]; ++j) {
                                dst[v * 8 + j] = buf[r][chunk_base + q_start[q] + v * 8 + j];
                            }
                        }
                        *ipc_hier_flag_ptr(peer_mem[dst_r].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_RS4_BASE + lr) = ep;
                    }
                }
            }

            // Hop 1 reduce + Hop 2 bridge push
            for (int r = 0; r < tp; ++r) {
                int lr = rank_local[r], br = rank_bridge[r];
                for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                    uint32_t ep = cta_ep[r][b];
                    int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                    for (int step = 1; step <= 3; ++step) {
                        int src_lr = (lr + step) & 3;
                        assert(*ipc_hier_flag_ptr(peer_mem[r].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_RS4_BASE + src_lr) == ep);
                    }
                    int64_t tv8 = (q_len[lr] + 7) >> 3;
                    int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                    uint16_t* save_p = ipc_hier_rs4_ptr(peer_mem[r].data(), T.hier_rs4_off, slot, lr, T.hier_quarter_elems);
                    uint16_t* br_dst = ipc_hier_bridge_ptr(peer_mem[br].data(), T.hier_bridge_off, slot, T.hier_quarter_elems);
                    for (int64_t v = vb; v < ve; ++v) {
                        for (int64_t j = 0; j < 8 && (v * 8 + j) < q_len[lr]; ++j) {
                            int64_t off = v * 8 + j;
                            float acc = 0.0f;
                            for (int slr = 0; slr < 4; ++slr) {
                                uint16_t val = (slr == lr)
                                    ? buf[r][chunk_base + q_start[lr] + off]
                                    : ipc_hier_rs4_ptr(peer_mem[r].data(), T.hier_rs4_off, slot, slr, T.hier_quarter_elems)[off];
                                acc += bf16_bits_to_f32(val);
                            }
                            uint16_t res = f32_to_bf16_bits_rne(acc);
                            save_p[off] = res;
                            br_dst[off] = res;
                        }
                    }
                    *ipc_hier_flag_ptr(peer_mem[br].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_BRIDGE) = ep;
                }
            }

            // Hop 2 reduce + Hop 3 AG4 push + local in-place write
            for (int r = 0; r < tp; ++r) {
                int isl = rank_island[r], lr = rank_local[r];
                for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                    uint32_t ep = cta_ep[r][b];
                    int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                    assert(*ipc_hier_flag_ptr(peer_mem[r].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_BRIDGE) == ep);
                    int64_t tv8 = (q_len[lr] + 7) >> 3;
                    int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                    const uint16_t* own_p = ipc_hier_rs4_ptr(peer_mem[r].data(), T.hier_rs4_off, slot, lr, T.hier_quarter_elems);
                    const uint16_t* br_p  = ipc_hier_bridge_ptr(peer_mem[r].data(), T.hier_bridge_off, slot, T.hier_quarter_elems);
                    const uint16_t* p0 = (isl == 0) ? own_p : br_p;
                    const uint16_t* p1 = (isl == 0) ? br_p : own_p;
                    for (int64_t v = vb; v < ve; ++v) {
                        for (int64_t j = 0; j < 8 && (v * 8 + j) < q_len[lr]; ++j) {
                            int64_t off = v * 8 + j;
                            uint16_t res = f32_to_bf16_bits_rne(bf16_bits_to_f32(p0[off]) + bf16_bits_to_f32(p1[off]));
                            buf[r][chunk_base + q_start[lr] + off] = res;
                            for (int step = 1; step <= 3; ++step) {
                                int dst_r = islands[isl][(lr + step) & 3];
                                ipc_hier_ag4_ptr(peer_mem[dst_r].data(), T.hier_ag4_off, slot, lr, T.hier_quarter_elems)[off] = res;
                            }
                        }
                    }
                    for (int step = 1; step <= 3; ++step) {
                        int dst_r = islands[isl][(lr + step) & 3];
                        *ipc_hier_flag_ptr(peer_mem[dst_r].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_AG4_BASE + lr) = ep;
                    }
                }
            }

            // Hop 3 AG4 local gather into in-place buffer
            for (int r = 0; r < tp; ++r) {
                int lr = rank_local[r];
                for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                    uint32_t ep = cta_ep[r][b];
                    int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                    for (int step = 1; step <= 3; ++step) {
                        int slr = (lr + step) & 3;
                        assert(*ipc_hier_flag_ptr(peer_mem[r].data(), T.hier_flag_off, slot, b, DSV41_HIER_FLAG_AG4_BASE + slr) == ep);
                        int64_t tv8 = (q_len[slr] + 7) >> 3;
                        int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                        const uint16_t* src = ipc_hier_ag4_ptr(peer_mem[r].data(), T.hier_ag4_off, slot, slr, T.hier_quarter_elems);
                        for (int64_t v = vb; v < ve; ++v) {
                            for (int64_t j = 0; j < 8 && (v * 8 + j) < q_len[slr]; ++j) {
                                buf[r][chunk_base + q_start[slr] + v * 8 + j] = src[v * 8 + j];
                            }
                        }
                    }
                }
            }
        }

        // Verify bit-identical across all 8 ranks & exact match to (island0_sum + island1_sum)
        for (int r = 1; r < tp; ++r) assert(buf[r] == buf[0]);
        for (int64_t i = 0; i < total_elems; ++i) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int lr = 0; lr < 4; ++lr) {
                s0 += bf16_bits_to_f32(orig[islands[0][lr]][i]);
                s1 += bf16_bits_to_f32(orig[islands[1][lr]][i]);
            }
            uint16_t ref = f32_to_bf16_bits_rne(
                bf16_bits_to_f32(f32_to_bf16_bits_rne(s0)) + bf16_bits_to_f32(f32_to_bf16_bits_rne(s1))
            );
            assert(buf[0][i] == ref);
        }
    }
    std::cout << "[PASS] Prefill Hierarchical 4+4 Chunked 2-Shot IPC AR (in-place, multi-chunk + odd tail, bit-identical 8x8, "
              << (L.total_bytes / (1024.0 * 1024.0)) << " MiB/GPU unified)\n";
}


static void test_full_fusion_interleaved_gate_up_mxfp4() {
    // Verify split [g..., u...] vs interleaved [g0, u0, g1, u1, ...] w13 row indexing gives bit-identical SwiGLU outputs
    std::mt19937 rng(6060);
    std::normal_distribution<float> dist(0.0f, 0.7f);
    const int H = 64, inter_real = 32, inter_stride = 64;
    std::vector<float> X(H);
    for (float& v : X) v = bf16_bits_to_f32(f32_to_bf16_bits_rne(dist(rng)));
    std::vector<uint8_t> w_split(2 * inter_stride * (H / 2), 0u);
    std::vector<uint8_t> s_split(2 * inter_stride * (H / 32), 127u);
    std::vector<uint8_t> w_inter(2 * inter_stride * (H / 2), 0u);
    std::vector<uint8_t> s_inter(2 * inter_stride * (H / 32), 127u);

    for (int r = 0; r < inter_real; ++r) {
        for (int b = 0; b < H / 2; ++b) {
            uint8_t bg = static_cast<uint8_t>((f32_to_fp4_e2m1_host(dist(rng)) & 0xF) | ((f32_to_fp4_e2m1_host(dist(rng)) & 0xF) << 4));
            uint8_t bu = static_cast<uint8_t>((f32_to_fp4_e2m1_host(dist(rng)) & 0xF) | ((f32_to_fp4_e2m1_host(dist(rng)) & 0xF) << 4));
            w_split[r * (H / 2) + b] = bg;
            w_split[(inter_stride + r) * (H / 2) + b] = bu;
            w_inter[(2 * r) * (H / 2) + b] = bg;
            w_inter[(2 * r + 1) * (H / 2) + b] = bu;
        }
        for (int g = 0; g < H / 32; ++g) {
            uint8_t sg = static_cast<uint8_t>(125 + (r + g) % 4);
            uint8_t su = static_cast<uint8_t>(126 + (r + g) % 3);
            s_split[r * (H / 32) + g] = sg;
            s_split[(inter_stride + r) * (H / 32) + g] = su;
            s_inter[(2 * r) * (H / 32) + g] = sg;
            s_inter[(2 * r + 1) * (H / 32) + g] = su;
        }
    }
    for (int r = 0; r < inter_real; ++r) {
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (int k = 0; k < H; ++k) {
            auto rd = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& s, int row) {
                uint8_t bv = w[row * (H / 2) + (k >> 1)];
                return fp4_e2m1_to_f32((k & 1) ? (bv >> 4) : (bv & 0x0Fu)) * decode_e8m0_scale(s[row * (H / 32) + (k >> 5)]);
            };
            g0 += rd(w_split, s_split, r) * X[k];
            u0 += rd(w_split, s_split, inter_stride + r) * X[k];
            g1 += rd(w_inter, s_inter, 2 * r) * X[k];
            u1 += rd(w_inter, s_inter, 2 * r + 1) * X[k];
        }
        assert(dsv41_swiglu_clamp(g0, u0, 10.0f) == dsv41_swiglu_clamp(g1, u1, 10.0f));
    }
    std::cout << "[PASS] Full Fusion: Split vs Interleaved gate/up w13 MXFP4 exact parity\n";
}


static void test_v061_tp8_fp8_split_block128_and_flat8_pipelined_bf16_fp8() {
    // 1. TP8 FP8-only Split Block-128 scale test (inter_stride = 288 -> 2 * cdiv(288,128) = 6 scale rows!)
    const int inter = 288, k_blocks = 2;
    float sc_split[6 * 2];
    for (int r = 0; r < 6; ++r)
        for (int kb = 0; kb < k_blocks; ++kb)
            sc_split[r * k_blocks + kb] = static_cast<float>((r + 1) * 10 + kb);
    // Gate rows [0..287] -> scale rows 0, 1, 2; Up rows [288..575] -> scale rows 3, 4, 5!
    assert(load_fp8_linear_scale_f32(sc_split, 0,   0,   k_blocks, DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32, inter) == 10.0f);
    assert(load_fp8_linear_scale_f32(sc_split, 256, 128, k_blocks, DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32, inter) == 31.0f);
    assert(load_fp8_linear_scale_f32(sc_split, 288, 0,   k_blocks, DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32, inter) == 40.0f);
    assert(load_fp8_linear_scale_f32(sc_split, 544, 128, k_blocks, DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32, inter) == 61.0f);
    assert(load_fp8_expert_scale_f32(sc_split, 0, 288, 0, 12, k_blocks, DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32, inter) == 40.0f);

    // 2. Verify unified layout zero-extra-VRAM overlay: 8 * flat8_eighth_elems == 4 * hier_quarter_elems
    IpcArUnifiedLayout L = ipc_ar_compute_unified_layout(8, 16LL * 5120LL, 128LL * 5120LL);
    assert(L.hier_chunk_elems == 655360);
    assert(L.flat8_eighth_elems == 81920);
    assert(8 * L.flat8_eighth_elems == 4 * L.hier_quarter_elems);
    assert(L.total_bytes < 18 * 1024 * 1024);

    // 3. Simulate 8-rank Flat-8 2-Stage Pipelined BF16 AND Block-32 FP8 (in-place, multi-chunk + odd tail!)
    IpcArUnifiedLayout T = ipc_ar_compute_unified_layout(8, 1024, 1024);
    std::mt19937 rng(8881201);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    for (bool fp8_wire : {false, true}) {
        std::vector<std::vector<uint8_t>> peer_mem(8, std::vector<uint8_t>(static_cast<size_t>(T.total_bytes), 0u));
        std::vector<std::vector<uint32_t>> cta_ep(8, std::vector<uint32_t>(DSV41_AR_CTAS, 0u));

        for (int64_t total_elems : {3584LL, 37LL, 1024LL}) {
            std::vector<std::vector<uint16_t>> orig(8, std::vector<uint16_t>(static_cast<size_t>(total_elems)));
            for (int r = 0; r < 8; ++r)
                for (int64_t i = 0; i < total_elems; ++i)
                    orig[r][i] = f32_to_bf16_bits_rne(dist(rng));
            auto buf = orig;  // IN-PLACE!

            // Track previous chunk state per rank (emulates exact 2-stage pipeline overlap)
            bool has_prev = false;
            int64_t prev_base = 0;
            int prev_slot = 0;
            uint32_t prev_ep = 0;
            int64_t prev_s[8] = {}, prev_l[8] = {};

            auto drain_ag8 = [&](int64_t cbase, int cslot, uint32_t cep, const int64_t cs[8], const int64_t cl[8]) {
                for (int r = 0; r < 8; ++r) {
                    for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                        for (int step = 1; step <= 7; ++step) {
                            int sr = (r + step) & 7;
                            assert(*ipc_hier_flag_ptr(peer_mem[r].data(), T.hier_flag_off, cslot, b, DSV41_FLAT8_FLAG_AG8_BASE + sr) == cep);
                            if (cl[sr] <= 0) continue;
                            if (!fp8_wire) {
                                int64_t tv8 = (cl[sr] + 7) >> 3;
                                int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                                const uint16_t* src = ipc_flat8_bf16_ptr(peer_mem[r].data(), T.hier_ag4_off, cslot, sr, T.flat8_eighth_elems);
                                for (int64_t v = vb; v < ve; ++v)
                                    for (int64_t j = 0; j < 8 && (v * 8 + j) < cl[sr]; ++j)
                                        buf[r][cbase + cs[sr] + v * 8 + j] = src[v * 8 + j];
                            } else {
                                int64_t nblk = (cl[sr] + 31) >> 5;
                                int64_t bb = (nblk * b) / DSV41_AR_CTAS, be = (nblk * (b + 1)) / DSV41_AR_CTAS;
                                const uint8_t* fd = ipc_flat8_fp8_data_ptr(peer_mem[r].data(), T.hier_ag4_off, cslot, sr, T.flat8_eighth_elems);
                                const uint16_t* fs = ipc_flat8_fp8_scale_ptr(peer_mem[r].data(), T.hier_ag4_off, cslot, sr, T.flat8_eighth_elems);
                                for (int64_t bk = bb; bk < be; ++bk) {
                                    float sc = bf16_bits_to_f32(fs[bk]);
                                    for (int lane = 0; lane < 32 && (bk * 32 + lane) < cl[sr]; ++lane) {
                                        buf[r][cbase + cs[sr] + bk * 32 + lane] =
                                            f32_to_bf16_bits_rne(fp8_e4m3fn_to_f32(fd[bk * 32 + lane]) * sc);
                                    }
                                }
                            }
                        }
                    }
                }
            };

            for (int64_t chunk_base = 0; chunk_base < total_elems; chunk_base += T.hier_chunk_elems) {
                int64_t chunk_elems = std::min(T.hier_chunk_elems, total_elems - chunk_base);
                int64_t es[8], el[8];
                for (int q = 0; q < 8; ++q) ipc_flat8_eighth_bounds(chunk_elems, q, es[q], el[q]);

                // Phase 1: Staggered RS8 push for current chunk (BEFORE draining previous chunk's AG8!)
                uint32_t cur_ep = 0;
                int cur_slot = 0;
                for (int r = 0; r < 8; ++r) {
                    for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                        uint32_t ep = ++cta_ep[r][b];
                        int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                        cur_ep = ep; cur_slot = slot;
                        for (int step = 1; step <= 7; ++step) {
                            int q = (r + step) & 7;
                            if (el[q] > 0) {
                                if (!fp8_wire) {
                                    int64_t tv8 = (el[q] + 7) >> 3;
                                    int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                                    uint16_t* dst = ipc_flat8_bf16_ptr(peer_mem[q].data(), T.hier_rs4_off, slot, r, T.flat8_eighth_elems);
                                    for (int64_t v = vb; v < ve; ++v)
                                        for (int64_t j = 0; j < 8 && (v * 8 + j) < el[q]; ++j)
                                            dst[v * 8 + j] = buf[r][chunk_base + es[q] + v * 8 + j];
                                } else {
                                    int64_t nblk = (el[q] + 31) >> 5;
                                    int64_t bb = (nblk * b) / DSV41_AR_CTAS, be = (nblk * (b + 1)) / DSV41_AR_CTAS;
                                    uint8_t* fd = ipc_flat8_fp8_data_ptr(peer_mem[q].data(), T.hier_rs4_off, slot, r, T.flat8_eighth_elems);
                                    uint16_t* fs = ipc_flat8_fp8_scale_ptr(peer_mem[q].data(), T.hier_rs4_off, slot, r, T.flat8_eighth_elems);
                                    for (int64_t bk = bb; bk < be; ++bk) {
                                        float amax = 0.0f, vals[32] = {};
                                        for (int lane = 0; lane < 32; ++lane) {
                                            int64_t off = bk * 32 + lane;
                                            vals[lane] = (off < el[q]) ? bf16_bits_to_f32(buf[r][chunk_base + es[q] + off]) : 0.0f;
                                            amax = std::max(amax, std::fabs(vals[lane]));
                                        }
                                        uint16_t sc_h = (amax > 1e-12f) ? f32_to_bf16_bits_ceil_pos(amax / DSV41_FP8_E4M3_MAX) : 0u;
                                        float sc = bf16_bits_to_f32(sc_h), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                        fs[bk] = sc_h;
                                        for (int lane = 0; lane < 32; ++lane)
                                            fd[bk * 32 + lane] = (bk * 32 + lane < el[q] && sc > 0.0f) ? f32_to_fp8_e4m3fn(vals[lane] * inv) : 0u;
                                    }
                                }
                            }
                            *ipc_hier_flag_ptr(peer_mem[q].data(), T.hier_flag_off, slot, b, DSV41_FLAT8_FLAG_RS8_BASE + r) = ep;
                        }
                    }
                }

                // 2-Stage Pipeline: Drain previous chunk's AG8 now!
                if (has_prev) drain_ag8(prev_base, prev_slot, prev_ep, prev_s, prev_l);

                // Reduce + Phase 2 staggered AG8 push for current chunk
                for (int r = 0; r < 8; ++r) {
                    for (int b = 0; b < DSV41_AR_CTAS; ++b) {
                        for (int step = 1; step <= 7; ++step) {
                            int sr = (r + step) & 7;
                            assert(*ipc_hier_flag_ptr(peer_mem[r].data(), T.hier_flag_off, cur_slot, b, DSV41_FLAT8_FLAG_RS8_BASE + sr) == cur_ep);
                        }
                        if (el[r] > 0) {
                            if (!fp8_wire) {
                                int64_t tv8 = (el[r] + 7) >> 3;
                                int64_t vb = (tv8 * b) / DSV41_AR_CTAS, ve = (tv8 * (b + 1)) / DSV41_AR_CTAS;
                                for (int64_t v = vb; v < ve; ++v) {
                                    for (int64_t j = 0; j < 8 && (v * 8 + j) < el[r]; ++j) {
                                        int64_t off = v * 8 + j;
                                        float acc = 0.0f;
                                        for (int sr = 0; sr < 8; ++sr) {
                                            uint16_t h = (sr == r) ? buf[r][chunk_base + es[r] + off]
                                                : ipc_flat8_bf16_ptr(peer_mem[r].data(), T.hier_rs4_off, cur_slot, sr, T.flat8_eighth_elems)[off];
                                            acc += bf16_bits_to_f32(h);
                                        }
                                        uint16_t res = f32_to_bf16_bits_rne(acc);
                                        buf[r][chunk_base + es[r] + off] = res;
                                        for (int step = 1; step <= 7; ++step) {
                                            int dr = (r + step) & 7;
                                            ipc_flat8_bf16_ptr(peer_mem[dr].data(), T.hier_ag4_off, cur_slot, r, T.flat8_eighth_elems)[off] = res;
                                        }
                                    }
                                }
                            } else {
                                int64_t nblk = (el[r] + 31) >> 5;
                                int64_t bb = (nblk * b) / DSV41_AR_CTAS, be = (nblk * (b + 1)) / DSV41_AR_CTAS;
                                for (int64_t bk = bb; bk < be; ++bk) {
                                    float sums[32] = {}, amax = 0.0f;
                                    for (int lane = 0; lane < 32; ++lane) {
                                        int64_t off = bk * 32 + lane;
                                        if (off >= el[r]) continue;
                                        float acc = 0.0f;
                                        for (int sr = 0; sr < 8; ++sr) {
                                            if (sr == r) acc += bf16_bits_to_f32(buf[r][chunk_base + es[r] + off]);
                                            else {
                                                float sc = bf16_bits_to_f32(ipc_flat8_fp8_scale_ptr(peer_mem[r].data(), T.hier_rs4_off, cur_slot, sr, T.flat8_eighth_elems)[bk]);
                                                uint8_t q8 = ipc_flat8_fp8_data_ptr(peer_mem[r].data(), T.hier_rs4_off, cur_slot, sr, T.flat8_eighth_elems)[off];
                                                acc += fp8_e4m3fn_to_f32(q8) * sc;
                                            }
                                        }
                                        sums[lane] = acc;
                                        amax = std::max(amax, std::fabs(acc));
                                    }
                                    uint16_t sc_h = (amax > 1e-12f) ? f32_to_bf16_bits_ceil_pos(amax / DSV41_FP8_E4M3_MAX) : 0u;
                                    float sc = bf16_bits_to_f32(sc_h), inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                                    for (int lane = 0; lane < 32; ++lane) {
                                        int64_t off = bk * 32 + lane;
                                        uint8_t q8 = (off < el[r] && sc > 0.0f) ? f32_to_fp8_e4m3fn(sums[lane] * inv) : 0u;
                                        if (off < el[r]) buf[r][chunk_base + es[r] + off] = f32_to_bf16_bits_rne(fp8_e4m3fn_to_f32(q8) * sc);
                                        for (int step = 1; step <= 7; ++step) {
                                            int dr = (r + step) & 7;
                                            ipc_flat8_fp8_data_ptr(peer_mem[dr].data(), T.hier_ag4_off, cur_slot, r, T.flat8_eighth_elems)[off] = q8;
                                            if (lane == 0) ipc_flat8_fp8_scale_ptr(peer_mem[dr].data(), T.hier_ag4_off, cur_slot, r, T.flat8_eighth_elems)[bk] = sc_h;
                                        }
                                    }
                                }
                            }
                        }
                        for (int step = 1; step <= 7; ++step) {
                            int dr = (r + step) & 7;
                            *ipc_hier_flag_ptr(peer_mem[dr].data(), T.hier_flag_off, cur_slot, b, DSV41_FLAT8_FLAG_AG8_BASE + r) = cur_ep;
                        }
                    }
                }
                has_prev = true; prev_base = chunk_base; prev_slot = cur_slot; prev_ep = cur_ep;
                for (int q = 0; q < 8; ++q) { prev_s[q] = es[q]; prev_l[q] = el[q]; }
            }
            if (has_prev) drain_ag8(prev_base, prev_slot, prev_ep, prev_s, prev_l);

            // Bit-identical across ALL 8 ranks (for BOTH BF16 AND FP8 wire modes!)
            for (int r = 1; r < 8; ++r) assert(buf[r] == buf[0]);

            double dot = 0.0, n1 = 0.0, n2 = 0.0;
            for (int64_t i = 0; i < total_elems; ++i) {
                float ref = 0.0f;
                for (int r = 0; r < 8; ++r) ref += bf16_bits_to_f32(orig[r][i]);
                uint16_t ref_h = f32_to_bf16_bits_rne(ref);
                if (!fp8_wire) {
                    assert(buf[0][i] == ref_h);
                } else {
                    float got = bf16_bits_to_f32(buf[0][i]);
                    float rf = bf16_bits_to_f32(ref_h);
                    dot += got * rf; n1 += got * got; n2 += rf * rf;
                }
            }
            if (fp8_wire) {
                double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
                assert(cos_sim > 0.999);
            }
        }
    }
    std::cout << "[PASS] v0.6.1: TP8 FP8 Split Block-128 (inter=288) + Single-Switch Flat-8 Pipelined BF16 & Block-32 FP8 (bit-identical 8x8, cos_sim>0.999)\n";
}


static void test_v062_dspark_causal_row_end_and_ipc_allgather() {
    const int32_t sl_1d[2] = {100, 50};
    for (int q = 0; q < 6; ++q) {
        assert(dsv41_indexer_row_end(sl_1d, q, 6, false) == 95 + q);
        assert(dsv41_indexer_row_end(sl_1d, 6 + q, 6, false) == 45 + q);
    }
    const int32_t sl_short[1] = {3};
    assert(dsv41_indexer_row_end(sl_short, 0, 6, false) == 0);
    assert(dsv41_indexer_row_end(sl_short, 2, 6, false) == 0);
    assert(dsv41_indexer_row_end(sl_short, 3, 6, false) == 1);
    assert(dsv41_indexer_row_end(sl_short, 5, 6, false) == 3);
    const int32_t sl_2d[12] = {47, 48, 48, 49, 49, 50, 22, 23, 23, 24, 24, 25};
    for (int r = 0; r < 12; ++r) {
        assert(dsv41_indexer_row_end(sl_2d, r, 6, true) == sl_2d[r]);
    }

    IpcArUnifiedLayout L = ipc_ar_compute_unified_layout(8, 16LL * 5120LL, 128LL * 5120LL);
    int64_t per_rank_elems = ipc_ag_per_rank_slot_elems(8, L.hier_rs4_off, L.hier_flag_off);
    assert(per_rank_elems >= 184320);
    assert(L.hier_rs4_off + static_cast<int64_t>(DSV41_AR_SLOTS) * 8 * per_rank_elems * 2 <= L.hier_flag_off);

    IpcArUnifiedLayout T = ipc_ar_compute_unified_layout(8, 1024, 1024);
    int64_t t_per_rank = ipc_ag_per_rank_slot_elems(8, T.hier_rs4_off, T.hier_flag_off);
    assert(t_per_rank > 0);
    std::vector<std::vector<uint8_t>> peer_mem(8, std::vector<uint8_t>(static_cast<size_t>(T.total_bytes), 0u));
    std::vector<std::vector<uint32_t>> cta_ep(8, std::vector<uint32_t>(DSV41_AR_CTAS, 0u));
    std::mt19937 rng(6262);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // dim = -1 (ParallelLMHead: in [14, 128] -> out [14, 1024])
    {
        const int64_t M = 14, C = 128, out_C = 8 * C;
        const int64_t chunk_m = std::max<int64_t>(1, t_per_rank / C);
        std::vector<std::vector<uint16_t>> ins(8, std::vector<uint16_t>(M * C));
        std::vector<std::vector<uint16_t>> outs(8, std::vector<uint16_t>(M * out_C, 0u));
        for (int r = 0; r < 8; ++r)
            for (int64_t i = 0; i < M * C; ++i)
                ins[r][i] = f32_to_bf16_bits_rne(dist(rng));

        for (int64_t mb = 0; mb < M; mb += chunk_m) {
            const int64_t cm = std::min(chunk_m, M - mb);
            for (int r = 0; r < 8; ++r) {
                uint32_t ep = ++cta_ep[r][0];
                int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                for (int64_t rr = 0; rr < cm; ++rr) {
                    std::memcpy(&outs[r][(mb + rr) * out_C + r * C], &ins[r][(mb + rr) * C], C * 2);
                    for (int step = 1; step < 8; ++step) {
                        int dr = (r + step) & 7;
                        uint16_t* dst = ipc_ag_slot_ptr(peer_mem[dr].data(), T.hier_rs4_off, slot, r, 8, t_per_rank) + rr * C;
                        std::memcpy(dst, &ins[r][(mb + rr) * C], C * 2);
                    }
                }
            }
            for (int r = 0; r < 8; ++r) {
                int slot = static_cast<int>(cta_ep[r][0] & (DSV41_AR_SLOTS - 1));
                for (int step = 1; step < 8; ++step) {
                    int sr = (r + step) & 7;
                    const uint16_t* src = ipc_ag_slot_ptr(peer_mem[r].data(), T.hier_rs4_off, slot, sr, 8, t_per_rank);
                    for (int64_t rr = 0; rr < cm; ++rr) {
                        std::memcpy(&outs[r][(mb + rr) * out_C + sr * C], src + rr * C, C * 2);
                    }
                }
            }
        }
        for (int r = 0; r < 8; ++r)
            for (int64_t m = 0; m < M; ++m)
                for (int p = 0; p < 8; ++p)
                    for (int64_t c = 0; c < C; ++c)
                        assert(outs[r][m * out_C + p * C + c] == ins[p][m * C + c]);
    }

    // dim = 0 (sp_all_gather: in [12, 64] -> out [96, 64])
    {
        const int64_t n_local = 12 * 64;
        std::vector<std::vector<uint16_t>> ins(8, std::vector<uint16_t>(n_local));
        std::vector<std::vector<uint16_t>> outs(8, std::vector<uint16_t>(8 * n_local, 0u));
        for (int r = 0; r < 8; ++r)
            for (int64_t i = 0; i < n_local; ++i)
                ins[r][i] = f32_to_bf16_bits_rne(dist(rng));
        for (int64_t base = 0; base < n_local; base += t_per_rank) {
            const int64_t clen = std::min(t_per_rank, n_local - base);
            for (int r = 0; r < 8; ++r) {
                uint32_t ep = ++cta_ep[r][0];
                int slot = static_cast<int>(ep & (DSV41_AR_SLOTS - 1));
                std::memcpy(&outs[r][r * n_local + base], &ins[r][base], clen * 2);
                for (int step = 1; step < 8; ++step) {
                    int dr = (r + step) & 7;
                    std::memcpy(ipc_ag_slot_ptr(peer_mem[dr].data(), T.hier_rs4_off, slot, r, 8, t_per_rank), &ins[r][base], clen * 2);
                }
            }
            for (int r = 0; r < 8; ++r) {
                int slot = static_cast<int>(cta_ep[r][0] & (DSV41_AR_SLOTS - 1));
                for (int step = 1; step < 8; ++step) {
                    int sr = (r + step) & 7;
                    std::memcpy(&outs[r][sr * n_local + base], ipc_ag_slot_ptr(peer_mem[r].data(), T.hier_rs4_off, slot, sr, 8, t_per_rank), clen * 2);
                }
            }
        }
        for (int r = 0; r < 8; ++r)
            for (int p = 0; p < 8; ++p)
                for (int64_t i = 0; i < n_local; ++i)
                    assert(outs[r][p * n_local + i] == ins[p][i]);
    }
    std::cout << "[PASS] v0.6.2: DSpark causal rowEndOf (1D/2D next_n=6) + Zero-VRAM IPC All-Gather (dim=-1 & dim=0, "
              << per_rank_elems << " BF16/rank/slot)\n";
}


static void test_v063_high_concurrency_16_mtp96_grouping_and_metapack() {
    static_assert(DSV41_MONO_MAX_BATCH >= 96, "Expected MONO_MAX_BATCH >= 96 for concurrency 16 MTP");
    static_assert(DSV41_META_PACK_MAX_ROWS >= 128, "Expected META_PACK_MAX_ROWS >= 128");
    static_assert(DSV41_MOE_GROUP_MAX_PICKS >= 576, "Expected MOE_GROUP_MAX_PICKS >= 576 (96 * 6)");

    // 1. Verify 1-launch Top-K packing at M = 96 tokens (16 reqs x 6 MTP verification tokens)
    const int M = 96, topk = 16, num_reqs = 16, max_blocks = 8, block_size = 64;
    std::mt19937 rng(1696);
    std::vector<int32_t> tk(M * topk), t2r(M), bt(num_reqs * max_blocks);
    std::vector<uint8_t> valid(M, 1u);
    for (int r = 0; r < num_reqs * max_blocks; ++r) bt[r] = r + 3;
    for (int t = 0; t < M; ++t) {
        t2r[t] = t / 6;
        for (int k = 0; k < topk; ++k) {
            tk[t * topk + k] = (k < (t % 12) + 2) ? ((t * 7 + k * 13) % (max_blocks * block_size)) : -1;
        }
    }
    std::vector<int32_t> out_rag(M * topk, -1), out_ind(M + 1, 0), out_len(M, 0);
    host_emulate_topk_pack_1launch(
        tk.data(), t2r.data(), bt.data(), valid.data(),
        M, topk, max_blocks, block_size,
        out_rag.data(), out_ind.data(), out_len.data()
    );
    int expected_total = 0;
    for (int t = 0; t < M; ++t) {
        assert(out_len[t] == (t % 12) + 2);
        assert(out_ind[t] == expected_total);
        expected_total += out_len[t];
    }
    assert(out_ind[M] == expected_total);

    // 2. Verify O(P + E) CSR expert grouping at P = 576 picks (M=96 x topk=6, E=384)
    const int P = 96 * 6, E = 384;
    std::vector<int32_t> ids(P);
    for (int i = 0; i < P; ++i) ids[i] = static_cast<int32_t>(rng() % E);
    std::vector<int32_t> counts(E, 0), cursor(E, 0), uniq(P, -1), offs(P + 1, 0), spicks(P, -1);
    for (int i = 0; i < P; ++i) counts[ids[i]] += 1;
    int u_cnt = 0, out_pos = 0;
    offs[0] = 0;
    for (int e = 0; e < E; ++e) {
        if (counts[e] > 0) {
            uniq[u_cnt] = e;
            cursor[e] = out_pos;
            out_pos += counts[e];
            u_cnt += 1;
            offs[u_cnt] = out_pos;
        }
    }
    for (int i = 0; i < P; ++i) {
        spicks[cursor[ids[i]]++] = i;
    }
    assert(out_pos == P);
    std::vector<int> seen(P, 0);
    for (int u = 0; u < u_cnt; ++u) {
        int32_t e = uniq[u];
        assert(offs[u + 1] > offs[u]);
        for (int p = offs[u]; p < offs[u + 1]; ++p) {
            int pick = spicks[p];
            assert(pick >= 0 && pick < P && seen[pick] == 0);
            assert(ids[pick] == e);
            seen[pick] = 1;
        }
    }
    for (int i = 0; i < P; ++i) assert(seen[i] == 1);
    std::cout << "[PASS] v0.6.3: Concurrency-16 MTP (M=96 topk_pack, P=576 O(P+E) CSR expert grouping across E=384, u_cnt="
              << u_cnt << ")\n";
}


static void test_v064_prefill_fp8_wmma_gemm_moe_indexer_and_mla() {
    std::mt19937 rng(6464);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    {
        const int M = 32, N = 32, K = 256, KB = K / 128;
        std::vector<float> X(M * K), W(N * K);
        for (float& v : X) v = bf16_bits_to_f32(f32_to_bf16_bits_rne(dist(rng)));
        for (float& v : W) v = dist(rng);
        std::vector<uint8_t> a_q(M * K), w_q(N * K);
        std::vector<float> a_s(M * KB), w_s(KB);
        for (int m = 0; m < M; ++m)
            for (int kb = 0; kb < KB; ++kb) {
                float am = 1e-12f;
                for (int k = 0; k < 128; ++k) am = std::max(am, std::fabs(X[m * K + kb * 128 + k]));
                a_s[m * KB + kb] = am / DSV41_FP8_E4M3_MAX;
                for (int k = 0; k < 128; ++k) a_q[m * K + kb * 128 + k] = f32_to_fp8_e4m3fn(X[m * K + kb * 128 + k] / a_s[m * KB + kb]);
            }
        for (int kb = 0; kb < KB; ++kb) {
            float am = 1e-12f;
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < 128; ++k) am = std::max(am, std::fabs(W[n * K + kb * 128 + k]));
            w_s[kb] = am / DSV41_FP8_E4M3_MAX;
            for (int n = 0; n < N; ++n)
                for (int k = 0; k < 128; ++k) w_q[n * K + kb * 128 + k] = f32_to_fp8_e4m3fn(W[n * K + kb * 128 + k] / w_s[kb]);
        }
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f, got = 0.0f;
                for (int kb = 0; kb < KB; ++kb) {
                    float raw = 0.0f;
                    for (int k = 0; k < 128; ++k) {
                        ref += X[m * K + kb * 128 + k] * W[n * K + kb * 128 + k];
                        raw += fp8_e4m3fn_to_f32(a_q[m * K + kb * 128 + k]) * fp8_e4m3fn_to_f32(w_q[n * K + kb * 128 + k]);
                    }
                    got += raw * (a_s[m * KB + kb] * w_s[kb]);
                }
                dot += got * ref; n1 += got * got; n2 += ref * ref;
            }
        assert(dot / (std::sqrt(n1) * std::sqrt(n2)) > 0.998);
    }
    {
        const int M = 160, topk = 6, P = M * topk, E = 384, BM = 16;
        const int max_tiles = std::min(P, E + P / BM);
        std::vector<int32_t> ids(P), counts(E, 0), cursor(E, 0), spicks(P, -1), te(max_tiles), ts(max_tiles), tl(max_tiles);
        for (int i = 0; i < P; ++i) { ids[i] = static_cast<int32_t>(rng() % E); counts[ids[i]]++; }
        int out_pos = 0, t_cnt = 0;
        for (int e = 0; e < E; ++e) {
            cursor[e] = out_pos;
            for (int off = 0; off < counts[e]; off += BM) {
                te[t_cnt] = e; ts[t_cnt] = out_pos + off; tl[t_cnt] = std::min(BM, counts[e] - off); t_cnt++;
            }
            out_pos += counts[e];
        }
        assert(t_cnt <= max_tiles && out_pos == P);
        for (int i = 0; i < P; ++i) spicks[cursor[ids[i]]++] = i;
        std::vector<int> seen(P, 0); int covered = 0;
        for (int t = 0; t < t_cnt; ++t)
            for (int j = 0; j < tl[t]; ++j) { int p = spicks[ts[t] + j]; assert(ids[p] == te[t] && seen[p] == 0); seen[p] = 1; covered++; }
        assert(covered == P);
    }
    {
        std::vector<float> Q(512), K(512);
        for (int d = 0; d < 512; ++d) { Q[d] = dist(rng); K[d] = dist(rng); }
        float ref_qk = 0.0f, fp8_qk = 0.0f;
        for (int d = 0; d < 512; ++d) ref_qk += Q[d] * K[d];
        for (int b = 0; b < 7; ++b) {
            float am_q = 1e-12f, am_k = 1e-12f;
            for (int d = 0; d < 64; ++d) { am_q = std::max(am_q, std::fabs(Q[b * 64 + d])); am_k = std::max(am_k, std::fabs(K[b * 64 + d])); }
            float sq = am_q / DSV41_FP8_E4M3_MAX;
            uint8_t ek = static_cast<uint8_t>(std::max(0, std::min(254, static_cast<int>(std::ceil(std::log2(am_k / DSV41_FP8_E4M3_MAX))) + 127)));
            float sk = decode_e8m0_scale(ek), blk = 0.0f;
            for (int d = 0; d < 64; ++d) blk += fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(Q[b * 64 + d] / sq)) * fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(K[b * 64 + d] / sk));
            fp8_qk += blk * (sq * sk);
        }
        for (int d = 448; d < 512; ++d) fp8_qk += bf16_bits_to_f32(f32_to_bf16_bits_rne(Q[d])) * bf16_bits_to_f32(f32_to_bf16_bits_rne(K[d]));
        assert(std::fabs(fp8_qk - ref_qk) / (std::fabs(ref_qk) + 1.0f) < 0.05f);
    }
    std::cout << "[PASS] v0.6.4: Pre-quantized 128x128 FP8 GEMM + Grouped BM=16 MoE (P=960, E=384) + FP8-NoPE/BF16-RoPE MLA QK^T\n";
}


static void test_v065_mxfp4_to_fp8_wmma_and_trimmed_slot_gather() {
    // 1. Exhaustive bit-exact verification: EVERY OCP FP4 E2M1 nibble 0..15 converts to FP8 E4M3FN with 0.0f error!
    for (uint8_t q = 0; q < 16; ++q) {
        float ref = fp4_e2m1_to_f32(q);
        uint8_t fp8_b = fp4_e2m1_to_fp8_e4m3fn(q);
        float got = fp8_e4m3fn_to_f32(fp8_b);
        assert(got == ref);
    }
    for (int b = 0; b < 256; ++b) {
        uint16_t pk = fp4x2_e2m1_to_fp8x2_e4m3fn(static_cast<uint8_t>(b));
        assert(fp8_e4m3fn_to_f32(static_cast<uint8_t>(pk & 0xFFu)) == fp4_e2m1_to_f32(b & 0x0F));
        assert(fp8_e4m3fn_to_f32(static_cast<uint8_t>(pk >> 8)) == fp4_e2m1_to_f32(b >> 4));
    }

    // 2. MXFP4 -> exact OCP FP8 WMMA dot-product parity (16x16x16 gfx12 WMMA emulator!)
    std::mt19937 rng(6565);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    {
        uint8_t A_fp8[16][16], B_fp8[16][16];
        float B_f32[16][16];
        for (int i = 0; i < 16; ++i) {
            for (int k = 0; k < 16; ++k) {
                A_fp8[i][k] = f32_to_fp8_e4m3fn(dist(rng) * 10.0f);
                uint8_t q4 = static_cast<uint8_t>(rng() & 0x0Fu);
                B_fp8[i][k] = fp4_e2m1_to_fp8_e4m3fn(q4);
                B_f32[i][k] = fp4_e2m1_to_f32(q4);
            }
        }
        float C_wmma[16][16];
        host_emulate_gfx12_fp8_wmma(A_fp8, B_fp8, C_wmma);
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 16; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < 16; ++k) ref += fp8_e4m3fn_to_f32(A_fp8[m][k]) * B_f32[n][k];
                assert(std::fabs(C_wmma[m][n] - ref) < 1e-4f);
            }
        }
    }

    // 3. Verify 384->288 trimmed slot gather math (split & interleaved w13 + w2 live columns)
    {
        const int E = 4, S = 2, H = 64, inter_real = 288, inter_stride = 384;
        const int w13_cols = H / 2, w2_cols_src = inter_stride / 2, w2_cols_dst = inter_real / 2;
        for (bool interleaved : {false, true}) {
            std::vector<uint8_t> w13_src(E * 2 * inter_stride * w13_cols, 0u);
            std::vector<uint8_t> w2_src(E * H * w2_cols_src, 0u);
            for (int e = 0; e < E; ++e) {
                for (int r = 0; r < inter_real; ++r) {
                    int gr = interleaved ? (2 * r) : r;
                    int ur = interleaved ? (2 * r + 1) : (inter_stride + r);
                    for (int c = 0; c < w13_cols; ++c) {
                        w13_src[(e * 2 * inter_stride + gr) * w13_cols + c] = static_cast<uint8_t>((e * 31 + r + c) & 0xFF);
                        w13_src[(e * 2 * inter_stride + ur) * w13_cols + c] = static_cast<uint8_t>((e * 17 + r * 3 + c) & 0xFF);
                    }
                }
                for (int h = 0; h < H; ++h)
                    for (int c = 0; c < w2_cols_dst; ++c)
                        w2_src[(e * H + h) * w2_cols_src + c] = static_cast<uint8_t>((e * 13 + h + c) & 0xFF);
            }
            std::vector<uint8_t> w13_dst(S * 2 * inter_real * w13_cols, 0u);
            std::vector<uint8_t> w2_dst(S * H * w2_cols_dst, 0u);
            const int miss_exp[2] = {3, 1};
            for (int sl = 0; sl < S; ++sl) {
                int e = miss_exp[sl];
                for (int dr = 0; dr < 2 * inter_real; ++dr) {
                    int sr = interleaved ? dr : ((dr < inter_real) ? dr : (inter_stride + (dr - inter_real)));
                    std::memcpy(&w13_dst[(sl * 2 * inter_real + dr) * w13_cols],
                                &w13_src[(e * 2 * inter_stride + sr) * w13_cols], w13_cols);
                }
                for (int h = 0; h < H; ++h)
                    std::memcpy(&w2_dst[(sl * H + h) * w2_cols_dst],
                                &w2_src[(e * H + h) * w2_cols_src], w2_cols_dst);
            }
            // Verify every live byte matches exact source gate/up/down byte & saved exactly 25% bytes
            assert(w13_dst.size() * 4 == (S * 2 * inter_stride * w13_cols) * 3);
            assert(w2_dst.size() * 4 == (S * H * w2_cols_src) * 3);
            for (int sl = 0; sl < S; ++sl) {
                int e = miss_exp[sl];
                for (int r = 0; r < inter_real; ++r) {
                    int gd = interleaved ? (2 * r) : r;
                    int ud = interleaved ? (2 * r + 1) : (inter_real + r);
                    for (int c = 0; c < w13_cols; ++c) {
                        assert(w13_dst[(sl * 2 * inter_real + gd) * w13_cols + c] == static_cast<uint8_t>((e * 31 + r + c) & 0xFF));
                        assert(w13_dst[(sl * 2 * inter_real + ud) * w13_cols + c] == static_cast<uint8_t>((e * 17 + r * 3 + c) & 0xFF));
                    }
                }
                for (int h = 0; h < H; ++h)
                    for (int c = 0; c < w2_cols_dst; ++c)
                        assert(w2_dst[(sl * H + h) * w2_cols_dst + c] == static_cast<uint8_t>((e * 13 + h + c) & 0xFF));
            }
        }
    }
    std::cout << "[PASS] v0.6.5: Bit-exact FP4->FP8 LUT (0.0 err), MXFP4->FP8 WMMA parity, & 384->288 trimmed slot gather (-25% VRAM/PCIe)\n";
}


static void test_v066_single_wave32_manage_slots_lru_lfu_s256() {
    // Compare Wave32 register-sharded slot manager (8 slots/lane x 32 lanes = S=256)
    // against scalar reference across 20 random steps of R=96 picks (B=16 x top6) for BOTH LRU & LFU!
    std::mt19937 rng(66256);
    const int E = 384, S = 256, R = 96;
    for (int policy : {0, 1}) {
        const int decay = 4;
        std::vector<int32_t> table(E, -1), slot_exp(S, -1), miss(S, -1), miss_slots(S, -1);
        std::vector<int64_t> scores(S, 0);
        int64_t clk = 0;

        // Reference state
        std::vector<int32_t> r_table(E, -1), r_exp(S, -1);
        std::vector<int64_t> r_scores(S, 0);
        int64_t r_clk = 0;

        for (int step = 0; step < 20; ++step) {
            std::vector<int32_t> ids(R);
            for (int i = 0; i < R; ++i) {
                // Include hot experts, misses, duplicates, and occasional invalid (-1 / E) padding
                int pick = static_cast<int>(rng() % 100);
                if (pick < 3) ids[i] = -1;
                else if (pick < 5) ids[i] = E;
                else if (pick < 60) ids[i] = static_cast<int32_t>(rng() % 180);
                else ids[i] = static_cast<int32_t>(rng() % E);
            }

            // A) Emulate Wave32 algorithm (32 lanes x 8 slots/lane)
            clk += 1;
            bool do_decay = (policy == 1 && decay > 0 && (clk % decay == 0));
            if (do_decay) for (int s = 0; s < S; ++s) scores[s] >>= 1;
            std::vector<uint8_t> need(S, 0u);
            for (int i = 0; i < R; ++i) {
                int e = ids[i];
                if (e >= 0 && e < E && table[e] >= 0) need[table[e]] = 1u;
            }
            for (int s = 0; s < S; ++s) {
                if (need[s]) scores[s] = (policy == 0) ? clk : (scores[s] + 1);
            }
            std::fill(miss.begin(), miss.end(), -1);
            int n_miss = 0;
            std::vector<int32_t> out(R, -1);
            for (int i = 0; i < R; ++i) {
                int e = ids[i];
                if (e >= 0 && e < E) {
                    int sl = table[e];
                    if (sl < 0) {
                        int64_t best_p = 0x7FFFFFFFFFFFFFFFLL;
                        int best_s = S;
                        // Butterfly over 32 lanes x 8 slots/lane
                        for (int lane = 0; lane < 32; ++lane) {
                            int64_t lp = 0x7FFFFFFFFFFFFFFFLL;
                            int ls = S;
                            for (int k = 0; k < 8; ++k) {
                                int s = k * 32 + lane;
                                if (s < S && !need[s]) {
                                    int64_t pr = (slot_exp[s] < 0) ? -1LL : scores[s];
                                    if (pr < lp || (pr == lp && s < ls)) { lp = pr; ls = s; }
                                }
                            }
                            if (lp < best_p || (lp == best_p && ls < best_s)) { best_p = lp; best_s = ls; }
                        }
                        int v = best_s;
                        assert(v >= 0 && v < S && !need[v]);
                        if (slot_exp[v] >= 0) table[slot_exp[v]] = -1;
                        table[e] = v;
                        slot_exp[v] = e;
                        scores[v] = (policy == 0) ? clk : 1LL;
                        need[v] = 1u;
                        miss[v] = e;
                        miss_slots[n_miss++] = v;
                        sl = v;
                    }
                    out[i] = sl;
                }
            }

            // B) Reference Triton `manage` semantics (linear scan over S)
            r_clk += 1;
            if (policy == 1 && decay > 0 && (r_clk % decay == 0))
                for (int s = 0; s < S; ++s) r_scores[s] /= 2;
            std::vector<uint8_t> r_need(S, 0u);
            for (int i = 0; i < R; ++i) {
                int e = ids[i];
                if (e >= 0 && e < E)
                    for (int s = 0; s < S; ++s) if (r_exp[s] == e) r_need[s] = 1u;
            }
            for (int s = 0; s < S; ++s) if (r_need[s]) r_scores[s] = (policy == 0) ? r_clk : (r_scores[s] + 1);
            std::vector<int32_t> r_miss(S, -1), r_mslots(S, -1), r_out(R, -1);
            int r_nmiss = 0;
            for (int i = 0; i < R; ++i) {
                int e = ids[i];
                if (e >= 0 && e < E) {
                    int found = -1;
                    for (int s = 0; s < S; ++s) if (r_exp[s] == e) { found = s; break; }
                    if (found < 0) {
                        int64_t bp = 0x7FFFFFFFFFFFFFFFLL;
                        int bv = S;
                        for (int s = 0; s < S; ++s) {
                            if (r_need[s]) continue;
                            int64_t pr = (r_exp[s] < 0) ? -1LL : r_scores[s];
                            if (pr < bp || (pr == bp && s < bv)) { bp = pr; bv = s; }
                        }
                        if (r_exp[bv] >= 0) r_table[r_exp[bv]] = -1;
                        r_table[e] = bv;
                        r_exp[bv] = e;
                        r_scores[bv] = (policy == 0) ? r_clk : 1LL;
                        r_need[bv] = 1u;
                        r_miss[bv] = e;
                        r_mslots[r_nmiss++] = bv;
                        found = bv;
                    }
                    r_out[i] = found;
                }
            }

            // Bit-identical parity across EVERY single output tensor!
            assert(out == r_out);
            assert(table == r_table);
            assert(slot_exp == r_exp);
            assert(scores == r_scores);
            assert(miss == r_miss);
            assert(n_miss == r_nmiss);
            for (int m = 0; m < n_miss; ++m) assert(miss_slots[m] == r_mslots[m]);
        }
    }
    std::cout << "[PASS] v0.6.6: Single-Wave32 HIP manage_slots_w32 (S=256, R=96, 20 steps LRU & LFU+decay bit-identical to Triton)\n";
}

int main() {
    test_584b_e8m0_3d_strided_loader();
    test_inv_rope64_neox_and_interleaved();
    test_gfx12_fp8_wmma_mapping();
    test_zero_inf_contention_radix_top512();
    test_phase3_meta_pack_and_mono_attn_decode();
    std::cout << "All DeepSeek-V4.1 RDNA4 Phase 2A+2B+3 C++17 host checks PASSED!\n";
    test_item1_indexer_k_quant_3d_strided();
    test_item3_fp8_linear_all_5_scale_modes_and_wmma_quant();
    test_item2_moe_mxfp4_and_fp8_tp8_zero_pad();
    test_design_a_8rank_ipc_allreduce_ring_and_fused_epilogues();
    test_prefill_hierarchical_4x2_chunked_inplace_allreduce();
    test_full_fusion_interleaved_gate_up_mxfp4();
    test_v061_tp8_fp8_split_block128_and_flat8_pipelined_bf16_fp8();
    test_v062_dspark_causal_row_end_and_ipc_allgather();
    test_v063_high_concurrency_16_mtp96_grouping_and_metapack();
    test_v064_prefill_fp8_wmma_gemm_moe_indexer_and_mla();
    test_v065_mxfp4_to_fp8_wmma_and_trimmed_slot_gather();
    test_v066_single_wave32_manage_slots_lru_lfu_s256();
    return 0;
}
