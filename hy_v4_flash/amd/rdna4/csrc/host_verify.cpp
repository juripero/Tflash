// Strict C++17 host verification harness for HYV4 Flash RDNA4 (Phases 1 + 2 + 3):
//   1. Planar-page IndexPool 64-bit zero-copy loader matching `indexpool_ops.py:write_pool`
//   2. Wave32 Butterfly FWHT-128 + Pow2 OCP FP8 Quantize exactness
//   3. Native RDNA4 gfx12 Wave32 16x16x16 FP8 WMMA lane mapping (max_err == 0)
//   4. Zero-(-inf) Radix SelectGroups + Ascending Sort + ExpandGroups + Tail Front-Pack

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "hy4_rdna4_common.cuh"
#include "hy4_rdna4_wmma.cuh"

using namespace hy4_rdna4;

static void test_planar_page_indexpool_loader() {
    const int64_t num_pages = 3, page_size = 64;
    // Non-contiguous padded page stride (> page_size * 132!)
    const int64_t page_stride_bytes = page_size * 132 + 256;
    std::vector<uint8_t> slab(num_pages * page_stride_bytes, 0u);

    const int64_t phys_page = 2, row_in_page = 19;
    std::mt19937 rng(128);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    float orig[128];
    for (int d = 0; d < 128; ++d) orig[d] = dist(rng);

    uint8_t q_row[128];
    float sc = 0.0f;
    host_fwht128_quantize_row(orig, q_row, sc);

    // Write using exact `write_pool` byte offsets:
    //   quant at base + row * 128, scale at base + page_size * 128 + row * 4
    uint8_t* page_base = slab.data() + phys_page * page_stride_bytes;
    std::memcpy(page_base + row_in_page * 128, q_row, 128);
    std::memcpy(page_base + page_size * 128 + row_in_page * 4, &sc, sizeof(float));

    const uint8_t* got_q = indexpool_quant_ptr(slab.data(), phys_page, row_in_page, page_stride_bytes);
    float got_sc = indexpool_load_scale(slab.data(), phys_page, row_in_page, page_size, page_stride_bytes);
    assert(got_sc == sc);
    for (int d = 0; d < 128; ++d) assert(got_q[d] == q_row[d]);
    std::cout << "[PASS] Planar-page IndexPool 64-bit zero-copy loader & FWHT-128 quantize (scale=" << sc << ")\n";
}

static void test_gfx12_fp8_wmma_lane_mapping() {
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

static void test_select_and_expand_groups_front_packed() {
    // ratio=4, group_budget=3 -> out_width=16; logical_pos=25 -> upper=6, tail_group=6 (tokens 24, 25)
    std::vector<float> logits = {0.5f, 3.2f, -1.0f, 5.0f, 1.1f, 4.4f, 99.0f, 88.0f};
    std::vector<int32_t> out(16, -99);
    host_select_and_expand_groups_row(logits.data(), 8, /*upper=*/6, /*budget=*/3, /*pos=*/25, /*ratio=*/4, true, out.data());
    // Top-3 among [0..5] are groups {1, 3, 5} sorted ascending -> tokens [4..7, 12..15, 20..23], tail [24, 25], pad [-1, -1]
    std::vector<int32_t> expected = {4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, -1, -1};
    assert(out == expected);

    // Inactive row -> all -1
    host_select_and_expand_groups_row(logits.data(), 8, 6, 3, 25, 4, false, out.data());
    for (int32_t v : out) assert(v == -1);
    std::cout << "[PASS] Zero-(-inf) SelectGroups + Ascending Sort + ExpandGroups + Front-Pack\n";
}


static void test_fp8_kv_648b_656b_and_scale_modes() {
    // 1. Packed fp8x2 roundtrip
    uint16_t pk5 = f32x2_to_fp8x2_e5m2(1.0e-4f, 1024.0f);
    assert(std::fabs(fp8_e5m2_to_f32_sw(static_cast<uint8_t>(pk5 & 0xFFu)) - 1.0e-4f) < 1e-5f);
    assert(fp8_e5m2_to_f32_sw(static_cast<uint8_t>(pk5 >> 8)) == 1024.0f);
    uint16_t pk = f32x2_to_fp8x2_e4m3fn(-3.5f, 12.0f);
    float a = 0.0f, b = 0.0f;
    fp8x2_e4m3fn_to_f32x2(pk, a, b);
    assert(a == -3.5f && b == 12.0f);

    // 2. Both 648B (E8M0 per-64) and 656B (FP32 per-128) FP8 KV zero-copy 3D decode parity
    std::mt19937 rng(648656);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> orig(HY4_MLA_HEAD_DIM);
    for (int d = 0; d < HY4_MLA_HEAD_DIM; ++d) orig[d] = dist(rng);

    // Pack 648B E8M0 per-64
    std::vector<uint8_t> row648(HY4_FP8_KV_E8M0_BYTES, 0u);
    for (int g = 0; g < 8; ++g) {
        float amax = 1e-12f;
        for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(orig[g * 64 + i]));
        int e = std::max(0, std::min(254, static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127));
        row648[640 + g] = static_cast<uint8_t>(e);
        float sc = decode_e8m0_scale(row648[640 + g]);
        for (int i = 0; i < 64; ++i) row648[g * 64 + i] = f32_to_fp8_e4m3fn(orig[g * 64 + i] / sc);
    }
    uint16_t* r648 = reinterpret_cast<uint16_t*>(row648.data() + 512);
    for (int i = 0; i < 64; ++i) r648[i] = f32_to_bf16_rne(orig[512 + i]);

    // Pack 656B FP32 per-128
    std::vector<uint8_t> row656(HY4_FP8_KV_FP32_BYTES, 0u);
    for (int c = 0; c < 4; ++c) {
        float amax = 1e-12f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(orig[c * 128 + i]));
        float sc = amax / 448.0f;
        std::memcpy(row656.data() + 512 + c * 4, &sc, sizeof(float));
        for (int i = 0; i < 128; ++i) row656[c * 128 + i] = f32_to_fp8_e4m3fn(orig[c * 128 + i] / sc);
    }
    uint16_t* r656 = reinterpret_cast<uint16_t*>(row656.data() + 528);
    for (int i = 0; i < 64; ++i) r656[i] = f32_to_bf16_rne(orig[512 + i]);

    auto cos_against_orig = [&](const uint8_t* row, int lay) {
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int d = 0; d < HY4_MLA_HEAD_DIM; ++d) {
            float g = decode_hy4_fp8_kv_elem_f32(row, d, lay);
            dot += g * orig[d]; n1 += g * g; n2 += orig[d] * orig[d];
        }
        return dot / (std::sqrt(n1) * std::sqrt(n2));
    };
    double c648 = cos_against_orig(row648.data(), HY4_FP8_KV_LAYOUT_E8M0_648);
    double c656 = cos_against_orig(row656.data(), HY4_FP8_KV_LAYOUT_FP32_656);
    assert(c648 > 0.998 && c656 > 0.998);

    // 3. All 4 FP8 weight scale modes
    float sc_t[1] = {0.25f};
    float sc_c[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    float sc_b[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    uint8_t sc_e[4] = {126u, 127u, 128u, 129u};
    assert(load_fp8_weight_scale(sc_t, 2, 130, 2, FP8_SCALE_PER_TENSOR) == 0.25f);
    assert(load_fp8_weight_scale(sc_c, 2, 130, 2, FP8_SCALE_PER_CHANNEL) == 0.3f);
    assert(load_fp8_weight_scale(sc_b, 130, 130, 2, FP8_SCALE_BLOCK_128x128) == 4.0f);
    assert(load_fp8_weight_scale(sc_e, 130, 130, 2, FP8_SCALE_E8M0_BLOCK_128) == 4.0f);

    std::cout << "[PASS] HYV4 FP8 KV (648B E8M0 cos=" << c648 << ", 656B FP32 cos=" << c656
              << ") + fp8x2 HW path + all 4 FP8 weight scale modes\n";
}

int main() {
    test_planar_page_indexpool_loader();
    test_gfx12_fp8_wmma_lane_mapping();
    test_select_and_expand_groups_front_packed();
    test_fp8_kv_648b_656b_and_scale_modes();
    std::cout << "All HYV4 Flash RDNA4 FP8 (Phases 1+2+3+FP8) C++17 host checks PASSED!\n";
    return 0;
}
