# DeepSeek-V4.1-Flash Native AMD RDNA4 (`gfx1200` / `gfx1201`) Acceleration Stack

Complete Wave32 HIP + Triton acceleration package for running **DeepSeek-V4.1-Flash** at **TP8 on 8× AMD Radeon AI PRO R9700 (`gfx1201`)** organized across **two 4-GPU PCIe switches** (`[0,1,2,3]` + `[4,5,6,7]`, full 8×8 P2P).

---

## 1. Architecture Overview

| Layer / Stage | Decode Path (`B = 1..8`) | Prefill Path (`M > 8`) | Kernel / File |
| :--- | :--- | :--- | :--- |
| **Sparse Indexer K-Cache Insert** *(Item 1)* | Zero-copy 3D strided Wave32 FP8 quant & insert (`fp32` / `ue8m0`, 0 LDS, zero host syncs) | Native HIP or vLLM cache op | `csrc/dsv41_indexer_k_cache_w32.hip` |
| **Sparse Indexer Logits + Top-512** *(Phase 2B/3B)* | 1-launch fused candidate FP8 WMMA + Wave32 Radix Top-512 (`mono_cand_indexer_top512_w32`) / Dense FP8 WMMA (`indexer_dense_paged_wmma_fp8`) | Dense/Candidate FP8 WMMA + Radix Top-512 | `csrc/dsv41_mono_indexer_decode_w32.hip`, `csrc/dsv41_indexer_wmma_gfx12.hip`, `csrc/dsv41_radix_top512_w32.hip` |
| **Metadata / Top-K Packing** *(Phase 3A)* | 1-launch Wave32 Top-K & SWA dense-to-ragged packers (zero host syncs, HIP-graph safe) | Ragged SWA/Top-K builder | `csrc/dsv41_meta_pack_w32.hip`, `mono/dsv41_meta_pack_w32.py` |
| **Unified Sparse MLA Attention** *(Phase 2A/3B)* | Persistent 64-CTA Wave32 Split-KV MonoKernel + 584B E8M0 loader + fused 64-dim Inv-RoPE | Native `gfx12` BF16 WMMA prefill + fused 64-dim Inv-RoPE | `csrc/dsv41_mono_attn_decode_w32.hip`, `csrc/dsv41_unified_mla_prefill_wmma.hip`, `triton_kernels/unified_mla_splitkv_w32.py` |
| **Dense Attention & Shared-Expert Projections** *(Item 3)* | Wave32 skinny block-scaled FP8/MXFP8 GEMV (`M <= 16`, all 5 scale formats, zero preshuffle) | Native `gfx12` FP8 WMMA GEMM (`64×64×128`, 18.4 KB LDS, fused 32-group dynamic activation quant) | `csrc/dsv41_fp8_linear_gfx12.hip` |
| **Routed MoE (`384 experts, top-6`, TP8 `inter_real=288`)** *(Item 2)* | Wave32 fused Stage-1 (Gate+Up+SwiGLU-clamp 10.0, device-side grouping) + Stage-2 (Down+Top-K combine); **skips TP8 padded columns `288..384`** (-25% GDDR6 reads) for both **MXFP4** and **FP8** | Stock vLLM MoE (`M > 32`) + Hierarchical 4+4 IPC All-Reduce | `csrc/dsv41_moe_decode_w32.hip` |
| **TP8 All-Reduce — Decode** *(Design A, `M <= 8`)* | **Fused Persistent 64-CTA 1-Shot IPC Epilogues** inside `wo_b` (`fp8_gemv_ipc_allreduce_w32`) and `MoE Stage-2 + shared_out` (`moe_*_ipc_decode_w32`) — 0 extra launches, 0 RCCL | — | `csrc/dsv41_ipc_allreduce_w32.hip`, `ipc_allreduce.py` |
| **TP8 All-Reduce — Prefill** *(Hierarchical 4+4, `M > 8`)* | — | **Persistent 64-CTA Chunked 2-Level Hierarchical (4+4) Push-Based 2-Shot IPC All-Reduce** (`ipc_allreduce_hier_4x2_bf16_w32`) — **1.75 N total traffic**, **0.25 N cross-switch traffic** (4× lower than flat 2-shot!), 3 hops, in-place | `csrc/dsv41_ipc_allreduce_w32.hip`, `ipc_allreduce.py` |

---

## 2. Two 4-GPU Switch Hierarchical All-Reduce Design (`4 + 4`)

### Physical Topology & Data Flow
```
  Switch 0 (Island 0):  [Rank 0] === [Rank 1] === [Rank 2] === [Rank 3]
                           ||           ||           ||           ||      (Hop 2: 0.25 N/GPU,
                           ||           ||           ||           ||       1:1 paired bridge!)
  Switch 1 (Island 1):  [Rank 4] === [Rank 5] === [Rank 6] === [Rank 7]
```

Each prefill tensor (of arbitrary size `M × 5120`, e.g., `M = 16..16384`) is processed in fixed **`128`-token chunks** (`655,360` BF16 = `1.28 MiB/chunk`, partitioned into four `320 KiB` 16-byte aligned quarters) inside one persistent `64-CTA × 256-thread` kernel:

1. **Hop 1 — Intra-Switch 4-GPU Staggered Reduce-Scatter (`0.75 N` local switch, `0` cross-bridge):**
   - Rank `r` pushes 3 remote quarters (`q = (local_r + 1..3) & 3`) using unit-stride coalesced 16-byte (`uint4`) posted PCIe writes into its switch peers' uncached `RS4[slot][local_r]` buffers (zero self-copy, zero switch incast).
   - Signals `FLAG_RS4` at `__HIP_MEMORY_SCOPE_SYSTEM` (`__ATOMIC_RELEASE`), polls peers (`__ATOMIC_ACQUIRE`), and reduces quarter `local_r` in deterministic intra-island order `0..3` in FP32 → BF16.
   - Immediately writes the island partial to its private `RS4[slot][local_r]` AND pushes it 1:1 across the inter-switch bridge to `bridge_peer`'s `BRIDGE[slot]` buffer.
2. **Hop 2 — Paired Cross-Bridge Reduce (`0.25 N` cross-bridge, 4× lower than flat 8-way):**
   - Signals and polls `FLAG_BRIDGE` with `bridge_peer` (`0↔4`, `1↔5`, `2↔6`, `3↔7`).
   - Reduces `island_0 + island_1` in fixed order (FP32 → BF16 -> **bit-identical on all 8 GPUs**), writes quarter `local_r` directly to `out_bf16` (safe in-place `out == in`), and pushes staggered to the 3 intra-switch peers' `AG4[slot][local_r]`.
3. **Hop 3 — Intra-Switch 4-GPU All-Gather (`0.75 N` local switch, `0` cross-bridge):**
   - Signals and polls `FLAG_AG4`, then copies the 3 remote reduced quarters locally from `AG4[slot][src]` into `out_bf16`.

### Memory Footprint & Ring Safety
- **Single uncached IPC allocation per GPU:** `~16.3 MiB` total (`5.01 MiB` for 1-shot decode + `11.27 MiB` for 4-slot hierarchical 4+4 prefill — `0.05%` of an R9700's 32 GiB VRAM).
- **4-slot ring (`ep & 3`) + device-resident per-CTA epoch counters:** 100% HIP-graph capture safe and mathematically race-free across arbitrary chunk counts and consecutive layers.

---

## 3. vLLM Prefill & Decode Hook Map

All hooks activate automatically on `gfx1200` / `gfx1201` (explicitly excluding CDNA and `gfx1250`):

| Hook Site | File | Decode (`M <= 8`) | Prefill (`M > 8`) |
| :--- | :--- | :--- | :--- |
| `DeepseekV41LLMForCausalLM.process_weights_after_loading()` | `amd/model.py` | Eagerly allocates uncached IPC, verifies 8×8 P2P, runs 1-shot + Hier 4+4 self-tests, and installs `tp_group.all_reduce` hook before warmup/compile/capture | Same (armed once at startup) |
| `tp_group.all_reduce` *(universal hook)* | `amd/rdna4/ipc_allreduce.py` | Standalone 64-CTA 1-shot IPC (in-place) for any un-fused BF16 call | **Chunked Hierarchical 4+4 IPC (in-place)** for `DeepseekV4MoEBase` FFN, BF16 `wo_b`, `VocabParallelEmbedding`, `DSpark`, etc. (non-BF16 / non-contiguous passes through to RCCL) |
| `DeepseekV41ROCMAiterMLAAttention._wo_b_after_wo_a()` → `try_rdna4_fp8_linear()` | `amd/rocm.py`, `amd/rdna4/hip_ops.py` | **Fused 64-CTA `wo_b` FP8 GEMV + 1-shot IPC AR + post-AR bias** | `gfx12` FP8 WMMA GEMM → **Hierarchical 4+4 IPC AR (in-place)** → post-AR bias |
| `DeepseekV4MoE.forward()` → `try_rdna4_fused_moe_ipc_forward()` | `amd/model.py`, `amd/rdna4/rocm_adapter.py` | Router + unreduced FP8 `shared_experts` + Stage-1 + **Fused 64-CTA Stage-2 (`routed + shared_out`) + 1-shot IPC AR** | Falls through to `DeepseekV4MoEBase.forward` → caught by `maybe_all_reduce_tensor_model_parallel` / `tp_group.all_reduce` → **Hierarchical 4+4 IPC AR** |
| `experts.maybe_all_reduce_tensor_model_parallel` | `amd/rdna4/rocm_adapter.py` | Standalone 1-shot IPC AR | **Hierarchical 4+4 IPC AR (in-place)** |

---

## 4. Build & Installation on 8× R9700 (`gfx1201`)

```bash
# 1. Extract into vLLM's DeepSeek-V4.1 model directory
unzip -o amd_rdna4_full_tp8_hier_ar.zip -d /path/to/vllm/vllm/models/deepseek_v41/

# 2. Build the native gfx1201 HIP extension
cd /path/to/vllm/vllm/models/deepseek_v41/amd/rdna4/csrc
PYTORCH_ROCM_ARCH="gfx1201" python3 setup_rdna4.py build_ext --build-lib=..

# 3. Run strict C++17 host verification (0 warnings, all phases + 8-rank Hier 4+4)
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I. host_verify.cpp -o /tmp/host_verify && /tmp/host_verify

# 4. Verify all compiled HIP extension symbols load in your vLLM venv
python3 -c "
from vllm.models.deepseek_v41.amd.rdna4.hip_ops import get_dsv41_hip_extension
ext = get_dsv41_hip_extension()
syms = (
    'unified_mla_prefill_wmma', 'mono_attn_decode_persistent_w32',
    'indexer_k_quant_and_cache_w32', 'mono_cand_indexer_top512_w32',
    'fp8_linear_gfx12', 'moe_mxfp4_decode_w32', 'moe_fp8_decode_w32',
    'ipc_allreduce_bf16_w32', 'fp8_gemv_ipc_allreduce_w32',
    'moe_mxfp4_ipc_decode_w32', 'moe_fp8_ipc_decode_w32',
    'ipc_allreduce_hier_4x2_bf16_w32',
)
print({s: hasattr(ext, s) for s in syms})
assert all(hasattr(ext, s) for s in syms)
"
```

### Checking Your Physical 4+4 Switch Mapping

Run `rocm-smi --showtopo` on the host and inspect the `Weight` / `Hops` matrix:
- If GPUs `0,1,2,3` have low hop distance to each other (Switch 0) and `4,5,6,7` to each other (Switch 1), the default requires **no env var**.
- If PCIe enumeration interleaved the two switches (e.g., `0,2,4,6` on Switch 0 and `1,3,5,7` on Switch 1), set:
  ```bash
  export VLLM_DSV41_RDNA4_SWITCH_ISLANDS="0,2,4,6;1,3,5,7"
  ```
  Paired cross-bridge communication automatically runs between index `i` of Island 0 and index `i` of Island 1 (`0↔1`, `2↔3`, `4↔5`, `6↔7`).

---

## 5. Environment Variables & A/B Tuning Reference

| Environment Variable | Default | Purpose |
| :--- | :---: | :--- |
| `VLLM_DSV41_DISABLE_RDNA4_BACKEND` | `0` | `1` disables the entire RDNA4 package cleanly |
| `VLLM_DSV41_RDNA4_USE_IPC_AR` | `1` | Master toggle for custom HIP IPC all-reduce (`0` reverts all reductions to RCCL) |
| `VLLM_DSV41_RDNA4_USE_PREFILL_IPC_AR` | `1` | Toggles Hierarchical 4+4 prefill IPC all-reduce (`0` keeps 1-shot decode only, RCCL for prefill) |
| `VLLM_DSV41_RDNA4_HOOK_TP_AR` | `1` | Toggles the universal `tp_group.all_reduce` hook (`0` keeps only direct `wo_b`/`MoE` hooks) |
| `VLLM_DSV41_RDNA4_FUSE_AR_EPILOGUE` | `1` | Toggles Design A fused epilogues (`0` runs unfused GEMV/MoE + standalone IPC all-reduce) |
| `VLLM_DSV41_RDNA4_AR_MAX_M` | `8` | Crossover batch size `M` between 1-shot fused decode (`M <= 8`) and Hierarchical 4+4 (`M > 8`; max `16`) |
| `VLLM_DSV41_RDNA4_PREFILL_AR_CHUNK_TOKENS` | `128` | Tokens per chunk in Hierarchical 4+4 (`128` -> `1.28 MiB/chunk`, `16.3 MiB/GPU`; `256` -> `2.56 MiB/chunk`, `27.5 MiB/GPU`) |
| `VLLM_DSV41_RDNA4_PREFILL_AR_MAX_ELEMS` | `67108864` | Upper element cap for prefill IPC AR (`~13,107` tokens at `H=5120`; larger falls back to RCCL) |
| `VLLM_DSV41_RDNA4_SWITCH_ISLANDS` | `0,1,2,3;4,5,6,7` | Physical 4+4 switch grouping (semicolon-separated islands of 4 comma-separated TP ranks) |
| `VLLM_DSV41_RDNA4_AR_SKIP_SELFTEST` | `0` | `1` skips the startup 1-shot + Hierarchical 4+4 numeric probe |
| `VLLM_DSV41_RDNA4_USE_HIP_K_INSERT` | `1` | Item 1: native 3D strided Wave32 FP8 indexer K-cache quantize & insert |
| `VLLM_DSV41_RDNA4_USE_HIP_INDEXER` | `1` | Phase 2B/3B: native `gfx12` FP8 WMMA sparse indexer + Wave32 Radix Top-512 |
| `VLLM_DSV41_RDNA4_USE_MOE` | `1` | Item 2: Wave32 fused MXFP4/FP8 MoE decode (`VLLM_DSV41_RDNA4_MOE_MAX_M=32`) |
| `VLLM_DSV41_RDNA4_CAPTURE_PLAIN_MOE` | `0` | Set to `1` only if a vLLM MoE backend swizzles `w13`/`w2` during `process_weights_after_loading` |
| `VLLM_DSV41_RDNA4_USE_FP8_LINEAR` | `1` | Item 3: native `gfx12` block-scaled FP8/MXFP8 GEMV (`M<=16`) + WMMA GEMM (`M>16`) |
| `VLLM_DSV41_RDNA4_USE_MONO` | `1` | Phase 3A/3B: persistent 64-CTA attention/indexer decode MonoKernels & 1-launch packers |

---

## 6. Recommended Launch Command (TP8 on 8× R9700)

```bash
export VLLM_ROCM_USE_AITER=0
export VLLM_DSV41_RDNA4_SWITCH_ISLANDS="0,1,2,3;4,5,6,7"   # adjust to match rocm-smi --showtopo
export VLLM_DSV41_RDNA4_AR_MAX_M=8
export VLLM_DSV41_RDNA4_PREFILL_AR_CHUNK_TOKENS=128

vllm serve /path/to/DeepSeek-V4.1-Flash   --tensor-parallel-size 8   --attention-backend ROCM_FLASHMLA_SPARSE_DSV41
```

Look for these two startup log lines confirming all 8 ranks armed cleanly:
```text
[RDNA4 IPC AR] Ready: TP=8 rank=0 island=0 local_r=0 bridge=4 (16.29 MiB uncached/GPU; decode 1-shot M<=8, prefill hier 4+4 chunk=128 toks)
[RDNA4 IPC AR] Hooked vLLM tp_group.all_reduce (prefill hier 4+4 + decode 1-shot)
```

If any GPU pair lacks P2P or fails the startup numeric self-test, all 8 ranks reach consensus via `tp_group.cpu_group` and fall back cleanly to RCCL with zero risk of hangs.

---

## 7. Full Fusion With `vllm_expert_cache` (`0.7.1+gfx1201.rdna4.fused`)

When `EXPERT_CACHE_DISABLE=0`, `amd/rdna4/` fuses directly with `TritonSlotCache`:
* `inspect_rdna4_paged_slot_moe()` binds `cache.slots` zero-copy (including transposed OAI Triton `StridedLayout` views via `.transpose(1, 2)`) and verifies TP8 `288/384` zero-padding once on the full backing source tensors outside capture.
* `try_rdna4_fused_moe_ipc_forward()` runs non-poisoning pre-checks, enters `with cache.invocation():`, runs `manage` + `gather_fused4`, and executes Wave32 Stage-1 + persistent 64-CTA Stage-2 (`routed + shared_out`) + 1-shot IPC all-reduce directly from the `S`-slot GPU bank.
* Non-fused single-wave / `token_waves` calls execute via `_try_rdna4_slot_executor()` in `vllm_expert_cache/backends/triton_mxfp4.py`.
* Set `VLLM_DSV41_RDNA4_FUSE_PAGED_MOE=0` to revert paged MoE compute to OAI Triton while keeping all other RDNA4 kernels and 1-shot / Hierarchical 4+4 IPC all-reduce active.
* Set `VLLM_DSV41_RDNA4_MOE_GATE_UP_INTERLEAVED=auto|0|1` to override split vs. interleaved `w13` row layout detection.

---

## Single 8-GPU PCIe Switch & FP8-Only DeepSeek-V4.1 (`0.6.1`)

When all 8× R9700 GPUs sit behind a **single non-blocking PCIe Gen 5 switch**, set (or let `auto` detect via KFD `io_links`):

```bash
export VLLM_DSV41_RDNA4_AR_TOPO=flat8          # auto | flat8 | hier4x2
export VLLM_DSV41_RDNA4_AR_WIRE_DTYPE=fp8      # auto | fp8 (1.88x BW, default on flat8) | bf16 (lossless)
export VLLM_DSV41_RDNA4_AR_MAX_M=8             # M<=8: staggered fused 1-shot; M>8: pipelined flat8
```

* **`flat8` + `fp8` wire:** 2-stage chunk-pipelined 8-way staggered RS8 + AG8 using per-32 OCP FP8 E4M3FN + BF16 ceil-scale (`~0.93 N` effective BF16 PCIe traffic vs `1.75 N` BF16, **bit-identical** across all 8 GPUs, zero extra VRAM).
* **`flat8` + `bf16` wire:** Lossless 2-stage chunk-pipelined BF16 (`1.75 N`, 2 sync hops, 1 BF16 rounding) for exact A/B parity verification.
* **FP8-only TP8 `inter=288` checkpoints:** `DSV41_FP8_SCALE_BLOCK_128_SPLIT_F32` automatically handles stacked `w13` (`[E, 6, K/128]`) and `shared_experts.gate_up_proj` (`[6, K/128]`) Block-128×128 FP8 scale layouts natively in `gfx12` HIP.

---

## DSpark / MTP Speculative Decoding Optimizations (`0.6.2`)

* **`VLLM_DSV41_RDNA4_FP8_WIRE_MIN_M=64`** — Keeps `B = 2..10` DSpark verification steps (`8 < M < 64`) on lossless Flat-8 BF16 while keeping long prefills (`M >= 64`) on 1.88x Block-32 FP8 wire compression.
* **`VLLM_DSV41_RDNA4_USE_IPC_AG=1`** — Accelerates `ParallelLMHead` (`dim=-1`) and `sp_all_gather` (`dim=0`) via zero-VRAM persistent 64-CTA 1-shot staggered IPC all-gather (`VLLM_DSV41_RDNA4_IPC_AG_MAX_ELEMS=4194304`).
* **`VLLM_DSV41_RDNA4_USE_FUSED_MARKOV=1`** — Unlocks `amd/ops/fused_markov.py` on RDNA4 (`gfx1200`/`gfx1201`), replacing 5x sequential Markov `all_gather`/GEMV loops with 6 Triton launches.
* **Causal `next_n > 1` Indexer & Draft Post-Load Safety** — Enforces exact causal `rowEndOf` for 1D & 2D `seq_lens` across all RDNA4 indexer/radix HIP kernels, routes draft `precompute_and_store_context_kv` through Item 3 FP8 linear, and eagerly builds draft descriptors in `DSparkDeepseekV4ForCausalLM.process_weights_after_loading()`.

---

## High-Concurrency (`max_concurrency = 16`) HIP Graph Config (`0.6.3`)

* **With DSpark MTP (`n_spec = 5, next_n = 6`, up to `M = 96` verification tokens):**
  ```json
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":96,"cudagraph_capture_sizes":[6,12,18,24,36,48,60,72,84,96]}'
  ```
  *(If using paged experts at concurrency 16, set `EXPERT_CACHE_SLOTS=96` or `128` to minimize `token_waves` inside captured graphs.)*
* **Without MTP (`next_n = 1`, up to `M = 16` decode tokens):**
  ```json
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1,"max_cudagraph_capture_size":16,"cudagraph_capture_sizes":[1,2,4,8,12,16]}'
  ```
* All 5 RDNA4 static scratch caches (`_MOE_SCRATCH_CACHE`, `_MONO_INDEXER_SCRATCH_CACHE`, `_SPLIT_KV_WORKSPACE_CACHE`, `_TOPK_PACK_BUFFERS`, `fused_markov._buffers`) are eagerly pre-allocated at post-load (~15 MiB/GPU via `VLLM_DSV41_RDNA4_PREALLOC_MAX_TOKENS=96`) and guarded against graph-private pool caching.

---

## Prefill Compute Acceleration (`0.6.4`)

* **`VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA=1`** (`VLLM_DSV41_RDNA4_MOE_WMMA_MIN_M=17`) — Routes FP8-only MoE for `M >= 17` (concurrency-16 MTP `18..96` AND arbitrary prefill `M`) to grouped `gfx12` FP8 WMMA Stage-1 + Stage-2.
* **`VLLM_DSV41_RDNA4_USE_HIP_PREFILL_INDEXER=1`** — Routes causal prefill sparse indexing on all 8 index layers to `dsv41_indexer_prefill_paged_wmma_fp8` + `radix_top512_w32`.
* **`VLLM_DSV41_RDNA4_USE_FP8_GEMM128=1`** (`VLLM_DSV41_RDNA4_FP8_GEMM128_MIN_M=32`) — Runs pre-quantized `128x128x128` 8-accumulator/wave FP8 WMMA with `ds_read_b64` and single per-128 rescaling on `wq_b`, `wo_b`, `wo_a`, `fused_wqa_wkv`, and `shared_experts`.
* **`VLLM_DSV41_RDNA4_USE_WO_A_FP8=1`** — Replaces BF16 `rocm_inv_rope_einsum` on `wo_a` with native `gfx12` FP8 GEMV/WMMA (zero-copy single-group at TP8).
* **Single-pass FP8-NoPE Prefill MLA (`dsv41_unified_mla_prefill_wmma.hip`)** — 1x KV load kept in padded LDS, FP8 WMMA on 448 NoPE `QK^T`, 4 waves/CTA at TP4/TP8, 0% wave idle in `P*V`.

---

## MXFP4 Routed-Expert Acceleration & 288-Column Slot Trimming (`0.6.5`)

* **Grouped MXFP4 -> Bit-Exact OCP FP8 WMMA (`moe_mxfp4_prefill_wmma_gfx12`)** — Automatically accelerates `MOE_FMT_MXFP4` for `M >= 17` (concurrency-16 MTP, `token_waves`, and `expert_waves` prefill chunks) on RDNA4's 383 TFLOPS FP8 WMMA (`VLLM_DSV41_RDNA4_USE_MOE_PREFILL_WMMA=1`).
* **`EXPERT_CACHE_TRIM_ZERO_PAD=1`** — Compacts TP8 padded `384`-column MXFP4 slots down to `288` live columns in VRAM and during UVA misses via `gather_trimmed_mxfp4_slots_w32` (`-25%` slot VRAM & `-25%` PCIe miss bytes), enabling **`EXPERT_CACHE_SLOTS=256`** (`66.7%` residency in `22.4 GiB/GPU`) on 32 GiB R9700s.

---

## `vllm_expert_cache` Production Hardening (`0.6.6`)

* **`EXPERT_CACHE_USE_HIP_MANAGE=1`** — Runs native single-Wave32 HIP `manage_slots_w32` (`S <= 512`, 0 cross-warp barriers, O(1) table lookup, bit-identical LRU/LFU semantics to Triton `manage`).
* **`EXPERT_CACHE_ALLOW_UNREVIEWED_TRITON=0`** — Set to `1` to bypass the `triton_kernels` `3.5.x–3.9.x` allowlist on newer vLLM/ROCm container builds.
* Includes eager post-arm descriptor setup for trimmed `288`-col slots, nested `CudaGraphManager` side-stream capture adoption, non-poisoning `token_waves` warmup validation, true 128-bit `global_load_b128 NT` UVA gathers, pre-arm `torch.cuda.empty_cache()`, and container-safe `libamdhip64` resolution in `draft_residency.py`.

---

## vLLM `v0.35.0` Support (`0.7.0`)

* Dedicated `integration/v0.35.0/` tree rebased cleanly onto stock vLLM `v0.35.0` (`triton_kernels 3.8`, MRV2-only runner, extensible KV cache, split decode/prefill capture sizes).
* `install_vllm.py` auto-detects stock `v0.35.0` via SHA-256 and deploys the matching `v0.35.0` `model.py`, `rocm.py`, `dspark.py`, `ops/fused_markov.py`, `dspark/utils.py`, and `amd/rdna4/` (preserving `integration/v0.34.0/` and `9a6032d` support).
* Under `v0.35.0`'s extensible KV cache (`gpu_memory_utilization` defaults to `1.0`), `arm_target_layers()` runs `torch.cuda.empty_cache()` and allocates `EXPERT_CACHE_SLOTS` before KV sizing.
* Recommended `v0.35.0` compilation config for `max_concurrency = 16`:
  * Without MTP: `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,4,8,12,16]}'`
  * With DSpark MTP (`n_spec = 5`): `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":96,"decode_cudagraph_capture_request_sizes":[1,2,3,4,6,8,10,12,14,16]}'`
