"""One-command ROCm PyTorch extension builder for `_dsv41_rdna4_hip` (gfx1200/gfx1201)."""
import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

CSRC = Path(__file__).resolve().parent
SOURCES = [
    "dsv41_rdna4_bindings.cpp",
    "dsv41_unified_mla_prefill_wmma.hip",
    "dsv41_indexer_wmma_gfx12.hip",
    "dsv41_radix_top512_w32.hip",
    "dsv41_meta_pack_w32.hip",
    "dsv41_mono_attn_decode_w32.hip",
    "dsv41_mono_indexer_decode_w32.hip",
    "dsv41_indexer_k_cache_w32.hip",
    "dsv41_fp8_linear_gfx12.hip",
    "dsv41_moe_decode_w32.hip",
    "dsv41_ipc_allreduce_w32.hip",
    "dsv41_moe_prefill_fp8_wmma_gfx12.hip",
]

archs = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1200;gfx1201").split(";")
hip_flags = [
    "-O3",
    "-funsafe-math-optimizations",
    "-fno-math-errno",
    "-fno-trapping-math",
    "-ffp-contract=fast",
] + [
    f"--offload-arch={a.strip()}" for a in archs if a.strip()
]

setup(
    name="_dsv41_rdna4_hip",
    ext_modules=[
        CUDAExtension(
            name="_dsv41_rdna4_hip",
            sources=[str(CSRC / s) for s in SOURCES],
            include_dirs=[str(CSRC)],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": hip_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
