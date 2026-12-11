cmake_minimum_required(VERSION 3.21)
project(dsv41_rdna4_phase2ab_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_ARCHITECTURES "gfx1200;gfx1201" CACHE STRING "AMD RDNA4 target architectures")

find_package(hip REQUIRED)
find_package(Torch REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

add_library(_dsv41_rdna4_hip MODULE
    dsv41_rdna4_bindings.cpp
    dsv41_unified_mla_prefill_wmma.hip
    dsv41_indexer_wmma_gfx12.hip
    dsv41_radix_top512_w32.hip
    dsv41_meta_pack_w32.hip
    dsv41_mono_attn_decode_w32.hip
    dsv41_mono_indexer_decode_w32.hip
    dsv41_indexer_k_cache_w32.hip
    dsv41_fp8_linear_gfx12.hip
    dsv41_moe_decode_w32.hip
    dsv41_ipc_allreduce_w32.hip
    dsv41_moe_prefill_fp8_wmma_gfx12.hip
)

set_target_properties(_dsv41_rdna4_hip PROPERTIES PREFIX "" SUFFIX ".so")

target_compile_options(_dsv41_rdna4_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;--offload-arch=gfx1200;--offload-arch=gfx1201;-mwavefrontsize64=0;-funsafe-math-optimizations;-fno-math-errno;-fno-trapping-math;-ffp-contract=fast>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-DTORCH_EXTENSION_NAME=_dsv41_rdna4_hip>
)

target_include_directories(_dsv41_rdna4_hip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORCH_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

target_link_libraries(_dsv41_rdna4_hip PRIVATE ${TORCH_LIBRARIES} hip::device)
