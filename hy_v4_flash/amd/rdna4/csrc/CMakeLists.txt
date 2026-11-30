cmake_minimum_required(VERSION 3.21)
project(hy4_rdna4_complete_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_ARCHITECTURES "gfx1200;gfx1201" CACHE STRING "AMD RDNA4 target architectures")

find_package(hip REQUIRED)
find_package(Torch REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

add_library(_hy4_rdna4_hip MODULE
    hy4_rdna4_bindings.cpp
    hy4_mla_bf16_wmma.hip
    hy4_indexpool_ops_w32.hip
    hy4_indexpool_wmma_gfx12.hip
    hy4_mono_latent_moe_w32.hip
    hy4_mla_fp8_wmma.hip
    hy4_mono_latent_moe_fp8_w32.hip
    hy4_fp8_skinny_gemv_w32.hip
)

set_target_properties(_hy4_rdna4_hip PROPERTIES PREFIX "" SUFFIX ".so")

target_compile_options(_hy4_rdna4_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;--offload-arch=gfx1200;--offload-arch=gfx1201;-mwavefrontsize64=0;-ffast-math>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-DTORCH_EXTENSION_NAME=_hy4_rdna4_hip>
)

target_include_directories(_hy4_rdna4_hip PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORCH_INCLUDE_DIRS}
    ${Python3_INCLUDE_DIRS}
)

target_link_libraries(_hy4_rdna4_hip PRIVATE ${TORCH_LIBRARIES} hip::device)
