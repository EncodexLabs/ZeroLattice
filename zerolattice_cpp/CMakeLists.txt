cmake_minimum_required(VERSION 3.24)
project(zerolattice_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120a)

find_package(CUDAToolkit REQUIRED)

# Strictly sm_120a (NO datacenter tcgen05/TMEM) and IEEE-exact FP32 GDP recurrence (fast-math flag forbidden!)
set(ZL_CUDA_FLAGS
    -O3
    --expt-relaxed-constexpr
    -diag-suppress=177
    -arch=sm_120a
)

set(ZL_CXX_FLAGS
    -O3
    -march=native
    -flto=auto
    -Wall
    -Wextra
    -Wno-unused-parameter
)

add_library(zerolattice_core STATIC
    src/telemetry.cpp
    src/zlbin_loader.cpp
    src/zl_runtime_helpers.cpp
)
target_include_directories(zerolattice_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(zerolattice_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${ZL_CUDA_FLAGS}>
)
target_link_libraries(zerolattice_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublasLt
    CUDA::nvml
    pthread
)

add_library(zerolattice_kernels STATIC
    src/prefill_workspace.cpp
    kernels/zl_decode_dense.cu
    kernels/zl_lm_shortlist.cu
    kernels/zl_decode_moe.cu
    kernels/zl_gdp_dsa_zl2.cu
    kernels/zl_spec_verify.cu
    kernels/zl_mtp_1bit.cu
    kernels/zl_prefill.cu
)
target_include_directories(zerolattice_kernels PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(zerolattice_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:CUDA>:${ZL_CUDA_FLAGS}>
)
target_link_libraries(zerolattice_kernels PUBLIC
    zerolattice_core
)

add_executable(zerolattice_test
    tests/test_foundation.cpp
)
target_compile_options(zerolattice_test PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_test PRIVATE
    zerolattice_core
)
target_link_options(zerolattice_test PRIVATE -flto=auto)

add_executable(zerolattice_test_kernels
    tests/test_kernels.cpp
)
target_compile_options(zerolattice_test_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_test_kernels PRIVATE
    zerolattice_kernels
)
target_link_options(zerolattice_test_kernels PRIVATE -flto=auto)

add_library(zerolattice_runtime STATIC
    src/pools.cpp
    src/tier3_slab_store.cpp
    src/suffix_sam.cpp
    src/grammar.cpp
    src/engine.cpp
    src/speculative.cpp
    src/scheduler.cpp
)
target_include_directories(zerolattice_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_compile_options(zerolattice_runtime PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_runtime PUBLIC
    zerolattice_kernels
    xxhash
    blake3
    uring
    lmdb
)

add_executable(zerolattice_test_engine
    tests/test_engine.cpp
)
target_compile_options(zerolattice_test_engine PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_test_engine PRIVATE
    zerolattice_runtime
)
target_link_options(zerolattice_test_engine PRIVATE -flto=auto)

add_executable(zerolattice_server
    src/server_main.cpp
)
target_compile_options(zerolattice_server PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_server PRIVATE
    zerolattice_runtime
)
target_link_options(zerolattice_server PRIVATE -flto=auto)

add_executable(zerolattice_profile
    tools/m09_profile_driver.cpp
)
target_compile_options(zerolattice_profile PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_profile PRIVATE
    zerolattice_runtime
)
target_link_options(zerolattice_profile PRIVATE -flto=auto)

add_executable(zerolattice_test_tier3
    tests/test_tier3.cpp
)
target_compile_options(zerolattice_test_tier3 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_test_tier3 PRIVATE
    zerolattice_runtime
)
target_link_options(zerolattice_test_tier3 PRIVATE -flto=auto)

add_executable(zerolattice_test_w3_w4
    tests/test_w3_w4.cpp
)
target_compile_options(zerolattice_test_w3_w4 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${ZL_CXX_FLAGS}>
)
target_link_libraries(zerolattice_test_w3_w4 PRIVATE
    zerolattice_runtime
)
target_link_options(zerolattice_test_w3_w4 PRIVATE -flto=auto)
