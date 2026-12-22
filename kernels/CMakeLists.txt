cmake_minimum_required(VERSION 3.20)
project(dist_robust_gpu_groupby LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")

add_library(cpu_oracle SHARED cpu_oracle/cpu_oracle.cpp)
target_include_directories(cpu_oracle PUBLIC include)
target_compile_options(cpu_oracle PRIVATE -O3 -Wall -Wextra)

add_executable(oracle_selftest cpu_oracle/oracle_selftest.cpp cpu_oracle/cpu_oracle.cpp)
target_include_directories(oracle_selftest PRIVATE include)
target_compile_options(oracle_selftest PRIVATE -O3 -Wall -Wextra)

add_library(groupby_cuda_kernels STATIC
    src/global_hash_groupby.cu
    src/warp_agg_hash_groupby.cu
    src/shared_privatized_groupby.cu
    src/warp_sort_reduce_groupby.cu
    src/heavy_hitter_hybrid_groupby.cu
    src/partitioned_radix_groupby.cu
)
target_include_directories(groupby_cuda_kernels PUBLIC include)
target_compile_options(groupby_cuda_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo -Xptxas=-v>
)
