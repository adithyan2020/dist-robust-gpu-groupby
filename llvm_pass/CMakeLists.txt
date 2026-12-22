cmake_minimum_required(VERSION 3.20)
project(GroupByKernelAnalysisPass LANGUAGES CXX)

find_package(LLVM REQUIRED CONFIG)
include_directories(${LLVM_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})
set(CMAKE_CXX_STANDARD 17)

add_library(GroupByKernelAnalysisPass MODULE GroupByKernelAnalysisPass.cpp)
set_target_properties(GroupByKernelAnalysisPass PROPERTIES COMPILE_FLAGS "-fno-rtti")
