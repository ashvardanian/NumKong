# A C++20 consumer of NumKong's installed targets: the C headers keep its standard, the containers raise it to C++23.
cmake_minimum_required(VERSION 4.3)
project(numkong_cxx20_consumer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
# No unit here uses C++20 modules, and a Clang installed without `clang-scan-deps` would fail under Ninja.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
find_package(numkong CONFIG REQUIRED COMPONENTS header)

add_library(numkong_cxx20_header OBJECT header.cpp)
target_link_libraries(numkong_cxx20_header PRIVATE numkong::header)

add_library(numkong_cxx20_types OBJECT types.cpp)
target_link_libraries(numkong_cxx20_types PRIVATE numkong::types)

# Reaching the containers without `numkong::types` stays at C++20, which their guard rejects.
add_library(numkong_cxx20_rejected OBJECT EXCLUDE_FROM_ALL types.cpp)
target_link_libraries(numkong_cxx20_rejected PRIVATE numkong::abi)
