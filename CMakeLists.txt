cmake_minimum_required(VERSION 3.20)
project(BandQ VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)

set(BANDQ_BASE_FLAGS
    -O3
    -fno-math-errno
    -fno-trapping-math
    -Wall
    -Wextra
)

set(BANDQ_AVX512_ONLY_FLAGS
    -mavx512f
    -mavx512bw
    -mavx512vl
    -mavx512dq
    -mavx512vbmi
    -mavx512vnni
    -mfma
    -mf16c
    -mbmi2
    -mpopcnt
)

add_library(bandq STATIC
    src/pca.cpp
    src/layout.cpp
    src/coarse.cpp
    src/lut.cpp
    src/kernel_avx512.cpp
    src/encoder_avx512.cpp
    src/quantizer.cpp
    src/index.cpp
)
add_library(BandQ::bandq ALIAS bandq)
target_compile_features(bandq PUBLIC cxx_std_20)
target_include_directories(bandq
    PUBLIC  ${PROJECT_SOURCE_DIR}/include
    PRIVATE ${PROJECT_SOURCE_DIR}/src
)
target_compile_options(bandq PRIVATE ${BANDQ_BASE_FLAGS})
# Scope AVX-512 ISA flags strictly to the SIMD kernel translation units so that
# `index.cpp` / `quantizer.cpp` / `layout.cpp` can safely execute runtime CPUID checks
# on any x86-64 CPU without triggering SIGILL in function prologues.
set_source_files_properties(
    src/coarse.cpp
    src/lut.cpp
    src/kernel_avx512.cpp
    src/encoder_avx512.cpp
    PROPERTIES COMPILE_OPTIONS "${BANDQ_AVX512_ONLY_FLAGS}"
)
target_link_libraries(bandq PUBLIC OpenMP::OpenMP_CXX)

option(BANDQ_BUILD_TESTS "Build unit and exactness tests" ON)
option(BANDQ_BUILD_BENCH "Build end-to-end recall and QPS benchmarks" ON)

if(BANDQ_BUILD_TESTS)
    enable_testing()
    add_executable(test_bandq tests/test_index.cpp)
    target_include_directories(test_bandq PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_options(test_bandq PRIVATE ${BANDQ_BASE_FLAGS})
    target_link_libraries(test_bandq PRIVATE bandq)
    add_test(NAME bandq_io COMMAND test_bandq --io)
    add_test(NAME bandq_index COMMAND test_bandq)
    set_tests_properties(bandq_index PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(BANDQ_BUILD_BENCH)
    add_executable(build_index bench/build_index.cpp)
    target_compile_options(build_index PRIVATE ${BANDQ_BASE_FLAGS})
    target_link_libraries(build_index PRIVATE bandq)

    add_executable(bench_e2e bench/bench_e2e.cpp)
    target_compile_options(bench_e2e PRIVATE ${BANDQ_BASE_FLAGS})
    target_link_libraries(bench_e2e PRIVATE bandq)
endif()
