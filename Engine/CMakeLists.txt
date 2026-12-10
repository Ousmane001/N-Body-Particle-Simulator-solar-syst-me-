# CMake configuration for the CPU and CUDA variants.
cmake_minimum_required(VERSION 3.21)
project(nbody_gpu VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")

add_library(nbody_common
    src/common/state.cpp
    src/common/diagnostics.cpp
    src/common/initial_conditions.cpp
    src/common/benchmark.cpp)
target_include_directories(nbody_common PUBLIC include)
target_compile_features(nbody_common PUBLIC cxx_std_17)
set_target_properties(nbody_common PROPERTIES CXX_EXTENSIONS OFF)

add_library(nbody_simulation
    src/common/live.cpp
    src/common/simulation.cpp)
target_link_libraries(nbody_simulation PUBLIC nbody_common)
set_target_properties(nbody_simulation PROPERTIES CXX_EXTENSIONS OFF)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(nbody_common PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_compile_options(nbody_simulation PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()
add_executable(nbody_cpu src/main.cpp src/cpu/separate_arrays.cpp)
target_link_libraries(nbody_cpu PRIVATE nbody_simulation)
add_executable(nbody_cpu_naive src/cpu/naive.cpp)
target_link_libraries(nbody_cpu_naive PRIVATE nbody_common)
find_package(Threads REQUIRED)
add_executable(nbody_cpu_pairwise src/main.cpp src/cpu/pairwise.cpp)
target_compile_definitions(nbody_cpu_pairwise PRIVATE NBODY_CPU_PAIRWISE)
target_link_libraries(nbody_cpu_pairwise PRIVATE nbody_simulation Threads::Threads)

find_package(OpenMP)
add_executable(nbody_cpu_openmp src/main.cpp src/cpu/openmp.cpp)
target_compile_definitions(nbody_cpu_openmp PRIVATE NBODY_CPU_OPENMP)
target_link_libraries(nbody_cpu_openmp PRIVATE nbody_simulation)
if(OpenMP_CXX_FOUND)
    target_link_libraries(nbody_cpu_openmp PRIVATE OpenMP::OpenMP_CXX)
else()
    message(WARNING
        "OpenMP not found — nbody_cpu_openmp will run single-threaded.\n"
        "  GCC/Linux:   sudo apt install libomp-dev   (or equivalent)\n"
        "  Clang/macOS: brew install libomp\n"
        "  macOS hint:  re-run cmake with:\n"
        "    -DOpenMP_CXX_FLAGS='-Xpreprocessor -fopenmp'\n"
        "    -DOpenMP_CXX_LIB_NAMES=omp\n"
        "    -DOpenMP_omp_LIBRARY=$(brew --prefix libomp)/lib/libomp.dylib")
    # Without -fopenmp the compiler may warn about unknown #pragma omp directives.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(nbody_cpu_openmp PRIVATE -Wno-unknown-pragmas)
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(nbody_cpu PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_compile_options(nbody_cpu_naive PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_compile_options(nbody_cpu_pairwise PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    target_compile_options(nbody_cpu_openmp PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()

include(CheckLanguage)
# A previous configure may have run before CUDA was installed.
if(CMAKE_CUDA_COMPILER MATCHES "NOTFOUND$")
    unset(CMAKE_CUDA_COMPILER CACHE)
endif()
check_language(CUDA)
set(cuda_force_variants separate_arrays coalesced_tiled tiled_configurable
    block_reduction pairwise pairwise_tiled warp_shuffle)
set(cuda_standalone_variants naive tiled_resident barnes_hut)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED YES)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    foreach(variant IN LISTS cuda_force_variants)
        set(target "nbody_gpu_${variant}")
        string(REPLACE "_" "-" algo "${variant}")
        # This main is used for CUDA variants that only calculate forces.
        add_library("${target}_runner" STATIC src/main.cpp)
        target_compile_definitions("${target}_runner" PRIVATE "NBODY_GPU_FORCE_VARIANT=\"gpu-${algo}\"")
        if(variant STREQUAL "pairwise_tiled")
            target_compile_definitions("${target}_runner" PRIVATE NBODY_GPU_TILE_SIZE=pairwise_default_tile_size)
        elseif(variant STREQUAL "tiled_configurable" OR variant STREQUAL "block_reduction")
            target_compile_definitions("${target}_runner" PRIVATE NBODY_GPU_TILE_SIZE=configurable_default_tile_size)
        endif()
        target_link_libraries("${target}_runner" PUBLIC nbody_simulation)
        add_executable("${target}" "src/gpu/${variant}.cu")
        target_link_libraries("${target}" PRIVATE "${target}_runner")
    endforeach()

    foreach(variant IN LISTS cuda_standalone_variants)
        add_executable("nbody_gpu_${variant}" "src/gpu/${variant}.cu")
        target_link_libraries("nbody_gpu_${variant}" PRIVATE nbody_common)
    endforeach()
else()
    foreach(variant IN LISTS cuda_force_variants cuda_standalone_variants)
        add_custom_target("nbody_gpu_${variant}"
            COMMAND "${CMAKE_COMMAND}" -E echo "CUDA compiler not found. Install the NVIDIA CUDA Toolkit to build this GPU variant."
            COMMAND "${CMAKE_COMMAND}" -E false
            VERBATIM)
    endforeach()
endif()
