cmake_minimum_required(VERSION 3.14)
project(CustomLLMEngine CXX)

# Enforce C++17
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Maximum optimization for inference
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

# --- HARDWARE ACCELERATION CHECK ---
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    # Apple Silicon (M1/M2/M3/M4) 
    message(STATUS "Apple Silicon detected. Utilizing ARM NEON intrinsics.")
    # NEON is enabled by default on Apple ARM64, but we can tune for the CPU
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mcpu=apple-m1 -ffast-math")
else()
    # x86_64 Architecture (Intel/AMD)
    message(STATUS "x86_64 architecture detected. Enabling AVX-512 & FMA.")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mavx512dq -mfma")
endif()

# --- MACOS OPENMP FIX ---
if(APPLE)
    # Explicitly tell CMake where Homebrew installed libomp
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "/opt/homebrew/opt/libomp/lib/libomp.dylib")
endif()

# Find and link OpenMP for multithreading
find_package(OpenMP REQUIRED)

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Main executable
add_executable(llm_engine 
    src/main.cpp 
    src/allocator.cpp
    src/math_utils.cpp
    src/layers.cpp
    src/attention.cpp
    src/model.cpp
)

# Link OpenMP to the executable
target_link_libraries(llm_engine PRIVATE OpenMP::OpenMP_CXX)

# --- GOOGLE TEST SETUP ---
# Fetch GTest directly from GitHub
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG release-1.12.1
)
# Prevent GTest from overriding parent compiler settings on some OSs
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Enable testing for the repository
enable_testing()

# Create the test executable
add_executable(engine_tests
    tests/test_allocator.cpp
    src/allocator.cpp
    src/math_utils.cpp
)

# Link OpenMP and GTest to the test runner
target_link_libraries(engine_tests PRIVATE OpenMP::OpenMP_CXX gtest_main)

# Expose tests to CMake's CTest runner
include(GoogleTest)
gtest_discover_tests(engine_tests)