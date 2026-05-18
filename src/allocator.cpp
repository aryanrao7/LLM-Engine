#include "allocator.h"
#include <cstdlib>
#include <stdexcept>
#include <iostream>

ArenaAllocator::ArenaAllocator(size_t size_in_bytes) : capacity(size_in_bytes), offset(0) {
    // 64-byte alignment is optimal for AVX-512, ARM NEON, and general CPU cache lines
    size_t alignment = 64; 
    
    // Ensure total size is a multiple of the alignment (required by C++17 std::aligned_alloc)
    size_t alloc_size = (size_in_bytes + alignment - 1) & ~(alignment - 1);
    
    buffer = static_cast<float*>(std::aligned_alloc(alignment, alloc_size));

    if (!buffer) {
        throw std::runtime_error("ArenaAllocator: Failed to allocate memory. Check system RAM.");
    }
    
    std::cout << "[Memory] Allocated Arena: " << alloc_size / (1024 * 1024) << " MB\n";
}

ArenaAllocator::~ArenaAllocator() {
    if (buffer) {
        std::free(buffer);
    }
}

float* ArenaAllocator::allocate(size_t num_floats) {
    size_t bytes_needed = num_floats * sizeof(float);
    
    // Pad the requested size to ensure the NEXT allocation remains 64-byte aligned
    size_t alignment = 64;
    size_t aligned_bytes = (bytes_needed + alignment - 1) & ~(alignment - 1);

    if (offset + aligned_bytes > capacity) {
        throw std::runtime_error("ArenaAllocator: Out of memory! Increase arena capacity.");
    }

    // Hand out the pointer and bump the offset
    float* ptr = reinterpret_cast<float*>(reinterpret_cast<char*>(buffer) + offset);
    offset += aligned_bytes;
    
    return ptr;
}

void ArenaAllocator::reset() {
    // Zero-cost memory deallocation for the entire generation step
    offset = 0; 
}