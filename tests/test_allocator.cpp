#include <gtest/gtest.h>
#include "../include/allocator.h"
#include <stdexcept>
#include <cstdint>

// Validation: Ensure memory is properly aligned for AVX-512 / ARM NEON
TEST(ArenaAllocatorTest, ArchitectureAlignment) {
    ArenaAllocator allocator(1024);
    float* ptr = allocator.allocate(10);
    
    ASSERT_NE(ptr, nullptr);
    
    // 64-byte alignment check
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    EXPECT_EQ(addr % 64, 0) << "CRITICAL: Memory pointer is not 64-byte aligned!";
}

// Validation: Arena boundary protections
TEST(ArenaAllocatorTest, OutOfMemoryThrowsException) {
    ArenaAllocator allocator(128); // 128 bytes total
    
    // Requesting more bytes than the capacity should throw a runtime error
    EXPECT_THROW(allocator.allocate(1024), std::runtime_error);
}

// Validation: Zero-cost deallocation resets offsets correctly
TEST(ArenaAllocatorTest, ResetFreesMemory) {
    ArenaAllocator allocator(128);
    allocator.allocate(16);
    allocator.reset();
    
    // Should succeed without throwing because the offset was cleared
    EXPECT_NO_THROW(allocator.allocate(32)); 
}