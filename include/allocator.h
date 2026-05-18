#pragma once
#include <cstddef>

class ArenaAllocator {
private:
    float* buffer;
    size_t capacity;
    size_t offset;

public:
    ArenaAllocator(size_t size_in_bytes);
    ~ArenaAllocator();

    // Prevent copying
    ArenaAllocator(const ArenaAllocator&) = delete;
    ArenaAllocator& operator=(const ArenaAllocator&) = delete;

    // Returns a pointer to the next free block of memory
    float* allocate(size_t num_floats);
    
    // Resets the offset back to 0 for the next generation step
    void reset();
};