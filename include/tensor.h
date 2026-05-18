#pragma once
#include <cstdint>

// A lightweight, non-owning tensor struct. 
// The actual memory will be managed by our Arena Allocator.
struct Tensor {
    float* data;
    int ndim;
    int shape[4]; // Max 4 dimensions (Batch, Heads, SeqLen, EmbedDim)
    
    // Helper to calculate total elements
    int size() const {
        int s = 1;
        for (int i = 0; i < ndim; i++) {
            s *= shape[i];
        }
        return s;
    }
};