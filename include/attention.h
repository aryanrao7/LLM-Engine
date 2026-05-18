#pragma once
#include "tensor.h"

struct AttentionWeights {
    float* wq; // Query weights [hidden_dim, hidden_dim]
    float* wk; // Key weights   [hidden_dim, hidden_dim]
    float* wv; // Value weights [hidden_dim, hidden_dim]
    float* wo; // Output weights [hidden_dim, hidden_dim]
};

// Computes the attention step for a single token at a given position 'pos'
void attention_forward(
    float* out,             // Output buffer [hidden_dim]
    float* x,               // Input hidden states [hidden_dim]
    int pos,                // Current token position in the sequence
    int seq_len,            // Maximum sequence length allowed
    int hidden_dim,
    int num_heads,
    const AttentionWeights& weights,
    float* key_cache,       // Persistent Key Cache buffer [seq_len, hidden_dim]
    float* value_cache,     // Persistent Value Cache buffer [seq_len, hidden_dim]
    float* scratch          // Temporary buffer provided by our Arena Allocator
);