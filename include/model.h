#pragma once
#include "attention.h"

struct FeedForwardWeights {
    float* w1; // Gate projection [hidden_dim, intermediate_dim]
    float* w2; // Down projection  [intermediate_dim, hidden_dim]
    float* w3; // Up projection    [hidden_dim, intermediate_dim]
};

struct TransformerBlockWeights {
    float* rms_att_weight; // RMSNorm weights before Attention [hidden_dim]
    float* rms_ffn_weight; // RMSNorm weights before FFN [hidden_dim]
    AttentionWeights att;
    FeedForwardWeights ffn;
};

// Executes a full forward pass through one Transformer layer block
void transformer_block_forward(
    float* out,                       // Output hidden states [hidden_dim]
    float* x,                         // Input hidden states [hidden_dim]
    int pos,
    int seq_len,
    int hidden_dim,
    int num_heads,
    int intermediate_dim,
    const TransformerBlockWeights& weights,
    float* key_cache,
    float* value_cache,
    float* scratch                    // Temporary workspace memory
);