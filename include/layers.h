#pragma once
#include "tensor.h"

// 1. Embedding Layer: Fetches the vector for a given token ID
void embedding_forward(float* out, const int token_id, const float* weight, int hidden_dim);

// 2. SiLU Activation: Used inside the SwiGLU Feed-Forward Network
void silu_forward(float* out, const float* x, int size);

// 3. RoPE: Applies rotary positional encoding to Query and Key vectors
void rope_forward(float* q, float* k, int pos, int head_dim, int num_heads);