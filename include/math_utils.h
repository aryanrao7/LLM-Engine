#pragma once

// Computes y = W * x
// W is shape (n, d), x is shape (d,), y is shape (n,)
// n = out_features, d = in_features
void matmul(float* out, const float* x, const float* w, int n, int d);

// RMSNorm (Root Mean Square Normalization)
// Used in modern architectures like Llama 2 to stabilize training/inference
void rmsnorm(float* out, float* x, float* weight, int size);