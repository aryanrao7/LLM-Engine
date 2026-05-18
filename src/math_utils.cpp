#include "math_utils.h"
#include <cmath>
#include <omp.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

void matmul(float* out, const float* x, const float* w, int n, int d) {
    // OpenMP: Distribute the 'n' output features across available CPU cores
    #pragma omp parallel for
    for (int i = 0; i < n; i++) {
        float val = 0.0f;
        int j = 0;

#if defined(__AVX512F__)
        // AVX-512: Process 16 floats (512 bits) at a time
        __m512 sum = _mm512_setzero_ps();
        for (; j <= d - 16; j += 16) {
            __m512 w_vec = _mm512_loadu_ps(&w[i * d + j]);
            __m512 x_vec = _mm512_loadu_ps(&x[j]);
            sum = _mm512_fmadd_ps(w_vec, x_vec, sum); // Fused Multiply-Add
        }
        // Horizontal add to reduce the 16-element vector to a single scalar
        val += _mm512_reduce_add_ps(sum);
        
#elif defined(__ARM_NEON)
        // ARM NEON (Apple Silicon): Process 4 floats (128 bits) at a time
        float32x4_t sum = vdupq_n_f32(0.0f);
        for (; j <= d - 4; j += 4) {
            float32x4_t w_vec = vld1q_f32(&w[i * d + j]);
            float32x4_t x_vec = vld1q_f32(&x[j]);
            sum = vmlaq_f32(sum, w_vec, x_vec);
        }
        // Horizontal add
        val += vaddvq_f32(sum);
#endif

        // Fallback for remaining elements (or if no SIMD is available)
        for (; j < d; j++) {
            val += w[i * d + j] * x[j];
        }
        
        out[i] = val;
    }
}

void rmsnorm(float* out, float* x, float* weight, int size) {
    // 1. Calculate sum of squares
    float ss = 0.0f;
    for (int j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    
    // 2. Calculate mean and add epsilon for numerical stability
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    
    // 3. Normalize and scale by learned weights
    for (int j = 0; j < size; j++) {
        out[j] = weight[j] * (ss * x[j]);
    }
}