#include "attention.h"
#include "math_utils.h"
#include "layers.h"
#include <cmath>
#include <omp.h>

void attention_forward(
    float* out, float* x, int pos, int seq_len,
    int hidden_dim, int num_heads, const AttentionWeights& weights,
    float* key_cache, float* value_cache, float* scratch
) {
    int head_dim = hidden_dim / num_heads;
    float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // Allocate partitions within our temporary scratch space
    float* q = scratch;
    float* k = scratch + hidden_dim;
    float* v = scratch + 2 * hidden_dim;
    float* att_scores = scratch + 3 * hidden_dim; // Buffer size: [num_heads * seq_len]

    // 1. Project input hidden state x into Q, K, V vectors
    matmul(q, x, weights.wq, hidden_dim, hidden_dim);
    matmul(k, x, weights.wk, hidden_dim, hidden_dim);
    matmul(v, x, weights.wv, hidden_dim, hidden_dim);

    // 2. Apply Rotary Positional Embeddings (RoPE) to Q and K
    rope_forward(q, k, pos, head_dim, num_heads);

    // 3. Cache current K and V vectors into our persistent KV Cache
    float* k_cache_row = key_cache + pos * hidden_dim;
    float* v_cache_row = value_cache + pos * hidden_dim;
    for (int i = 0; i < hidden_dim; i++) {
        k_cache_row[i] = k[i];
        v_cache_row[i] = v[i];
    }

    // 4. Multi-Head Attention Calculation Loop
    #pragma omp parallel for
    for (int h = 0; h < num_heads; h++) {
        float* head_q = q + h * head_dim;
        float* head_scores = att_scores + h * seq_len;

        // Step A: Calculate attention scores for all tokens up to current 'pos'
        for (int t = 0; t <= pos; t++) {
            float* head_k = key_cache + t * hidden_dim + h * head_dim;
            float score = 0.0f;
            for (int i = 0; i < head_dim; i++) {
                score += head_q[i] * head_k[i];
            }
            head_scores[t] = score * scale;
        }

        // Step B: Softmax over the scores of historical tokens [0 ... pos]
        float max_val = head_scores[0];
        for (int t = 1; t <= pos; t++) {
            if (head_scores[t] > max_val) max_val = head_scores[t];
        }

        float sum_exp = 0.0f;
        for (int t = 0; t <= pos; t++) {
            head_scores[t] = expf(head_scores[t] - max_val);
            sum_exp += head_scores[t];
        }
        for (int t = 0; t <= pos; t++) {
            head_scores[t] /= sum_exp;
        }

        // Step C: Compute weighted sum of V vectors to get head output
        float* head_out = out + h * head_dim;
        // Reset head output slice
        for (int i = 0; i < head_dim; i++) head_out[i] = 0.0f;

        for (int t = 0; t <= pos; t++) {
            float* head_v = value_cache + t * hidden_dim + h * head_dim;
            float a = head_scores[t];
            for (int i = 0; i < head_dim; i++) {
                head_out[i] += a * head_v[i];
            }
        }
    }

    // 5. Final output projection: Multiply mixed head states by output weights (wo)
    // Re-use scratch space to hold unprojected output safely before writing back
    float* mixed_heads = scratch + 3 * hidden_dim + num_heads * seq_len;
    for (int i = 0; i < hidden_dim; i++) mixed_heads[i] = out[i];

    matmul(out, mixed_heads, weights.wo, hidden_dim, hidden_dim);
}