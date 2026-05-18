#include "layers.h"
#include <cmath>

void embedding_forward(float* out, const int token_id, const float* weight, int hidden_dim) {
    // A simple memory copy: grab the row corresponding to the token_id
    const float* token_row = weight + (token_id * hidden_dim);
    for (int i = 0; i < hidden_dim; i++) {
        out[i] = token_row[i];
    }
}

void silu_forward(float* out, const float* x, int size) {
    // SiLU(x) = x * sigmoid(x)
    for (int i = 0; i < size; i++) {
        float val = x[i];
        val *= (1.0f / (1.0f + expf(-val)));
        out[i] = val;
    }
}

void rope_forward(float* q, float* k, int pos, int head_dim, int num_heads) {
    for (int h = 0; h < num_heads; h++) {
        float* q_head = q + h * head_dim;
        float* k_head = k + h * head_dim;

        // RoPE applies rotation to pairs of dimensions
        for (int i = 0; i < head_dim; i += 2) {
            // Calculate the frequency for the current dimension pair
            float freq = 1.0f / powf(10000.0f, static_cast<float>(i) / static_cast<float>(head_dim));
            float val = static_cast<float>(pos) * freq;
            float fcr = cosf(val);
            float fci = sinf(val);

            // Rotate Query vector
            float q0 = q_head[i];
            float q1 = q_head[i + 1];
            q_head[i]     = q0 * fcr - q1 * fci;
            q_head[i + 1] = q0 * fci + q1 * fcr;

            // Rotate Key vector
            float k0 = k_head[i];
            float k1 = k_head[i + 1];
            k_head[i]     = k0 * fcr - k1 * fci;
            k_head[i + 1] = k0 * fci + k1 * fcr;
        }
    }
}