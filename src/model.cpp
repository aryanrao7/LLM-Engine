#include "model.h"
#include "math_utils.h"
#include "layers.h"
#include <omp.h>

void transformer_block_forward(
    float* out, float* x, int pos, int seq_len,
    int hidden_dim, int num_heads, int intermediate_dim,
    const TransformerBlockWeights& weights,
    float* key_cache, float* value_cache, float* scratch
) {
    // Partition our scratch memory for local sub-layer steps
    float* norm_x = scratch; 
    float* att_out = scratch + hidden_dim;
    
    // ----------------------------------------------------
    // Sub-Layer 1: RMSNorm + Attention + Residual Connection
    // ----------------------------------------------------
    rmsnorm(norm_x, x, weights.rms_att_weight, hidden_dim);
    
    // Set up nested scratch memory pointer for the deep attention steps
    float* att_scratch = scratch + 2 * hidden_dim;
    attention_forward(
        att_out, norm_x, pos, seq_len, 
        hidden_dim, num_heads, weights.att, 
        key_cache, value_cache, att_scratch
    );
    
    // Residual Add: h1 = x + att_out (Fixed placeholder typo here)
    float* h1 = out; 
    for (int i = 0; i < hidden_dim; i++) {
        h1[i] = x[i] + att_out[i];
    }

    // ----------------------------------------------------
    // Sub-Layer 2: RMSNorm + SwiGLU FFN + Residual Connection
    // ----------------------------------------------------
    float* norm_h1 = scratch; // reuse beginning of scratch space safely
    rmsnorm(norm_h1, h1, weights.rms_ffn_weight, hidden_dim);
    
    // Slice scratch allocations for parallel SwiGLU linear projections
    float* ffn_scratch_w1 = scratch + 2 * hidden_dim;
    float* ffn_scratch_w3 = scratch + 2 * hidden_dim + intermediate_dim;
    
    // Compute parallel projections: w1(x) and w3(x)
    matmul(ffn_scratch_w1, norm_h1, weights.ffn.w1, intermediate_dim, hidden_dim);
    matmul(ffn_scratch_w3, norm_h1, weights.ffn.w3, intermediate_dim, hidden_dim);
    
    // Apply SiLU activation to the gating branch: w1(x) = Swish(w1(x))
    silu_forward(ffn_scratch_w1, ffn_scratch_w1, intermediate_dim);
    
    // Element-wise multiply the branches: gate * up_proj (SwiGLU step)
    for (int i = 0; i < intermediate_dim; i++) {
        ffn_scratch_w1[i] *= ffn_scratch_w3[i];
    }
    
    // Down projection back to hidden dimension: write into raw att_out buffer slot
    float* ffn_out = att_out; 
    matmul(ffn_out, ffn_scratch_w1, weights.ffn.w2, hidden_dim, intermediate_dim);
    
    // Final Residual Add: out = h1 + ffn_out
    for (int i = 0; i < hidden_dim; i++) {
        out[i] = h1[i] + ffn_out[i];
    }
}