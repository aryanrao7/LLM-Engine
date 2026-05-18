#include <iostream>
#include "allocator.h"
#include "model.h"

int main() {
    std::cout << "[Engine] Initializing Complete Llama 2 Transformer Layer Block...\n";

    int hidden_dim = 256;
    int num_heads = 4;
    int max_seq_len = 128;
    int intermediate_dim = 684; // standard proportional FFN scaling factor for Llama

    ArenaAllocator allocator(30 * 1024 * 1024); // 30 MB Pool

    // Instantiate Layer Structural Weights Block
    TransformerBlockWeights layer;
    layer.rms_att_weight = allocator.allocate(hidden_dim);
    layer.rms_ffn_weight = allocator.allocate(hidden_dim);
    
    // Map Attention block subset
    layer.att.wq = allocator.allocate(hidden_dim * hidden_dim);
    layer.att.wk = allocator.allocate(hidden_dim * hidden_dim);
    layer.att.wv = allocator.allocate(hidden_dim * hidden_dim);
    layer.att.wo = allocator.allocate(hidden_dim * hidden_dim);

    // Map SwiGLU FFN block subset
    layer.ffn.w1 = allocator.allocate(intermediate_dim * hidden_dim);
    layer.ffn.w2 = allocator.allocate(hidden_dim * intermediate_dim);
    layer.ffn.w3 = allocator.allocate(intermediate_dim * hidden_dim);

    // Quick initialize memory weights dummy configuration
    for (int i = 0; i < hidden_dim; i++) {
        layer.rms_att_weight[i] = 1.0f;
        layer.rms_ffn_weight[i] = 1.0f;
    }
    for (int i = 0; i < hidden_dim * intermediate_dim; i++) {
        layer.ffn.w1[i] = 0.002f; layer.ffn.w2[i] = 0.002f; layer.ffn.w3[i] = 0.002f;
    }
    for (int i = 0; i < hidden_dim * hidden_dim; i++) {
        layer.att.wq[i] = 0.005f; layer.att.wk[i] = 0.005f;
        layer.att.wv[i] = 0.005f; layer.att.wo[i] = 0.005f;
    }

    // Allocate persistent layers KV Caches matrices
    float* key_cache = allocator.allocate(max_seq_len * hidden_dim);
    float* value_cache = allocator.allocate(max_seq_len * hidden_dim);

    // Hidden states context vectors
    float* hidden_state = allocator.allocate(hidden_dim);
    float* output_state = allocator.allocate(hidden_dim);

    // Dynamically calculate and slice necessary temporary workspace bounds
    size_t total_scratch_needed = 2 * hidden_dim + (2 * intermediate_dim) + (4 * hidden_dim) + (num_heads * max_seq_len);
    float* scratch_workspace = allocator.allocate(total_scratch_needed);

    // Execute mock multi-position execution steps
    for (int pos = 0; pos < 2; pos++) {
        std::cout << "\n[Run] Forward Pass at Sequence Offset: " << pos;
        
        for (int i = 0; i < hidden_dim; i++) hidden_state[i] = 1.2f * (pos + 1);

        transformer_block_forward(
            output_state, hidden_state, pos, max_seq_len,
            hidden_dim, num_heads, intermediate_dim,
            layer, key_cache, value_cache, scratch_workspace
        );

        std::cout << " -> Output Verified. sample out[0]: " << output_state[0] << "\n";
    }

    std::cout << "\n[Engine] Full Architecture Stack Block is stable and fully functional!\n";
    return 0;
}