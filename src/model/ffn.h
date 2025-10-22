#ifndef FFN_H
#define FFN_H

#include <stddef.h>
#include "../core/quantization.h"

// Feed-Forward Network
// ====================
// Two-layer MLP with activation
//
// FFN(x) = activation(W1 * x) * W2
//
// For Chita-32: d_model=48, ffn_dim=96
// For Tartán-128: d_model=64, ffn_dim=128

typedef struct {
    size_t d_model;
    size_t ffn_dim;

    // Weights (ternary quantized)
    ternary_weights_t* w1;  // Up-projection [d_model x ffn_dim]
    ternary_weights_t* w2;  // Down-projection [ffn_dim x d_model]

    // Workspace
    float* hidden_buf;  // [ffn_dim]

} ffn_t;

// Create FFN layer
ffn_t* ffn_create(size_t d_model, size_t ffn_dim);

// Free FFN layer
void ffn_free(ffn_t* ffn);

// Forward pass
// x: [d_model] input
// out: [d_model] output
void ffn_forward(ffn_t* ffn, const float* x, float* out);

// Memory usage
size_t ffn_memory_usage(const ffn_t* ffn);

// Initialize random weights (for testing)
void ffn_init_random_weights(ffn_t* ffn, unsigned int seed);

#endif // FFN_H
