#ifndef ATTENTION_H
#define ATTENTION_H

#include <stddef.h>
#include "../core/quantization.h"

// Multi-Head Self-Attention
// =========================
// Scaled dot-product attention with multiple heads
//
// Attention(Q, K, V) = softmax(QK^T / √d_k) V
//
// For Chita-32: 3 heads, d_model=48, d_head=16
// For Tartán-128: 4 heads, d_model=64, d_head=16

typedef struct {
    size_t d_model;      // Model dimension
    size_t n_heads;      // Number of attention heads
    size_t d_head;       // Head dimension (d_model / n_heads)
    size_t max_seq_len;  // Maximum sequence length

    // Q, K, V projection weights (ternary quantized)
    ternary_weights_t* wq;  // [d_model x d_model]
    ternary_weights_t* wk;  // [d_model x d_model]
    ternary_weights_t* wv;  // [d_model x d_model]

    // Output projection
    ternary_weights_t* wo;  // [d_model x d_model]

    // Workspace buffers (reused across calls to save memory)
    float* q_buf;        // Query buffer [seq_len x d_model]
    float* k_buf;        // Key buffer [seq_len x d_model]
    float* v_buf;        // Value buffer [seq_len x d_model]
    float* scores_buf;   // Attention scores [n_heads x seq_len x seq_len]
    float* out_buf;      // Output buffer [seq_len x d_model]

} attention_t;

// Create attention layer
attention_t* attention_create(size_t d_model, size_t n_heads, size_t max_seq_len);

// Free attention layer
void attention_free(attention_t* attn);

// Forward pass
// x: [seq_len x d_model] input embeddings
// mask: optional causal mask (NULL for full attention)
// out: [seq_len x d_model] output
void attention_forward(attention_t* attn, const float* x, size_t seq_len,
                      const float* mask, float* out);

// Memory usage
size_t attention_memory_usage(const attention_t* attn);

// Initialize weights (for testing - normally loaded from checkpoint)
void attention_init_random_weights(attention_t* attn, unsigned int seed);

#endif // ATTENTION_H
