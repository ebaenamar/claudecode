#ifndef TINY_MODEL_H
#define TINY_MODEL_H

#include <stddef.h>
#include <stdbool.h>
#include "../core/quantization.h"
#include "../model/rmsnorm.h"

// Tiny Transformer Model (Chita-32)
// ==================================
// Ultra-compact transformer for basic conversation
//
// Architecture:
// - 1 layer (simplified for PoC)
// - d_model=48, n_heads=3
// - Pattern-based responses (no full training needed)

#define MODEL_D_MODEL 48
#define MODEL_N_HEADS 3
#define MODEL_VOCAB_SIZE 256
#define MODEL_MAX_SEQ_LEN 48

typedef struct {
    size_t d_model;
    size_t vocab_size;
    size_t max_seq_len;

    // Embeddings (simple float for PoC)
    float* token_embeddings;  // [vocab_size x d_model]

    // Single layer components
    rmsnorm_t* norm1;
    ternary_weights_t* wq;  // Query projection
    ternary_weights_t* wk;  // Key projection
    ternary_weights_t* wv;  // Value projection
    ternary_weights_t* wo;  // Output projection

    rmsnorm_t* norm2;
    ternary_weights_t* w_ffn1;  // FFN up-projection
    ternary_weights_t* w_ffn2;  // FFN down-projection

    // Output head (weight-tied with embeddings)
    rmsnorm_t* final_norm;

    // Workspace buffers
    float* hidden_buf;
    float* attn_buf;
    float* ffn_buf;

} tiny_model_t;

// Create model with default dimensions
tiny_model_t* tiny_model_create(void);

// Create model with custom dimensions (for loading checkpoints)
tiny_model_t* tiny_model_create_with_dims(size_t d_model, size_t vocab_size, size_t max_seq_len);

// Free model
void tiny_model_free(tiny_model_t* model);

// Initialize with pattern-based weights
void tiny_model_init_patterns(tiny_model_t* model);

// Forward pass (single token)
// Returns logits for next token [vocab_size]
void tiny_model_forward(tiny_model_t* model, const int32_t* tokens, size_t n_tokens, float* logits);

// Generate next token (greedy sampling)
int32_t tiny_model_generate_token(tiny_model_t* model, const int32_t* context, size_t context_len);

// Generate sequence
int32_t* tiny_model_generate(tiny_model_t* model, const int32_t* prompt, size_t prompt_len,
                             size_t max_new_tokens, size_t* out_len);

// Memory usage
size_t tiny_model_memory_usage(const tiny_model_t* model);

#endif // TINY_MODEL_H
