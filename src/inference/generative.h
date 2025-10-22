#ifndef GENERATIVE_H
#define GENERATIVE_H

#include <stdint.h>
#include <stddef.h>
#include "../inference/tiny_model.h"

// Autoregressive Text Generation
// ===============================
// Implements token-by-token generation with sampling strategies

// Sampling configuration
typedef struct {
    float temperature;   // 0.0 = greedy, >1.0 = more random
    int top_k;          // Keep only top K tokens (0 = disabled)
    float top_p;        // Nucleus sampling threshold (0.0-1.0, 0 = disabled)
    int max_tokens;     // Maximum tokens to generate
    int32_t eos_token;  // End-of-sequence token
} sample_config_t;

// Generation state
typedef struct {
    tiny_model_t* model;
    int32_t* context;      // Current context tokens
    size_t context_len;    // Length of context
    size_t context_cap;    // Capacity of context buffer
    sample_config_t config;
} generation_state_t;

// Create generation state
generation_state_t* generation_create(tiny_model_t* model, sample_config_t config);

// Free generation state
void generation_free(generation_state_t* state);

// Generate next token given current context
int32_t generation_sample_next(generation_state_t* state);

// Generate text autoregressively
// Returns: newly generated tokens (caller must free)
int32_t* generation_generate(generation_state_t* state,
                             const int32_t* prompt, size_t prompt_len,
                             size_t* out_len);

// Sampling strategies
int32_t sample_greedy(const float* logits, size_t vocab_size);
int32_t sample_temperature(const float* logits, size_t vocab_size, float temperature);
int32_t sample_top_k(const float* logits, size_t vocab_size, int k, float temperature);
int32_t sample_top_p(const float* logits, size_t vocab_size, float p, float temperature);

#endif // GENERATIVE_H
