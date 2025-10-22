#include "generative.h"
#include "../core/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

// Helper: Random float in [0, 1)
static float randf() {
    return (float)rand() / (float)RAND_MAX;
}

// Helper: Sample from distribution
static int32_t sample_from_probs(const float* probs, size_t n) {
    float r = randf();
    float cdf = 0.0f;
    for (size_t i = 0; i < n; i++) {
        cdf += probs[i];
        if (r < cdf) {
            return (int32_t)i;
        }
    }
    return (int32_t)(n - 1);  // fallback
}

generation_state_t* generation_create(tiny_model_t* model, sample_config_t config) {
    if (!model) return NULL;

    generation_state_t* state = malloc(sizeof(generation_state_t));
    if (!state) return NULL;

    state->model = model;
    state->config = config;
    state->context_cap = model->max_seq_len;
    state->context = malloc(state->context_cap * sizeof(int32_t));
    state->context_len = 0;

    if (!state->context) {
        free(state);
        return NULL;
    }

    // Seed RNG
    srand(time(NULL));

    return state;
}

void generation_free(generation_state_t* state) {
    if (state) {
        free(state->context);
        free(state);
    }
}

int32_t sample_greedy(const float* logits, size_t vocab_size) {
    int32_t best_token = 0;
    float best_score = logits[0];

    for (size_t i = 1; i < vocab_size; i++) {
        if (logits[i] > best_score) {
            best_score = logits[i];
            best_token = (int32_t)i;
        }
    }

    return best_token;
}

int32_t sample_temperature(const float* logits, size_t vocab_size, float temperature) {
    if (temperature <= 0.0001f) {
        return sample_greedy(logits, vocab_size);
    }

    // Apply temperature and softmax
    float* probs = malloc(vocab_size * sizeof(float));
    if (!probs) return sample_greedy(logits, vocab_size);

    // Find max for numerical stability
    float max_logit = logits[0];
    for (size_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    // Softmax with temperature
    float sum = 0.0f;
    for (size_t i = 0; i < vocab_size; i++) {
        probs[i] = expf((logits[i] - max_logit) / temperature);
        sum += probs[i];
    }

    // Normalize
    if (sum > 0.0f) {
        for (size_t i = 0; i < vocab_size; i++) {
            probs[i] /= sum;
        }
    }

    int32_t token = sample_from_probs(probs, vocab_size);
    free(probs);

    return token;
}

int32_t sample_top_k(const float* logits, size_t vocab_size, int k, float temperature) {
    if (k <= 0 || k >= (int)vocab_size) {
        return sample_temperature(logits, vocab_size, temperature);
    }

    // Create sortable array
    typedef struct { float logit; int32_t idx; } token_pair_t;
    token_pair_t* pairs = malloc(vocab_size * sizeof(token_pair_t));
    if (!pairs) return sample_greedy(logits, vocab_size);

    for (size_t i = 0; i < vocab_size; i++) {
        pairs[i].logit = logits[i];
        pairs[i].idx = (int32_t)i;
    }

    // Partial sort to find top-k (simple bubble sort for small k)
    for (int i = 0; i < k; i++) {
        for (size_t j = i + 1; j < vocab_size; j++) {
            if (pairs[j].logit > pairs[i].logit) {
                token_pair_t temp = pairs[i];
                pairs[i] = pairs[j];
                pairs[j] = temp;
            }
        }
    }

    // Build top-k logits
    float* top_k_logits = malloc(k * sizeof(float));
    if (!top_k_logits) {
        free(pairs);
        return sample_greedy(logits, vocab_size);
    }

    for (int i = 0; i < k; i++) {
        top_k_logits[i] = pairs[i].logit;
    }

    // Sample from top-k
    int32_t sampled_idx = sample_temperature(top_k_logits, k, temperature);
    int32_t token = pairs[sampled_idx].idx;

    free(top_k_logits);
    free(pairs);

    return token;
}

int32_t sample_top_p(const float* logits, size_t vocab_size, float p, float temperature) {
    if (p <= 0.0f || p >= 1.0f) {
        return sample_temperature(logits, vocab_size, temperature);
    }

    // Create sorted array
    typedef struct { float prob; int32_t idx; } token_pair_t;
    token_pair_t* pairs = malloc(vocab_size * sizeof(token_pair_t));
    if (!pairs) return sample_greedy(logits, vocab_size);

    // Apply softmax first
    float max_logit = logits[0];
    for (size_t i = 1; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    float sum = 0.0f;
    for (size_t i = 0; i < vocab_size; i++) {
        pairs[i].prob = expf((logits[i] - max_logit) / temperature);
        sum += pairs[i].prob;
        pairs[i].idx = (int32_t)i;
    }

    // Normalize
    if (sum > 0.0f) {
        for (size_t i = 0; i < vocab_size; i++) {
            pairs[i].prob /= sum;
        }
    }

    // Sort by probability (descending)
    for (size_t i = 0; i < vocab_size - 1; i++) {
        for (size_t j = i + 1; j < vocab_size; j++) {
            if (pairs[j].prob > pairs[i].prob) {
                token_pair_t temp = pairs[i];
                pairs[i] = pairs[j];
                pairs[j] = temp;
            }
        }
    }

    // Find nucleus (cumulative probability >= p)
    float cumsum = 0.0f;
    size_t nucleus_size = 0;
    for (size_t i = 0; i < vocab_size; i++) {
        cumsum += pairs[i].prob;
        nucleus_size++;
        if (cumsum >= p) break;
    }

    // Sample from nucleus
    int32_t sampled_idx = sample_from_probs(&pairs[0].prob, nucleus_size);
    int32_t token = pairs[sampled_idx].idx;

    free(pairs);

    return token;
}

int32_t generation_sample_next(generation_state_t* state) {
    if (!state || !state->model || state->context_len == 0) {
        return -1;
    }

    // Get logits from model (allocate dynamically)
    size_t vocab_size = state->model->vocab_size;
    float* logits = malloc(vocab_size * sizeof(float));
    if (!logits) return -1;

    tiny_model_forward(state->model, state->context, state->context_len, logits);

    // Sample based on config
    int32_t next_token;

    if (state->config.top_k > 0) {
        next_token = sample_top_k(logits, vocab_size,
                                 state->config.top_k,
                                 state->config.temperature);
    } else if (state->config.top_p > 0.0f) {
        next_token = sample_top_p(logits, vocab_size,
                                 state->config.top_p,
                                 state->config.temperature);
    } else if (state->config.temperature > 0.0001f) {
        next_token = sample_temperature(logits, vocab_size,
                                       state->config.temperature);
    } else {
        next_token = sample_greedy(logits, vocab_size);
    }

    free(logits);
    return next_token;
}

int32_t* generation_generate(generation_state_t* state,
                             const int32_t* prompt, size_t prompt_len,
                             size_t* out_len) {
    if (!state || !prompt || prompt_len == 0) {
        *out_len = 0;
        return NULL;
    }

    // Allocate output buffer
    size_t max_total = prompt_len + state->config.max_tokens;
    int32_t* output = malloc(max_total * sizeof(int32_t));
    if (!output) {
        *out_len = 0;
        return NULL;
    }

    // Copy prompt to context
    size_t copy_len = prompt_len < state->context_cap ? prompt_len : state->context_cap;
    memcpy(state->context, prompt, copy_len * sizeof(int32_t));
    state->context_len = copy_len;

    // Copy prompt to output
    memcpy(output, prompt, copy_len * sizeof(int32_t));
    size_t output_len = copy_len;

    // Generate tokens
    for (int i = 0; i < state->config.max_tokens; i++) {
        // Sample next token
        int32_t next_token = generation_sample_next(state);

        // Check for end-of-sequence
        if (next_token == state->config.eos_token) {
            break;
        }

        // Add to output
        if (output_len < max_total) {
            output[output_len++] = next_token;
        }

        // Add to context (with sliding window if needed)
        if (state->context_len < state->context_cap) {
            state->context[state->context_len++] = next_token;
        } else {
            // Slide context window
            memmove(state->context, state->context + 1,
                   (state->context_cap - 1) * sizeof(int32_t));
            state->context[state->context_cap - 1] = next_token;
        }

        // Safety: prevent infinite loops
        if (output_len >= max_total) {
            break;
        }
    }

    *out_len = output_len;
    return output;
}
