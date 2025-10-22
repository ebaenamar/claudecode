#include "attention.h"
#include "../core/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

attention_t* attention_create(size_t d_model, size_t n_heads, size_t max_seq_len) {
    if (d_model == 0 || n_heads == 0 || d_model % n_heads != 0) {
        return NULL;
    }

    attention_t* attn = calloc(1, sizeof(attention_t));
    if (!attn) return NULL;

    attn->d_model = d_model;
    attn->n_heads = n_heads;
    attn->d_head = d_model / n_heads;
    attn->max_seq_len = max_seq_len;

    // Allocate workspace buffers
    attn->q_buf = malloc(max_seq_len * d_model * sizeof(float));
    attn->k_buf = malloc(max_seq_len * d_model * sizeof(float));
    attn->v_buf = malloc(max_seq_len * d_model * sizeof(float));
    attn->scores_buf = malloc(n_heads * max_seq_len * max_seq_len * sizeof(float));
    attn->out_buf = malloc(max_seq_len * d_model * sizeof(float));

    if (!attn->q_buf || !attn->k_buf || !attn->v_buf ||
        !attn->scores_buf || !attn->out_buf) {
        attention_free(attn);
        return NULL;
    }

    // Note: Weights (wq, wk, wv, wo) are NULL initially
    // They should be loaded from checkpoint or initialized

    return attn;
}

void attention_free(attention_t* attn) {
    if (!attn) return;

    free_ternary_weights(attn->wq);
    free_ternary_weights(attn->wk);
    free_ternary_weights(attn->wv);
    free_ternary_weights(attn->wo);

    free(attn->q_buf);
    free(attn->k_buf);
    free(attn->v_buf);
    free(attn->scores_buf);
    free(attn->out_buf);

    free(attn);
}

void attention_forward(attention_t* attn, const float* x, size_t seq_len,
                      const float* mask, float* out) {
    if (!attn || !x || !out || seq_len > attn->max_seq_len) return;
    if (!attn->wq || !attn->wk || !attn->wv || !attn->wo) return;

    const size_t d_model = attn->d_model;
    const size_t n_heads = attn->n_heads;
    const size_t d_head = attn->d_head;

    // Project to Q, K, V: [seq_len x d_model] → [seq_len x d_model]
    for (size_t t = 0; t < seq_len; t++) {
        const float* x_t = &x[t * d_model];
        ternary_matvec(attn->wq, d_model, d_model, x_t, &attn->q_buf[t * d_model]);
        ternary_matvec(attn->wk, d_model, d_model, x_t, &attn->k_buf[t * d_model]);
        ternary_matvec(attn->wv, d_model, d_model, x_t, &attn->v_buf[t * d_model]);
    }

    // Multi-head attention
    const float scale = 1.0f / sqrtf((float)d_head);

    for (size_t h = 0; h < n_heads; h++) {
        // For each head, compute attention scores
        float* scores = &attn->scores_buf[h * seq_len * seq_len];

        for (size_t i = 0; i < seq_len; i++) {
            const float* q_i = &attn->q_buf[i * d_model + h * d_head];

            for (size_t j = 0; j < seq_len; j++) {
                const float* k_j = &attn->k_buf[j * d_model + h * d_head];

                // Score = (Q · K^T) / √d_head
                float score = vec_dot(q_i, k_j, d_head) * scale;

                // Apply mask if provided (for causal/autoregressive attention)
                if (mask && mask[i * seq_len + j] == 0.0f) {
                    score = -INFINITY;
                }

                scores[i * seq_len + j] = score;
            }

            // Softmax over keys for this query
            softmax(&scores[i * seq_len], seq_len);
        }

        // Compute weighted sum of values
        for (size_t i = 0; i < seq_len; i++) {
            float* out_i = &attn->out_buf[i * d_model + h * d_head];
            zero_floats(out_i, d_head);

            for (size_t j = 0; j < seq_len; j++) {
                float attn_weight = scores[i * seq_len + j];
                const float* v_j = &attn->v_buf[j * d_model + h * d_head];

                for (size_t k = 0; k < d_head; k++) {
                    out_i[k] += attn_weight * v_j[k];
                }
            }
        }
    }

    // Output projection: [seq_len x d_model] → [seq_len x d_model]
    for (size_t t = 0; t < seq_len; t++) {
        ternary_matvec(attn->wo, d_model, d_model,
                      &attn->out_buf[t * d_model],
                      &out[t * d_model]);
    }
}

size_t attention_memory_usage(const attention_t* attn) {
    if (!attn) return 0;

    size_t total = sizeof(attention_t);

    // Weights
    if (attn->wq) total += ternary_weights_memory_usage(attn->wq);
    if (attn->wk) total += ternary_weights_memory_usage(attn->wk);
    if (attn->wv) total += ternary_weights_memory_usage(attn->wv);
    if (attn->wo) total += ternary_weights_memory_usage(attn->wo);

    // Buffers
    total += attn->max_seq_len * attn->d_model * sizeof(float) * 4; // q, k, v, out
    total += attn->n_heads * attn->max_seq_len * attn->max_seq_len * sizeof(float); // scores

    return total;
}

void attention_init_random_weights(attention_t* attn, unsigned int seed) {
    if (!attn) return;

    srand(seed);
    size_t n = attn->d_model * attn->d_model;

    // Create temporary float arrays and quantize
    float* temp = malloc(n * sizeof(float));
    if (!temp) return;

    // Initialize Q weights
    for (size_t i = 0; i < n; i++) {
        temp[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }
    attn->wq = quantize_to_ternary(temp, n);

    // Initialize K weights
    for (size_t i = 0; i < n; i++) {
        temp[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }
    attn->wk = quantize_to_ternary(temp, n);

    // Initialize V weights
    for (size_t i = 0; i < n; i++) {
        temp[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }
    attn->wv = quantize_to_ternary(temp, n);

    // Initialize O weights
    for (size_t i = 0; i < n; i++) {
        temp[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
    }
    attn->wo = quantize_to_ternary(temp, n);

    free(temp);
}
