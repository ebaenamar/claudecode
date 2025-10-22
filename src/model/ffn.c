#include "ffn.h"
#include "../core/tensor.h"
#include <stdlib.h>
#include <string.h>

ffn_t* ffn_create(size_t d_model, size_t ffn_dim) {
    if (d_model == 0 || ffn_dim == 0) return NULL;

    ffn_t* ffn = calloc(1, sizeof(ffn_t));
    if (!ffn) return NULL;

    ffn->d_model = d_model;
    ffn->ffn_dim = ffn_dim;

    // Allocate workspace
    ffn->hidden_buf = malloc(ffn_dim * sizeof(float));
    if (!ffn->hidden_buf) {
        free(ffn);
        return NULL;
    }

    return ffn;
}

void ffn_free(ffn_t* ffn) {
    if (!ffn) return;

    free_ternary_weights(ffn->w1);
    free_ternary_weights(ffn->w2);
    free(ffn->hidden_buf);
    free(ffn);
}

void ffn_forward(ffn_t* ffn, const float* x, float* out) {
    if (!ffn || !x || !out) return;
    if (!ffn->w1 || !ffn->w2) return;

    // Up-projection: [d_model] → [ffn_dim]
    ternary_matvec(ffn->w1, ffn->ffn_dim, ffn->d_model, x, ffn->hidden_buf);

    // Activation (SiLU/Swish is common in modern transformers)
    silu(ffn->hidden_buf, ffn->ffn_dim);

    // Down-projection: [ffn_dim] → [d_model]
    ternary_matvec(ffn->w2, ffn->d_model, ffn->ffn_dim, ffn->hidden_buf, out);
}

size_t ffn_memory_usage(const ffn_t* ffn) {
    if (!ffn) return 0;

    size_t total = sizeof(ffn_t);
    if (ffn->w1) total += ternary_weights_memory_usage(ffn->w1);
    if (ffn->w2) total += ternary_weights_memory_usage(ffn->w2);
    total += ffn->ffn_dim * sizeof(float);

    return total;
}

void ffn_init_random_weights(ffn_t* ffn, unsigned int seed) {
    if (!ffn) return;

    srand(seed);

    // W1: [d_model x ffn_dim]
    size_t n1 = ffn->d_model * ffn->ffn_dim;
    float* temp1 = malloc(n1 * sizeof(float));
    if (temp1) {
        for (size_t i = 0; i < n1; i++) {
            temp1[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        }
        ffn->w1 = quantize_to_ternary(temp1, n1);
        free(temp1);
    }

    // W2: [ffn_dim x d_model]
    size_t n2 = ffn->ffn_dim * ffn->d_model;
    float* temp2 = malloc(n2 * sizeof(float));
    if (temp2) {
        for (size_t i = 0; i < n2; i++) {
            temp2[i] = ((float)rand() / RAND_MAX - 0.5f) * 0.1f;
        }
        ffn->w2 = quantize_to_ternary(temp2, n2);
        free(temp2);
    }
}
