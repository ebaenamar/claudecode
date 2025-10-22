#include "rmsnorm.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

rmsnorm_t* rmsnorm_create(size_t dim, float eps) {
    if (dim == 0) return NULL;

    rmsnorm_t* norm = malloc(sizeof(rmsnorm_t));
    if (!norm) return NULL;

    norm->dim = dim;
    norm->eps = eps;
    norm->weight = malloc(dim * sizeof(float));

    if (!norm->weight) {
        free(norm);
        return NULL;
    }

    // Initialize weights to 1.0 by default
    rmsnorm_init_weights(norm, 1.0f);

    return norm;
}

void rmsnorm_free(rmsnorm_t* norm) {
    if (norm) {
        free(norm->weight);
        free(norm);
    }
}

void rmsnorm_forward(const rmsnorm_t* norm, float* x) {
    if (!norm || !x) return;

    // Calculate RMS: sqrt(mean(x²) + ε)
    float sum_sq = 0.0f;
    for (size_t i = 0; i < norm->dim; i++) {
        sum_sq += x[i] * x[i];
    }

    float rms = sqrtf(sum_sq / norm->dim + norm->eps);

    // Normalize and scale: x = (x / rms) * weight
    float inv_rms = 1.0f / rms;
    for (size_t i = 0; i < norm->dim; i++) {
        x[i] = (x[i] * inv_rms) * norm->weight[i];
    }
}

void rmsnorm_forward_out(const rmsnorm_t* norm, const float* x, float* out) {
    if (!norm || !x || !out) return;

    // Copy to output buffer
    memcpy(out, x, norm->dim * sizeof(float));

    // Apply RMSNorm in-place on output
    rmsnorm_forward(norm, out);
}

void rmsnorm_init_weights(rmsnorm_t* norm, float value) {
    if (!norm) return;
    for (size_t i = 0; i < norm->dim; i++) {
        norm->weight[i] = value;
    }
}

size_t rmsnorm_memory_usage(const rmsnorm_t* norm) {
    if (!norm) return 0;
    return sizeof(rmsnorm_t) + norm->dim * sizeof(float);
}
