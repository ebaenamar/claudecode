#include "quantization.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

// === Helper Functions ===

static inline void pack_ternary_4(uint8_t* byte, ternary_t w0, ternary_t w1,
                                   ternary_t w2, ternary_t w3) {
    *byte = (w0 & 0x3) | ((w1 & 0x3) << 2) | ((w2 & 0x3) << 4) | ((w3 & 0x3) << 6);
}

static inline ternary_t unpack_ternary(uint8_t byte, int position) {
    return (byte >> (position * 2)) & 0x3;
}

static float ternary_to_float(ternary_t t) {
    switch (t) {
        case TERNARY_NEG: return -1.0f;
        case TERNARY_ZERO: return 0.0f;
        case TERNARY_POS: return 1.0f;
        default: return 0.0f;
    }
}

// === Ternary Quantization ===

ternary_weights_t* quantize_to_ternary(const float* weights, size_t n) {
    if (!weights || n == 0) return NULL;

    // Allocate structure
    ternary_weights_t* tw = malloc(sizeof(ternary_weights_t));
    if (!tw) return NULL;

    // Calculate statistics for scaling
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float abs_val = fabsf(weights[i]);
        if (abs_val > max_abs) max_abs = abs_val;
    }

    // Set scale and zero point
    tw->scale = max_abs > 0.0f ? max_abs : 1.0f;
    tw->zero_point = 0.0f;
    tw->num_weights = n;

    // Allocate packed storage
    size_t packed_size = ternary_packed_size(n);
    tw->data = calloc(packed_size, 1);
    if (!tw->data) {
        free(tw);
        return NULL;
    }

    // Quantize and pack
    for (size_t i = 0; i < n; i += 4) {
        ternary_t w[4] = {TERNARY_ZERO, TERNARY_ZERO, TERNARY_ZERO, TERNARY_ZERO};

        for (int j = 0; j < 4 && (i + j) < n; j++) {
            float normalized = weights[i + j] / tw->scale;

            // Threshold-based ternary quantization
            // [-1, -0.33] → -1
            // (-0.33, 0.33) → 0
            // [0.33, 1] → +1
            if (normalized <= -0.33f) {
                w[j] = TERNARY_NEG;
            } else if (normalized >= 0.33f) {
                w[j] = TERNARY_POS;
            } else {
                w[j] = TERNARY_ZERO;
            }
        }

        pack_ternary_4(&tw->data[i / 4], w[0], w[1], w[2], w[3]);
    }

    return tw;
}

void free_ternary_weights(ternary_weights_t* tw) {
    if (tw) {
        free(tw->data);
        free(tw);
    }
}

ternary_t get_ternary_weight(const ternary_weights_t* tw, size_t index) {
    if (!tw || index >= tw->num_weights) return TERNARY_ZERO;

    size_t byte_idx = index / 4;
    int position = index % 4;
    return unpack_ternary(tw->data[byte_idx], position);
}

float get_ternary_weight_float(const ternary_weights_t* tw, size_t index) {
    ternary_t t = get_ternary_weight(tw, index);
    return ternary_to_float(t) * tw->scale;
}

void dequantize_ternary_range(const ternary_weights_t* tw,
                               size_t start, size_t count,
                               float* out) {
    if (!tw || !out) return;

    for (size_t i = 0; i < count; i++) {
        size_t idx = start + i;
        if (idx >= tw->num_weights) break;
        out[i] = get_ternary_weight_float(tw, idx);
    }
}

// === INT8 Quantization ===

int8_tensor_t* quantize_to_int8(const float* data, size_t n) {
    if (!data || n == 0) return NULL;

    int8_tensor_t* t = malloc(sizeof(int8_tensor_t));
    if (!t) return NULL;

    // Find min/max for quantization range
    float min_val = data[0], max_val = data[0];
    for (size_t i = 1; i < n; i++) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }

    // Calculate scale and zero point
    float range = max_val - min_val;
    t->scale = range > 0.0f ? range / 255.0f : 1.0f;
    t->zero_point = min_val;
    t->size = n;

    // Allocate storage
    t->data = malloc(n);
    if (!t->data) {
        free(t);
        return NULL;
    }

    // Quantize
    for (size_t i = 0; i < n; i++) {
        float normalized = (data[i] - t->zero_point) / t->scale;
        int val = (int)(normalized + 0.5f);
        if (val < -128) val = -128;
        if (val > 127) val = 127;
        t->data[i] = (int8_t)val;
    }

    return t;
}

void free_int8_tensor(int8_tensor_t* t) {
    if (t) {
        free(t->data);
        free(t);
    }
}

float dequantize_int8_value(const int8_tensor_t* t, size_t index) {
    if (!t || index >= t->size) return 0.0f;
    return (float)t->data[index] * t->scale + t->zero_point;
}

void dequantize_int8_range(const int8_tensor_t* t,
                           size_t start, size_t count,
                           float* out) {
    if (!t || !out) return;

    for (size_t i = 0; i < count; i++) {
        size_t idx = start + i;
        if (idx >= t->size) break;
        out[i] = dequantize_int8_value(t, idx);
    }
}

// === Fast Dot Product ===

float ternary_int8_dot(const ternary_weights_t* weights,
                       const int8_tensor_t* activations,
                       size_t n) {
    if (!weights || !activations || n == 0) return 0.0f;
    if (n > weights->num_weights || n > activations->size) return 0.0f;

    float sum = 0.0f;

    // Process in chunks of 4 for cache efficiency
    for (size_t i = 0; i < n; i += 4) {
        size_t byte_idx = i / 4;
        uint8_t packed = weights->data[byte_idx];

        for (int j = 0; j < 4 && (i + j) < n; j++) {
            ternary_t w_ternary = unpack_ternary(packed, j);
            float w = ternary_to_float(w_ternary) * weights->scale;
            float a = dequantize_int8_value(activations, i + j);
            sum += w * a;
        }
    }

    return sum;
}

float ternary_float_dot(const ternary_weights_t* weights,
                        const float* activations,
                        size_t n) {
    if (!weights || !activations || n == 0) return 0.0f;
    if (n > weights->num_weights) return 0.0f;

    float sum = 0.0f;

    for (size_t i = 0; i < n; i += 4) {
        size_t byte_idx = i / 4;
        uint8_t packed = weights->data[byte_idx];

        for (int j = 0; j < 4 && (i + j) < n; j++) {
            ternary_t w_ternary = unpack_ternary(packed, j);
            float w = ternary_to_float(w_ternary) * weights->scale;
            sum += w * activations[i + j];
        }
    }

    return sum;
}

// === Matrix Operations ===

void ternary_matvec(const ternary_weights_t* A, size_t m, size_t n,
                    const float* x, float* y) {
    if (!A || !x || !y) return;

    for (size_t row = 0; row < m; row++) {
        float sum = 0.0f;
        size_t offset = row * n;

        for (size_t col = 0; col < n; col++) {
            float w = get_ternary_weight_float(A, offset + col);
            sum += w * x[col];
        }

        y[row] = sum;
    }
}

// === Memory Usage ===

size_t ternary_weights_memory_usage(const ternary_weights_t* tw) {
    if (!tw) return 0;
    return sizeof(ternary_weights_t) + ternary_packed_size(tw->num_weights);
}

size_t int8_tensor_memory_usage(const int8_tensor_t* t) {
    if (!t) return 0;
    return sizeof(int8_tensor_t) + t->size;
}

// === Statistics ===

ternary_stats_t analyze_ternary_weights(const ternary_weights_t* tw) {
    ternary_stats_t stats = {0, 0, 0, 0.0f};
    if (!tw) return stats;

    for (size_t i = 0; i < tw->num_weights; i++) {
        ternary_t t = get_ternary_weight(tw, i);
        switch (t) {
            case TERNARY_NEG: stats.num_neg++; break;
            case TERNARY_ZERO: stats.num_zero++; break;
            case TERNARY_POS: stats.num_pos++; break;
        }
    }

    stats.sparsity = 100.0f * stats.num_zero / tw->num_weights;
    return stats;
}

void print_ternary_stats(const ternary_stats_t* stats, const char* label) {
    printf("Ternary stats [%s]:\n", label);
    printf("  -1: %zu (%.1f%%)\n", stats->num_neg,
           100.0f * stats->num_neg / (stats->num_neg + stats->num_zero + stats->num_pos));
    printf("   0: %zu (%.1f%% sparsity)\n", stats->num_zero, stats->sparsity);
    printf("  +1: %zu (%.1f%%)\n", stats->num_pos,
           100.0f * stats->num_pos / (stats->num_neg + stats->num_zero + stats->num_pos));
}
