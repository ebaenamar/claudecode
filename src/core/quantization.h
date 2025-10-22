#ifndef QUANTIZATION_H
#define QUANTIZATION_H

#include <stdint.h>
#include <stddef.h>

// 2-bit Ternary Quantization for Tiny LLMs
// ========================================
// Pioneering implementation of true 2-bit ternary weights {-1, 0, +1}
// Achieves ~16x compression vs FP32, ~4x vs INT8
//
// Encoding: 2 bits per weight
//   00 → -1
//   01 →  0
//   10 → +1
//   11 → reserved (unused)
//
// Packing: 4 weights per byte

// Ternary weight value
typedef enum {
    TERNARY_NEG = 0,  // -1
    TERNARY_ZERO = 1, //  0
    TERNARY_POS = 2,  // +1
} ternary_t;

// Packed ternary weights (read-only, stored in Flash)
typedef struct {
    uint8_t* data;      // Packed 2-bit values (4 weights/byte)
    size_t num_weights; // Total number of weights
    float scale;        // Scaling factor for dequantization
    float zero_point;   // Zero point offset
} ternary_weights_t;

// INT8 quantized tensor (for embeddings, activations)
typedef struct {
    int8_t* data;
    size_t size;
    float scale;
    float zero_point;
} int8_tensor_t;

// === Ternary Quantization ===

// Quantize float array to ternary (training/export time)
ternary_weights_t* quantize_to_ternary(const float* weights, size_t n);

// Free ternary weights
void free_ternary_weights(ternary_weights_t* tw);

// Get single ternary weight value (unpacked)
ternary_t get_ternary_weight(const ternary_weights_t* tw, size_t index);

// Get weight as float (dequantized)
float get_ternary_weight_float(const ternary_weights_t* tw, size_t index);

// Dequantize range to float buffer (for vectorized ops)
void dequantize_ternary_range(const ternary_weights_t* tw,
                               size_t start, size_t count,
                               float* out);

// === INT8 Quantization (for embeddings/activations) ===

// Quantize float array to INT8
int8_tensor_t* quantize_to_int8(const float* data, size_t n);

// Free INT8 tensor
void free_int8_tensor(int8_tensor_t* t);

// Dequantize INT8 to float
float dequantize_int8_value(const int8_tensor_t* t, size_t index);

// Dequantize range to float buffer
void dequantize_int8_range(const int8_tensor_t* t,
                           size_t start, size_t count,
                           float* out);

// === Fast Dot Product (Quantized) ===

// Ternary × INT8 dot product (optimized for inference)
// result = sum(ternary_weights[i] * int8_activations[i])
float ternary_int8_dot(const ternary_weights_t* weights,
                       const int8_tensor_t* activations,
                       size_t n);

// Ternary × Float dot product
float ternary_float_dot(const ternary_weights_t* weights,
                        const float* activations,
                        size_t n);

// === Matrix Operations ===

// Ternary matrix-vector multiply: y = Ax (A is ternary, x is float)
// A: [m x n] ternary matrix (stored row-major)
// x: [n] float vector
// y: [m] float output vector
void ternary_matvec(const ternary_weights_t* A, size_t m, size_t n,
                    const float* x, float* y);

// === Memory Size Calculations ===

// Calculate packed size for n ternary weights
static inline size_t ternary_packed_size(size_t n) {
    return (n + 3) / 4;  // 4 weights per byte, round up
}

// Calculate memory footprint
size_t ternary_weights_memory_usage(const ternary_weights_t* tw);
size_t int8_tensor_memory_usage(const int8_tensor_t* t);

// === Statistics ===

// Analyze weight distribution (for validation)
typedef struct {
    size_t num_neg;   // Count of -1
    size_t num_zero;  // Count of 0
    size_t num_pos;   // Count of +1
    float sparsity;   // Percentage of zeros
} ternary_stats_t;

ternary_stats_t analyze_ternary_weights(const ternary_weights_t* tw);
void print_ternary_stats(const ternary_stats_t* stats, const char* label);

#endif // QUANTIZATION_H
