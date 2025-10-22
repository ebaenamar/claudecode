#ifndef TENSOR_H
#define TENSOR_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// Simple tensor operations for inference
// No autograd, training, or dynamic shapes needed

typedef struct {
    float* data;
    size_t* shape;     // [dim0, dim1, ...]
    size_t ndim;       // Number of dimensions
    size_t size;       // Total elements
} tensor_t;

// === Tensor Creation ===

tensor_t* tensor_create(size_t* shape, size_t ndim);
tensor_t* tensor_create_1d(size_t n);
tensor_t* tensor_create_2d(size_t rows, size_t cols);
void tensor_free(tensor_t* t);

// === Tensor Info ===

size_t tensor_memory_usage(const tensor_t* t);
void tensor_print_shape(const tensor_t* t, const char* label);

// === Basic Operations ===

// Fill with value
void tensor_fill(tensor_t* t, float value);

// Copy data
void tensor_copy(const tensor_t* src, tensor_t* dst);

// Element-wise operations
void tensor_add(const tensor_t* a, const tensor_t* b, tensor_t* out);     // out = a + b
void tensor_mul(const tensor_t* a, const tensor_t* b, tensor_t* out);     // out = a * b (element-wise)
void tensor_scale(tensor_t* t, float scalar);                              // t *= scalar
void tensor_add_scalar(tensor_t* t, float scalar);                         // t += scalar

// === Vector Operations ===

// Dot product
float vec_dot(const float* a, const float* b, size_t n);

// L2 norm
float vec_norm(const float* v, size_t n);

// Normalize (in-place)
void vec_normalize(float* v, size_t n);

// === Matrix Operations ===

// Matrix-vector multiply: y = Ax
// A: [m x n] matrix (row-major)
// x: [n] vector
// y: [m] output vector
void matvec(const float* A, size_t m, size_t n, const float* x, float* y);

// Matrix-matrix multiply: C = AB
// A: [m x k], B: [k x n], C: [m x n]
void matmul(const float* A, const float* B, float* C, size_t m, size_t k, size_t n);

// === Activations ===

// ReLU (in-place)
void relu(float* x, size_t n);

// GELU (in-place) - Gaussian Error Linear Unit
// Used in modern transformers
void gelu(float* x, size_t n);

// SiLU/Swish (in-place) - x * sigmoid(x)
void silu(float* x, size_t n);

// Softmax (in-place)
void softmax(float* x, size_t n);

// === Utility ===

// Copy memory (helper)
void copy_floats(const float* src, float* dst, size_t n);

// Zeroes
void zero_floats(float* dst, size_t n);

#endif // TENSOR_H
