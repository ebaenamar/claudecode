#include "tensor.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

// === Tensor Creation ===

tensor_t* tensor_create(size_t* shape, size_t ndim) {
    if (!shape || ndim == 0) return NULL;

    tensor_t* t = malloc(sizeof(tensor_t));
    if (!t) return NULL;

    t->ndim = ndim;
    t->shape = malloc(ndim * sizeof(size_t));
    if (!t->shape) {
        free(t);
        return NULL;
    }

    // Calculate total size
    t->size = 1;
    for (size_t i = 0; i < ndim; i++) {
        t->shape[i] = shape[i];
        t->size *= shape[i];
    }

    // Allocate data
    t->data = malloc(t->size * sizeof(float));
    if (!t->data) {
        free(t->shape);
        free(t);
        return NULL;
    }

    return t;
}

tensor_t* tensor_create_1d(size_t n) {
    size_t shape[] = {n};
    return tensor_create(shape, 1);
}

tensor_t* tensor_create_2d(size_t rows, size_t cols) {
    size_t shape[] = {rows, cols};
    return tensor_create(shape, 2);
}

void tensor_free(tensor_t* t) {
    if (t) {
        free(t->data);
        free(t->shape);
        free(t);
    }
}

// === Tensor Info ===

size_t tensor_memory_usage(const tensor_t* t) {
    if (!t) return 0;
    return sizeof(tensor_t) + t->ndim * sizeof(size_t) + t->size * sizeof(float);
}

void tensor_print_shape(const tensor_t* t, const char* label) {
    if (!t) {
        printf("%s: NULL\n", label);
        return;
    }

    printf("%s: [", label);
    for (size_t i = 0; i < t->ndim; i++) {
        printf("%zu", t->shape[i]);
        if (i < t->ndim - 1) printf(", ");
    }
    printf("] (%zu elements, %.2f KB)\n", t->size, t->size * sizeof(float) / 1024.0f);
}

// === Basic Operations ===

void tensor_fill(tensor_t* t, float value) {
    if (!t) return;
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] = value;
    }
}

void tensor_copy(const tensor_t* src, tensor_t* dst) {
    if (!src || !dst) return;
    if (src->size != dst->size) return;
    memcpy(dst->data, src->data, src->size * sizeof(float));
}

void tensor_add(const tensor_t* a, const tensor_t* b, tensor_t* out) {
    if (!a || !b || !out) return;
    if (a->size != b->size || a->size != out->size) return;

    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] + b->data[i];
    }
}

void tensor_mul(const tensor_t* a, const tensor_t* b, tensor_t* out) {
    if (!a || !b || !out) return;
    if (a->size != b->size || a->size != out->size) return;

    for (size_t i = 0; i < a->size; i++) {
        out->data[i] = a->data[i] * b->data[i];
    }
}

void tensor_scale(tensor_t* t, float scalar) {
    if (!t) return;
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] *= scalar;
    }
}

void tensor_add_scalar(tensor_t* t, float scalar) {
    if (!t) return;
    for (size_t i = 0; i < t->size; i++) {
        t->data[i] += scalar;
    }
}

// === Vector Operations ===

float vec_dot(const float* a, const float* b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

float vec_norm(const float* v, size_t n) {
    return sqrtf(vec_dot(v, v, n));
}

void vec_normalize(float* v, size_t n) {
    float norm = vec_norm(v, n);
    if (norm > 1e-8f) {
        for (size_t i = 0; i < n; i++) {
            v[i] /= norm;
        }
    }
}

// === Matrix Operations ===

void matvec(const float* A, size_t m, size_t n, const float* x, float* y) {
    for (size_t i = 0; i < m; i++) {
        y[i] = vec_dot(&A[i * n], x, n);
    }
}

void matmul(const float* A, const float* B, float* C, size_t m, size_t k, size_t n) {
    // C[i,j] = sum_p A[i,p] * B[p,j]
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < n; j++) {
            float sum = 0.0f;
            for (size_t p = 0; p < k; p++) {
                sum += A[i * k + p] * B[p * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}

// === Activations ===

void relu(float* x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

void gelu(float* x, size_t n) {
    // GELU(x) ≈ x * 0.5 * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;

    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        float x3 = xi * xi * xi;
        float inner = sqrt_2_over_pi * (xi + coeff * x3);
        x[i] = 0.5f * xi * (1.0f + tanhf(inner));
    }
}

void silu(float* x, size_t n) {
    // SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    for (size_t i = 0; i < n; i++) {
        float xi = x[i];
        x[i] = xi / (1.0f + expf(-xi));
    }
}

void softmax(float* x, size_t n) {
    if (n == 0) return;

    // Find max for numerical stability
    float max_val = x[0];
    for (size_t i = 1; i < n; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    // Exp and sum
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    // Normalize
    if (sum > 0.0f) {
        for (size_t i = 0; i < n; i++) {
            x[i] /= sum;
        }
    }
}

// === Utility ===

void copy_floats(const float* src, float* dst, size_t n) {
    memcpy(dst, src, n * sizeof(float));
}

void zero_floats(float* dst, size_t n) {
    memset(dst, 0, n * sizeof(float));
}
