#ifndef RMSNORM_H
#define RMSNORM_H

#include <stddef.h>

// RMSNorm: Root Mean Square Layer Normalization
// ==============================================
// Used in LLaMA, PaLM, T5 - more efficient than LayerNorm
//
// RMSNorm(x) = (x / RMS(x)) * γ
// where RMS(x) = sqrt(mean(x²) + ε)
//
// Benefits vs LayerNorm:
// - No mean calculation (cheaper)
// - No bias term (fewer parameters)
// - Similar performance in practice

typedef struct {
    float* weight;  // Learned scale parameters (γ)
    size_t dim;     // Feature dimension
    float eps;      // Small constant for numerical stability
} rmsnorm_t;

// Create RMSNorm layer
rmsnorm_t* rmsnorm_create(size_t dim, float eps);

// Free RMSNorm layer
void rmsnorm_free(rmsnorm_t* norm);

// Forward pass (in-place)
// x: [dim] input vector (modified in-place)
void rmsnorm_forward(const rmsnorm_t* norm, float* x);

// Forward pass (out-of-place)
// x: [dim] input vector
// out: [dim] output buffer
void rmsnorm_forward_out(const rmsnorm_t* norm, const float* x, float* out);

// Initialize weights (typically to 1.0)
void rmsnorm_init_weights(rmsnorm_t* norm, float value);

// Memory usage
size_t rmsnorm_memory_usage(const rmsnorm_t* norm);

#endif // RMSNORM_H
