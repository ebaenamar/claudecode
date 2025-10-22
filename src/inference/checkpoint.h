#ifndef CHECKPOINT_H
#define CHECKPOINT_H

#include <stdint.h>
#include <stddef.h>
#include "tiny_model.h"

// Checkpoint Loading
// ==================
// Load CHITA32 quantized checkpoint into model

typedef struct {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t vocab_size;
    int32_t seq_len;
    float scale;
    int32_t num_weights;
} chita32_header_t;

// Load CHITA32 checkpoint file
// Returns: 0 on success, -1 on error
int checkpoint_load_chita32(const char* filepath, tiny_model_t* model);

// Helper: unpack 2-bit ternary weights
// Returns: unpacked int8 array {-1, 0, +1} (caller must free)
int8_t* checkpoint_unpack_ternary(const uint8_t* packed, size_t num_weights);

#endif // CHECKPOINT_H
