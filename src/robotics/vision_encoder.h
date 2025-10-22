#ifndef VISION_ENCODER_H
#define VISION_ENCODER_H

#include <stdint.h>
#include <stddef.h>
#include "../core/quantization.h"
#include "../model/rmsnorm.h"

// Vision Encoder for Chita-32-VLA
// ================================
// Converts 64x64 RGB images to 64 visual tokens
// Compatible with language model embedding space (d_model=48)

#define VIS_IMAGE_SIZE 64      // 64x64 input image
#define VIS_PATCH_SIZE 8       // 8x8 patches
#define VIS_NUM_PATCHES 64     // (64/8)^2 = 64 patches
#define VIS_CHANNELS 3         // RGB
#define VIS_EMBED_DIM 48       // Match language model

// Image tensor (64x64x3 RGB)
typedef struct {
    uint8_t data[VIS_IMAGE_SIZE * VIS_IMAGE_SIZE * VIS_CHANNELS];
} image_t;

// Vision encoder model
typedef struct {
    size_t image_size;         // 64
    size_t patch_size;         // 8
    size_t num_patches;        // 64
    size_t embed_dim;          // 48

    // Patch embedding: [patch_size * patch_size * channels] -> embed_dim
    // 8*8*3 = 192 inputs, 48 outputs = 9,216 weights
    ternary_weights_t* patch_embed;

    // Positional embedding: [num_patches] -> embed_dim
    // 64 positions × 48 dim = 3,072 weights
    ternary_weights_t* pos_embed;

    // Layer normalization
    rmsnorm_t* norm;

    // Workspace buffers
    float* patch_buf;    // Flattened patch [192]
    float* embed_buf;    // Patch embedding [48]

} vision_encoder_t;

// Visual tokens output (64 patches × 48 dim)
typedef struct {
    float* tokens;      // [64 x 48] embeddings
    size_t num_tokens;  // 64
    size_t embed_dim;   // 48
} visual_tokens_t;

// === Vision Encoder Functions ===

// Create vision encoder
vision_encoder_t* vision_encoder_create(void);

// Free vision encoder
void vision_encoder_free(vision_encoder_t* encoder);

// Initialize with random weights (for testing)
void vision_encoder_init_random(vision_encoder_t* encoder);

// Encode image to visual tokens
// Returns 64 tokens of dimension 48
visual_tokens_t* vision_encoder_forward(vision_encoder_t* encoder,
                                        const image_t* image);

// Free visual tokens
void visual_tokens_free(visual_tokens_t* tokens);

// === Utility Functions ===

// Load image from RGB array
image_t* image_from_rgb(const uint8_t* rgb_data, size_t width, size_t height);

// Resize image to 64x64 (bilinear interpolation)
image_t* image_resize(const uint8_t* rgb_data, size_t width, size_t height);

// Free image
void image_free(image_t* img);

// Extract patch from image (8x8 region)
void vision_extract_patch(const image_t* image, size_t patch_row, size_t patch_col,
                          float* patch_buf);

// Memory usage
size_t vision_encoder_memory_usage(const vision_encoder_t* encoder);

#endif // VISION_ENCODER_H
