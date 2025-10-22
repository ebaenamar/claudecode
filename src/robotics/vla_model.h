#ifndef VLA_MODEL_H
#define VLA_MODEL_H

#include <stdint.h>
#include <stddef.h>
#include "vision_encoder.h"
#include "action_tokenizer.h"
#include "../inference/tiny_model.h"
#include "../tokenizer/tokenizer.h"
#include "../core/quantization.h"

// Chita-32-VLA: Vision-Language-Action Model
// ===========================================
// Complete VLA model for robot control on ESP32-S3
//
// Pipeline:
// 1. Vision encoder: Image (64x64) → 64 visual tokens
// 2. Language tokenizer: "pick up cup" → text tokens
// 3. Multimodal fusion: Concat [vision, language] → transformer
// 4. Action decoder: Hidden states → robot actions (7-DOF)

#define VLA_MAX_VISUAL_TOKENS 64    // From 64x64 image with 8x8 patches
#define VLA_MAX_TEXT_TOKENS 48      // Max language command length
#define VLA_MAX_TOTAL_TOKENS (VLA_MAX_VISUAL_TOKENS + VLA_MAX_TEXT_TOKENS)  // 112
#define VLA_ACTION_DIM 7            // Gripper + position (3) + orientation (3)

// VLA input (vision + language)
typedef struct {
    image_t* image;             // 64x64 RGB image
    const char* language;       // Text command (e.g., "pick up the red cup")
} vla_input_t;

// VLA output (robot action)
typedef struct {
    robot_action_t action;      // Continuous action values
    action_tokens_t tokens;     // Quantized tokens
    float confidence;           // Model confidence [0, 1]
} vla_output_t;

// Action decoder (maps transformer output to actions)
typedef struct {
    size_t hidden_dim;          // 48 (from transformer)
    size_t action_dim;          // 7 (robot DOF)

    // Linear projection: [hidden_dim] → [action_dim]
    ternary_weights_t* action_head;  // [48 x 7] = 336 weights

    // Per-dimension scaling and bias
    float* action_scales;       // [7] scale factors
    float* action_biases;       // [7] bias terms

    // Action configuration
    action_config_t* config;

} action_decoder_t;

// Complete VLA model
typedef struct {
    // Core components
    vision_encoder_t* vision;       // Vision encoder (image → tokens)
    tiny_model_t* transformer;      // Language model (shared)
    action_decoder_t* action;       // Action decoder (hidden → actions)

    // Modality embeddings
    float* vision_modality_embed;   // [48] for visual tokens
    float* text_modality_embed;     // [48] for text tokens

    // Workspace buffers
    float* fused_tokens;            // [112 x 48] for vision+text
    size_t* token_types;            // [112] modality indicators (0=vision, 1=text)

} vla_model_t;

// === VLA Model Functions ===

// Create VLA model
vla_model_t* vla_model_create(void);

// Free VLA model
void vla_model_free(vla_model_t* model);

// Initialize with random weights (for testing)
void vla_model_init_random(vla_model_t* model);

// Load VLA checkpoint
int vla_model_load_checkpoint(vla_model_t* model, const char* vision_path,
                              const char* transformer_path,
                              const char* action_path);

// Forward pass: (image, language) → robot action
vla_output_t* vla_model_forward(vla_model_t* model, const vla_input_t* input);

// Free VLA output
void vla_output_free(vla_output_t* output);

// === Action Decoder Functions ===

// Create action decoder
action_decoder_t* action_decoder_create(size_t hidden_dim, size_t action_dim);

// Free action decoder
void action_decoder_free(action_decoder_t* decoder);

// Decode hidden state to action
robot_action_t action_decoder_forward(action_decoder_t* decoder,
                                     const float* hidden_state);

// === Utility Functions ===

// Memory usage
size_t vla_model_memory_usage(const vla_model_t* model);

// Print model summary
void vla_model_print_summary(const vla_model_t* model);

// === Evaluation Functions ===

// Compute action prediction error
float vla_evaluate_action_error(const vla_output_t* pred,
                               const robot_action_t* true_action);

// Test model on single example
bool vla_test_single(vla_model_t* model,
                    const image_t* image,
                    const char* language,
                    const robot_action_t* expected_action,
                    float error_threshold);

#endif // VLA_MODEL_H
