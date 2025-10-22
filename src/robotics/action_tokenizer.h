#ifndef ACTION_TOKENIZER_H
#define ACTION_TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// Action Tokenizer for 7-DOF Robot Arm
// ======================================
// Converts continuous robot actions to/from discrete tokens
// Supports gripper + 3D position + 3D orientation

// 7-DOF robot action (continuous values)
typedef struct {
    float gripper;              // 0.0 = closed, 1.0 = open
    float x, y, z;              // Position in meters [-1.0, +1.0]
    float roll, pitch, yaw;     // Orientation in radians [-π, +π]
} robot_action_t;

// Quantized action tokens (7 bytes total)
typedef struct {
    uint8_t gripper;            // 0-255 → [0.0, 1.0]
    uint8_t x, y, z;            // 0-255 → [-1.0, +1.0]
    uint8_t roll, pitch, yaw;   // 0-255 → [-π, +π]
} action_tokens_t;

// Action tokenizer configuration
typedef struct {
    // Position bounds (meters)
    float pos_min;              // Default: -1.0
    float pos_max;              // Default: +1.0

    // Orientation bounds (radians)
    float orient_min;           // Default: -π
    float orient_max;           // Default: +π

    // Gripper bounds
    float gripper_min;          // Default: 0.0 (closed)
    float gripper_max;          // Default: 1.0 (open)

} action_config_t;

// === Action Tokenizer Functions ===

// Create default configuration
action_config_t* action_config_create_default(void);

// Encode continuous action to tokens
action_tokens_t action_encode(const robot_action_t* action,
                              const action_config_t* config);

// Decode tokens to continuous action
robot_action_t action_decode(const action_tokens_t* tokens,
                             const action_config_t* config);

// === Utility Functions ===

// Quantize float to uint8 within bounds
uint8_t action_quantize_scalar(float value, float min_val, float max_val);

// Dequantize uint8 to float within bounds
float action_dequantize_scalar(uint8_t token, float min_val, float max_val);

// Clip action to valid bounds
void action_clip(robot_action_t* action, const action_config_t* config);

// Print action (for debugging)
void action_print(const robot_action_t* action);
void action_tokens_print(const action_tokens_t* tokens);

// Compute L2 distance between actions
float action_distance(const robot_action_t* a, const robot_action_t* b);

// Check if action is safe (within bounds)
bool action_is_safe(const robot_action_t* action, const action_config_t* config);

#endif // ACTION_TOKENIZER_H
