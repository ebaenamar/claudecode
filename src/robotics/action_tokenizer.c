#include "action_tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

action_config_t* action_config_create_default(void) {
    action_config_t* config = malloc(sizeof(action_config_t));
    if (!config) return NULL;

    config->pos_min = -1.0f;
    config->pos_max = 1.0f;
    config->orient_min = -(float)M_PI;
    config->orient_max = (float)M_PI;
    config->gripper_min = 0.0f;
    config->gripper_max = 1.0f;

    return config;
}

uint8_t action_quantize_scalar(float value, float min_val, float max_val) {
    // Clip to bounds
    if (value < min_val) value = min_val;
    if (value > max_val) value = max_val;

    // Normalize to [0, 1]
    float normalized = (value - min_val) / (max_val - min_val);

    // Quantize to [0, 255]
    int quantized = (int)(normalized * 255.0f + 0.5f);

    // Clip to uint8 range
    if (quantized < 0) quantized = 0;
    if (quantized > 255) quantized = 255;

    return (uint8_t)quantized;
}

float action_dequantize_scalar(uint8_t token, float min_val, float max_val) {
    // Normalize to [0, 1]
    float normalized = (float)token / 255.0f;

    // Scale to [min_val, max_val]
    return min_val + normalized * (max_val - min_val);
}

action_tokens_t action_encode(const robot_action_t* action,
                              const action_config_t* config) {
    action_tokens_t tokens;

    tokens.gripper = action_quantize_scalar(action->gripper,
                                            config->gripper_min,
                                            config->gripper_max);

    tokens.x = action_quantize_scalar(action->x,
                                     config->pos_min,
                                     config->pos_max);

    tokens.y = action_quantize_scalar(action->y,
                                     config->pos_min,
                                     config->pos_max);

    tokens.z = action_quantize_scalar(action->z,
                                     config->pos_min,
                                     config->pos_max);

    tokens.roll = action_quantize_scalar(action->roll,
                                        config->orient_min,
                                        config->orient_max);

    tokens.pitch = action_quantize_scalar(action->pitch,
                                         config->orient_min,
                                         config->orient_max);

    tokens.yaw = action_quantize_scalar(action->yaw,
                                       config->orient_min,
                                       config->orient_max);

    return tokens;
}

robot_action_t action_decode(const action_tokens_t* tokens,
                             const action_config_t* config) {
    robot_action_t action;

    action.gripper = action_dequantize_scalar(tokens->gripper,
                                              config->gripper_min,
                                              config->gripper_max);

    action.x = action_dequantize_scalar(tokens->x,
                                       config->pos_min,
                                       config->pos_max);

    action.y = action_dequantize_scalar(tokens->y,
                                       config->pos_min,
                                       config->pos_max);

    action.z = action_dequantize_scalar(tokens->z,
                                       config->pos_min,
                                       config->pos_max);

    action.roll = action_dequantize_scalar(tokens->roll,
                                          config->orient_min,
                                          config->orient_max);

    action.pitch = action_dequantize_scalar(tokens->pitch,
                                           config->orient_min,
                                           config->orient_max);

    action.yaw = action_dequantize_scalar(tokens->yaw,
                                         config->orient_min,
                                         config->orient_max);

    return action;
}

void action_clip(robot_action_t* action, const action_config_t* config) {
    // Clip gripper
    if (action->gripper < config->gripper_min) action->gripper = config->gripper_min;
    if (action->gripper > config->gripper_max) action->gripper = config->gripper_max;

    // Clip position
    if (action->x < config->pos_min) action->x = config->pos_min;
    if (action->x > config->pos_max) action->x = config->pos_max;

    if (action->y < config->pos_min) action->y = config->pos_min;
    if (action->y > config->pos_max) action->y = config->pos_max;

    if (action->z < config->pos_min) action->z = config->pos_min;
    if (action->z > config->pos_max) action->z = config->pos_max;

    // Clip orientation
    if (action->roll < config->orient_min) action->roll = config->orient_min;
    if (action->roll > config->orient_max) action->roll = config->orient_max;

    if (action->pitch < config->orient_min) action->pitch = config->orient_min;
    if (action->pitch > config->orient_max) action->pitch = config->orient_max;

    if (action->yaw < config->orient_min) action->yaw = config->orient_min;
    if (action->yaw > config->orient_max) action->yaw = config->orient_max;
}

void action_print(const robot_action_t* action) {
    printf("Robot Action:\n");
    printf("  Gripper: %.3f\n", action->gripper);
    printf("  Position: (%.3f, %.3f, %.3f)\n", action->x, action->y, action->z);
    printf("  Orientation: (r=%.3f, p=%.3f, y=%.3f)\n",
           action->roll, action->pitch, action->yaw);
}

void action_tokens_print(const action_tokens_t* tokens) {
    printf("Action Tokens:\n");
    printf("  Gripper: %u\n", tokens->gripper);
    printf("  Position: (%u, %u, %u)\n", tokens->x, tokens->y, tokens->z);
    printf("  Orientation: (r=%u, p=%u, y=%u)\n",
           tokens->roll, tokens->pitch, tokens->yaw);
}

float action_distance(const robot_action_t* a, const robot_action_t* b) {
    float dx = a->x - b->x;
    float dy = a->y - b->y;
    float dz = a->z - b->z;

    float droll = a->roll - b->roll;
    float dpitch = a->pitch - b->pitch;
    float dyaw = a->yaw - b->yaw;

    float dg = a->gripper - b->gripper;

    // L2 distance (weighted)
    return sqrtf(dx*dx + dy*dy + dz*dz +
                 0.5f * (droll*droll + dpitch*dpitch + dyaw*dyaw) +
                 0.1f * dg*dg);
}

bool action_is_safe(const robot_action_t* action, const action_config_t* config) {
    if (action->gripper < config->gripper_min || action->gripper > config->gripper_max)
        return false;

    if (action->x < config->pos_min || action->x > config->pos_max)
        return false;

    if (action->y < config->pos_min || action->y > config->pos_max)
        return false;

    if (action->z < config->pos_min || action->z > config->pos_max)
        return false;

    if (action->roll < config->orient_min || action->roll > config->orient_max)
        return false;

    if (action->pitch < config->orient_min || action->pitch > config->orient_max)
        return false;

    if (action->yaw < config->orient_min || action->yaw > config->orient_max)
        return false;

    return true;
}
