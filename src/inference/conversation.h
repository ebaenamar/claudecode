#ifndef CONVERSATION_H
#define CONVERSATION_H

#include <stdbool.h>

// Pattern-based Conversation System
// ==================================
// Simple rule-based responses for PoC
// Works without full LLM training

typedef struct {
    const char* pattern;
    const char* response;
} conversation_rule_t;

// Initialize conversation system
void conversation_init(void);

// Get response for input (pattern matching)
const char* conversation_get_response(const char* input);

// Check if input matches a pattern
bool conversation_has_response(const char* input);

#endif // CONVERSATION_H
