#include "conversation.h"
#include <string.h>
#include <ctype.h>
#include <stdlib.h>

// Conversation patterns (Spanish & English)
static const conversation_rule_t rules[] = {
    // Greetings - Spanish
    {"hola", "Hola! Como estas?"},
    {"buenos dias", "Buenos dias! Como puedo ayudarte?"},
    {"buenas tardes", "Buenas tardes!"},
    {"buenas noches", "Buenas noches!"},
    {"que tal", "Todo bien, gracias!"},

    // Greetings - English
    {"hello", "Hello! How are you?"},
    {"hi", "Hi there!"},
    {"hey", "Hey! What's up?"},
    {"good morning", "Good morning!"},
    {"good afternoon", "Good afternoon!"},

    // Questions - Spanish
    {"como estas", "Estoy bien, gracias!"},
    {"que haces", "Soy un asistente en ESP32"},
    {"quien eres", "Soy Chita-32, un LLM tiny"},
    {"que eres", "Soy un modelo de lenguaje pequeno"},

    // Questions - English
    {"how are you", "I'm doing well, thanks!"},
    {"what are you", "I'm Chita-32, a tiny LLM"},
    {"who are you", "I'm a small language model"},

    // Commands - Spanish
    {"luz on", "OK, luz encendida"},
    {"luz off", "OK, luz apagada"},
    {"temperatura", "23 grados"},
    {"hora", "Son las 10:30"},

    // Commands - English
    {"light on", "OK, light on"},
    {"light off", "OK, light off"},
    {"temperature", "23 degrees"},
    {"time", "It's 10:30"},

    // Polite - Spanish
    {"gracias", "De nada!"},
    {"adios", "Hasta luego!"},
    {"chao", "Chao!"},

    // Polite - English
    {"thanks", "You're welcome!"},
    {"thank you", "You're welcome!"},
    {"bye", "Goodbye!"},
    {"goodbye", "See you later!"},

    // Default
    {NULL, "No entiendo. Prueba: hola, luz on, temperatura"}
};

static const size_t num_rules = sizeof(rules) / sizeof(rules[0]);

// Convert string to lowercase (in-place)
static void str_tolower(char* str) {
    for (char* p = str; *p; p++) {
        *p = tolower(*p);
    }
}

// Simple pattern matching (substring search)
static bool str_contains(const char* haystack, const char* needle) {
    return strstr(haystack, needle) != NULL;
}

void conversation_init(void) {
    // Nothing to initialize
}

const char* conversation_get_response(const char* input) {
    if (!input || strlen(input) == 0) {
        return "...";
    }

    // Normalize input
    char* normalized = strdup(input);
    if (!normalized) return "Error";

    str_tolower(normalized);

    // Match against patterns
    for (size_t i = 0; i < num_rules - 1; i++) {  // -1 to skip default
        if (rules[i].pattern && str_contains(normalized, rules[i].pattern)) {
            free(normalized);
            return rules[i].response;
        }
    }

    free(normalized);

    // Return default response
    return rules[num_rules - 1].response;
}

bool conversation_has_response(const char* input) {
    const char* response = conversation_get_response(input);
    return response != rules[num_rules - 1].response;  // Not default
}
