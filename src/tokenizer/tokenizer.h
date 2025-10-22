#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// Byte-level Tokenizer (Vocab 256)
// =================================
// Simplest possible tokenization: 1 byte = 1 token
// Works for ASCII and basic conversation in Spanish/English
//
// Special tokens:
// 0: <PAD>
// 1: <START>
// 2: <END>
// 3-255: ASCII/UTF-8 bytes

#define TOK_PAD 0
#define TOK_START 1
#define TOK_END 2
#define TOK_FIRST_CHAR 3

#define MAX_TOKENS 256

typedef struct {
    int32_t* tokens;
    size_t length;
    size_t capacity;
} token_sequence_t;

// Create tokenizer
void tokenizer_init(void);

// Encode text to tokens
token_sequence_t* tokenizer_encode(const char* text);

// Decode tokens to text
char* tokenizer_decode(const int32_t* tokens, size_t length);

// Free token sequence
void tokenizer_free_sequence(token_sequence_t* seq);

// Token utilities
const char* tokenizer_token_to_string(int32_t token);
bool tokenizer_is_special(int32_t token);

#endif // TOKENIZER_H
