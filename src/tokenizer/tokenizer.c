#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

void tokenizer_init(void) {
    // Nothing to initialize for byte-level tokenizer
}

token_sequence_t* tokenizer_encode(const char* text) {
    if (!text) return NULL;

    size_t text_len = strlen(text);
    token_sequence_t* seq = malloc(sizeof(token_sequence_t));
    if (!seq) return NULL;

    // Allocate with room for START and END tokens
    seq->capacity = text_len + 3;
    seq->tokens = malloc(seq->capacity * sizeof(int32_t));
    if (!seq->tokens) {
        free(seq);
        return NULL;
    }

    seq->length = 0;

    // Add START token
    seq->tokens[seq->length++] = TOK_START;

    // Convert each byte to token (offset by TOK_FIRST_CHAR)
    for (size_t i = 0; i < text_len; i++) {
        uint8_t byte = (uint8_t)text[i];

        // Map ASCII byte to token space
        if (byte < TOK_FIRST_CHAR) {
            // Control characters → skip or map to space
            seq->tokens[seq->length++] = ' ' + TOK_FIRST_CHAR;
        } else if (byte < 256) {
            seq->tokens[seq->length++] = byte;
        }
    }

    // Add END token
    seq->tokens[seq->length++] = TOK_END;

    return seq;
}

char* tokenizer_decode(const int32_t* tokens, size_t length) {
    if (!tokens || length == 0) return NULL;

    // Allocate output buffer (worst case: 1 byte per token)
    char* output = malloc(length + 1);
    if (!output) return NULL;

    size_t out_idx = 0;

    for (size_t i = 0; i < length; i++) {
        int32_t token = tokens[i];

        // Skip special tokens
        if (token == TOK_PAD || token == TOK_START || token == TOK_END) {
            continue;
        }

        // Convert token back to byte
        if (token >= TOK_FIRST_CHAR && token < 256) {
            output[out_idx++] = (char)token;
        }
    }

    output[out_idx] = '\0';
    return output;
}

void tokenizer_free_sequence(token_sequence_t* seq) {
    if (seq) {
        free(seq->tokens);
        free(seq);
    }
}

const char* tokenizer_token_to_string(int32_t token) {
    static char buf[32];

    if (token == TOK_PAD) return "<PAD>";
    if (token == TOK_START) return "<START>";
    if (token == TOK_END) return "<END>";

    if (token >= TOK_FIRST_CHAR && token < 256) {
        if (isprint(token)) {
            snprintf(buf, sizeof(buf), "'%c'", token);
        } else {
            snprintf(buf, sizeof(buf), "<%d>", token);
        }
        return buf;
    }

    return "<UNK>";
}

bool tokenizer_is_special(int32_t token) {
    return token < TOK_FIRST_CHAR;
}
