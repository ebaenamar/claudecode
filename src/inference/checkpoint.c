#include "checkpoint.h"
#include "../core/quantization.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int8_t* checkpoint_unpack_ternary(const uint8_t* packed, size_t num_weights) {
    int8_t* unpacked = malloc(num_weights * sizeof(int8_t));
    if (!unpacked) return NULL;

    for (size_t i = 0; i < num_weights; i++) {
        size_t byte_idx = i / 4;
        size_t bit_pos = (i % 4) * 2;
        uint8_t two_bit = (packed[byte_idx] >> bit_pos) & 0b11;

        // Decode: 00→-1, 01→0, 10→+1
        if (two_bit == 0b00) {
            unpacked[i] = -1;
        } else if (two_bit == 0b01) {
            unpacked[i] = 0;
        } else if (two_bit == 0b10) {
            unpacked[i] = +1;
        } else {
            unpacked[i] = 0;  // fallback
        }
    }

    return unpacked;
}

int checkpoint_load_chita32(const char* filepath, tiny_model_t* model) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open checkpoint file: %s\n", filepath);
        return -1;
    }

    // Read magic number
    char magic[8];
    if (fread(magic, 1, 8, f) != 8) {
        fprintf(stderr, "Error: Failed to read magic number\n");
        fclose(f);
        return -1;
    }

    if (strncmp(magic, "CHITA32", 7) != 0) {
        fprintf(stderr, "Error: Invalid magic number (not a CHITA32 file)\n");
        fclose(f);
        return -1;
    }

    // Read header
    chita32_header_t header;
    if (fread(&header.dim, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.hidden_dim, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.n_layers, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.n_heads, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.vocab_size, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.seq_len, sizeof(int32_t), 1, f) != 1 ||
        fread(&header.scale, sizeof(float), 1, f) != 1 ||
        fread(&header.num_weights, sizeof(int32_t), 1, f) != 1) {
        fprintf(stderr, "Error: Failed to read header\n");
        fclose(f);
        return -1;
    }

    printf("Loaded CHITA32 checkpoint:\n");
    printf("  dim: %d\n", header.dim);
    printf("  hidden_dim: %d\n", header.hidden_dim);
    printf("  n_layers: %d\n", header.n_layers);
    printf("  n_heads: %d\n", header.n_heads);
    printf("  vocab_size: %d\n", header.vocab_size);
    printf("  seq_len: %d\n", header.seq_len);
    printf("  scale: %.6f\n", header.scale);
    printf("  num_weights: %d\n", header.num_weights);

    // Read packed weights
    size_t num_bytes = (header.num_weights + 3) / 4;
    uint8_t* packed = malloc(num_bytes);
    if (!packed) {
        fprintf(stderr, "Error: Out of memory\n");
        fclose(f);
        return -1;
    }

    if (fread(packed, 1, num_bytes, f) != num_bytes) {
        fprintf(stderr, "Error: Failed to read packed weights\n");
        free(packed);
        fclose(f);
        return -1;
    }

    fclose(f);

    // Unpack weights
    printf("\nUnpacking %zu bytes...\n", num_bytes);
    int8_t* ternary = checkpoint_unpack_ternary(packed, header.num_weights);
    free(packed);

    if (!ternary) {
        fprintf(stderr, "Error: Failed to unpack weights\n");
        return -1;
    }

    // NOTE: Model should be created with matching dimensions using
    // tiny_model_create_with_dims() before calling this function
    printf("Verifying model dimensions...\n");
    if (model->d_model != (size_t)header.dim ||
        model->vocab_size != (size_t)header.vocab_size) {
        fprintf(stderr, "Error: Model dimensions mismatch!\n");
        fprintf(stderr, "  Model: d_model=%zu, vocab_size=%zu\n",
                model->d_model, model->vocab_size);
        fprintf(stderr, "  Checkpoint: dim=%d, vocab_size=%d\n",
                header.dim, header.vocab_size);
        free(ternary);
        return -1;
    }

    // Convert to float and load into model
    // This is a simplified loader that assumes flat weight layout
    // In reality, we'd need to carefully map weights to model layers
    printf("Loading weights into model...\n");

    size_t offset = 0;

    // Load token embeddings (vocab_size x d_model)
    size_t embed_size = model->vocab_size * model->d_model;
    if (offset + embed_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < embed_size; i++) {
            model->token_embeddings[i] = (float)ternary[offset + i] * header.scale;
        }
        offset += embed_size;
        printf("  Loaded token embeddings: %zu weights\n", embed_size);
    }

    // Load attention weights
    size_t attn_size = model->d_model * model->d_model;

    // wq
    if (offset + attn_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < attn_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->wq->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->wq->num_weights = attn_size;
        model->wq->scale = header.scale;
        offset += attn_size;
        printf("  Loaded wq: %zu weights\n", attn_size);
    }

    // wk
    if (offset + attn_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < attn_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->wk->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->wk->num_weights = attn_size;
        model->wk->scale = header.scale;
        offset += attn_size;
        printf("  Loaded wk: %zu weights\n", attn_size);
    }

    // wv
    if (offset + attn_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < attn_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->wv->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->wv->num_weights = attn_size;
        model->wv->scale = header.scale;
        offset += attn_size;
        printf("  Loaded wv: %zu weights\n", attn_size);
    }

    // wo
    if (offset + attn_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < attn_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->wo->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->wo->num_weights = attn_size;
        model->wo->scale = header.scale;
        offset += attn_size;
        printf("  Loaded wo: %zu weights\n", attn_size);
    }

    // Load FFN weights
    size_t ffn1_size = model->d_model * (model->d_model * 2);
    size_t ffn2_size = (model->d_model * 2) * model->d_model;

    // w_ffn1
    if (offset + ffn1_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < ffn1_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->w_ffn1->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->w_ffn1->num_weights = ffn1_size;
        model->w_ffn1->scale = header.scale;
        offset += ffn1_size;
        printf("  Loaded w_ffn1: %zu weights\n", ffn1_size);
    }

    // w_ffn2
    if (offset + ffn2_size <= (size_t)header.num_weights) {
        for (size_t i = 0; i < ffn2_size; i++) {
            size_t byte_idx = i / 4;
            size_t bit_pos = (i % 4) * 2;
            int8_t val = ternary[offset + i];
            uint8_t two_bit = (val == -1) ? 0b00 : (val == 0) ? 0b01 : 0b10;
            model->w_ffn2->data[byte_idx] |= (two_bit << bit_pos);
        }
        model->w_ffn2->num_weights = ffn2_size;
        model->w_ffn2->scale = header.scale;
        offset += ffn2_size;
        printf("  Loaded w_ffn2: %zu weights\n", ffn2_size);
    }

    printf("\nCheckpoint loaded successfully! (%zu / %d weights used)\n",
           offset, header.num_weights);

    free(ternary);
    return 0;
}
