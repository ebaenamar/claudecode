#include "tiny_model.h"
#include "../core/tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

tiny_model_t* tiny_model_create(void) {
    return tiny_model_create_with_dims(MODEL_D_MODEL, MODEL_VOCAB_SIZE, MODEL_MAX_SEQ_LEN);
}

tiny_model_t* tiny_model_create_with_dims(size_t d_model, size_t vocab_size, size_t max_seq_len) {
    tiny_model_t* model = calloc(1, sizeof(tiny_model_t));
    if (!model) return NULL;

    model->d_model = d_model;
    model->vocab_size = vocab_size;
    model->max_seq_len = max_seq_len;

    // Allocate embeddings
    model->token_embeddings = calloc(vocab_size * d_model, sizeof(float));
    if (!model->token_embeddings) {
        tiny_model_free(model);
        return NULL;
    }

    // Create norms
    model->norm1 = rmsnorm_create(d_model, 1e-6f);
    model->norm2 = rmsnorm_create(d_model, 1e-6f);
    model->final_norm = rmsnorm_create(d_model, 1e-6f);

    // Allocate buffers
    model->hidden_buf = malloc(max_seq_len * d_model * sizeof(float));
    model->attn_buf = malloc(d_model * sizeof(float));
    model->ffn_buf = malloc(d_model * 2 * sizeof(float));

    if (!model->norm1 || !model->norm2 || !model->final_norm ||
        !model->hidden_buf || !model->attn_buf || !model->ffn_buf) {
        tiny_model_free(model);
        return NULL;
    }

    return model;
}

void tiny_model_free(tiny_model_t* model) {
    if (!model) return;

    free(model->token_embeddings);
    rmsnorm_free(model->norm1);
    rmsnorm_free(model->norm2);
    rmsnorm_free(model->final_norm);
    free_ternary_weights(model->wq);
    free_ternary_weights(model->wk);
    free_ternary_weights(model->wv);
    free_ternary_weights(model->wo);
    free_ternary_weights(model->w_ffn1);
    free_ternary_weights(model->w_ffn2);
    free(model->hidden_buf);
    free(model->attn_buf);
    free(model->ffn_buf);
    free(model);
}

void tiny_model_init_patterns(tiny_model_t* model) {
    if (!model) return;

    // Initialize embeddings with simple pattern-based approach
    // Each token gets a unique but simple embedding
    for (size_t i = 0; i < MODEL_VOCAB_SIZE; i++) {
        for (size_t j = 0; j < MODEL_D_MODEL; j++) {
            // Simple positional pattern
            float val = sinf(i * 0.1f + j * 0.2f) * 0.1f;
            model->token_embeddings[i * MODEL_D_MODEL + j] = val;
        }
    }

    // Initialize weights with simple random patterns
    srand(42);

    size_t n_attn = MODEL_D_MODEL * MODEL_D_MODEL;
    float* temp = malloc(n_attn * sizeof(float));

    if (temp) {
        // Q, K, V, O weights
        for (size_t i = 0; i < n_attn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->wq = quantize_to_ternary(temp, n_attn);

        for (size_t i = 0; i < n_attn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->wk = quantize_to_ternary(temp, n_attn);

        for (size_t i = 0; i < n_attn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->wv = quantize_to_ternary(temp, n_attn);

        for (size_t i = 0; i < n_attn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->wo = quantize_to_ternary(temp, n_attn);

        free(temp);
    }

    // FFN weights (d_model x d_model*2 for simplicity)
    size_t n_ffn = MODEL_D_MODEL * MODEL_D_MODEL * 2;
    temp = malloc(n_ffn * sizeof(float));

    if (temp) {
        for (size_t i = 0; i < n_ffn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->w_ffn1 = quantize_to_ternary(temp, n_ffn);

        for (size_t i = 0; i < n_ffn; i++) temp[i] = ((float)rand()/RAND_MAX - 0.5f) * 0.1f;
        model->w_ffn2 = quantize_to_ternary(temp, n_ffn);

        free(temp);
    }
}

void tiny_model_forward(tiny_model_t* model, const int32_t* tokens, size_t n_tokens, float* logits) {
    if (!model || !tokens || !logits || n_tokens == 0) return;
    if (n_tokens > MODEL_MAX_SEQ_LEN) n_tokens = MODEL_MAX_SEQ_LEN;

    const size_t d = MODEL_D_MODEL;

    // Get last token embedding
    int32_t last_token = tokens[n_tokens - 1];
    if (last_token < 0 || last_token >= (int32_t)MODEL_VOCAB_SIZE) {
        // Invalid token - return uniform distribution
        for (size_t i = 0; i < MODEL_VOCAB_SIZE; i++) {
            logits[i] = 0.0f;
        }
        return;
    }

    float* x = model->hidden_buf;
    memcpy(x, &model->token_embeddings[last_token * d], d * sizeof(float));

    // Simplified single-layer forward pass
    // (In reality, you'd do full attention over sequence + residual connections)

    // Layer 1: Self-attention (simplified - just projection)
    if (model->wq && model->wo) {
        float* q = model->attn_buf;
        ternary_matvec(model->wq, d, d, x, q);
        rmsnorm_forward(model->norm1, q);
        ternary_matvec(model->wo, d, d, q, x);
    }

    // Layer 2: FFN
    if (model->w_ffn1 && model->w_ffn2) {
        float* ffn_hidden = model->ffn_buf;
        ternary_matvec(model->w_ffn1, d*2, d, x, ffn_hidden);
        silu(ffn_hidden, d*2);
        ternary_matvec(model->w_ffn2, d, d*2, ffn_hidden, x);
        rmsnorm_forward(model->norm2, x);
    }

    // Final norm
    rmsnorm_forward(model->final_norm, x);

    // Project to vocab (simplified - use embedding transpose)
    for (size_t i = 0; i < MODEL_VOCAB_SIZE; i++) {
        float* emb_i = &model->token_embeddings[i * d];
        logits[i] = vec_dot(x, emb_i, d);
    }
}

int32_t tiny_model_generate_token(tiny_model_t* model, const int32_t* context, size_t context_len) {
    float logits[MODEL_VOCAB_SIZE];
    tiny_model_forward(model, context, context_len, logits);

    // Greedy sampling: pick argmax
    int32_t best_token = 0;
    float best_score = logits[0];

    for (size_t i = 1; i < MODEL_VOCAB_SIZE; i++) {
        if (logits[i] > best_score) {
            best_score = logits[i];
            best_token = (int32_t)i;
        }
    }

    return best_token;
}

int32_t* tiny_model_generate(tiny_model_t* model, const int32_t* prompt, size_t prompt_len,
                             size_t max_new_tokens, size_t* out_len) {
    if (!model || !prompt || prompt_len == 0) {
        *out_len = 0;
        return NULL;
    }

    // Allocate output buffer
    size_t capacity = prompt_len + max_new_tokens;
    int32_t* output = malloc(capacity * sizeof(int32_t));
    if (!output) {
        *out_len = 0;
        return NULL;
    }

    // Copy prompt
    memcpy(output, prompt, prompt_len * sizeof(int32_t));
    size_t current_len = prompt_len;

    // Generate tokens
    for (size_t i = 0; i < max_new_tokens; i++) {
        int32_t next_token = tiny_model_generate_token(model, output, current_len);

        // Stop on END token
        if (next_token == 2) break;

        output[current_len++] = next_token;

        // Safety: don't exceed capacity
        if (current_len >= capacity) break;
    }

    *out_len = current_len;
    return output;
}

size_t tiny_model_memory_usage(const tiny_model_t* model) {
    if (!model) return 0;

    size_t total = sizeof(tiny_model_t);
    total += MODEL_VOCAB_SIZE * MODEL_D_MODEL * sizeof(float);  // embeddings

    if (model->norm1) total += rmsnorm_memory_usage(model->norm1);
    if (model->norm2) total += rmsnorm_memory_usage(model->norm2);
    if (model->final_norm) total += rmsnorm_memory_usage(model->final_norm);

    if (model->wq) total += ternary_weights_memory_usage(model->wq);
    if (model->wk) total += ternary_weights_memory_usage(model->wk);
    if (model->wv) total += ternary_weights_memory_usage(model->wv);
    if (model->wo) total += ternary_weights_memory_usage(model->wo);
    if (model->w_ffn1) total += ternary_weights_memory_usage(model->w_ffn1);
    if (model->w_ffn2) total += ternary_weights_memory_usage(model->w_ffn2);

    // Buffers
    total += MODEL_MAX_SEQ_LEN * MODEL_D_MODEL * sizeof(float);  // hidden_buf
    total += MODEL_D_MODEL * sizeof(float);  // attn_buf
    total += MODEL_D_MODEL * 2 * sizeof(float);  // ffn_buf

    return total;
}
