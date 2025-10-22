#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "inference/tiny_model.h"
#include "inference/generative.h"
#include "inference/checkpoint.h"
#include "tokenizer/tokenizer.h"
#include "simulation/esp32_sim.h"

void print_usage(const char* prog) {
    printf("Chita-32 Generative Text Demo\n");
    printf("==============================\n\n");
    printf("Usage: %s [options] <checkpoint.bin>\n\n", prog);
    printf("Options:\n");
    printf("  --prompt \"text\"       Initial prompt (default: \"Once upon a time\")\n");
    printf("  --max-tokens N        Max tokens to generate (default: 50)\n");
    printf("  --temperature T       Temperature for sampling (default: 0.8)\n");
    printf("  --top-k K            Top-K sampling (default: 40)\n");
    printf("  --top-p P            Top-P nucleus sampling (default: 0.9)\n");
    printf("  --help               Show this help\n");
    printf("\n");
    printf("Example:\n");
    printf("  %s --prompt \"The cat\" --max-tokens 100 models/chita32_260k.bin\n", prog);
}

int main(int argc, char** argv) {
    fprintf(stderr, "DEBUG: gen_demo started\n");
    fflush(stderr);

    // Parse arguments
    const char* checkpoint_path = NULL;
    const char* prompt_text = "Once upon a time";
    int max_tokens = 50;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.9f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) {
            prompt_text = argv[++i];
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) {
            temperature = atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            top_p = atof(argv[++i]);
        } else if (argv[i][0] != '-') {
            checkpoint_path = argv[i];
        }
    }

    fprintf(stderr, "DEBUG: Finished parsing arguments\n");
    fflush(stderr);

    if (!checkpoint_path) {
        fprintf(stderr, "Error: No checkpoint file specified\n\n");
        print_usage(argv[0]);
        return 1;
    }

    fprintf(stderr, "DEBUG: Checkpoint path: %s\n", checkpoint_path);
    fflush(stderr);

    printf("\n");
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║            Chita-32 Generative Text Generation                ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n");
    printf("\n");

    fprintf(stderr, "DEBUG: About to call esp32_sim_init\n");
    fflush(stderr);

    // Initialize ESP32 simulator
    esp32_sim_init(true, 8 * 1024 * 1024);  // 2MB PSRAM, 8MB Flash

    fprintf(stderr, "DEBUG: esp32_sim_init completed\n");
    fflush(stderr);

    printf("ESP32-S3 Simulator initialized\n");
    printf("  DRAM: 512 KB\n");
    printf("  PSRAM: 2 MB\n");
    printf("  Flash: 8 MB\n");
    printf("\n");

    // Read checkpoint header to get dimensions
    printf("Reading checkpoint header: %s\n", checkpoint_path);
    FILE* f = fopen(checkpoint_path, "rb");
    if (!f) {
        fprintf(stderr, "Error: Cannot open checkpoint: %s\n", checkpoint_path);
        return 1;
    }

    // Skip magic (8 bytes)
    fseek(f, 8, SEEK_SET);

    // Read dimensions
    int32_t dim, hidden_dim, n_layers, n_heads, vocab_size, seq_len;
    fread(&dim, sizeof(int32_t), 1, f);
    fread(&hidden_dim, sizeof(int32_t), 1, f);
    fread(&n_layers, sizeof(int32_t), 1, f);
    fread(&n_heads, sizeof(int32_t), 1, f);
    fread(&vocab_size, sizeof(int32_t), 1, f);
    fread(&seq_len, sizeof(int32_t), 1, f);
    fclose(f);

    printf("Checkpoint dimensions: dim=%d, vocab=%d, seq_len=%d\n",
           dim, vocab_size, seq_len);

    // Create model with matching dimensions
    printf("Creating model with checkpoint dimensions...\n");
    tiny_model_t* model = tiny_model_create_with_dims(dim, vocab_size, seq_len);
    if (!model) {
        fprintf(stderr, "Error: Failed to create model\n");
        return 1;
    }

    // Load checkpoint
    printf("Loading checkpoint weights...\n");
    if (checkpoint_load_chita32(checkpoint_path, model) != 0) {
        fprintf(stderr, "Error: Failed to load checkpoint\n");
        tiny_model_free(model);
        return 1;
    }

    printf("\n");
    printf("Model loaded successfully!\n");
    size_t model_mem = tiny_model_memory_usage(model);
    printf("  Memory usage: %zu bytes (%.2f KB)\n", model_mem, model_mem / 1024.0f);
    printf("\n");

    // Initialize tokenizer
    tokenizer_init();

    // Configuration
    sample_config_t config = {
        .temperature = temperature,
        .top_k = top_k,
        .top_p = top_p,
        .max_tokens = max_tokens,
        .eos_token = 2  // END token
    };

    printf("Generation config:\n");
    printf("  Temperature: %.2f\n", config.temperature);
    printf("  Top-K: %d\n", config.top_k);
    printf("  Top-P: %.2f\n", config.top_p);
    printf("  Max tokens: %d\n", config.max_tokens);
    printf("\n");

    // Create generation state
    generation_state_t* gen_state = generation_create(model, config);
    if (!gen_state) {
        fprintf(stderr, "Error: Failed to create generation state\n");
        tiny_model_free(model);
        return 1;
    }

    // Encode prompt
    printf("Prompt: \"%s\"\n", prompt_text);
    token_sequence_t* prompt_tokens = tokenizer_encode(prompt_text);
    if (!prompt_tokens) {
        fprintf(stderr, "Error: Failed to encode prompt\n");
        generation_free(gen_state);
        tiny_model_free(model);
        return 1;
    }

    printf("Encoded to %zu tokens\n", prompt_tokens->length);
    printf("\n");
    printf("─────────────────────────────────────────────────────────────────\n");
    printf("Generated text:\n");
    printf("─────────────────────────────────────────────────────────────────\n");
    printf("%s", prompt_text);
    fflush(stdout);

    // Generate text
    size_t output_len = 0;
    int32_t* output_tokens = generation_generate(gen_state,
                                                  prompt_tokens->tokens,
                                                  prompt_tokens->length,
                                                  &output_len);

    if (output_tokens) {
        // Decode and print (skip prompt tokens)
        for (size_t i = prompt_tokens->length; i < output_len; i++) {
            char token_str[2] = {(char)output_tokens[i], '\0'};
            printf("%s", token_str);
            fflush(stdout);
        }

        printf("\n");
        printf("─────────────────────────────────────────────────────────────────\n");
        printf("\n");
        printf("Generation complete!\n");
        printf("  Total tokens: %zu (%zu prompt + %zu generated)\n",
               output_len, prompt_tokens->length, output_len - prompt_tokens->length);

        free(output_tokens);
    } else {
        fprintf(stderr, "\nError: Generation failed\n");
    }

    // Memory report
    printf("\n");
    esp32_print_memory_report();

    // Cleanup
    tokenizer_free_sequence(prompt_tokens);
    generation_free(gen_state);
    tiny_model_free(model);

    return 0;
}
