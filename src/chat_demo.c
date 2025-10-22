#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simulation/esp32_sim.h"
#include "tokenizer/tokenizer.h"
#include "inference/conversation.h"
#include "inference/tiny_model.h"

#define MAX_INPUT 256

void print_banner() {
    printf("\n");
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║              ESP32 Tiny LLM - Chat Demo                   ║\n");
    printf("║                  Chita-32 Conversando                      ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n");
    printf("\n");
    printf("Sistema: Chita-32 (26KB model, 2-bit ternary)\n");
    printf("Modo:    Pattern-based responses (PoC sin training completo)\n");
    printf("\n");
    printf("Comandos disponibles:\n");
    printf("  - hola, buenos dias, como estas\n");
    printf("  - luz on/off, temperatura, hora\n");
    printf("  - quien eres, que haces\n");
    printf("  - /stats  - Ver estadísticas\n");
    printf("  - /quit   - Salir\n");
    printf("\n");
    printf("═══════════════════════════════════════════════════════════\n\n");
}

void print_stats(tiny_model_t* model) {
    printf("\n═══════════════════════════════════════════════════════════\n");
    printf("Estadísticas del Modelo\n");
    printf("═══════════════════════════════════════════════════════════\n");

    size_t mem = tiny_model_memory_usage(model);
    printf("Memoria total: %zu bytes (%.2f KB)\n", mem, mem / 1024.0f);

    esp32_memory_stats_t stats = esp32_get_memory_stats();
    printf("\nMemoria ESP32 (simulada):\n");
    printf("  DRAM peak: %zu bytes (%.2f KB)\n",
           stats.dram_peak, stats.dram_peak / 1024.0f);
    printf("  Allocs: %llu, Frees: %llu\n",
           (unsigned long long)stats.alloc_count,
           (unsigned long long)stats.free_count);

    esp32_timing_stats_t timing = esp32_get_timing_stats();
    printf("\nTiming:\n");
    printf("  CPU cycles: %llu\n", (unsigned long long)timing.cpu_cycles);

    printf("═══════════════════════════════════════════════════════════\n\n");
}

void chat_loop(tiny_model_t* model) {
    char input[MAX_INPUT];
    int turn = 0;

    printf("Tú: ");
    fflush(stdout);

    while (fgets(input, sizeof(input), stdin)) {
        turn++;

        // Remove newline
        input[strcspn(input, "\n")] = 0;

        // Check for commands
        if (strcmp(input, "/quit") == 0 || strcmp(input, "/q") == 0) {
            printf("\nChita-32: Hasta luego!\n\n");
            break;
        }

        if (strcmp(input, "/stats") == 0) {
            print_stats(model);
            printf("Tú: ");
            fflush(stdout);
            continue;
        }

        // Skip empty input
        if (strlen(input) == 0) {
            printf("Tú: ");
            fflush(stdout);
            continue;
        }

        // Get response
        esp32_start_profile("response");

        const char* response = conversation_get_response(input);

        esp32_end_profile("response");

        printf("Chita-32: %s\n", response);

        // Show encoding demo every few turns
        if (turn % 5 == 0) {
            token_sequence_t* tokens = tokenizer_encode(input);
            if (tokens) {
                printf("          (tokenized: %zu tokens)\n", tokens->length);
                tokenizer_free_sequence(tokens);
            }
        }

        printf("\nTú: ");
        fflush(stdout);
    }
}

void demo_conversation_samples() {
    printf("Probando respuestas del sistema:\n");
    printf("─────────────────────────────────────────────────────────\n");

    const char* samples[] = {
        "hola",
        "como estas",
        "luz on",
        "temperatura",
        "quien eres",
        "gracias",
        "xyz123",  // Unknown
        NULL
    };

    for (int i = 0; samples[i] != NULL; i++) {
        const char* response = conversation_get_response(samples[i]);
        printf("  \"%s\" → \"%s\"\n", samples[i], response);
    }

    printf("─────────────────────────────────────────────────────────\n\n");
}

void demo_tokenization() {
    printf("Probando tokenización:\n");
    printf("─────────────────────────────────────────────────────────\n");

    const char* samples[] = {
        "Hola",
        "luz on",
        "Buenos dias!",
        NULL
    };

    for (int i = 0; samples[i] != NULL; i++) {
        token_sequence_t* tokens = tokenizer_encode(samples[i]);
        if (tokens) {
            printf("  \"%s\":\n", samples[i]);
            printf("    Tokens: %zu [", tokens->length);
            for (size_t j = 0; j < tokens->length && j < 10; j++) {
                printf("%d", tokens->tokens[j]);
                if (j < tokens->length - 1) printf(", ");
            }
            printf("]\n");

            char* decoded = tokenizer_decode(tokens->tokens, tokens->length);
            if (decoded) {
                printf("    Decoded: \"%s\"\n", decoded);
                free(decoded);
            }

            tokenizer_free_sequence(tokens);
        }
    }

    printf("─────────────────────────────────────────────────────────\n\n");
}

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    print_banner();

    // Initialize systems
    esp32_sim_init(false, 8 * 1024 * 1024);
    tokenizer_init();
    conversation_init();

    // Create model
    printf("Inicializando modelo Chita-32...\n");
    tiny_model_t* model = tiny_model_create();

    if (!model) {
        printf("Error: No se pudo crear el modelo\n");
        return 1;
    }

    tiny_model_init_patterns(model);

    size_t mem = tiny_model_memory_usage(model);
    printf("✓ Modelo cargado: %.2f KB\n\n", mem / 1024.0f);

    // Run demos
    demo_conversation_samples();
    demo_tokenization();

    // Interactive chat
    printf("═══════════════════════════════════════════════════════════\n");
    printf("Modo Interactivo\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    chat_loop(model);

    // Cleanup
    tiny_model_free(model);

    // Print final stats
    printf("═══════════════════════════════════════════════════════════\n");
    printf("Resumen de Sesión\n");
    printf("═══════════════════════════════════════════════════════════\n");
    esp32_print_profile_report();
    esp32_print_memory_report();

    printf("\nGracias por probar Chita-32!\n");
    printf("Este es un PoC - el modelo real necesitará training completo.\n\n");

    return 0;
}
