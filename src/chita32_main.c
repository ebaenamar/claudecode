#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simulation/esp32_sim.h"
#include "core/quantization.h"
#include "core/tensor.h"
#include "model/rmsnorm.h"
#include "model/attention.h"

// Chita-32 Configuration
// d_model=48, 3 layers, 3 heads, FFN=96
// Target: ≤32KB total weights + ~28KB RAM peak

#define CHITA32_D_MODEL 48
#define CHITA32_N_LAYERS 3
#define CHITA32_N_HEADS 3
#define CHITA32_FFN_DIM 96
#define CHITA32_MAX_SEQ_LEN 48
#define CHITA32_VOCAB_SIZE 256

typedef struct {
    // Model dimensions
    size_t d_model;
    size_t n_layers;
    size_t n_heads;
    size_t ffn_dim;
    size_t max_seq_len;
    size_t vocab_size;

    // Embeddings (INT8 quantized)
    int8_tensor_t* token_embedding;  // [vocab_size x d_model]

    // Layers (simplified - just showing memory structure)
    attention_t** attention_layers;
    rmsnorm_t** norm_layers;

    // Output (weight tied with embedding)
    // No separate output layer - reuses token_embedding

} chita32_model_t;

void print_banner() {
    printf("╔════════════════════════════════════════════════════════════╗\n");
    printf("║          ESP32 Tiny LLM - Chita-32 Simulator              ║\n");
    printf("║                                                            ║\n");
    printf("║  Pioneering 2-bit Ternary Transformer for ESP32-S3        ║\n");
    printf("║  Target: ≤32KB weights, ~28KB RAM peak                    ║\n");
    printf("╚════════════════════════════════════════════════════════════╝\n\n");
}

void print_model_config() {
    printf("Model Configuration:\n");
    printf("  d_model:      %d\n", CHITA32_D_MODEL);
    printf("  n_layers:     %d\n", CHITA32_N_LAYERS);
    printf("  n_heads:      %d\n", CHITA32_N_HEADS);
    printf("  ffn_dim:      %d\n", CHITA32_FFN_DIM);
    printf("  max_seq_len:  %d tokens\n", CHITA32_MAX_SEQ_LEN);
    printf("  vocab_size:   %d\n", CHITA32_VOCAB_SIZE);
    printf("  quantization: 2-bit ternary (lineals) + INT8 (embeddings)\n\n");
}

void estimate_model_size() {
    printf("Estimated Model Size:\n");

    // Embeddings: vocab_size × d_model × INT8
    size_t embed_size = CHITA32_VOCAB_SIZE * CHITA32_D_MODEL;
    printf("  Embeddings (INT8):     %6zu bytes (%.2f KB)\n",
           embed_size, embed_size / 1024.0f);

    // Per-layer size (ternary 2-bit)
    // Attention: 4 × (d_model × d_model) = 4 × 48×48 = 9,216 params
    size_t attn_params = 4 * CHITA32_D_MODEL * CHITA32_D_MODEL;
    size_t attn_size = ternary_packed_size(attn_params);

    // FFN: 2 × (d_model × ffn_dim) = 2 × 48×96 = 9,216 params
    size_t ffn_params = 2 * CHITA32_D_MODEL * CHITA32_FFN_DIM;
    size_t ffn_size = ternary_packed_size(ffn_params);

    size_t layer_size = attn_size + ffn_size;
    printf("  Per Layer (2-bit):     %6zu bytes (%.2f KB)\n",
           layer_size, layer_size / 1024.0f);
    printf("    - Attention:         %6zu bytes\n", attn_size);
    printf("    - FFN:               %6zu bytes\n", ffn_size);

    // Total layers
    size_t all_layers = layer_size * CHITA32_N_LAYERS;
    printf("  All Layers (%d):       %6zu bytes (%.2f KB)\n",
           CHITA32_N_LAYERS, all_layers, all_layers / 1024.0f);

    // Norms (FP32 for simplicity, could be FP16)
    size_t norm_size = CHITA32_N_LAYERS * CHITA32_D_MODEL * sizeof(float);
    printf("  Norms (FP32):          %6zu bytes (%.2f KB)\n",
           norm_size, norm_size / 1024.0f);

    // Total
    size_t total = embed_size + all_layers + norm_size;
    printf("  ───────────────────────────────────────────\n");
    printf("  TOTAL:                 %6zu bytes (%.2f KB)\n\n",
           total, total / 1024.0f);

    if (total <= 32 * 1024) {
        printf("✓ Model fits within 32KB target!\n\n");
    } else {
        printf("✗ Model exceeds 32KB target (%.1f KB over)\n\n",
               (total - 32*1024) / 1024.0f);
    }
}

void test_quantization() {
    printf("═══════════════════════════════════════════════════════════\n");
    printf("Testing 2-bit Ternary Quantization\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    esp32_start_profile("quantization");

    // Create test weights
    const size_t n = 1024;
    float* weights = malloc(n * sizeof(float));

    // Initialize with random values
    for (size_t i = 0; i < n; i++) {
        weights[i] = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    }

    printf("Original weights: %zu floats × 4 bytes = %zu bytes\n",
           n, n * sizeof(float));

    // Quantize to ternary
    ternary_weights_t* tw = quantize_to_ternary(weights, n);

    if (tw) {
        size_t ternary_size = ternary_weights_memory_usage(tw);
        printf("Ternary weights:  %zu bytes (%.1fx compression)\n",
               ternary_size, (float)(n * sizeof(float)) / ternary_size);

        // Analyze distribution
        ternary_stats_t stats = analyze_ternary_weights(tw);
        print_ternary_stats(&stats, "test weights");

        // Test reconstruction
        float mse = 0.0f;
        for (size_t i = 0; i < n; i++) {
            float reconstructed = get_ternary_weight_float(tw, i);
            float error = weights[i] - reconstructed;
            mse += error * error;
        }
        mse /= n;
        printf("\nReconstruction MSE: %.6f\n", mse);

        free_ternary_weights(tw);
    }

    free(weights);
    esp32_end_profile("quantization");

    printf("\n");
}

void test_rmsnorm() {
    printf("═══════════════════════════════════════════════════════════\n");
    printf("Testing RMSNorm\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    esp32_start_profile("rmsnorm");

    const size_t dim = CHITA32_D_MODEL;
    rmsnorm_t* norm = rmsnorm_create(dim, 1e-6f);

    if (norm) {
        printf("Created RMSNorm: dim=%zu, memory=%zu bytes\n",
               dim, rmsnorm_memory_usage(norm));

        // Test input
        float* x = malloc(dim * sizeof(float));
        for (size_t i = 0; i < dim; i++) {
            x[i] = (float)i / dim;
        }

        printf("Input range: [%.3f, %.3f]\n", x[0], x[dim-1]);

        // Apply normalization
        rmsnorm_forward(norm, x);

        printf("Output range: [%.3f, %.3f]\n", x[0], x[dim-1]);

        // Check variance is ~1
        float mean_sq = 0.0f;
        for (size_t i = 0; i < dim; i++) {
            mean_sq += x[i] * x[i];
        }
        mean_sq /= dim;
        printf("Mean squared: %.3f (should be ~1.0)\n", mean_sq);

        free(x);
        rmsnorm_free(norm);
    }

    esp32_end_profile("rmsnorm");
    printf("\n");
}

void test_attention() {
    printf("═══════════════════════════════════════════════════════════\n");
    printf("Testing Multi-Head Attention\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    esp32_start_profile("attention_init");

    attention_t* attn = attention_create(CHITA32_D_MODEL, CHITA32_N_HEADS,
                                         CHITA32_MAX_SEQ_LEN);

    if (attn) {
        printf("Created Attention:\n");
        printf("  d_model=%zu, n_heads=%zu, d_head=%zu\n",
               attn->d_model, attn->n_heads, attn->d_head);
        printf("  max_seq_len=%zu\n", attn->max_seq_len);

        // Initialize random weights
        attention_init_random_weights(attn, 42);

        size_t mem = attention_memory_usage(attn);
        printf("  Memory usage: %zu bytes (%.2f KB)\n", mem, mem / 1024.0f);

        esp32_end_profile("attention_init");

        // Test forward pass
        esp32_start_profile("attention_forward");

        const size_t seq_len = 8;
        float* x = malloc(seq_len * CHITA32_D_MODEL * sizeof(float));
        float* out = malloc(seq_len * CHITA32_D_MODEL * sizeof(float));

        // Random input
        for (size_t i = 0; i < seq_len * CHITA32_D_MODEL; i++) {
            x[i] = ((float)rand() / RAND_MAX - 0.5f);
        }

        printf("\nForward pass with seq_len=%zu...\n", seq_len);
        attention_forward(attn, x, seq_len, NULL, out);
        printf("✓ Forward pass complete\n");

        free(x);
        free(out);
        esp32_end_profile("attention_forward");

        attention_free(attn);
    }

    printf("\n");
}

void run_tests() {
    test_quantization();
    test_rmsnorm();
    test_attention();
}

int main(int argc, char** argv) {
    print_banner();

    // Initialize ESP32 simulation
    esp32_sim_init(false, 8 * 1024 * 1024);  // No PSRAM, 8MB Flash

    print_model_config();
    estimate_model_size();

    printf("═══════════════════════════════════════════════════════════\n");
    printf("Running Component Tests\n");
    printf("═══════════════════════════════════════════════════════════\n\n");

    run_tests();

    // Print reports
    esp32_print_profile_report();
    esp32_print_memory_report();

    // Validate constraints
    if (esp32_validate_memory_constraints()) {
        printf("✓ All memory constraints satisfied!\n");
    } else {
        printf("✗ Memory constraints violated\n");
    }

    printf("\n");
    printf("Chita-32 simulation complete.\n");
    printf("Next steps:\n");
    printf("  - Train model and export weights\n");
    printf("  - Implement full transformer with FFN layers\n");
    printf("  - Add tokenizer and inference loop\n");
    printf("  - Port to ESP32-S3 hardware\n\n");

    return 0;
}
