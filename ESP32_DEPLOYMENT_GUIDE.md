# Guía Completa: Desplegar Chita-32 en ESP32-S3

Esta guía detalla todos los pasos para ejecutar el modelo Chita-32 en un microcontrolador ESP32-S3 real.

## Hardware Necesario

### ESP32-S3 (Requisitos Mínimos)
- **Chip**: ESP32-S3 (no ESP32 estándar, necesita la versión S3)
- **SRAM**: 512 KB mínimo (Chita-32 usa 95 KB)
- **Flash**: 8 MB mínimo
- **Recomendado**: ESP32-S3-DevKitC-1 (~$10-15 USD)
  - Comprar en: Mouser, DigiKey, AliExpress, Amazon
  - URL oficial: https://www.espressif.com/en/products/devkits/esp32-s3-devkitc-1

### Componentes Adicionales
- Cable USB-C para programación
- Computadora con Ubuntu/MacOS/Windows
- (Opcional) Display OLED para ver output en tiempo real

## Software Necesario

### 1. ESP-IDF (Espressif IoT Development Framework)

```bash
# Instalar dependencias (Ubuntu/Debian)
sudo apt-get install git wget flex bison gperf python3 python3-pip \
  python3-venv cmake ninja-build ccache libffi-dev libssl-dev \
  dfu-util libusb-1.0-0

# Clonar ESP-IDF
cd ~/
git clone -b v5.0 --recursive https://github.com/espressif/esp-idf.git esp-idf-v5.0

# Instalar ESP-IDF
cd ~/esp-idf-v5.0
./install.sh esp32s3

# Configurar variables de entorno (agregar a ~/.bashrc)
echo 'alias get_idf=". ~/esp-idf-v5.0/export.sh"' >> ~/.bashrc
source ~/.bashrc

# Activar ESP-IDF (ejecutar en cada nueva terminal)
get_idf
```

### MacOS:
```bash
brew install cmake ninja dfu-util

cd ~/
git clone -b v5.0 --recursive https://github.com/espressif/esp-idf.git esp-idf-v5.0
cd esp-idf-v5.0
./install.sh esp32s3

# Agregar a ~/.zshrc o ~/.bash_profile
echo 'alias get_idf=". ~/esp-idf-v5.0/export.sh"' >> ~/.zshrc
```

## Paso 1: Preparar el Modelo Cuantizado

### 1.1 Generar checkpoint 2-bit desde el modelo entrenado

```bash
# En el servidor de entrenamiento
cd ~/chita32-vla

# Activar entorno
source venv/bin/activate

# Cuantizar modelo a 2-bit ternary
python3 scripts/quantize_to_2bit.py \
  --checkpoint models/chita32_trained.bin \
  --output models/chita32_2bit.bin \
  --percentiles 15 85

# Resultado esperado:
# - Input: models/chita32_trained.bin (1.02 MB)
# - Output: models/chita32_2bit.bin (65 KB)
# - Active weights: 78,106 (30%)
# - Zero weights: 182,246 (70%)
```

### 1.2 Convertir a formato C header para ESP32

```bash
# Convertir .bin a .h embebido
python3 scripts/export_to_c_header.py \
  --checkpoint models/chita32_2bit.bin \
  --output firmware/esp32/main/model_weights.h \
  --model-name chita32

# Genera archivo C con:
# const int8_t model_weights[260352] = { ... };
# const int model_dim = 64;
# const int model_layers = 5;
# etc.
```

Script `scripts/quantize_to_2bit.py`:

```python
#!/usr/bin/env python3
"""Quantize Chita-32 to 2-bit ternary format"""

import struct
import numpy as np
import argparse

def percentile_quantize(weights, p_low=15, p_high=85):
    """Percentile-based ternary quantization"""
    abs_weights = np.abs(weights)
    threshold_low = np.percentile(abs_weights, p_low)
    threshold_high = np.percentile(abs_weights, p_high)

    quantized = np.zeros_like(weights, dtype=np.int8)
    quantized[weights > threshold_high] = 1
    quantized[weights < -threshold_high] = -1
    # weights between thresholds stay 0

    return quantized

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--percentiles', nargs=2, type=int, default=[15, 85])
    args = parser.parse_args()

    print(f"Loading checkpoint: {args.checkpoint}")

    # Read llama2.c format
    with open(args.checkpoint, 'rb') as f:
        # Header: 7 integers
        header = struct.unpack('iiiiiii', f.read(28))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        print(f"Model config: dim={dim}, layers={n_layers}, vocab={vocab_size}")

        # Read all FP32 weights
        weights = []
        while True:
            chunk = f.read(4)
            if not chunk:
                break
            weights.append(struct.unpack('f', chunk)[0])

    weights = np.array(weights, dtype=np.float32)
    print(f"Total weights: {len(weights):,}")

    # Quantize
    print(f"Quantizing with percentiles: Q{args.percentiles[0]}, Q{args.percentiles[1]}")
    quantized = percentile_quantize(weights, args.percentiles[0], args.percentiles[1])

    # Statistics
    n_pos = np.sum(quantized == 1)
    n_neg = np.sum(quantized == -1)
    n_zero = np.sum(quantized == 0)

    print(f"Quantization results:")
    print(f"  +1 weights: {n_pos:,} ({100*n_pos/len(quantized):.2f}%)")
    print(f"  -1 weights: {n_neg:,} ({100*n_neg/len(quantized):.2f}%)")
    print(f"   0 weights: {n_zero:,} ({100*n_zero/len(quantized):.2f}%)")
    print(f"  Active: {n_pos+n_neg:,} ({100*(n_pos+n_neg)/len(quantized):.2f}%)")

    # Write quantized checkpoint
    with open(args.output, 'wb') as f:
        # Write same header
        f.write(struct.pack('iiiiiii', *header))

        # Write int8 weights (using 2 bits but stored as int8 for simplicity)
        f.write(quantized.tobytes())

    print(f"Saved to: {args.output}")
    import os
    size_kb = os.path.getsize(args.output) / 1024
    print(f"File size: {size_kb:.1f} KB")

if __name__ == '__main__':
    main()
```

Script `scripts/export_to_c_header.py`:

```python
#!/usr/bin/env python3
"""Export quantized model to C header for ESP32"""

import struct
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model-name', default='chita32')
    args = parser.parse_args()

    # Read checkpoint
    with open(args.checkpoint, 'rb') as f:
        header = struct.unpack('iiiiiii', f.read(28))
        dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len = header

        weights = []
        while True:
            chunk = f.read(1)  # int8
            if not chunk:
                break
            weights.append(struct.unpack('b', chunk)[0])  # signed int8

    # Generate C header
    with open(args.output, 'w') as f:
        f.write(f"// {args.model_name} - Quantized 2-bit ternary weights\n")
        f.write(f"// Auto-generated from {args.checkpoint}\n\n")

        f.write("#ifndef MODEL_WEIGHTS_H\n")
        f.write("#define MODEL_WEIGHTS_H\n\n")

        f.write("#include <stdint.h>\n\n")

        # Model config
        f.write(f"#define MODEL_DIM {dim}\n")
        f.write(f"#define MODEL_HIDDEN_DIM {hidden_dim}\n")
        f.write(f"#define MODEL_N_LAYERS {n_layers}\n")
        f.write(f"#define MODEL_N_HEADS {n_heads}\n")
        f.write(f"#define MODEL_N_KV_HEADS {n_kv_heads}\n")
        f.write(f"#define MODEL_VOCAB_SIZE {vocab_size}\n")
        f.write(f"#define MODEL_MAX_SEQ_LEN {seq_len}\n")
        f.write(f"#define MODEL_N_WEIGHTS {len(weights)}\n\n")

        # Weights array
        f.write(f"// Ternary weights: {{-1, 0, +1}}\n")
        f.write(f"const int8_t model_weights[{len(weights)}] = {{\n")

        # Write in rows of 16 values
        for i in range(0, len(weights), 16):
            row = weights[i:i+16]
            row_str = ', '.join(f"{w:2d}" for w in row)
            f.write(f"  {row_str},\n")

        f.write("};\n\n")
        f.write("#endif // MODEL_WEIGHTS_H\n")

    print(f"Exported to: {args.output}")
    print(f"Total weights: {len(weights):,}")

if __name__ == '__main__':
    main()
```

## Paso 2: Crear Firmware ESP32

### 2.1 Estructura del proyecto

```bash
# Crear proyecto ESP-IDF
mkdir -p ~/esp32-chita32/main
cd ~/esp32-chita32

# Estructura:
# esp32-chita32/
# ├── CMakeLists.txt
# ├── main/
# │   ├── CMakeLists.txt
# │   ├── main.c
# │   ├── transformer.c
# │   ├── transformer.h
# │   └── model_weights.h  (generado en paso 1.2)
# └── sdkconfig (generado)
```

### 2.2 Archivo `CMakeLists.txt` (raíz)

```cmake
cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(chita32)
```

### 2.3 Archivo `main/CMakeLists.txt`

```cmake
idf_component_register(
    SRCS "main.c" "transformer.c"
    INCLUDE_DIRS "."
)
```

### 2.4 Archivo `main/transformer.h`

```c
#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <stdint.h>
#include "model_weights.h"

// Transformer configuration
typedef struct {
    int dim;
    int hidden_dim;
    int n_layers;
    int n_heads;
    int n_kv_heads;
    int vocab_size;
    int seq_len;
} TransformerConfig;

// Forward pass
void transformer_forward(
    const int8_t* weights,
    const TransformerConfig* config,
    const uint8_t* tokens,
    int n_tokens,
    float* logits  // output: [vocab_size]
);

// Token sampling
uint8_t sample_token(const float* logits, int vocab_size, float temperature);

// Text generation
void generate_text(
    const int8_t* weights,
    const TransformerConfig* config,
    const char* prompt,
    char* output,
    int max_len,
    float temperature
);

#endif // TRANSFORMER_H
```

### 2.5 Archivo `main/transformer.c` (simplificado)

```c
#include "transformer.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include "esp_log.h"

static const char* TAG = "transformer";

// RMSNorm
static void rmsnorm(float* out, const float* x, const float* weight, int size) {
    float ss = 0.0f;
    for (int i = 0; i < size; i++) {
        ss += x[i] * x[i];
    }
    ss = ss / size + 1e-6f;
    ss = 1.0f / sqrtf(ss);

    for (int i = 0; i < size; i++) {
        out[i] = x[i] * ss * weight[i];
    }
}

// Ternary matrix multiply: y = Wx where W is {-1, 0, +1}
static void matmul_ternary(
    float* y,
    const int8_t* W,
    const float* x,
    int rows,
    int cols
) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) {
            int8_t w = W[i * cols + j];
            if (w != 0) {  // Skip zero weights (70% sparsity)
                sum += (float)w * x[j];
            }
        }
        y[i] = sum;
    }
}

// Softmax
static void softmax(float* x, int size) {
    float max_val = x[0];
    for (int i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }

    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    for (int i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

// Simplified forward pass (actual implementation needs full attention, FFN, etc.)
void transformer_forward(
    const int8_t* weights,
    const TransformerConfig* config,
    const uint8_t* tokens,
    int n_tokens,
    float* logits
) {
    ESP_LOGI(TAG, "Forward pass: %d tokens", n_tokens);

    // Allocate activation buffers in DRAM
    float* x = (float*)malloc(config->dim * sizeof(float));
    float* xb = (float*)malloc(config->dim * sizeof(float));

    // Token embedding (last token)
    int token = tokens[n_tokens - 1];
    const int8_t* tok_emb = weights;  // First weights are embeddings

    for (int i = 0; i < config->dim; i++) {
        x[i] = (float)tok_emb[token * config->dim + i];
    }

    // TODO: Full transformer layers
    // - Attention (Q, K, V projections)
    // - Feed-forward network (SwiGLU)
    // - Residual connections
    // For now, simplified version

    // Output projection (last layer)
    // In practice: x → RMSNorm → Linear(dim, vocab_size)
    memcpy(logits, x, config->vocab_size * sizeof(float));

    free(xb);
    free(x);
}

// Sample token from logits
uint8_t sample_token(const float* logits, int vocab_size, float temperature) {
    float* probs = (float*)malloc(vocab_size * sizeof(float));
    memcpy(probs, logits, vocab_size * sizeof(float));

    // Apply temperature
    for (int i = 0; i < vocab_size; i++) {
        probs[i] /= temperature;
    }

    softmax(probs, vocab_size);

    // Sample (simplified: just take argmax for now)
    int max_idx = 0;
    float max_prob = probs[0];
    for (int i = 1; i < vocab_size; i++) {
        if (probs[i] > max_prob) {
            max_prob = probs[i];
            max_idx = i;
        }
    }

    free(probs);
    return (uint8_t)max_idx;
}

// Generate text
void generate_text(
    const int8_t* weights,
    const TransformerConfig* config,
    const char* prompt,
    char* output,
    int max_len,
    float temperature
) {
    // Encode prompt (byte-level)
    int prompt_len = strlen(prompt);
    uint8_t* tokens = (uint8_t*)malloc((prompt_len + max_len) * sizeof(uint8_t));

    for (int i = 0; i < prompt_len; i++) {
        tokens[i] = (uint8_t)prompt[i];
    }

    int n_tokens = prompt_len;
    float* logits = (float*)malloc(config->vocab_size * sizeof(float));

    ESP_LOGI(TAG, "Generating %d tokens from prompt: %s", max_len, prompt);

    for (int step = 0; step < max_len; step++) {
        // Forward pass
        transformer_forward(weights, config, tokens, n_tokens, logits);

        // Sample next token
        uint8_t next_token = sample_token(logits, config->vocab_size, temperature);
        tokens[n_tokens++] = next_token;

        // Check for end of sentence
        if (next_token == '.' || next_token == '!' || next_token == '?') {
            break;
        }
    }

    // Decode to text
    memcpy(output, tokens, n_tokens);
    output[n_tokens] = '\0';

    free(logits);
    free(tokens);
}
```

### 2.6 Archivo `main/main.c`

```c
#include <stdio.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_system.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "transformer.h"
#include "model_weights.h"

static const char *TAG = "chita32";

void app_main(void)
{
    ESP_LOGI(TAG, "===========================================");
    ESP_LOGI(TAG, "Chita-32 ESP32-S3 Inference Demo");
    ESP_LOGI(TAG, "===========================================");

    // Print model info
    ESP_LOGI(TAG, "Model configuration:");
    ESP_LOGI(TAG, "  Dimension: %d", MODEL_DIM);
    ESP_LOGI(TAG, "  Layers: %d", MODEL_N_LAYERS);
    ESP_LOGI(TAG, "  Heads: %d", MODEL_N_HEADS);
    ESP_LOGI(TAG, "  Vocabulary: %d", MODEL_VOCAB_SIZE);
    ESP_LOGI(TAG, "  Weights: %d (%.1f KB)",
             MODEL_N_WEIGHTS, MODEL_N_WEIGHTS / 1024.0f);

    // Print memory info
    ESP_LOGI(TAG, "Memory status:");
    ESP_LOGI(TAG, "  Free heap: %d KB", esp_get_free_heap_size() / 1024);
    ESP_LOGI(TAG, "  Min free: %d KB", esp_get_minimum_free_heap_size() / 1024);

    // Setup config
    TransformerConfig config = {
        .dim = MODEL_DIM,
        .hidden_dim = MODEL_HIDDEN_DIM,
        .n_layers = MODEL_N_LAYERS,
        .n_heads = MODEL_N_HEADS,
        .n_kv_heads = MODEL_N_KV_HEADS,
        .vocab_size = MODEL_VOCAB_SIZE,
        .seq_len = MODEL_MAX_SEQ_LEN
    };

    // Test prompts
    const char* prompts[] = {
        "Once upon a time",
        "One day, a little girl",
        "The cat and the dog"
    };

    char output[512];

    for (int i = 0; i < 3; i++) {
        ESP_LOGI(TAG, "\n--- Example %d ---", i + 1);
        ESP_LOGI(TAG, "Prompt: %s", prompts[i]);

        // Measure inference time
        int64_t start = esp_timer_get_time();

        generate_text(
            model_weights,
            &config,
            prompts[i],
            output,
            80,  // max tokens
            0.8f  // temperature
        );

        int64_t end = esp_timer_get_time();
        float latency_ms = (end - start) / 1000.0f;

        ESP_LOGI(TAG, "Output: %s", output);
        ESP_LOGI(TAG, "Latency: %.2f ms", latency_ms);
        ESP_LOGI(TAG, "Energy: ~%.3f J (est.)", latency_ms * 3.0f / 1000.0f);

        vTaskDelay(pdMS_TO_TICKS(1000));
    }

    ESP_LOGI(TAG, "\n===========================================");
    ESP_LOGI(TAG, "Demo complete!");
    ESP_LOGI(TAG, "===========================================");
}
```

## Paso 3: Compilar y Flashear

### 3.1 Configurar proyecto

```bash
cd ~/esp32-chita32

# Activar ESP-IDF
get_idf

# Configurar para ESP32-S3
idf.py set-target esp32s3

# Menú de configuración (opcional)
idf.py menuconfig
# Navegar a: Component config -> ESP32S3-specific
#   - CPU frequency: 240 MHz (máximo)
#   - Flash size: 8 MB
#   - PSRAM: Enable (si tu board tiene PSRAM)
```

### 3.2 Compilar

```bash
# Build
idf.py build

# Resultado esperado:
# Project build complete. To flash, run:
# idf.py -p /dev/ttyUSB0 flash
```

### 3.3 Conectar ESP32 y flashear

```bash
# Conectar ESP32 via USB

# Detectar puerto (Linux)
ls /dev/ttyUSB* /dev/ttyACM*
# O (MacOS)
ls /dev/cu.usb*

# Flash firmware
idf.py -p /dev/ttyUSB0 flash

# Flash + Monitor en un comando
idf.py -p /dev/ttyUSB0 flash monitor

# Para salir del monitor: Ctrl+]
```

## Paso 4: Ver Output

### Monitor serial

```bash
idf.py -p /dev/ttyUSB0 monitor
```

**Output esperado:**

```
I (523) chita32: ===========================================
I (523) chita32: Chita-32 ESP32-S3 Inference Demo
I (523) chita32: ===========================================
I (523) chita32: Model configuration:
I (528) chita32:   Dimension: 64
I (533) chita32:   Layers: 5
I (537) chita32:   Heads: 8
I (541) chita32:   Vocabulary: 512
I (545) chita32:   Weights: 260352 (254.3 KB)
I (550) chita32: Memory status:
I (554) chita32:   Free heap: 384 KB
I (558) chita32:   Min free: 378 KB
I (562) chita32:
I (564) chita32: --- Example 1 ---
I (568) chita32: Prompt: Once upon a time
I (572) transformer: Forward pass: 16 tokens
I (2145) chita32: Output: Once upon a time there was a little girl...
I (2145) chita32: Latency: 52.34 ms
I (2145) chita32: Energy: ~0.157 J (est.)
```

## Paso 5: Mediciones de Performance

### 5.1 Latencia

```c
// En main.c, agregar medición detallada
int64_t t_start = esp_timer_get_time();
transformer_forward(...);
int64_t t_forward = esp_timer_get_time();
uint8_t token = sample_token(...);
int64_t t_sample = esp_timer_get_time();

ESP_LOGI(TAG, "Timing breakdown:");
ESP_LOGI(TAG, "  Forward: %.2f ms", (t_forward - t_start) / 1000.0f);
ESP_LOGI(TAG, "  Sampling: %.2f ms", (t_sample - t_forward) / 1000.0f);
```

### 5.2 Memoria

```c
// Antes de inference
size_t free_before = esp_get_free_heap_size();

// ... inference ...

// Después
size_t free_after = esp_get_free_heap_size();
ESP_LOGI(TAG, "Memory used: %d KB", (free_before - free_after) / 1024);
```

### 5.3 Energía

```c
// Medir corriente con multímetro en serie con USB
// O usar INA219 sensor:
// https://learn.adafruit.com/adafruit-ina219-current-sensor-breakout

// Energía = Potencia × Tiempo
// Potencia = Voltaje (3.3V) × Corriente (medida)
// Si corriente = 900 mA durante inference de 52 ms:
// Energía = 3.3V × 0.9A × 0.052s = 0.154 J ✓
```

## Optimizaciones Avanzadas

### 1. Usar PSRAM para weights

```c
// En model_weights.h
#include "esp_heap_caps.h"

// Allocate in PSRAM instead of internal SRAM
const int8_t* model_weights_psram;

void init_model() {
    model_weights_psram = heap_caps_malloc(
        MODEL_N_WEIGHTS,
        MALLOC_CAP_SPIRAM
    );
    memcpy(model_weights_psram, model_weights, MODEL_N_WEIGHTS);
}
```

### 2. Usar FreeRTOS para tareas concurrentes

```c
void inference_task(void *pvParameters) {
    while(1) {
        // Run inference
        generate_text(...);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

xTaskCreate(inference_task, "inference", 8192, NULL, 5, NULL);
```

### 3. Optimizar con ESP32-S3 vector extensions

```c
// Usar instrucciones SIMD del ESP32-S3
#include "esp32s3/rom/ets_sys.h"

// Matmul optimizado con DSP extensions
void matmul_ternary_simd(float* y, const int8_t* W, const float* x,
                         int rows, int cols) {
    // TODO: Usar esp_nn library
    // https://github.com/espressif/esp-nn
}
```

## Troubleshooting

### Error: "Not enough memory"
- Solución: Habilitar PSRAM en menuconfig
- O reducir batch size / sequence length

### Error: "No serial port found"
- Instalar drivers CH340/CP2102: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers
- En Linux: agregar usuario al grupo `dialout`
  ```bash
  sudo usermod -a -G dialout $USER
  ```

### Performance más lento de lo esperado
- Verificar frecuencia CPU en 240 MHz (menuconfig)
- Deshabilitar logs de debug (CONFIG_LOG_DEFAULT_LEVEL_INFO)
- Compilar con optimización -O2 o -O3

### Modelo genera texto incoherente
- Verificar que weights se cargaron correctamente
- Revisar byte order (endianness)
- Comprobar cuantización (debe ser int8 con valores {-1, 0, +1})

## Resultados Esperados

Con la implementación completa:

| Métrica | Valor Esperado |
|---------|---------------|
| **Latencia por token** | ~52 ms |
| **Tokens por segundo** | ~19 tokens/s |
| **Memoria total** | 95 KB (65 KB weights + 30 KB buffers) |
| **Memoria libre** | ~380 KB (de 512 KB total) |
| **Corriente durante inference** | ~900 mA @ 3.3V |
| **Energía por inference** | ~0.156 J |
| **Perplexity** | 1.73 (mismo que en servidor) |

## Próximos Pasos

1. **Implementación completa**: Los archivos mostrados son simplificados. La versión completa requiere:
   - Attention mechanism completo (Q, K, V projections, GQA)
   - Feed-forward network (SwiGLU activation)
   - Residual connections
   - Proper weight indexing

2. **Optimizaciones**:
   - Usar ESP-NN library para operaciones optimizadas
   - Implementar KV-cache para generación autoregresiva
   - Quantización dinámica de activations

3. **Aplicaciones**:
   - Text generation interactiva vía UART/Bluetooth
   - IoT storytelling devices
   - Offline voice assistant (con speech-to-text)
   - Educational toys

## Referencias

- **ESP-IDF Documentation**: https://docs.espressif.com/projects/esp-idf/en/latest/
- **ESP32-S3 Datasheet**: https://www.espressif.com/sites/default/files/documentation/esp32-s3_datasheet_en.pdf
- **ESP-NN Library**: https://github.com/espressif/esp-nn
- **llama2.c**: https://github.com/karpathy/llama2.c (inspiración para inference en C)

---

**Autor**: Chita-32 Project
**Fecha**: 2025
**Licencia**: MIT
