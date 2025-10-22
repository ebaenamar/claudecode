# ESP32 Tiny LLM - Modo Simulación

Implementación pionera de LLM ultra-compacto para ESP32-S3 con cuantización ternaria (2-bit).

## Arquitecturas Implementadas

### Chita-32 (≤32KB total)
- **Params**: ~28-31KB de pesos
- **Vocab**: 256 tokens
- **Contexto**: 48 tokens
- **Arquitectura**: d_model=48, 3 capas, 3 heads, FFN=96
- **Cuantización**: 2-bit ternario (lineales) + INT8 (embeddings)
- **RAM pico**: 20-28KB
- **Uso**: Comandos/respuestas cortas, asistente domótico

### Tartán-128 (Layer-swapping)
- **Params**: ~120-180KB total en Flash (32KB por capa)
- **Vocab**: 512 tokens
- **Contexto**: 64 tokens
- **Arquitectura**: d_model=64, 4 capas, 4 heads, FFN=128
- **RAM pico**: 32KB (1 capa activa + buffers)
- **Uso**: Conversación corta, más variación

## Características Innovadoras

✅ **Cuantización ternaria real** (2-bit): Valores {-1, 0, +1}
✅ **RMSNorm** en lugar de LayerNorm (menos compute)
✅ **Weight tying** (embedding = softmax output)
✅ **Layer-swapping** desde Flash (técnica "LLM in a Flash")
✅ **Modo simulación** para testing sin hardware

## Estructura del Proyecto

```
src/
├── core/
│   ├── tensor.h/c          # Tensor operations (INT8, ternary)
│   ├── quantization.h/c    # 2-bit ternary packing/unpacking
│   └── memory.h/c          # Memory allocator simulation
├── model/
│   ├── transformer.h/c     # Micro-Transformer architecture
│   ├── attention.h/c       # Multi-head attention
│   ├── rmsnorm.h/c         # RMSNorm implementation
│   └── ffn.h/c             # Feed-forward network
├── inference/
│   ├── forward.h/c         # Forward pass
│   ├── decode.h/c          # Token generation (top-k/top-p)
│   └── layer_swap.h/c      # Flash layer-swapping
├── tokenizer/
│   ├── tokenizer.h/c       # Byte-level tokenizer
│   └── slots.h/c           # Slot system (<SLOT:LOCATION>)
├── simulation/
│   ├── esp32_sim.h/c       # ESP32-S3 constraints simulator
│   ├── flash_sim.h/c       # QSPI Flash timing simulation
│   └── profiler.h/c        # Memory/latency profiling
└── training/
    ├── export.py           # PyTorch → quantized weights
    └── vocab_builder.py    # Vocabulary construction
```

## Compilación y Ejecución

### Modo Simulación (sin hardware)

```bash
# Compilar para tu sistema (x86/ARM)
make simulation

# Ejecutar Chita-32
./build/chita32_sim --prompt "hola" --profile

# Ejecutar Tartán-128
./build/tartan128_sim --prompt "cuéntame una historia" --profile
```

### Hardware Real (ESP32-S3)

```bash
# Configurar ESP-IDF
. $HOME/esp/esp-idf/export.sh

# Compilar y flashear
idf.py build
idf.py flash monitor
```

## Limitaciones Aceptadas

- Conversación corta y de dominio cerrado
- Sin razonamiento largo ni few-shot learning
- Adaptación offline (no online learning)
- Vocabulario limitado (256-512 tokens)

## Benchmark Estado del Arte

| Proyecto | Plataforma | Params | RAM | Tokens/s | Cuant |
|----------|-----------|--------|-----|----------|-------|
| Dave Bennett | ESP32-S3 | 260K | 1MB | 19 | INT8 |
| llama4micro | Cortex-M7 | ~1M | 64MB | 2.5 | INT8 |
| **Chita-32** | ESP32-S3 | ~100K | 28KB | TBD | 2-bit |
| **Tartán-128** | ESP32-S3 | ~400K | 32KB | TBD | 2-bit |

## Referencias

- [LLM in a Flash (Apple)](https://arxiv.org/abs/2312.11514) - Layer-swapping technique
- [esp32-llm (Dave Bennett)](https://github.com/DaveBben/esp32-llm) - SIMD optimizations
- [Optimizing Tiny Transformers on MCUs](https://arxiv.org/abs/2404.02945) - Quantization strategies
- RMSNorm: Used in LLaMA, PaLM, T5

## Estado del Proyecto

🟡 **En desarrollo** - Modo simulación funcional, pendiente validación en hardware
