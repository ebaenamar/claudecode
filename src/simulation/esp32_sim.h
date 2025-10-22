#ifndef ESP32_SIM_H
#define ESP32_SIM_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

// ESP32-S3 Hardware Constraints Simulation
// ========================================
// This module simulates the memory and timing constraints of ESP32-S3
// to enable development and testing without physical hardware.

// Memory regions (ESP32-S3)
#define ESP32_IRAM_SIZE      (384 * 1024)   // 384 KB internal RAM
#define ESP32_DRAM_SIZE      (512 * 1024)   // 512 KB data RAM
#define ESP32_PSRAM_SIZE     (2 * 1024 * 1024)  // 2 MB PSRAM (optional)
#define ESP32_FLASH_SIZE     (8 * 1024 * 1024)  // 8 MB Flash

// Timing characteristics (CPU @ 240 MHz)
#define ESP32_CPU_FREQ_MHZ   240
#define ESP32_PSRAM_FREQ_MHZ 80
#define ESP32_FLASH_FREQ_MHZ 80

// Memory tracking
typedef struct {
    size_t iram_used;
    size_t iram_peak;
    size_t dram_used;
    size_t dram_peak;
    size_t psram_used;
    size_t psram_peak;
    size_t flash_used;
    uint64_t alloc_count;
    uint64_t free_count;
} esp32_memory_stats_t;

// Timing tracking (microseconds)
typedef struct {
    uint64_t cpu_cycles;
    uint64_t flash_reads;
    uint64_t flash_read_cycles;
    uint64_t psram_accesses;
    uint64_t psram_access_cycles;
} esp32_timing_stats_t;

// Initialize ESP32 simulation
void esp32_sim_init(bool enable_psram, size_t flash_size);

// Memory allocation (simulated with bounds checking)
void* esp32_malloc_dram(size_t size);
void* esp32_malloc_psram(size_t size);
void* esp32_malloc_flash(size_t size);  // For read-only data
void esp32_free(void* ptr);

// Memory info
size_t esp32_get_free_dram(void);
size_t esp32_get_free_psram(void);
esp32_memory_stats_t esp32_get_memory_stats(void);
void esp32_reset_memory_stats(void);

// Timing simulation
void esp32_tick_cycles(uint64_t cycles);
void esp32_simulate_flash_read(size_t bytes);
void esp32_simulate_psram_access(size_t bytes);
esp32_timing_stats_t esp32_get_timing_stats(void);
void esp32_reset_timing_stats(void);

// Convenience: measure execution time
uint64_t esp32_get_micros(void);  // Current time in microseconds
void esp32_delay_us(uint64_t us);

// Profiling helpers
void esp32_start_profile(const char* label);
void esp32_end_profile(const char* label);
void esp32_print_profile_report(void);

// Assertions for constraint validation
bool esp32_validate_memory_constraints(void);
void esp32_print_memory_report(void);

#endif // ESP32_SIM_H
