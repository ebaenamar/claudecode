#include "esp32_sim.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>

// Internal state
static struct {
    bool initialized;
    bool psram_enabled;
    size_t flash_size;

    esp32_memory_stats_t mem_stats;
    esp32_timing_stats_t timing_stats;

    struct timeval start_time;

    // Profile tracking (up to 32 concurrent profiles)
    struct {
        char label[64];
        uint64_t start_cycles;
        uint64_t total_cycles;
        uint32_t call_count;
    } profiles[32];
    int profile_count;

} g_esp32_sim;

// Initialize simulation
void esp32_sim_init(bool enable_psram, size_t flash_size) {
    memset(&g_esp32_sim, 0, sizeof(g_esp32_sim));

    g_esp32_sim.initialized = true;
    g_esp32_sim.psram_enabled = enable_psram;
    g_esp32_sim.flash_size = flash_size > 0 ? flash_size : ESP32_FLASH_SIZE;

    gettimeofday(&g_esp32_sim.start_time, NULL);

    printf("[ESP32-SIM] Initialized\n");
    printf("  DRAM: %zu KB\n", ESP32_DRAM_SIZE / 1024);
    printf("  PSRAM: %s (%zu MB)\n", enable_psram ? "enabled" : "disabled",
           enable_psram ? ESP32_PSRAM_SIZE / (1024*1024) : 0);
    printf("  Flash: %zu MB\n", g_esp32_sim.flash_size / (1024*1024));
    printf("  CPU: %d MHz\n\n", ESP32_CPU_FREQ_MHZ);
}

// Memory allocation implementations
void* esp32_malloc_dram(size_t size) {
    if (g_esp32_sim.mem_stats.dram_used + size > ESP32_DRAM_SIZE) {
        printf("[ESP32-SIM] ERROR: DRAM overflow! Requested %zu bytes, available %zu\n",
               size, ESP32_DRAM_SIZE - g_esp32_sim.mem_stats.dram_used);
        return NULL;
    }

    void* ptr = malloc(size);
    if (ptr) {
        g_esp32_sim.mem_stats.dram_used += size;
        if (g_esp32_sim.mem_stats.dram_used > g_esp32_sim.mem_stats.dram_peak) {
            g_esp32_sim.mem_stats.dram_peak = g_esp32_sim.mem_stats.dram_used;
        }
        g_esp32_sim.mem_stats.alloc_count++;
    }
    return ptr;
}

void* esp32_malloc_psram(size_t size) {
    if (!g_esp32_sim.psram_enabled) {
        printf("[ESP32-SIM] ERROR: PSRAM not enabled!\n");
        return NULL;
    }

    if (g_esp32_sim.mem_stats.psram_used + size > ESP32_PSRAM_SIZE) {
        printf("[ESP32-SIM] ERROR: PSRAM overflow! Requested %zu bytes, available %zu\n",
               size, ESP32_PSRAM_SIZE - g_esp32_sim.mem_stats.psram_used);
        return NULL;
    }

    void* ptr = malloc(size);
    if (ptr) {
        g_esp32_sim.mem_stats.psram_used += size;
        if (g_esp32_sim.mem_stats.psram_used > g_esp32_sim.mem_stats.psram_peak) {
            g_esp32_sim.mem_stats.psram_peak = g_esp32_sim.mem_stats.psram_used;
        }
        g_esp32_sim.mem_stats.alloc_count++;
    }
    return ptr;
}

void* esp32_malloc_flash(size_t size) {
    if (g_esp32_sim.mem_stats.flash_used + size > g_esp32_sim.flash_size) {
        printf("[ESP32-SIM] ERROR: Flash overflow! Requested %zu bytes, available %zu\n",
               size, g_esp32_sim.flash_size - g_esp32_sim.mem_stats.flash_used);
        return NULL;
    }

    void* ptr = malloc(size);
    if (ptr) {
        g_esp32_sim.mem_stats.flash_used += size;
        g_esp32_sim.mem_stats.alloc_count++;
    }
    return ptr;
}

void esp32_free(void* ptr) {
    if (ptr) {
        free(ptr);
        g_esp32_sim.mem_stats.free_count++;
    }
}

// Memory info
size_t esp32_get_free_dram(void) {
    return ESP32_DRAM_SIZE - g_esp32_sim.mem_stats.dram_used;
}

size_t esp32_get_free_psram(void) {
    if (!g_esp32_sim.psram_enabled) return 0;
    return ESP32_PSRAM_SIZE - g_esp32_sim.mem_stats.psram_used;
}

esp32_memory_stats_t esp32_get_memory_stats(void) {
    return g_esp32_sim.mem_stats;
}

void esp32_reset_memory_stats(void) {
    memset(&g_esp32_sim.mem_stats, 0, sizeof(g_esp32_sim.mem_stats));
}

// Timing simulation
void esp32_tick_cycles(uint64_t cycles) {
    g_esp32_sim.timing_stats.cpu_cycles += cycles;
}

void esp32_simulate_flash_read(size_t bytes) {
    g_esp32_sim.timing_stats.flash_reads++;
    // QSPI Flash @ 80 MHz: ~10 MB/s effective → ~100 ns/byte
    // At 240 MHz CPU: ~24 cycles/byte
    uint64_t cycles = (bytes * 24);
    g_esp32_sim.timing_stats.flash_read_cycles += cycles;
    esp32_tick_cycles(cycles);
}

void esp32_simulate_psram_access(size_t bytes) {
    g_esp32_sim.timing_stats.psram_accesses++;
    // PSRAM @ 80 MHz: ~3x slower than DRAM
    // Assume ~12 cycles/byte @ 240 MHz CPU
    uint64_t cycles = (bytes * 12);
    g_esp32_sim.timing_stats.psram_access_cycles += cycles;
    esp32_tick_cycles(cycles);
}

esp32_timing_stats_t esp32_get_timing_stats(void) {
    return g_esp32_sim.timing_stats;
}

void esp32_reset_timing_stats(void) {
    memset(&g_esp32_sim.timing_stats, 0, sizeof(g_esp32_sim.timing_stats));
}

// Time tracking
uint64_t esp32_get_micros(void) {
    struct timeval now;
    gettimeofday(&now, NULL);

    uint64_t elapsed_sec = now.tv_sec - g_esp32_sim.start_time.tv_sec;
    uint64_t elapsed_usec = now.tv_usec - g_esp32_sim.start_time.tv_usec;

    return elapsed_sec * 1000000 + elapsed_usec;
}

void esp32_delay_us(uint64_t us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000;
    ts.tv_nsec = (us % 1000000) * 1000;
    nanosleep(&ts, NULL);
}

// Profiling
void esp32_start_profile(const char* label) {
    if (g_esp32_sim.profile_count >= 32) return;

    int idx = g_esp32_sim.profile_count;
    strncpy(g_esp32_sim.profiles[idx].label, label, 63);
    g_esp32_sim.profiles[idx].start_cycles = g_esp32_sim.timing_stats.cpu_cycles;
    g_esp32_sim.profile_count++;
}

void esp32_end_profile(const char* label) {
    for (int i = 0; i < g_esp32_sim.profile_count; i++) {
        if (strcmp(g_esp32_sim.profiles[i].label, label) == 0) {
            uint64_t elapsed = g_esp32_sim.timing_stats.cpu_cycles -
                              g_esp32_sim.profiles[i].start_cycles;
            g_esp32_sim.profiles[i].total_cycles += elapsed;
            g_esp32_sim.profiles[i].call_count++;
            return;
        }
    }
}

void esp32_print_profile_report(void) {
    printf("\n=== ESP32 Profile Report ===\n");
    printf("%-30s %12s %12s %12s\n", "Label", "Calls", "Total (us)", "Avg (us)");
    printf("─────────────────────────────────────────────────────────────────\n");

    for (int i = 0; i < g_esp32_sim.profile_count; i++) {
        uint64_t total_us = (g_esp32_sim.profiles[i].total_cycles * 1000000ULL) /
                           (ESP32_CPU_FREQ_MHZ * 1000000ULL);
        uint64_t avg_us = g_esp32_sim.profiles[i].call_count > 0 ?
                         total_us / g_esp32_sim.profiles[i].call_count : 0;

        printf("%-30s %12u %12llu %12llu\n",
               g_esp32_sim.profiles[i].label,
               g_esp32_sim.profiles[i].call_count,
               (unsigned long long)total_us,
               (unsigned long long)avg_us);
    }
    printf("\n");
}

// Validation and reporting
bool esp32_validate_memory_constraints(void) {
    bool valid = true;

    if (g_esp32_sim.mem_stats.dram_peak > ESP32_DRAM_SIZE) {
        printf("[ESP32-SIM] FAIL: DRAM peak (%zu KB) exceeds limit (%d KB)\n",
               g_esp32_sim.mem_stats.dram_peak / 1024, ESP32_DRAM_SIZE / 1024);
        valid = false;
    }

    if (g_esp32_sim.psram_enabled &&
        g_esp32_sim.mem_stats.psram_peak > ESP32_PSRAM_SIZE) {
        printf("[ESP32-SIM] FAIL: PSRAM peak (%zu MB) exceeds limit (%d MB)\n",
               g_esp32_sim.mem_stats.psram_peak / (1024*1024),
               ESP32_PSRAM_SIZE / (1024*1024));
        valid = false;
    }

    if (g_esp32_sim.mem_stats.flash_used > g_esp32_sim.flash_size) {
        printf("[ESP32-SIM] FAIL: Flash usage (%zu MB) exceeds limit (%zu MB)\n",
               g_esp32_sim.mem_stats.flash_used / (1024*1024),
               g_esp32_sim.flash_size / (1024*1024));
        valid = false;
    }

    return valid;
}

void esp32_print_memory_report(void) {
    printf("\n=== ESP32 Memory Report ===\n");
    printf("DRAM:  used=%6zu KB, peak=%6zu KB, free=%6zu KB (%.1f%%)\n",
           g_esp32_sim.mem_stats.dram_used / 1024,
           g_esp32_sim.mem_stats.dram_peak / 1024,
           esp32_get_free_dram() / 1024,
           100.0 * g_esp32_sim.mem_stats.dram_peak / ESP32_DRAM_SIZE);

    if (g_esp32_sim.psram_enabled) {
        printf("PSRAM: used=%6zu KB, peak=%6zu KB, free=%6zu KB (%.1f%%)\n",
               g_esp32_sim.mem_stats.psram_used / 1024,
               g_esp32_sim.mem_stats.psram_peak / 1024,
               esp32_get_free_psram() / 1024,
               100.0 * g_esp32_sim.mem_stats.psram_peak / ESP32_PSRAM_SIZE);
    }

    printf("Flash: used=%6zu KB (%.1f%%)\n",
           g_esp32_sim.mem_stats.flash_used / 1024,
           100.0 * g_esp32_sim.mem_stats.flash_used / g_esp32_sim.flash_size);

    printf("\nAllocs: %llu, Frees: %llu\n",
           (unsigned long long)g_esp32_sim.mem_stats.alloc_count,
           (unsigned long long)g_esp32_sim.mem_stats.free_count);

    printf("\n=== Timing Stats ===\n");
    uint64_t total_us = (g_esp32_sim.timing_stats.cpu_cycles * 1000000ULL) /
                       (ESP32_CPU_FREQ_MHZ * 1000000ULL);
    printf("CPU cycles: %llu (%.2f ms)\n",
           (unsigned long long)g_esp32_sim.timing_stats.cpu_cycles,
           total_us / 1000.0);
    printf("Flash reads: %llu (%.2f ms)\n",
           (unsigned long long)g_esp32_sim.timing_stats.flash_reads,
           (g_esp32_sim.timing_stats.flash_read_cycles * 1000.0) /
           (ESP32_CPU_FREQ_MHZ * 1000ULL));
    printf("PSRAM accesses: %llu (%.2f ms)\n",
           (unsigned long long)g_esp32_sim.timing_stats.psram_accesses,
           (g_esp32_sim.timing_stats.psram_access_cycles * 1000.0) /
           (ESP32_CPU_FREQ_MHZ * 1000ULL));
    printf("\n");
}
