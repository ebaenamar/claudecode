# ESP32 Tiny LLM - Makefile (Simulation Mode)

CC = gcc
CXX = g++
CFLAGS = -std=c11 -Wall -Wextra -O3 -march=native -ffast-math
CXXFLAGS = -std=c++17 -Wall -Wextra -O3 -march=native
LDFLAGS = -lm

# Directories
SRC_DIR = src
BUILD_DIR = build
OBJ_DIR = $(BUILD_DIR)/obj

# Source files
CORE_SRC = $(wildcard $(SRC_DIR)/core/*.c)
MODEL_SRC = $(wildcard $(SRC_DIR)/model/*.c)
INFERENCE_SRC = $(wildcard $(SRC_DIR)/inference/*.c)
TOKENIZER_SRC = $(wildcard $(SRC_DIR)/tokenizer/*.c)
SIMULATION_SRC = $(wildcard $(SRC_DIR)/simulation/*.c)

# Object files
CORE_OBJ = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(CORE_SRC))
MODEL_OBJ = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(MODEL_SRC))
INFERENCE_OBJ = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(INFERENCE_SRC))
TOKENIZER_OBJ = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(TOKENIZER_SRC))
SIMULATION_OBJ = $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SIMULATION_SRC))

ALL_OBJ = $(CORE_OBJ) $(MODEL_OBJ) $(INFERENCE_OBJ) $(TOKENIZER_OBJ) $(SIMULATION_OBJ)

# Targets
CHITA32_TARGET = $(BUILD_DIR)/chita32_sim
TARTAN128_TARGET = $(BUILD_DIR)/tartan128_sim
CHAT_TARGET = $(BUILD_DIR)/chat_demo
GEN_TARGET = $(BUILD_DIR)/gen_demo

.PHONY: all clean simulation chita32 tartan128 chat gen test

all: simulation chat gen

simulation: chita32 tartan128

chita32: $(CHITA32_TARGET)

tartan128: $(TARTAN128_TARGET)

chat: $(CHAT_TARGET)

gen: $(GEN_TARGET)

# Create build directories
$(OBJ_DIR) $(BUILD_DIR):
	mkdir -p $(OBJ_DIR)/core $(OBJ_DIR)/model $(OBJ_DIR)/inference $(OBJ_DIR)/tokenizer $(OBJ_DIR)/simulation

# Compile object files
$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c | $(OBJ_DIR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $< -o $@

# Link Chita-32
$(CHITA32_TARGET): $(ALL_OBJ) $(OBJ_DIR)/chita32_main.o | $(BUILD_DIR)
	$(CC) $(ALL_OBJ) $(OBJ_DIR)/chita32_main.o -o $@ $(LDFLAGS)

# Link Tartán-128
$(TARTAN128_TARGET): $(ALL_OBJ) $(OBJ_DIR)/tartan128_main.o | $(BUILD_DIR)
	$(CC) $(ALL_OBJ) $(OBJ_DIR)/tartan128_main.o -o $@ $(LDFLAGS)

# Link Chat Demo
$(CHAT_TARGET): $(ALL_OBJ) $(OBJ_DIR)/chat_demo.o | $(BUILD_DIR)
	$(CC) $(ALL_OBJ) $(OBJ_DIR)/chat_demo.o -o $@ $(LDFLAGS)

# Link Generative Demo
$(GEN_TARGET): $(ALL_OBJ) $(OBJ_DIR)/gen_demo.o | $(BUILD_DIR)
	$(CC) $(ALL_OBJ) $(OBJ_DIR)/gen_demo.o -o $@ $(LDFLAGS)

# Main executables
$(OBJ_DIR)/chita32_main.o: $(SRC_DIR)/chita32_main.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $< -o $@

$(OBJ_DIR)/chat_demo.o: $(SRC_DIR)/chat_demo.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $< -o $@

$(OBJ_DIR)/gen_demo.o: $(SRC_DIR)/gen_demo.c | $(OBJ_DIR)
	$(CC) $(CFLAGS) -I$(SRC_DIR) -c $< -o $@

$(OBJ_DIR)/tartan128_main.o: $(SRC_DIR)/tartan128_main.c | $(OBJ_DIR)
	@echo "Note: tartan128_main.c not yet implemented, skipping..."
	@touch $@

# Tests
test: $(CHITA32_TARGET) $(TARTAN128_TARGET)
	@echo "Running Chita-32 tests..."
	$(CHITA32_TARGET) --test
	@echo "Running Tartán-128 tests..."
	$(TARTAN128_TARGET) --test

# Clean
clean:
	rm -rf $(BUILD_DIR)

# Help
help:
	@echo "ESP32 Tiny LLM - Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all         - Build everything (default)"
	@echo "  simulation  - Build both Chita-32 and Tartán-128"
	@echo "  chat        - Build interactive chat demo"
	@echo "  chita32     - Build Chita-32 only"
	@echo "  tartan128   - Build Tartán-128 only"
	@echo "  test        - Run test suite"
	@echo "  clean       - Remove build artifacts"
	@echo "  help        - Show this help"
	@echo ""
	@echo "To chat: make chat && ./build/chat_demo"
