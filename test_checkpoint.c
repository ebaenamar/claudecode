#include <stdio.h>
#include "src/inference/checkpoint.h"
#include "src/inference/tiny_model.h"

int main() {
    printf("Creating model...\n");
    tiny_model_t* model = tiny_model_create();
    if (!model) {
        printf("Failed to create model\n");
        return 1;
    }
    printf("Model created successfully\n");

    printf("Loading checkpoint...\n");
    int result = checkpoint_load_chita32("models/chita32_260k.bin", model);
    printf("checkpoint_load_chita32 returned: %d\n", result);

    if (result == 0) {
        printf("Success! Model dimensions:\n");
        printf("  d_model: %zu\n", model->d_model);
        printf("  vocab_size: %zu\n", model->vocab_size);
        printf("  max_seq_len: %zu\n", model->max_seq_len);
    }

    tiny_model_free(model);
    return 0;
}
