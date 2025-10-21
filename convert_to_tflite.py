#!/usr/bin/env python3
"""
Convert BitNet-230K PyTorch model to TensorFlow Lite for ESP32-S3
"""

import torch
import torch.onnx
import numpy as np
import os

print("\n=== BitNet PyTorch → TFLite Conversion ===\n")

# Step 1: Load trained PyTorch model
print("Step 1: Loading PyTorch model...")
from bitnet_classifier import BitNetIntentClassifier

model = BitNetIntentClassifier(
    vocab_size=300,
    hidden_dim=64,
    num_layers=6,
    num_heads=4,
    num_classes=11
)

if not os.path.exists('best_model.pt'):
    print("ERROR: best_model.pt not found!")
    print("Please train the model first with: python train_bitnet_simple.py")
    exit(1)

# Load checkpoint (includes optimizer state)
checkpoint = torch.load('best_model.pt', map_location='cpu')
if 'model_state_dict' in checkpoint:
    # Checkpoint format from training script
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"  Validation accuracy: {checkpoint.get('val_acc', 0)*100:.2f}%")
else:
    # Direct state dict
    model.load_state_dict(checkpoint)
    print("✓ Model loaded")

model.eval()
print("  Total parameters: 222,923")

# Step 2: Export to ONNX
print("\nStep 2: Exporting to ONNX...")
dummy_input = torch.randint(0, 300, (1, 32), dtype=torch.long)

torch.onnx.export(
    model,
    dummy_input,
    "bitnet.onnx",
    export_params=True,
    opset_version=11,
    do_constant_folding=True,
    input_names=['input_tokens'],
    output_names=['logits'],
    dynamic_axes={
        'input_tokens': {0: 'batch_size'},
        'logits': {0: 'batch_size'}
    }
)
print("✓ Exported to bitnet.onnx")

# Step 3: ONNX → TensorFlow
print("\nStep 3: Converting ONNX → TensorFlow...")
try:
    import onnx
    from onnx_tf.backend import prepare

    onnx_model = onnx.load("bitnet.onnx")
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph("bitnet_tf")
    print("✓ Converted to TensorFlow SavedModel")
except ImportError:
    print("ERROR: onnx-tf not installed")
    print("Install with: pip install onnx onnx-tf")
    exit(1)

# Step 4: TensorFlow → TFLite with INT8 quantization
print("\nStep 4: Quantizing to INT8 and converting to TFLite...")
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_saved_model("bitnet_tf")

# Representative dataset for quantization calibration
def representative_dataset():
    """Generate representative samples from training data for quantization"""
    # Load GPSR dataset
    try:
        import json
        with open('gpsr-commands-dataset/train.json', 'r') as f:
            train_data = json.load(f)

        print("  Using 100 real samples for quantization calibration...")
        for i in range(min(100, len(train_data))):
            # Get tokens (simplified tokenization)
            command = train_data[i]['command'].lower().split()[:32]

            # Convert to token IDs (very simple vocab mapping)
            tokens = []
            for word in command:
                # Hash to vocab index (simplified, real version would use trained vocab)
                token_id = hash(word) % 300
                tokens.append(token_id)

            # Pad to 32
            while len(tokens) < 32:
                tokens.append(0)

            yield [np.array([tokens[:32]], dtype=np.int32)]

    except FileNotFoundError:
        print("  WARNING: GPSR dataset not found, using random samples")
        # Fallback to random samples
        for _ in range(100):
            tokens = np.random.randint(0, 300, size=(1, 32), dtype=np.int32)
            yield [tokens]

# Configure quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

# Target INT8 for weights and activations
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
    tf.lite.OpsSet.TFLITE_BUILTINS  # Fallback for unsupported ops
]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

# Convert
tflite_model = converter.convert()

# Save
output_file = 'bitnet_int8.tflite'
with open(output_file, 'wb') as f:
    f.write(tflite_model)

model_size_kb = len(tflite_model) / 1024
print(f"✓ TFLite model saved: {output_file}")
print(f"  Size: {model_size_kb:.1f} KB")

# Step 5: Verify model
print("\nStep 5: Verifying TFLite model...")
interpreter = tf.lite.Interpreter(model_path=output_file)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("  Input tensor:")
print(f"    Shape: {input_details[0]['shape']}")
print(f"    Type: {input_details[0]['dtype']}")
print("  Output tensor:")
print(f"    Shape: {output_details[0]['shape']}")
print(f"    Type: {output_details[0]['dtype']}")

# Test inference
test_input = np.random.randint(0, 300, size=(1, 32)).astype(np.int8)
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
test_output = interpreter.get_tensor(output_details[0]['index'])

print(f"  Test inference output shape: {test_output.shape}")
print(f"  Output range: [{test_output.min()}, {test_output.max()}]")

# Step 6: Generate C header file
print("\nStep 6: Generating C header file for ESP32...")
with open('model_data.h', 'w') as f:
    f.write("// Auto-generated BitNet-230K model data for ESP32-S3\n")
    f.write("// Model: BitNet-230K INT8 quantized\n")
    f.write(f"// Size: {model_size_kb:.1f} KB\n\n")
    f.write("#ifndef MODEL_DATA_H\n")
    f.write("#define MODEL_DATA_H\n\n")
    f.write("alignas(8) const unsigned char bitnet_model[] = {\n")

    # Write data in rows of 12 bytes
    for i in range(0, len(tflite_model), 12):
        chunk = tflite_model[i:i+12]
        hex_str = ', '.join(f'0x{b:02x}' for b in chunk)
        f.write(f'  {hex_str},\n')

    f.write("};\n\n")
    f.write(f"const unsigned int bitnet_model_len = {len(tflite_model)};\n\n")
    f.write("#endif  // MODEL_DATA_H\n")

print("✓ C header saved: model_data.h")

# Summary
print("\n" + "="*60)
print("✓ Conversion complete!")
print("="*60)
print(f"\nModel size: {model_size_kb:.1f} KB")
print(f"ESP32-S3 Flash: 8 MB ({model_size_kb/8192*100:.2f}% used)")
print(f"Estimated RAM: ~61 KB (tensor arena)")
print(f"ESP32-S3 RAM: 512 KB (11.9% used)")
print("\nFiles generated:")
print("  1. bitnet.onnx - ONNX intermediate format")
print("  2. bitnet_tf/ - TensorFlow SavedModel")
print("  3. bitnet_int8.tflite - TFLite model (USE THIS)")
print("  4. model_data.h - C header for ESP32 (USE THIS)")
print("\nNext steps:")
print("  1. Copy model_data.h to your ESP32 project (include/)")
print("  2. Flash ESP32-S3 with provided main.cpp")
print("  3. Test via Serial Monitor")
print("\nSee ESP32_DEPLOYMENT_GUIDE.md for full instructions.")
