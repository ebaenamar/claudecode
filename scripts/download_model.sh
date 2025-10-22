#!/bin/bash

# Download TinyStories pre-trained models from Karpathy's tinyllamas

MODELS_DIR="models"
mkdir -p $MODELS_DIR

echo "Downloading TinyStories models..."
echo ""

# 260K model (smallest, ~1MB)
echo "1. stories260K.bin (~1MB, smallest)"
if [ ! -f "$MODELS_DIR/stories260K.bin" ]; then
    wget -P $MODELS_DIR https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
else
    echo "   Already downloaded"
fi

# 15M model (if you want better quality)
echo ""
echo "2. stories15M.bin (~60MB, better quality)"
read -p "Download 15M model? (y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    if [ ! -f "$MODELS_DIR/stories15M.bin" ]; then
        wget -P $MODELS_DIR https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M/stories15M.bin
    else
        echo "   Already downloaded"
    fi
fi

# Tokenizer
echo ""
echo "3. tokenizer.bin"
if [ ! -f "$MODELS_DIR/tokenizer.bin" ]; then
    wget -P $MODELS_DIR https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
else
    echo "   Already downloaded"
fi

echo ""
echo "✅ Download complete!"
echo ""
echo "Models available in: $MODELS_DIR/"
ls -lh $MODELS_DIR/
