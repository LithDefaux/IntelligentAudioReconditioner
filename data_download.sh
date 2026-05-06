#!/bin/bash

# Create the directory structure
mkdir -p data/raw/librispeech
mkdir -p data/raw/musan
mkdir -p data/raw/common_voice_ro

# Install aria2 if not present (Arch Linux)
if ! command -v aria2c &> /dev/null; then
    echo "aria2c not found. Please run: sudo pacman -S aria2"
    exit 1
fi

echo "--- Downloading LibriSpeech (100 hours Clean English) ---"
# Using 16 concurrent connections per file
aria2c -x 16 -s 16 -d data/raw/librispeech https://www.openslr.org/resources/12/train-clean-100.tar.gz

echo "--- Downloading MUSAN (Background Noise Corpus) ---"
aria2c -x 16 -s 16 -d data/raw/musan https://www.openslr.org/resources/17/musan.tar.gz

echo "--- Downloads Complete. Starting Extraction ---"
tar -xf data/raw/librispeech/train-clean-100.tar.gz -C data/raw/librispeech/
tar -xf data/raw/musan/musan.tar.gz -C data/raw/musan/

echo "--- Extraction Complete ---"