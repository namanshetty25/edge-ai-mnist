# Neuro32: Lightweight Neural Network Inference Engine for ESP32

A lightweight neural network implementation for ESP32 microcontrollers that classifies handwritten digits from the MNIST dataset.

## Overview

This project deploys a two-layer neural network (784→128→10 architecture) trained on the MNIST handwritten digit dataset onto an ESP32 DevKit V1. The model runs inference entirely on-device with ~97% accuracy.

## Architecture

```
Input (28x28 = 784 pixels)
        │
  ┌─────▼─────┐
  │ Dense(128) │  ← 100,352 weights + 128 biases
  │   ReLU     │
  └─────┬─────┘
        │
  ┌─────▼─────┐
  │ Dense(10)  │  ← 1,280 weights + 10 biases
  │  (logits)  │
  └─────┬─────┘
        │
  argmax → Predicted digit (0-9)
```

## Key Features

- **No TensorFlow Lite dependency** — custom C++ inference engine
- **Flash-efficient** — `const` arrays stored in flash automatically on ESP32
- **Zero heap allocation** — stack-allocated buffers during inference
- **Real-time** — inference benchmarked per image via Serial output

## Repository Structure

```
edge-ai-mnist/
├── platformio.ini          # PlatformIO build configuration
├── train_and_export.py     # Python: train model & export weights
├── README.md
└── src/
    ├── NeuralNetwork.h     # NN class header
    ├── NeuralNetwork.cpp   # NN inference implementation
    ├── main.cpp            # Arduino entry point
    ├── dense1_weights.h    # (generated) Layer 1 weights
    ├── dense1_bias.h       # (generated) Layer 1 biases
    ├── dense2_weights.h    # (generated) Layer 2 weights
    ├── dense2_bias.h       # (generated) Layer 2 biases
    └── test_images.h       # (generated) 20 test images + labels
```

## Setup

### Prerequisites

- Python 3.8+ with TensorFlow (`pip install tensorflow`)
- [PlatformIO](https://platformio.org/) (VS Code extension or CLI)
- ESP32 DevKit V1 board

### Step 1: Train & Export

```bash
cd edge-ai-mnist
python train_and_export.py
```

This trains the model on MNIST and generates C++ header files in `src/`.

### Step 2: Build & Flash

```bash
pio run -t upload
```

### Step 3: Run Inference

Open Serial Monitor at **115200 baud** and type `start`:

```
========================================
  ESP32 MNIST Neural Network Inference
  Architecture: 784 -> 128 -> 10
========================================
Type 'start' to run inference on 20 test images.

> start
Image   0 | Predicted: 7 | Actual: 7 | CORRECT | 12 ms
Image   1 | Predicted: 2 | Actual: 2 | CORRECT | 11 ms
...
Accuracy: 19 / 20 = 95.00%
```

