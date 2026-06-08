#include "NeuralNetwork.h"

NeuralNetwork::NeuralNetwork(const float* w1, const float* b1, const float* w2, const float* b2) {
    dense1_weights = w1;
    dense1_bias = b1;
    dense2_weights = w2;
    dense2_bias = b2;
}

bool NeuralNetwork::predict(const float* input, float* output) const {
    // Hidden layer buffer (128 neurons) — stack-allocated, no heap
    float hidden[128];

    // --- Layer 1: input(784) x weights(784x128) + bias(128) ---
    for (int j = 0; j < 128; ++j) {
        float sum = dense1_bias[j];
        for (int k = 0; k < 784; ++k) {
            sum += input[k] * dense1_weights[k * 128 + j];
        }
        // ReLU activation
        hidden[j] = (sum > 0.0f) ? sum : 0.0f;
    }

    // --- Layer 2: hidden(128) x weights(128x10) + bias(10) ---
    for (int j = 0; j < 10; ++j) {
        float sum = dense2_bias[j];
        for (int k = 0; k < 128; ++k) {
            sum += hidden[k] * dense2_weights[k * 10 + j];
        }
        output[j] = sum;  // Raw logits (no softmax needed for argmax)
    }

    return true;
}
