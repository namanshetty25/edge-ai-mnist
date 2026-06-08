#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

#include <Arduino.h>

class NeuralNetwork {
private:
    const float* dense1_weights;  // 784 x 128
    const float* dense1_bias;     // 128
    const float* dense2_weights;  // 128 x 10
    const float* dense2_bias;     // 10

public:
    NeuralNetwork(const float* w1, const float* b1, const float* w2, const float* b2);

    /**
     * Run forward pass on a 784-element input vector.
     * Writes 10 logits into the output buffer.
     * Returns true on success, false if something goes wrong.
     */
    bool predict(const float* input, float* output) const;
};

#endif // NEURAL_NETWORK_H
