#include <Arduino.h>
#include "NeuralNetwork.h"
#include "dense1_weights.h"
#include "dense1_bias.h"
#include "dense2_weights.h"
#include "dense2_bias.h"
#include "test_images.h"

// Instantiate the neural network with the trained weights
NeuralNetwork nn(dense1_weights, dense1_bias, dense2_weights, dense2_bias);

void runInference() {
    int correct = 0;
    int total = 20;

    Serial.println("  MNIST Inference — 20 Test Images");

    unsigned long totalTime = 0;

    for (int img = 0; img < total; ++img) {
        // Pointer directly into the flash-mapped test image array
        const float* input = &test_images[img * 784];

        unsigned long startMs = millis();

        float logits[10];
        nn.predict(input, logits);

        unsigned long elapsed = millis() - startMs;
        totalTime += elapsed;

        // Find argmax
        int predicted = 0;
        float best = logits[0];
        for (int j = 1; j < 10; ++j) {
            if (logits[j] > best) {
                best = logits[j];
                predicted = j;
            }
        }

        int actual = (int)test_labels[img];

        Serial.printf("Image %3d | Predicted: %d | Actual: %d | %s | %lu ms\n",
                      img, predicted, actual,
                      (predicted == actual) ? "CORRECT" : "WRONG",
                      elapsed);

        if (predicted == actual) {
            correct++;
        }

        delay(10);  // Small delay for serial stability
    }

    Serial.println("===========================================");
    Serial.printf("Accuracy: %d / %d = %.2f%%\n", correct, total,
                  (float)correct / total * 100.0f);
    Serial.printf("Total inference time: %lu ms\n", totalTime);
    Serial.printf("Average per image: %.1f ms\n", (float)totalTime / total);
    Serial.println("===========================================");
}

void setup() {
    Serial.begin(115200);
    while (!Serial);
    delay(1000);

    Serial.println();
    Serial.println("========================================");
    Serial.println("  ESP32 MNIST Neural Network Inference");
    Serial.println("  Architecture: 784 -> 128 -> 10");
    Serial.println("========================================");
    Serial.println("Type 'start' to run inference on 20 test images.");
}

void loop() {
    if (Serial.available()) {
        String command = Serial.readStringUntil('\n');
        command.trim();

        if (command.equalsIgnoreCase("start")) {
            Serial.println("\nStarting inference...\n");
            runInference();
            Serial.println("\nDone. Type 'start' to run again.");
        } else {
            Serial.println("Unknown command. Type 'start' to run inference.");
        }
    }
}
