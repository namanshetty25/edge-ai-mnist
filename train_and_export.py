import os
import tensorflow as tf
import numpy as np

# Set directories
OUT_DIR = os.path.join("src")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load MNIST Data (handwritten digits 0-9)
print("Loading MNIST dataset...")
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values to 0.0 - 1.0
x_train = x_train.astype(np.float32) / 255.0
x_test = x_test.astype(np.float32) / 255.0

print(f"Training set: {x_train.shape[0]} images")
print(f"Test set:     {x_test.shape[0]} images")

# 2. Build Model: 784 -> 128 -> 10
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    tf.keras.layers.Dense(128, activation='relu', name='dense_1'),
    tf.keras.layers.Dense(10, activation=None, name='dense_2')  # Linear (logits)
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

model.summary()

# 3. Train Model
print("\nTraining model...")
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.1)

# Evaluate model
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest accuracy: {test_acc*100:.2f}%")

# 4. Extract Weights and Biases
dense_1 = model.get_layer('dense_1')
dense_2 = model.get_layer('dense_2')

w1, b1 = dense_1.get_weights()
w2, b2 = dense_2.get_weights()

print(f"w1 shape: {w1.shape}")  # (784, 128)
print(f"b1 shape: {b1.shape}")  # (128,)
print(f"w2 shape: {w2.shape}")  # (128, 10)
print(f"b2 shape: {b2.shape}")  # (10,)

# 5. Write weights/biases to C++ header files
def write_header_file(filename, array_name, data, shape=None):
    filepath = os.path.join(OUT_DIR, filename)
    with open(filepath, "w") as f:
        guard = filename.replace(".", "_").upper()
        f.write(f"#ifndef {guard}\n")
        f.write(f"#define {guard}\n\n")

        flat_data = data.flatten()
        size = len(flat_data)

        f.write(f"// Shape: {shape if shape else data.shape}\n")
        f.write(f"const float {array_name}[{size}] = {{\n")

        chunk_size = 10
        for i in range(0, size, chunk_size):
            chunk = flat_data[i:i+chunk_size]
            chunk_str = ",".join([f"{val:.8f}f" for val in chunk])
            if i + chunk_size < size:
                f.write(f"  {chunk_str},\n")
            else:
                f.write(f"  {chunk_str}\n")

        f.write("};\n\n")
        f.write(f"#endif // {guard}\n")
    print(f"Saved: {filepath}")


write_header_file("dense1_weights.h", "dense1_weights", w1)
write_header_file("dense1_bias.h", "dense1_bias", b1)
write_header_file("dense2_weights.h", "dense2_weights", w2)
write_header_file("dense2_bias.h", "dense2_bias", b2)

# 6. Export Test Images
num_test_imgs = 20
selected_imgs = x_test[:num_test_imgs]
selected_labels = y_test[:num_test_imgs]

filepath = os.path.join(OUT_DIR, "test_images.h")
with open(filepath, "w") as f:
    f.write("#ifndef TEST_IMAGES_H\n")
    f.write("#define TEST_IMAGES_H\n\n")

    # Write test images
    flat_images = selected_imgs.flatten()
    total_pixels = len(flat_images)  # 100 * 784 = 78400
    f.write(f"// {num_test_imgs} test images of size 28x28 flattened\n")
    f.write(f"const float test_images[{total_pixels}] = {{\n")

    chunk_size = 14
    for i in range(0, total_pixels, chunk_size):
        chunk = flat_images[i:i+chunk_size]
        chunk_str = ",".join([f"{val:.8f}f" for val in chunk])
        if i + chunk_size < total_pixels:
            f.write(f"  {chunk_str},\n")
        else:
            f.write(f"  {chunk_str}\n")
    f.write("};\n\n")

    # Write test labels as int (not float)
    f.write(f"// Ground truth labels for the {num_test_imgs} test images\n")
    f.write(f"const int test_labels[{num_test_imgs}] = {{\n")
    labels_str = ",".join([str(int(val)) for val in selected_labels])
    f.write(f"  {labels_str}\n")
    f.write("};\n\n")

    f.write("#endif // TEST_IMAGES_H\n")

print(f"Saved: {filepath}")
print(f"\nExport complete! Files are saved in: {OUT_DIR}")
print("You can now build and flash the ESP32 project with PlatformIO.")
