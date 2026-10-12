"""
Defines and trains a deliberately SMALL 1D-CNN for vibration fault
classification, sized for eventual edge deployment.

Design choices (why it's "lightweight" on purpose):
  - Few convolutional filters (8-16, not 64-128 like typical CNNs)
  - Only 2 conv layers, not a deep stack
  - GlobalAveragePooling instead of Flatten + big Dense layer
    (Flatten before a Dense layer is usually where most of a model's
    parameters hide - GlobalAveragePooling avoids that entirely)
  - Total parameter count is printed at the end so you can see exactly
    how "lightweight" it is, in numbers you can quote in your paper.

This script only trains and evaluates the model normally (full precision,
on your PC). Quantization/TFLite conversion is a separate, later step -
see the note at the bottom.

Usage:
    pip install tensorflow numpy scikit-learn
    python build_model.py
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Run this script from inside src/ - reads the processed dataset from data/
DATA_FILE = "../data/cwru_windowed_dataset.npz"


def load_data():
    d = np.load(DATA_FILE, allow_pickle=True)
    X = d["X"]                      # (N, 1024)
    y_raw = d["fault_type"]         # (N,) strings: "Normal", "InnerRace", ...

    # Normalize each window to zero mean / unit variance (helps training,
    # and keeps values in a predictable range for later quantization)
    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-8)
    X = X[..., np.newaxis]          # (N, 1024, 1) - Conv1D expects a channel dim

    le = LabelEncoder()
    y = le.fit_transform(y_raw)     # strings -> integers
    num_classes = len(le.classes_)

    return X, y, le.classes_, num_classes


def build_lightweight_model(input_length, num_classes):
    model = models.Sequential([
        layers.Input(shape=(input_length, 1)),

        layers.Conv1D(filters=8, kernel_size=9, strides=2, activation="relu"),
        layers.MaxPooling1D(pool_size=2),

        layers.Conv1D(filters=16, kernel_size=5, strides=2, activation="relu"),
        layers.GlobalAveragePooling1D(),   # keeps the model small - no giant Dense layer

        layers.Dense(num_classes, activation="softmax"),
    ])
    return model


def main():
    X, y, class_names, num_classes = load_data()
    print(f"Loaded {X.shape[0]} samples, window length {X.shape[1]}, "
          f"{num_classes} classes: {list(class_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_lightweight_model(X.shape[1], num_classes)
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])

    model.summary()  # <- shows exact parameter count per layer

    total_params = model.count_params()
    print(f"\nTotal trainable parameters: {total_params:,}")
    print("(For reference: a typical full-size CNN has millions of parameters. "
          "This one is intentionally kept in the thousands.)")

    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=15,
        batch_size=64,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest accuracy: {test_acc:.4f}")

    model.save("../data/cwru_lightweight_model.h5")
    print("Saved full-precision model to '../data/cwru_lightweight_model.h5'")
    print("\nNext step: convert this .h5 model to TFLite with quantization "
          "to get the actual deployable, size-measured version.")


if __name__ == "__main__":
    main()