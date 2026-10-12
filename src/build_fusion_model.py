"""
Builds and trains the actual multi-modal fusion model - the core
contribution of the paper. Takes vibration, current, temperature, and
PLC operational tags in together, and produces one fault classification.

Architecture (3 branches, then combined):
    Vibration (1024 samples) --> small Conv1D branch --> 16 features
    Current   (1024 samples) --> small Conv1D branch --> 16 features
    Tags (temperature, PLC load%, PLC rpm, PLC run_state)
                              --> small Dense branch  --> 8 features
    [16 + 16 + 8 = 40 features] --> concatenate --> Dense --> class probabilities

Each branch is deliberately kept as small as the single-modality
vibration model from build_model.py - fusing modalities should not
mean abandoning the lightweight design goal.

Usage:
    pip install tensorflow numpy scikit-learn
    python build_fusion_model.py
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_FILE = "../data/cwru_multimodal_dataset.npz"


def load_and_prepare_data():
    d = np.load(DATA_FILE, allow_pickle=True)

    X_vib = d["X_vibration"]
    X_cur = d["X_current"]
    temperature = d["temperature"].astype(np.float32)
    plc_load_percent = d["plc_load_percent"].astype(np.float32)
    plc_rpm = d["plc_rpm"].astype(np.float32)
    plc_run_state = d["plc_run_state"].astype(np.float32)
    fault_type = d["fault_type"]

    # Normalize each vibration/current window (zero mean, unit variance)
    X_vib = (X_vib - X_vib.mean(axis=1, keepdims=True)) / (X_vib.std(axis=1, keepdims=True) + 1e-8)
    X_cur = (X_cur - X_cur.mean(axis=1, keepdims=True)) / (X_cur.std(axis=1, keepdims=True) + 1e-8)
    X_vib = X_vib[..., np.newaxis]
    X_cur = X_cur[..., np.newaxis]

    # Normalize the scalar tags onto comparable ranges (important - temperature
    # is ~25-41, plc_rpm is ~1730-1797, plc_load_percent is 0-10000: without
    # normalizing, the model would be dominated by whichever number is biggest)
    temperature_norm = (temperature - temperature.mean()) / (temperature.std() + 1e-8)
    load_norm = plc_load_percent / 10000.0  # already naturally 0-1
    rpm_norm = (plc_rpm - plc_rpm.mean()) / (plc_rpm.std() + 1e-8)
    run_state_norm = plc_run_state.astype(np.float32)  # constant 1, kept as-is

    tags = np.stack([temperature_norm, load_norm, rpm_norm, run_state_norm], axis=1)  # (N, 4)

    le = LabelEncoder()
    y = le.fit_transform(fault_type)

    return X_vib, X_cur, tags, y, le.classes_


def build_fusion_model(window_len, num_tags, num_classes):
    # --- Vibration branch ---
    vib_input = layers.Input(shape=(window_len, 1), name="vibration")
    v = layers.Conv1D(8, 9, strides=2, activation="relu")(vib_input)
    v = layers.MaxPooling1D(2)(v)
    v = layers.Conv1D(16, 5, strides=2, activation="relu")(v)
    v = layers.GlobalAveragePooling1D()(v)

    # --- Current branch (same small shape, separate learned weights) ---
    cur_input = layers.Input(shape=(window_len, 1), name="current")
    c = layers.Conv1D(8, 9, strides=2, activation="relu")(cur_input)
    c = layers.MaxPooling1D(2)(c)
    c = layers.Conv1D(16, 5, strides=2, activation="relu")(c)
    c = layers.GlobalAveragePooling1D()(c)

    # --- Tags branch (temperature + PLC operational tags) ---
    tags_input = layers.Input(shape=(num_tags,), name="tags")
    t = layers.Dense(8, activation="relu")(tags_input)

    # --- Fuse all three branches ---
    fused = layers.Concatenate()([v, c, t])
    output = layers.Dense(num_classes, activation="softmax")(fused)

    model = models.Model(inputs=[vib_input, cur_input, tags_input], outputs=output)
    return model


def main():
    X_vib, X_cur, tags, y, class_names = load_and_prepare_data()
    print(f"Loaded {X_vib.shape[0]} samples, {len(class_names)} classes: {list(class_names)}")

    idx = np.arange(len(y))
    idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)

    model = build_fusion_model(X_vib.shape[1], tags.shape[1], len(class_names))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    print(f"\nTotal trainable parameters: {model.count_params():,}")

    history = model.fit(
        {"vibration": X_vib[idx_train], "current": X_cur[idx_train], "tags": tags[idx_train]},
        y[idx_train],
        validation_split=0.1,
        epochs=30,
        batch_size=64,
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(
        {"vibration": X_vib[idx_test], "current": X_cur[idx_test], "tags": tags[idx_test]},
        y[idx_test],
        verbose=0,
    )
    print(f"\nFusion model test accuracy: {test_acc:.4f}")
    print("Compare this to your vibration-only baseline (75.97%) - the difference "
          "is the measured benefit of multi-modal fusion.")#worth reporting directly in your paper

    model.save("../data/cwru_fusion_model.keras")
    print("Saved to '../data/cwru_fusion_model.keras'")


if __name__ == "__main__":
    main()