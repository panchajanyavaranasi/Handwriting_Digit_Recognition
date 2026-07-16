"""
==============================================================================
HANDWRITTEN DIGIT RECOGNITION - END-TO-END TRAINING PIPELINE
==============================================================================
Covers workflow steps 1-13:
 1. Problem Statement
 2. Import Dataset
 3. EDA
 4. Image Preprocessing
 5. Feature Extraction
 6. Input-Output Separation
 7. Train-Test Split
 8. Build a Baseline CNN Model
 9. Hyperparameter Tuning
10. Model Building with the Best CNN Model
11. Model Evaluation
12. Model Saving
13. Model Loading

Run:
    pip install -r requirements.txt
    python 01_train_digit_cnn.py
==============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras import layers, models, Input
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==============================================================================
# 1. PROBLEM STATEMENT
# ==============================================================================
"""
Handwritten digits (0-9) are drawn by different people in different styles,
sizes and stroke thicknesses. The goal of this project is to build a
Convolutional Neural Network (CNN) that can look at a small grayscale image
of a handwritten digit and correctly classify it as one of the ten digits
(0-9). The final trained model will later be plugged into a real-time
"air-writing" application, where a user draws a digit in the air using their
index fingertip (tracked using MediaPipe hand-landmark detection), and the
model predicts what digit was drawn.

This is therefore a multi-class image classification problem with 10
classes, trained on the MNIST dataset, and designed to generalize to
hand-drawn, camera-derived digit images that were NOT part of MNIST.
"""


# ==============================================================================
# 2. IMPORT DATASET
# ==============================================================================
print("=" * 70)
print("STEP 2: Importing MNIST dataset")
print("=" * 70)

(X_train_full, y_train_full), (X_test, y_test) = mnist.load_data()

print(f"Full training set shape: {X_train_full.shape}, labels: {y_train_full.shape}")
print(f"Test set shape:          {X_test.shape}, labels: {y_test.shape}")


# ==============================================================================
# 3. EDA (Exploratory Data Analysis)
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 3: Exploratory Data Analysis")
print("=" * 70)

# Class distribution
unique, counts = np.unique(y_train_full, return_counts=True)
print("Class distribution in training set:")
for digit, count in zip(unique, counts):
    print(f"  Digit {digit}: {count} samples")

plt.figure(figsize=(8, 4))
sns.barplot(x=unique, y=counts, hue=unique, palette="viridis", legend=False)
plt.title("Class Distribution - Training Set")
plt.xlabel("Digit")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_class_distribution.png"))
plt.close()

# Sample images
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    idx = np.where(y_train_full == i)[0][0]
    ax.imshow(X_train_full[idx], cmap="gray")
    ax.set_title(f"Label: {i}")
    ax.axis("off")
plt.suptitle("Sample Images per Digit")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_sample_images.png"))
plt.close()

print(f"Pixel value range: min={X_train_full.min()}, max={X_train_full.max()}")
print("EDA plots saved to 'outputs/' folder.")


# ==============================================================================
# 4. IMAGE PREPROCESSING
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 4: Image Preprocessing")
print("=" * 70)

# Normalize pixel values to [0, 1]
X_train_full = X_train_full.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Reshape to add the channel dimension (28, 28, 1) required by Conv2D layers
X_train_full = X_train_full.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

print(f"Preprocessed training shape: {X_train_full.shape}")
print(f"Preprocessed test shape:     {X_test.shape}")


# ==============================================================================
# 5. FEATURE EXTRACTION
# ==============================================================================
"""
For CNNs, feature extraction is handled implicitly by the convolutional
layers themselves (edges -> strokes -> curves -> digit shapes), so a
separate manual feature-extraction step (like HOG or SIFT used with
classical ML models) is not required. The preprocessed, normalized pixel
grid IS the feature representation fed into the network. The convolution +
pooling stack below performs automatic hierarchical feature extraction.
"""
print("\n" + "=" * 70)
print("STEP 5: Feature Extraction")
print("=" * 70)
print("Using the CNN's convolutional layers as automatic feature extractors")
print("(raw normalized pixel grids are passed in as input).")


# ==============================================================================
# 6. INPUT-OUTPUT SEPARATION
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 6: Input-Output Separation")
print("=" * 70)

X = X_train_full                      # Inputs: preprocessed images
y = to_categorical(y_train_full, 10)  # Outputs: one-hot encoded labels
y_test_cat = to_categorical(y_test, 10)

print(f"X shape: {X.shape}, y shape: {y.shape}")


# ==============================================================================
# 7. TRAIN-TEST SPLIT
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 7: Train-Validation Split")
print("=" * 70)

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y_train_full
)

print(f"Train set: {X_train.shape}, Val set: {X_val.shape}, Test set: {X_test.shape}")


# ==============================================================================
# 8. BUILD A BASELINE CNN MODEL
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 8: Baseline CNN Model")
print("=" * 70)


def build_baseline_model():
    model = models.Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


baseline_model = build_baseline_model()
baseline_model.summary()

baseline_history = baseline_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=128,
    verbose=2,
)

baseline_val_acc = baseline_model.evaluate(X_val, y_val, verbose=0)[1]
print(f"Baseline model validation accuracy: {baseline_val_acc:.4f}")


# ==============================================================================
# 9. HYPERPARAMETER TUNING
# ==============================================================================
"""
A lightweight manual grid search is used here (no extra dependency like
keras-tuner is required). We vary:
  - number of conv filters
  - dropout rate
  - dense layer size
  - learning rate
For a more exhaustive search, swap this block out for keras-tuner's
Hyperband/RandomSearch/BayesianOptimization tuners.
"""
print("\n" + "=" * 70)
print("STEP 9: Hyperparameter Tuning (manual grid search)")
print("=" * 70)


def build_tunable_model(filters1=32, filters2=64, dense_units=128,
                         dropout_rate=0.3, learning_rate=1e-3):
    model = models.Sequential([
        Input(shape=(28, 28, 1)),
        layers.Conv2D(filters1, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(filters2, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate),
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(10, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


param_grid = [
    {"filters1": 32, "filters2": 64,  "dense_units": 128, "dropout_rate": 0.3, "learning_rate": 1e-3},
    {"filters1": 64, "filters2": 128, "dense_units": 256, "dropout_rate": 0.4, "learning_rate": 1e-3},
    {"filters1": 32, "filters2": 64,  "dense_units": 256, "dropout_rate": 0.5, "learning_rate": 5e-4},
]

best_val_acc = -1
best_params = None
best_model = None

for i, params in enumerate(param_grid):
    print(f"\n--- Trial {i + 1}/{len(param_grid)}: {params} ---")
    model = build_tunable_model(**params)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=5,
        batch_size=128,
        verbose=0,
    )
    val_acc = history.history["val_accuracy"][-1]
    print(f"Validation accuracy: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_params = params
        best_model = model

print(f"\nBest hyperparameters found: {best_params}")
print(f"Best validation accuracy during search: {best_val_acc:.4f}")


# ==============================================================================
# 10. MODEL BUILDING WITH THE BEST CNN MODEL
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 10: Training Final Model with Best Hyperparameters")
print("=" * 70)

final_model = build_tunable_model(**best_params)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
    ModelCheckpoint(
        os.path.join(OUTPUT_DIR, "best_model_checkpoint.keras"),
        monitor="val_accuracy",
        save_best_only=True,
    ),
]

# Light data augmentation to improve robustness to real-world, camera-drawn digits
datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
)
datagen.fit(X_train)

final_history = final_model.fit(
    datagen.flow(X_train, y_train, batch_size=128),
    validation_data=(X_val, y_val),
    epochs=25,
    callbacks=callbacks,
    verbose=2,
)

# Plot training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(final_history.history["accuracy"], label="train")
axes[0].plot(final_history.history["val_accuracy"], label="val")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(final_history.history["loss"], label="train")
axes[1].plot(final_history.history["val_loss"], label="val")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"))
plt.close()


# ==============================================================================
# 11. MODEL EVALUATION
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 11: Model Evaluation on Test Set")
print("=" * 70)

test_loss, test_acc = final_model.evaluate(X_test, y_test_cat, verbose=0)
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

y_pred_probs = final_model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=4))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Test Set")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
plt.close()

print("Confusion matrix saved to outputs/confusion_matrix.png")


# ==============================================================================
# 12. MODEL SAVING
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 12: Saving the Final Model")
print("=" * 70)

MODEL_PATH = os.path.join(OUTPUT_DIR, "digit_cnn_model.keras")
final_model.save(MODEL_PATH)
print(f"Model saved to: {MODEL_PATH}")


# ==============================================================================
# 13. MODEL LOADING
# ==============================================================================
print("\n" + "=" * 70)
print("STEP 13: Loading the Saved Model (sanity check)")
print("=" * 70)

loaded_model = tf.keras.models.load_model(MODEL_PATH)
sanity_loss, sanity_acc = loaded_model.evaluate(X_test, y_test_cat, verbose=0)
print(f"Reloaded model test accuracy: {sanity_acc:.4f} (should match Step 11 result)")

print("\nAll 13 steps complete. Proceed to '02_mediapipe_digit_recognition.py'")
print("for the real-time air-writing digit recognition app (Step 14).")