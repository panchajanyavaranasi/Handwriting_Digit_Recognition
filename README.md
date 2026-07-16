# Handwritten Digit Recognition with MediaPipe Integration

An end-to-end project that trains a CNN on MNIST and then uses it to
recognize digits drawn **in the air** with your index finger, tracked live
via a webcam using MediaPipe Hands.

## Project structure

```
digit_project/
├── 01_train_digit_cnn.py            # Steps 1-13: data -> EDA -> preprocessing
│                                     # -> baseline CNN -> tuning -> best model
│                                     # -> evaluation -> save/load
├── 02_mediapipe_digit_recognition.py# Step 14: real-time air-writing app
├── requirements.txt
├── outputs/                         # created automatically
│   ├── digit_cnn_model.keras         # the saved trained model
│   ├── best_model_checkpoint.keras
│   ├── eda_class_distribution.png
│   ├── eda_sample_images.png
│   ├── training_curves.png
│   └── confusion_matrix.png
└── README.md
```

## Requirements

- **Python 3.10 or 3.11** (Python 3.12/3.13 are NOT supported — MediaPipe's
  legacy `solutions` API, used by `mp.solutions.hands`, does not ship
  working wheels for newer Python versions yet)
- A webcam (only needed for the real-time app, not for training)

## Setup

**Windows (PowerShell):**
```powershell
py -3.11 -m venv venv311
venv311\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell blocks the activation script with an execution-policy error,
run this once per terminal session first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

**macOS/Linux:**
```bash
python3.11 -m venv venv311
source venv311/bin/activate
pip install -r requirements.txt
```

### Pinned versions (important)

This project pins specific versions in `requirements.txt` because newer
releases of TensorFlow, MediaPipe, and NumPy conflict with each other:

| Package | Version | Why |
|---|---|---|
| Python | 3.10 / 3.11 | MediaPipe's `solutions` API isn't built for 3.12+ |
| tensorflow | 2.15.0 | Compatible with numpy `<2.0` and Keras 2.x `.keras` format |
| mediapipe | 0.10.9 | Last version with a reliably working `solutions` API that doesn't drag in `jax`/numpy 2.x |
| numpy | 1.26.4 | Satisfies both tensorflow's `<2.0` requirement and mediapipe |

If you ever see errors like `AttributeError: module 'mediapipe' has no
attribute 'solutions'` or `numpy` version conflicts, reinstall using the
exact pinned versions above rather than the latest ones.

**Note on model compatibility:** always train and load the model using the
*same* environment/Keras version. A `.keras` file saved under Keras 3
(newer TensorFlow) will fail to load under Keras 2.15 with an error like
`Unrecognized keyword arguments: ['batch_shape', 'optional']`. If you
retrain in a different environment, rerun `01_train_digit_cnn.py` there
before running the MediaPipe app.

## Step 1 — Train the model

```bash
python 01_train_digit_cnn.py
```

This runs the full pipeline:

1. **Problem Statement** — classify handwritten digits (0-9) with a CNN,
   robust enough to generalize to camera-captured, hand-drawn digits.
2. **Import Dataset** — loads MNIST via `tf.keras.datasets.mnist`.
3. **EDA** — class balance chart + sample images per digit, saved as PNGs.
4. **Image Preprocessing** — normalization to `[0,1]` and reshaping to
   `(28, 28, 1)`.
5. **Feature Extraction** — handled implicitly by the CNN's conv/pool
   layers (explained inline in the script).
6. **Input–Output Separation** — `X` (images) vs `y` (one-hot labels).
7. **Train-Test Split** — stratified train/validation split (test set is
   MNIST's original held-out set).
8. **Baseline CNN Model** — a simple 2-conv-layer network trained for a
   few epochs to establish a reference accuracy.
9. **Hyperparameter Tuning** — manual grid search over filters, dropout,
   dense units, and learning rate (swap in `keras-tuner` for a larger
   search if you like).
10. **Best CNN Model** — retrained with the winning hyperparameters, plus
    batch norm, dropout, light data augmentation, early stopping, and
    checkpointing for extra robustness.
11. **Model Evaluation** — test accuracy, classification report, and a
    confusion matrix heatmap.
12. **Model Saving** — saved to `outputs/digit_cnn_model.keras`.
13. **Model Loading** — reloads the saved model as a sanity check before
    handing off to the real-time app.

## Step 2 — Run the real-time air-writing app

```bash
python 02_mediapipe_digit_recognition.py
```

This is **Step 14** of the workflow:

- Captures live webcam video with OpenCV.
- Detects hand landmarks with MediaPipe Hands.
- Tracks the index fingertip (landmark #8); a simple "finger up" gesture
  (tip above the PIP joint) toggles drawing on/off, so you can move your
  hand without drawing unwanted lines.
- Draws the fingertip trajectory on a virtual canvas overlaid on the
  video feed.
- On demand (`p` key), converts the canvas into an image, crops to the
  drawn strokes, pads to a square, resizes to 28×28, and normalizes it —
  matching the exact preprocessing used during training.
- Loads `outputs/digit_cnn_model.keras` and predicts the digit.
- Displays the predicted digit and confidence on screen.

**Controls:**
| Key | Action |
|-----|--------|
| Draw | Raise your index finger (others down) and move it in front of the camera |
| `p` | Run prediction on the current canvas |
| `c` | Clear the canvas |
| `q` | Quit |

## Uploading this project to GitHub

The trained model and generated plots live in `outputs/`, and `venv311/`
can be several GB — both are excluded via `.gitignore` so your repo stays
small. Anyone who clones the repo just runs `01_train_digit_cnn.py` once
to regenerate `outputs/` locally.

```bash
cd C:\CV_Handwritten_Digits

# One-time git setup (skip if already configured)
git init
git add .
git commit -m "Initial commit: handwritten digit recognition with MediaPipe"

# Create a new empty repo on github.com first (no README/license),
# then connect it and push:
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

For any future changes:
```bash
git add .
git commit -m "Describe your change"
git push
```

## Notes / tips for best accuracy

- Draw digits large and centered, similar in stroke-thickness ratio to
  MNIST digits (thick, bold strokes work better than thin ones).
- Good, even lighting improves MediaPipe's hand-tracking accuracy.
- If predictions are consistently wrong for certain digits, add more
  data augmentation (rotation/shear) in Step 10 to better match how
  people write in the air versus MNIST's centered scanned digits.