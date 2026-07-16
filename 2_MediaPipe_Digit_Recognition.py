"""
==============================================================================
STEP 14: MEDIAPIPE INTEGRATION - REAL-TIME AIR-WRITING DIGIT RECOGNITION
==============================================================================
This script:
  - Captures live video from the webcam
  - Detects hand landmarks using MediaPipe Hands
  - Tracks the index fingertip (landmark #8)
  - Draws the fingertip trajectory on a virtual canvas ("air writing")
  - Converts the virtual canvas into an image
  - Resizes/preprocesses the image to match the CNN's expected input (28x28x1)
  - Loads the saved CNN model (from 01_train_digit_cnn.py)
  - Predicts the handwritten digit
  - Displays the predicted digit on screen in real time

CONTROLS (while the webcam window is focused):
  - Pinch index finger up (default drawing mode) to draw
  - Press 'p'      -> run prediction on the current canvas drawing
  - Press 'c'      -> clear the canvas
  - Press 'q'      -> quit the application

Run:
    pip install -r requirements.txt
    python 02_mediapipe_digit_recognition.py
==============================================================================
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import os

MODEL_PATH = os.path.join("outputs", "digit_cnn_model.keras")

# ------------------------------------------------------------------
# Load the trained CNN model (Step 14 sub-step: "Load the saved CNN model")
# ------------------------------------------------------------------
print("Loading trained CNN model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

# ------------------------------------------------------------------
# MediaPipe Hands setup
# ------------------------------------------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

INDEX_FINGERTIP = 8
INDEX_PIP = 6  # used to detect whether the finger is extended (drawing gesture)

# ------------------------------------------------------------------
# Video capture + virtual canvas
# ------------------------------------------------------------------
cap = cv2.VideoCapture(0)
FRAME_W, FRAME_H = 960, 720
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)

prev_point = None
predicted_digit = None
prediction_confidence = None

DRAW_COLOR = (255, 255, 255)
DRAW_THICKNESS = 8


def is_index_finger_up(hand_landmarks, frame_h):
    """Simple heuristic: index fingertip is above the PIP joint (y is smaller)."""
    tip_y = hand_landmarks.landmark[INDEX_FINGERTIP].y * frame_h
    pip_y = hand_landmarks.landmark[INDEX_PIP].y * frame_h
    return tip_y < pip_y


def preprocess_canvas_for_model(canvas_bgr):
    """
    Convert the drawn virtual canvas into a 28x28 grayscale, normalized
    tensor matching the CNN's expected input shape, mirroring MNIST-style
    formatting (white digit on black background).
    """
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)

    # Find bounding box of the drawn strokes to crop tightly around the digit
    coords = cv2.findNonZero(gray)
    if coords is None:
        return None  # nothing drawn yet

    x, y, w, h = cv2.boundingRect(coords)
    pad = 20
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    digit_crop = gray[y1:y2, x1:x2]

    # Make it square by padding the shorter side (preserve aspect ratio)
    h_crop, w_crop = digit_crop.shape
    side = max(h_crop, w_crop)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h_crop) // 2
    x_off = (side - w_crop) // 2
    square[y_off:y_off + h_crop, x_off:x_off + w_crop] = digit_crop

    # Resize to 28x28 (Step: "Resize and preprocess the image")
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize to [0, 1] and reshape to (1, 28, 28, 1) for the CNN
    normalized = resized.astype("float32") / 255.0
    tensor = normalized.reshape(1, 28, 28, 1)
    return tensor


print("\nStarting webcam. Controls: draw with index finger up, "
      "'p' = predict, 'c' = clear, 'q' = quit.\n")

while True:
    success, frame = cap.read()
    if not success:
        print("Failed to read from webcam.")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect hand landmarks (Step: "Detect hand landmarks using MediaPipe")
    results = hands.process(rgb_frame)

    drawing_now = False

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        # Track the index fingertip (Step: "Track the index fingertip")
        tip = hand_landmarks.landmark[INDEX_FINGERTIP]
        cx, cy = int(tip.x * FRAME_W), int(tip.y * FRAME_H)

        if is_index_finger_up(hand_landmarks, FRAME_H):
            drawing_now = True
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

            # Draw the fingertip trajectory on the virtual canvas
            if prev_point is not None:
                cv2.line(canvas, prev_point, (cx, cy), DRAW_COLOR, DRAW_THICKNESS)
            prev_point = (cx, cy)
        else:
            prev_point = None
    else:
        prev_point = None

    # Overlay the canvas onto the live frame for visual feedback
    combined = cv2.addWeighted(frame, 0.7, canvas, 1.0, 0)

    # Display current prediction, if any
    if predicted_digit is not None:
        cv2.putText(
            combined,
            f"Prediction: {predicted_digit}  ({prediction_confidence:.1%})",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 0, 255),
            3,
        )

    cv2.putText(combined, "p: predict | c: clear | q: quit",
                (20, FRAME_H - 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2)

    cv2.imshow("Air-Writing Digit Recognition", combined)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    elif key == ord("c"):
        canvas = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        predicted_digit = None
        prediction_confidence = None
        prev_point = None

    elif key == ord("p"):
        # Convert canvas -> image -> preprocess -> predict
        tensor = preprocess_canvas_for_model(canvas)
        if tensor is None:
            print("Nothing drawn yet — draw a digit first.")
        else:
            probs = model.predict(tensor, verbose=0)[0]
            predicted_digit = int(np.argmax(probs))
            prediction_confidence = float(np.max(probs))
            print(f"Predicted digit: {predicted_digit} "
                  f"(confidence: {prediction_confidence:.2%})")

cap.release()
cv2.destroyAllWindows()
hands.close()