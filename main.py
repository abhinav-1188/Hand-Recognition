# main.py - Capture webcam, detect hands, classify gestures, display overlay.

import cv2
import mediapipe as mp
from gesture_classifier import classify_gesture

# Initialize MediaPipe Hands model (detect up to 2 hands for speed)
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Open default webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

while True:
    success, frame = cap.read()
    if not success:
        print("ERROR: Failed to capture image")
        break

    # Flip and convert color
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame with MediaPipe
    results = hands.process(rgb_frame)
    annotated = frame.copy()

    # Loop through detected hands
    if results.multi_hand_landmarks:
        for hand_landmarks, hand_class in zip(results.multi_hand_landmarks, 
                                              results.multi_handedness):
            # Draw hand landmarks on frame
            mp_draw.draw_landmarks(
                annotated, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # Convert normalized landmarks to pixel coordinates
            h, w, _ = frame.shape
            coords = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
            # Gesture classification
            gesture = classify_gesture(coords)

            # Compute bounding box of hand
            x_coords = [p[0] for p in coords]
            y_coords = [p[1] for p in coords]
            x_min = int(min(x_coords) * w) - 20
            x_max = int(max(x_coords) * w) + 20
            y_min = int(min(y_coords) * h) - 20
            y_max = int(max(y_coords) * h) + 20
            # Clamp to image bounds
            x_min, y_min = max(x_min, 0), max(y_min, 0)
            x_max, y_max = min(x_max, w), min(y_max, h)

            # Draw bounding box
            cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max),
                          (0, 255, 0), 2)

            # Map gesture to action (stub)
            action = ""
            if gesture == "ThumbsUp":
                action = "Play/Pause"
            elif gesture == "OpenPalm":
                action = "Volume Up"
            elif gesture == "Fist":
                action = "Volume Down"

            # Label gesture (or action) above hand
            label = action if action else gesture
            cv2.putText(annotated, label, (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Display annotated frame
    cv2.imshow("Hand Gesture Recognition", annotated)

    # Exit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
