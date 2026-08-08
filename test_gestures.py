# test_gestures.py - (Optional) Basic tests for gesture_classifier.py
import numpy as np
from gesture_classifier import classify_gesture

# Example: stubbed landmarks for open palm (all finger tips above PIP)
open_landmarks = [(0.5, 0.9, 0)] * 21  # stub
open_landmarks[8] = (0.5, 0.4, 0)   # index tip high
open_landmarks[12] = (0.6, 0.4, 0)  # middle tip high
open_landmarks[16] = (0.4, 0.4, 0)  # ring tip high
open_landmarks[20] = (0.6, 0.4, 0)  # pinky tip high
# Rest points are around y=0.9 (palm)
print("Open Palm test:", classify_gesture(open_landmarks))

# Example: stubbed landmarks for fist (all folded)
fist_landmarks = [(0.5, 0.4, 0)] * 21  # stub (all tips low)
print("Fist test:", classify_gesture(fist_landmarks))

# Example: thumb up (thumb high, others low)
thumbs_landmarks = [(0.5, 0.4, 0)] * 21
thumbs_landmarks[4] = (0.5, 0.2, 0)   # thumb tip high
thumbs_landmarks[3] = (0.5, 0.3, 0)   # thumb IP joint
print("Thumbs Up test:", classify_gesture(thumbs_landmarks))
