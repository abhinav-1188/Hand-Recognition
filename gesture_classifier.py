# gesture_classifier.py - Simple rule-based gesture classification using landmarks.

def classify_gesture(landmarks):
    """
    Classify gesture from a list of 21 (x, y, z) landmarks (normalized).
    Returns one of: "OpenPalm", "Fist", "ThumbsUp", or "Unknown".
    """
    if not landmarks or len(landmarks) != 21:
        return "Unknown"

    # Determine if fingers (index, middle, ring, pinky) are extended.
    fingers = []
    # Landmark indices for fingertips and corresponding PIP joints
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    for tip, pip in zip(tip_ids, pip_ids):
        # In image coords: lower y means higher (finger up)
        if landmarks[tip][1] < landmarks[pip][1]:
            fingers.append(1)
        else:
            fingers.append(0)

    # All fingers extended -> Open Palm
    if sum(fingers) == 4:
        return "OpenPalm"
    # All fingers folded -> could be Fist or ThumbsUp
    if sum(fingers) == 0:
        # Check thumb: compare thumb tip and IP joint
        # If thumb tip is above its IP joint, assume thumbs up
        if landmarks[4][1] < landmarks[3][1]:
            return "ThumbsUp"
        else:
            return "Fist"
    # Otherwise not recognized
    return "Unknown"
