"""
Thumbs-up detection: MediaPipe finds the hand, then the gesture classifier trained in
media_robotics (experiments/02_gesture_classifier) says which gesture it is.

models/thumbs_up.joblib is a copy of that gesture_model.joblib. It knows six gestures;
only "thumbs_up" matters here. A thumbs up only counts once it has been held steadily for
HOLD_FRAMES frames in a row, so one lucky frame can't switch the alarm off.
"""

import time
import urllib.request

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from caregiver.paths import MODELS

CLASSIFIER_PATH = MODELS / "thumbs_up.joblib"
HAND_MODEL_PATH = MODELS / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
GESTURE = "thumbs_up"
MIN_CONFIDENCE = 0.8   # classifier guesses below this don't count
HOLD_FRAMES = 10       # thumbs-up frames in a row needed to accept it

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]


def ensure_hand_model():
    if HAND_MODEL_PATH.exists():
        return
    print("Downloading MediaPipe hand model (about 8 MB)...")
    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    partial = HAND_MODEL_PATH.with_suffix(".part")  # so a broken download isn't kept
    urllib.request.urlretrieve(HAND_MODEL_URL, partial)
    partial.rename(HAND_MODEL_PATH)


def to_features(landmarks, handedness):
    """
    Same as media_robotics hand_utils.to_features; it must stay identical, or the
    classifier gets numbers it wasn't trained on.
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    pts -= pts[0]                     # wrist becomes (0, 0, 0)
    if handedness == "Left":
        pts[:, 0] *= -1               # mirror a left hand to look like a right hand
    size = np.linalg.norm(pts[9, :2])  # wrist -> middle-finger base
    if size > 0:
        pts /= size
    return pts.flatten()


class ThumbsUpDetector:
    def __init__(self, classifier_path=CLASSIFIER_PATH):
        ensure_hand_model()
        self.classifier = joblib.load(classifier_path)
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,  # the person may hold up either hand
        ))
        self.start = time.monotonic()
        self.last_ms = -1
        self.streak = 0
        self.last_hands = []      # landmarks from the latest frame, for drawing
        self.last_guess = None    # (gesture, confidence) of the latest frame

    def reset(self):
        self.streak = 0

    def update(self, frame_bgr):
        """Look at one frame. Returns True once a thumbs up has been held long enough."""
        # VIDEO mode needs timestamps that always go up
        self.last_ms = max(int((time.monotonic() - self.start) * 1000), self.last_ms + 1)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self.last_ms)

        self.last_hands = result.hand_landmarks
        self.last_guess = None
        seen = False
        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            probs = self.classifier.predict_proba(
                [to_features(landmarks, handedness[0].category_name)])[0]
            best = probs.argmax()
            gesture, conf = self.classifier.classes_[best], float(probs[best])
            if self.last_guess is None or gesture == GESTURE:
                self.last_guess = (gesture, conf)
            if gesture == GESTURE and conf >= MIN_CONFIDENCE:
                seen = True
        # The robot's camera isn't mirrored, unlike the webcam the model was trained on.
        # to_features mirrors left hands anyway, so this shouldn't matter, but check it.
        self.streak = self.streak + 1 if seen else 0
        return self.streak >= HOLD_FRAMES

    def draw(self, frame):
        h, w = frame.shape[:2]
        for landmarks in self.last_hands:
            pts = [(int(p.x * w), int(p.y * h)) for p in landmarks]
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
        if self.last_guess:
            gesture, conf = self.last_guess
            cv2.putText(frame, f"hand: {gesture} {conf:.2f}  hold {self.streak}/{HOLD_FRAMES}",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    def close(self):
        self.hands.close()
