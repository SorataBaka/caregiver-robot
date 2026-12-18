"""
Fall detection: finds people in a camera picture and says which of them have fallen.

    ┌──────────────────────────────────────────────────────────────────────────────┐
    │ FALL MODEL OWNER: this is your file. The rest of the robot only relies on     │
    │                                                                              │
    │     FallDetector(model_path).detect(frame_bgr) -> list[Person]               │
    │                                                                              │
    │ with `fallen` set on each Person. Change anything inside as long as that      │
    │ stays true. Put the trained weights at models/fall_pose.pt (or pass           │
    │ --fall-model to the caregiver node).                                         │
    └──────────────────────────────────────────────────────────────────────────────┘

Until the trained model exists, the node falls back to the stock YOLO11 pose model and
counts *every* person as fallen, so the approach and alarm can be tested by walking (or
lying) in front of the robot.
"""

from dataclasses import dataclass

import numpy as np

from caregiver.paths import MODELS

DEFAULT_MODEL = MODELS / "fall_pose.pt"
STAND_IN_MODEL = MODELS / "yolo11n-pose.pt"  # downloaded automatically by Ultralytics
MIN_SCORE = 0.5            # ignore detections less sure than this
MIN_KEYPOINT_CONF = 0.5    # keypoints less sure than this are treated as not visible
MIN_VISIBLE_KEYPOINTS = 3  # fewer than this: use the box centre instead


@dataclass
class Person:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    keypoints: np.ndarray                   # (17, 2) x, y in pixels, COCO order
    keypoint_conf: np.ndarray               # (17,) 0..1
    score: float                            # how sure the model is, 0..1
    fallen: bool
    track_id: int | None = None             # same person keeps the same id between frames


def center(person):
    """
    (x, y) in pixels: the average of the visible keypoints. Hidden keypoints are reported
    as (0, 0), so averaging them all would drag the centre to the corner.
    """
    visible = person.keypoint_conf >= MIN_KEYPOINT_CONF
    if visible.sum() >= MIN_VISIBLE_KEYPOINTS:
        return tuple(person.keypoints[visible].mean(axis=0))
    x1, y1, x2, y2 = person.box
    return (x1 + x2) / 2, (y1 + y2) / 2


def horizontal_offset(person, frame_width):
    """Where the person is across the picture: -1 = left edge, 1 = right edge."""
    return 2 * center(person)[0] / frame_width - 1


def pick_target(people, previous_id=None):
    """The fallen person to go to: the one we were already following, else the surest."""
    fallen = [p for p in people if p.fallen]
    if not fallen:
        return None
    for p in fallen:
        if previous_id is not None and p.track_id == previous_id:
            return p
    return max(fallen, key=lambda p: p.score)


class FallDetector:
    def __init__(self, model_path=DEFAULT_MODEL, fall_classes=("fall", "fallen")):
        """
        model_path: YOLO11 pose weights. fall_classes: class names that mean "fallen".
        A model with only the class "person" (the stock one) counts everyone as fallen.
        """
        from ultralytics import YOLO  # slow to import, so only when actually used

        self.model = YOLO(str(model_path))
        names = set(self.model.names.values())
        self.fall_classes = set(fall_classes) & names or {"person"}

    def detect(self, frame_bgr):
        # track() keeps ids stable between frames, so the robot sticks to one person
        result = self.model.track(frame_bgr, persist=True, verbose=False)[0]
        if result.boxes is None or result.keypoints is None:
            return []
        boxes = result.boxes
        xy = result.keypoints.xy.cpu().numpy()
        conf = (result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None
                else np.ones(xy.shape[:2]))
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)

        people = []
        for i in range(len(boxes)):
            score = float(boxes.conf[i])
            if score < MIN_SCORE:
                continue
            name = self.model.names[int(boxes.cls[i])]
            people.append(Person(
                box=tuple(boxes.xyxy[i].tolist()),
                keypoints=xy[i],
                keypoint_conf=conf[i],
                score=score,
                fallen=name in self.fall_classes,
                track_id=ids[i],
            ))
        return people


# COCO keypoint pairs, for drawing a skeleton
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def draw_person(frame, person, is_target=False):
    import cv2

    color = (0, 0, 255) if person.fallen else (0, 200, 0)
    x1, y1, x2, y2 = map(int, person.box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_target else 1)
    label = f"{'FALLEN' if person.fallen else 'person'} {person.score:.2f}"
    cv2.putText(frame, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    visible = person.keypoint_conf >= MIN_KEYPOINT_CONF
    for a, b in SKELETON:
        if visible[a] and visible[b]:
            cv2.line(frame, tuple(map(int, person.keypoints[a])),
                     tuple(map(int, person.keypoints[b])), color, 2)
    cx, cy = map(int, center(person))
    cv2.drawMarker(frame, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
