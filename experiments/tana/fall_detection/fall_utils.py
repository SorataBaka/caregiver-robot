"""Shared helpers for fall detection (自由課題, group 4, ML part).

Pipeline:
  camera frame -> MediaPipe PoseLandmarker (pretrained, 33 body points)
               -> features (bounding box, aspect ratio, torso angle)
               -> posture label (rule-based, later: fall state machine)
"""
import math
import os
import time
import urllib.request

import cv2
import numpy as np

# Pretrained pose model from Google (downloaded once, ~9 MB). "full" is more
# robust than "lite" for unusual poses such as lying on the floor.
POSE_MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
                  'pose_landmarker_full/float16/latest/pose_landmarker_full.task')
DEFAULT_POSE_MODEL = os.path.expanduser('~/ros2_ws/models/pose_landmarker_full.task')

# MediaPipe pose landmark indices we use.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28

# Lines to draw the body skeleton (no face/hand details).
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),   # shoulders + arms
    (11, 23), (12, 24), (23, 24),                       # torso
    (23, 25), (25, 27), (24, 26), (26, 28),             # legs
]

VIS_MIN = 0.5   # a landmark with visibility below this is treated as "not seen"
TORSO_VIS = 0.65  # stricter for shoulders/hips: a guessed hip (e.g. hidden by a desk)
                  # gives a wrong torso angle, so we would rather say "unknown"


def open_camera(index=0, width=640, height=480):
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise RuntimeError(
            f'Cannot open camera {index}. On macOS allow the terminal app in '
            'System Settings > Privacy & Security > Camera, then restart it. '
            'If an iPhone is nearby, try camera index 1.')
    return cap


def ensure_pose_model(path=DEFAULT_POSE_MODEL):
    """Download the MediaPipe pose model the first time."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f'Downloading pose model to {path} ...')
        urllib.request.urlretrieve(POSE_MODEL_URL, path)
    return path


class PoseTracker:
    """MediaPipe Tasks PoseLandmarker, one person, video mode."""

    def __init__(self, model_path=DEFAULT_POSE_MODEL):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self._mp = mp
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=ensure_pose_model(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = 0

    def detect(self, bgr):
        """Return a (33, 4) array [x_px, y_px, z, visibility], or None if no person."""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self._last_ts + 1)  # must increase
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.pose_landmarks:
            return None
        return np.array([[p.x * w, p.y * h, p.z, p.visibility]
                         for p in result.pose_landmarks[0]], dtype=np.float32)

    def close(self):
        self._landmarker.close()


def _mid(lm, a, b, vmin=VIS_MIN):
    """Midpoint of two landmarks, or None if neither is visible."""
    pa, pb = lm[a], lm[b]
    va, vb = pa[3] >= vmin, pb[3] >= vmin
    if va and vb:
        return (pa[:2] + pb[:2]) / 2
    if va:
        return pa[:2].copy()
    if vb:
        return pb[:2].copy()
    return None


def pose_features(lm):
    """Numbers that describe the posture.

    box          (x1, y1, x2, y2) around all visible landmarks, in pixels
    center_x     horizontal center of the box (used later to steer the robot)
    aspect       box width / height  (standing ~0.3-0.6, lying > 1)
    torso_angle  angle of the hip->shoulder line from vertical, degrees
                 (0 = upright, 90 = horizontal). None if not visible.
    """
    vis = lm[lm[:, 3] >= VIS_MIN]
    if len(vis) < 4:
        return None
    x1, y1 = vis[:, 0].min(), vis[:, 1].min()
    x2, y2 = vis[:, 0].max(), vis[:, 1].max()
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)

    torso_angle = None
    sh = _mid(lm, L_SHOULDER, R_SHOULDER, TORSO_VIS)
    hp = _mid(lm, L_HIP, R_HIP, TORSO_VIS)
    if sh is not None and hp is not None:
        dx, dy = sh - hp
        # image y grows downward, so "up" is -dy
        torso_angle = math.degrees(math.atan2(abs(dx), -dy))

    return {
        'box': (int(x1), int(y1), int(x2), int(y2)),
        'center_x': float((x1 + x2) / 2),
        'aspect': float(w / h),
        'torso_angle': torso_angle,
        'n_visible': int(len(vis)),
    }


def posture_label(feat):
    """Very first rule (Step 1 only): one frame, no time check yet."""
    if feat is None:
        return 'NO PERSON'
    ang = feat['torso_angle']
    if ang is not None and ang > 60:
        return 'LYING'
    if ang is None and feat['aspect'] > 1.2:
        return 'LYING'
    return 'UPRIGHT'


def effective_angle(feat):
    """Torso angle, or None when shoulders + hips are not clearly visible.

    Step 2 v1 guessed from the box shape (aspect > 1.2 = lying) when the torso
    was hidden. Test log: 73 % of frames had no torso (sitting at a desk hides
    the hips) and a head+shoulders+arms box is wide -> false LYING/FALLING.
    So now: no torso -> "unknown", never "lying".
    """
    if feat is None:
        return None
    return feat['torso_angle']


class FallDetector:
    """Turns per-frame posture into a fall decision using TIME.

    States
      NO_PERSON  nobody seen for longer than lost_timeout
      UPRIGHT    torso roughly vertical
      FALLING    went from upright to lying FAST (<= sudden_max s); waiting to confirm
      FALLEN     stayed lying for >= confirm_time s after a fast drop   <- the alarm
      LYING      lying, but got there SLOWLY (lay down on purpose) -> no alarm
      PARTIAL    a person is seen but shoulders+hips are not (too close / hidden)
                 -> posture unknown, no decision. On the robot: back up a bit.

    The torso angle is smoothed with a median of the last `smooth_n` frames so
    one bad frame cannot flip the state.

    FALLING/FALLEN are "sticky": if the person disappears from view (common when
    lying on the floor) we keep the state. Only being upright again for
    recover_time seconds clears it.
    """

    def __init__(self, upright_max=40.0, lying_min=60.0, sudden_max=1.0,
                 confirm_time=1.5, recover_time=1.0, lost_timeout=1.0,
                 smooth_n=5):
        self.upright_max = upright_max      # below this = upright
        self.lying_min = lying_min          # above this = lying (40..60 = in between)
        self.sudden_max = sudden_max        # max seconds from upright to lying for a "fall"
        self.confirm_time = confirm_time    # must stay lying this long
        self.recover_time = recover_time    # must be upright this long to reset
        self.lost_timeout = lost_timeout
        self.smooth_n = smooth_n
        self.reset()

    def reset(self):
        self.state = 'NO_PERSON'
        self.last_seen = None
        self.last_upright = None     # last time the torso was upright
        self.lying_since = None      # first frame of the current lying period
        self.upright_since = None    # first frame of the current upright period
        self.drop_time = None        # how long upright -> lying took (for display/log)
        self.recent = []             # last few (t, raw angle) for the median filter
        self.angle = None            # smoothed angle of the latest frame

    def update(self, feat, t):
        """Feed one frame's features (or None) at time t (seconds). Returns the state."""
        raw = effective_angle(feat)
        if raw is not None:
            if self.recent and t - self.recent[-1][0] > 0.5:
                self.recent = []          # long gap: old values are stale
            self.recent.append((t, raw))
            self.recent = self.recent[-self.smooth_n:]
            ang = float(np.median([a for _, a in self.recent]))
        else:
            ang = None
        self.angle = ang

        if ang is None:
            if (self.state in ('UPRIGHT', 'LYING', 'PARTIAL', 'NO_PERSON')
                    and (self.last_seen is None
                         or t - self.last_seen > self.lost_timeout)):
                self.state = 'PARTIAL' if feat is not None else 'NO_PERSON'
            if self.state == 'FALLING' and self.lying_since is not None \
                    and t - self.lying_since >= self.confirm_time:
                self.state = 'FALLEN'   # was falling, then vanished: assume the worst
            return self.state

        self.last_seen = t

        if ang < self.upright_max:
            self.lying_since = None
            if self.upright_since is None:
                self.upright_since = t
            self.last_upright = t
            if self.state in ('NO_PERSON', 'UPRIGHT', 'PARTIAL'):
                self.state = 'UPRIGHT'
            elif t - self.upright_since >= self.recover_time:
                self.state = 'UPRIGHT'           # got up again
        elif ang > self.lying_min:
            self.upright_since = None
            if self.lying_since is None:
                self.lying_since = t
                if self.state in ('UPRIGHT', 'NO_PERSON', 'PARTIAL'):
                    if self.last_upright is not None:
                        self.drop_time = t - self.last_upright
                    else:
                        self.drop_time = None
                    if self.drop_time is not None and self.drop_time <= self.sudden_max:
                        self.state = 'FALLING'
                    else:
                        self.state = 'LYING'
            if self.state == 'FALLING' and t - self.lying_since >= self.confirm_time:
                self.state = 'FALLEN'
        else:
            # in between (e.g. bending, or mid-fall): keep the state, but it breaks
            # an "upright" streak
            self.upright_since = None
        return self.state

    def lying_seconds(self, t):
        return 0.0 if self.lying_since is None else t - self.lying_since


STATE_COLORS = {   # BGR
    'NO_PERSON': (180, 180, 180),
    'PARTIAL': (255, 200, 0),
    'UPRIGHT': (0, 255, 0),
    'LYING': (0, 255, 255),
    'FALLING': (0, 165, 255),
    'FALLEN': (0, 0, 255),
}


def draw_pose(img, lm, feat=None):
    for a, b in POSE_CONNECTIONS:
        if lm[a, 3] >= VIS_MIN and lm[b, 3] >= VIS_MIN:
            cv2.line(img, (int(lm[a, 0]), int(lm[a, 1])),
                     (int(lm[b, 0]), int(lm[b, 1])), (0, 255, 0), 2)
    for x, y, _, v in lm:
        if v >= VIS_MIN:
            cv2.circle(img, (int(x), int(y)), 3, (0, 0, 255), -1)
    if feat is not None:
        x1, y1, x2, y2 = feat['box']
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cx = int(feat['center_x'])
        cv2.line(img, (cx, y1), (cx, y2), (255, 200, 0), 1)


def put_label(img, text, row=0, color=(255, 255, 255)):
    y = 30 + 30 * row
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
