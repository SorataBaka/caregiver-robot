# Models

| File | What | Who | In git? |
|---|---|---|---|
| `thumbs_up.joblib` | Gesture classifier (6 gestures, uses `thumbs_up`). Copied from `media_robotics/experiments/02_gesture_classifier/gesture_model.joblib`. | done | yes |
| `fall_pose.pt` | YOLO11 pose model trained to detect fallen people. Class name `fall` or `fallen` marks a fallen person (see `fall_detector.py`). | fall model owner | add it when ready |
| `hand_landmarker.task` | MediaPipe hand model | downloaded on first run | no |
| `yolo11n-pose.pt` | Stock YOLO11 pose model, used as a stand-in until `fall_pose.pt` exists | downloaded on first run | no |

`thumbs_up.joblib` was trained with scikit-learn 1.10.0, which `pixi.toml` pins. If you
retrain it with another version, update the pin too.
