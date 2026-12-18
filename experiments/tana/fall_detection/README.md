# Fall detection experiments (Tana)

This is a rule-based fall detector: **MediaPipe Pose** (pretrained, no fine-tuning) plus **timing rules**.
It is still an experiment and is not yet wired into `ros2_ws/src/caregiver/`.

## Idea
1. MediaPipe PoseLandmarker finds 33 body points. From the shoulders and hips we get the **torso angle** (0° = upright, 90° = horizontal).
2. A fall is a **sudden** change (upright → lying in ≤ 1.0 s) followed by **staying down** for 1.5 s.
   Lying down slowly gives `LYING` (no alarm). Getting up quickly cancels the alarm.
3. If the shoulders and hips are not clearly visible (too close to the camera, or hidden by a desk), the state is `PARTIAL`. It is never guessed as lying.

States: `UPRIGHT`, `FALLING`, `FALLEN` (alarm), `LYING`, `PARTIAL`, `NO_PERSON`. Details and test results are in
[step1_report.md](step1_report.md) and [step2_report.md](step2_report.md).

## Files
| File | What |
|---|---|
| `fall_utils.py` | `PoseTracker` (MediaPipe), `pose_features()`, `FallDetector` (time-based state machine), drawing |
| `fall_camera_test.py` | laptop webcam or video file test, no ROS |
| `fall_detector_node.py` | ROS node: `/image_raw/compressed` (default; raw `Image` topics also work) → `/fall_state` (String), `/person_offset` (Float32, -1 left … +1 right) |
| `logs/step2_v1_log.csv` | webcam log of v1 (many false alarms, analysed in step2_report) |
| `logs/step2_v2_log.csv` | webcam log of v2 (fixed) |
| `step3_report.md`, `logs/step3_robot_log.csv` | robot camera over ROS: 32 fps, 11 ms per frame |

## Run (inside `pixi shell`, from this folder)
```bash
python fall_camera_test.py                       # webcam; keys: q quit, r reset, f fake fall (rotate 90°)
python fall_camera_test.py --video fall1.mov     # recorded clip
python fall_detector_node.py                     # needs robot/start.sh running (camera on /image_raw/compressed)
```
The pose model (`pose_landmarker_full.task`, ~9 MB) downloads on first run to `~/ros2_ws/models/`.

## Status
- [x] Step 1: pose and torso angle on the webcam
- [x] Step 2: time-based fall rule; fixed false alarms when sitting at a desk
- [x] Step 3: robot camera over ROS: 32 fps received, 11 ms per frame (on a phone hotspot; see below)
- [x] Step 4–5: trained our own CNN classifier instead of hand-written rules: see [../fall_cnn](../fall_cnn)
- [ ] Evaluate on recorded fall clips
- [ ] Fit into the `caregiver` contract `FallDetector(model_path).detect(frame) -> list[Person]`
      (this detector is MediaPipe + time-based, not a trained YOLO `fall_pose.pt`)

## Notes for the team (measured in Step 3)
- **Class Wi-Fi is not usable for video:** ping Mac→router 4.7 ms, but Mac→Pi **4,300 ms**. On a phone hotspot: Mac→Pi 9 ms and 32 fps.
- **QoS:** for `/image_raw/compressed` over Wi-Fi, BEST_EFFORT gave 6.4 fps vs RELIABLE 2.8 fps. For **raw** 640×480 images on localhost it was the opposite (BEST_EFFORT 0.2 fps, RELIABLE 20 fps). `camera.py` uses BEST_EFFORT, which is right for compressed.
- `/person_offset` can go beyond ±1 (e.g. -1.33) when a person is cut off at the image edge, so clamp it before steering.
