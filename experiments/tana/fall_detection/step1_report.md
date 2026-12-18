# Step 1 – Body pose from the Mac webcam (done 2026-12-18)

**Goal:** Check that a pretrained model can find a person and measure the torso tilt, before using ROS or the robot.

## What we used
- **Model:** MediaPipe PoseLandmarker *full* (Google, pretrained, 33 body landmarks, no fine-tuning).
  The model file downloads automatically to `~/ros2_ws/models/pose_landmarker_full.task`.
- **Why MediaPipe instead of YOLO-pose:** it was already installed in the pixi env (also used for the thumbs-up gesture), and it needs no PyTorch on Python 3.14.
- **Code:**
  - `src/hello/hello/fall_utils.py`: `PoseTracker`, `pose_features()`, `posture_label()`, drawing helpers
  - `src/hello/hello/fall_camera_test.py`: webcam test window (entry point `fall_camera_test`)

## Features calculated each frame
| Feature | Definition | Used for |
|---|---|---|
| `box` | min/max of the visible landmarks (visibility ≥ 0.5) | drawing, size |
| `aspect` | box width / height | fallback when the torso is not visible |
| `torso_angle` | angle of the hip-midpoint → shoulder-midpoint line from vertical (0° = upright, 90° = horizontal) | main posture cue |
| `center_x` | horizontal center of the box | later: turn the robot to keep the person centered |

Rule for one frame: `torso_angle > 60°` → LYING (or `aspect > 1.2` if the torso is not visible), otherwise UPRIGHT.

## How to run
```bash
cd ~/ros2_ws && pixi shell
source install/local_setup.zsh
ros2 run hello fall_camera_test        # q to quit, --camera 1 for another camera
```

## Result
- The window opened, and the skeleton and box were drawn correctly.
- Upright: UPRIGHT. Lying: a red **LYING** appeared at a torso angle of about **65° and above**, which matches the 60° threshold.

## Limitation found (fixed in Step 2)
This rule looks at one frame only, so it cannot tell *falling* from *lying down on purpose*. Step 2 adds timing: the change must be sudden, and the person must stay down.
