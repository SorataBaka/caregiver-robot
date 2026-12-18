# Step 2 – Time-based fall decision (done 2026-12-18)

**Goal:** Tell a real fall (sudden, then the person stays down) from lying down on purpose, sitting, or bending. Webcam only; no ROS or robot yet.

## Fall rule (`FallDetector` in `src/hello/hello/fall_utils.py`)
| State | Condition |
|---|---|
| UPRIGHT | smoothed torso angle < 40° |
| FALLING | went from < 40° to > 60° within **≤ 1.0 s** (`sudden_max`) |
| FALLEN (alarm) | still > 60° **1.5 s** (`confirm_time`) after a FALLING |
| LYING | > 60°, but got there slowly, so no alarm |
| PARTIAL | person detected, but shoulders + hips not clearly visible, so posture unknown |
| NO_PERSON | nobody seen for > 1 s |

- The torso angle is the **median of the last 5 frames**, so 1–2 bad frames cannot change the state.
- FALLING/FALLEN are sticky: if the person disappears after falling, we keep the alarm. Being upright for 1 s clears it.
- Between 40° and 60° the state is held (hysteresis).

## Problem found and how we fixed it (v1 → v2)
**v1 symptom:** sitting at the desk sometimes gave FALLING/FALLEN.

**Analysis of the log (`step2_log.csv`, 3,687 frames):**
- 73 % of frames had **no torso angle**, because the desk hides the hips.
- v1 then guessed from the box shape (`aspect > 1.2` → lying). But head + shoulders + arms close to the camera already makes a wide box, so sitting was classified as lying.

**v2 fixes:**
1. Removed the aspect-ratio fallback. A hidden torso now gives `PARTIAL` (unknown), never lying.
2. Shoulders/hips now need visibility ≥ 0.65 (was 0.5), so hips that the model guessed behind the desk are ignored.
3. Median filter over 5 frames.

**Replaying the v1 log through v2:** FALLEN went from 204 frames to **0**. Most of the desk time became PARTIAL.

## Test tools added (`fall_camera_test`)
- `f` key: rotates the image 90°, which acts as an instant "fake fall" for testing the timing logic without lying down.
- `--video file.mov`: runs on a recorded clip, using the video's own clock.
- `--log file.csv`: saves t, raw angle, smoothed angle, aspect, center_x, and state for every frame.
- `--sudden`, `--confirm`: tune the thresholds.

## Offline checks (simulated angle sequences, all passed)
fast fall + stay → FALLEN · slow lie-down → LYING · fall + get up within 1 s → UPRIGHT (no alarm) · fall then out of view → FALLEN · walk out of frame → NO_PERSON · sitting at desk (wide box, no torso) → PARTIAL · 1–2 noisy frames → stays UPRIGHT · rotate fake fall → FALLEN → UPRIGHT

## Live test result (v2, log `step2b_log.csv`)
- Sitting close at the desk: stays **PARTIAL**, no false alarms.
- Standing ~2 m away and pressing `f`: FALLING, then **FALLEN** about 1.5 s later.

## Still to do
- Real falls on recorded phone clips (onto a bed) with `--video`, to build a small evaluation set (count correct and wrong detections) for the report.
- The robot camera viewpoint (low, ~1.5–2 m away) is different from the laptop webcam. Covered in Step 3.
