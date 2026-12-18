# Step 3 – Fall detector on the robot camera over ROS (done 2026-12-18)

**Goal:** Run the Step 2 detector on the Raspberry Pi Mouse camera in real time, with the robot not moving.

## Setup
- **Pi:** team script `robot/start.sh none` → `v4l2_camera_node` at 320×240, publishing `/image_raw` and `/image_raw/compressed` (JPEG).
- **Mac:** `ros2 run hello fall_detector_node` (`src/hello/hello/fall_detector_node.py`)
  - subscribes to `/image_raw/compressed` (default; any topic not ending in `/compressed` is read as a raw `Image`)
  - publishes `/fall_state` (String) and `/person_offset` (Float32, -1 = left edge … +1 = right edge, NaN = nobody)
  - parameters: `image_topic`, `qos` (auto/best_effort/reliable), `rotate`, `log`, `sudden`, `confirm`, `show`

## Problems found and how we fixed them
| Problem | Cause (measured) | Fix |
|---|---|---|
| `cap_image` not found | The team robot uses `v4l2_camera` (`/image_raw`), not the ch.9 sample | Default topic `/image_raw/compressed`, with compressed JPEG support |
| No images at all | The camera node ran but published nothing (`/camera_info` was 0 Hz too) | Teammate fixed the camera on the Pi |
| rx 0.1 fps | (a) QoS: on class Wi-Fi, BEST_EFFORT gave **6.4 fps** and RELIABLE **2.8 fps** (RELIABLE re-sends lost pieces of old pictures) | `qos:=auto`: BEST_EFFORT for compressed, RELIABLE for raw |
| | (b) **The Pi's Wi-Fi link:** ping Mac→router 4.7 ms, but Mac→Pi **4,300 ms** | Mac and Pi moved to a phone hotspot: ping Mac→Pi **9 ms** |
| Warning flood in the terminal | The warning repeated every 3 s while no images arrived | Warn once per outage, and log when images return |

Earlier finding (localhost): raw 640×480 images (~0.9 MB) need RELIABLE; BEST_EFFORT delivered only 2 of ~280.

## Result (log `step3_log.csv`, 4,902 frames)
- **rx ≈ 32 fps** (camera rate, nearly all frames arrive), **AI ≈ 11 ms per frame** on the M4.
- All states appeared: UPRIGHT 2,987 · FALLING 474 · FALLEN 587 · LYING 299 · PARTIAL 297 · NO_PERSON 258 frames.
- The fake fall (`f` key) reached FALLEN, and the tester reported that everything worked.

## Notes and limitations
- `person_offset` went to **-1.33** at times: MediaPipe estimates landmarks outside the image when a person is cut off at the edge. Clamp it to [-1, 1] before steering.
- The class Wi-Fi is not usable for video; use the hotspot (or run detection on the Pi).
- The distance at which the full torso becomes visible from the low camera was not recorded. Measure it when collecting data.
- The detector is still **hand-written rules** (thresholds 40°/60°, 1.0 s, 1.5 s). The next step replaces them with a trained classifier.
