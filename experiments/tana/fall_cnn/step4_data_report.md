# Step 4 – Training data for the fall classifier (done 2026-12-18)

**Goal:** A clean, leak-free dataset of **person crops** for training a CNN that classifies one person per frame.

## Why single frames, and why a CNN on crops
- The robot **searches the room and finds people who are already down**. It rarely sees the fall itself, so the question per frame is "is this person fallen?".
- Two stages: a stock person detector finds people, then **our fine-tuned CNN** classifies each person crop.
  This fits the team contract `FallDetector.detect() -> list[Person]` (`Person.fallen`).
- One frame cannot tell *fell* from *lay down on purpose*, so the training data needs hard negatives (sitting, people in bed).

## Dataset
- **Source:** Roboflow Universe "Fall Detection" by Evvin (https://universe.roboflow.com/evvin/fall-detection-acou5), **CC BY 4.0**.
  Forked to our workspace, and a new version was exported **without** the original version's 90° rotation and grayscale augmentations.
  Preprocessing: Auto-Orient, Fit (black edges) 640×640, no augmentation. 9,535 images, YOLOv11 format.
- **Classes:** Falling, Sitting, Sleeping, Standing.
- **Rejected candidates:** a 1,000-image, single-class set of mostly outdoor accident photos (its "4.5k images" description was wrong); the original Evvin v1 export (rotations would label horizontal people as "Standing").

## Problems found and fixed
| Problem | How we found it | Fix |
|---|---|---|
| **Train/test leakage:** 195 of 958 Roboflow test images (20 %) also appear in train/valid; video frames (e.g. 300 frames of `lie-no-hat_mp4`) spread over all splits | dHash of every image, and video names in the file names | Group images (same hash, or same video), then **split by group** 70/15/15. Checked: 0 groups in more than one split |
| **Rotated photos labelled Standing:** 775 Standing boxes wider than tall | Sample grid: clearly 90°-rotated standing people | Dropped (w/h > 1.2 for Standing) |
| Tall "Sleeping" boxes (1,041) | Sample grid: mostly real top-down photos of people in bed | Kept (legitimate) |
| Tiny boxes (< 24 px) | — | Dropped (557) |

## Crop method (`ml/make_crops.py`)
Box + 10 % margin, pasted into the middle of a **black square** (not stretched, so body shape is kept), resized to 224×224.

## Result: `data/fall_crops/` (not in git, 178 MB)
| split | Falling | Sitting | Sleeping | Standing | total |
|---|---|---|---|---|---|
| train | 1,376 | 2,276 | 2,689 | 3,987 | 10,328 |
| val | 306 | 489 | 598 | 857 | 2,250 |
| test | 292 | 538 | 525 | 853 | 2,208 |

Sample crops: `crops_train_grid.jpg`.

## Known limitations
- **Falling is the smallest class** (about 13 %), so training needs class weights.
- "Sleeping" includes some people lying on a **floor**, which looks like a fall. The label depends on context the crop may not show.
- Near-duplicates that are not pixel-identical (e.g. the same scene photographed twice) can still cross splits; only identical images and named videos are grouped.
- All photos are from normal camera heights; the robot camera is about 10 cm off the floor, so we need a separate test on robot images.
