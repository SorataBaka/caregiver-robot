# Step 5 – Fine-tuned CNN fall classifier (done 2026-12-18)

**Goal:** Train our own classifier: person crop → Falling / Sitting / Sleeping / Standing. For the robot, **fallen = Falling**.

## Method (`ml/train_cnn.py`)
- **Model:** MobileNetV3-Large, pretrained on ImageNet (transfer learning); the last layer was replaced with a 4-class layer. 17 MB.
- **Data:** `data/fall_crops` (Step 4): 10,328 train / 2,250 val / 2,208 test crops, leak-free group split.
- **Two phases:** epochs 1–2 train only the new last layer (backbone frozen, lr 1e-3); epochs 3–12 fine-tune the whole network (lr 2e-4, cosine decay), AdamW.
- **Class imbalance:** weighted cross-entropy (Falling ×1.88, Standing ×0.65), label smoothing 0.05.
- **Augmentation (safe only):** horizontal flip, ±10° rotation, ±10 % zoom/shift, colour jitter, 10 % grayscale. **No 90° rotation**, because a rotated standing person looks fallen.
- **Model selection:** best validation macro-F1 (epoch 11). The **test split was used once**, at the end.
- **Hardware:** MacBook Air M4, Apple GPU (MPS), about 2.5 min per epoch, about 30 min in total.

## Training curve (validation)
| epoch | phase | train acc | val acc | val macro-F1 | val fall recall |
|---|---|---|---|---|---|
| 1 | last layer only | 0.725 | 0.789 | 0.765 | 0.690 |
| 2 | last layer only | 0.780 | 0.803 | 0.783 | 0.853 |
| 3 | full fine-tune | 0.826 | 0.839 | 0.827 | 0.784 |
| 6 | | 0.926 | 0.871 | 0.863 | 0.908 |
| 11 (best) | | 0.978 | **0.884** | **0.873** | 0.908 |
| 12 | | 0.979 | 0.883 | 0.872 | 0.882 |

Fine-tuning the whole network added about **+8 points** over training the last layer alone. Train accuracy (98 %) is well above validation (88 %), so the model is starting to overfit; more data or stronger augmentation would help.

## Test result (2,208 crops, never seen in training)
**Accuracy 88.1 %, macro-F1 0.874**

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| **Falling** | 0.816 | 0.863 | 0.839 | 292 |
| Sitting | 0.823 | 0.751 | 0.785 | 538 |
| Sleeping | 0.992 | 0.964 | 0.978 | 525 |
| Standing | 0.872 | 0.918 | 0.894 | 853 |

![confusion matrix](step5_confusion_test.png)

**Fallen vs not fallen (what the robot needs):** precision **0.816**, recall **0.863**, F1 0.839
→ 252 of 292 falls found, **40 missed**, **57 false alarms** (29 Sitting, 15 Standing, 13 Sleeping).

## What the confusion matrix tells us
- **Falling ↔ Sitting is the main fall error** (29 each way): a person sitting on the ground after a fall, or sitting low on the floor, looks similar in one frame.
- **Sleeping is almost never confused with Falling** (13 of 525). The model uses context (bed, pillows) well.
- **Sitting → Standing** (102) is the largest error overall, but it does not matter for the robot (both are "not fallen").

## Next
1. **Live test on the robot camera:** MediaPipe/YOLO person box → square crop → this CNN. The low camera viewpoint is not in the training data, so expect lower accuracy.
2. **Threshold:** use P(Falling) with a threshold chosen on the **validation** set to trade missed falls against false alarms (for safety, prefer fewer missed falls).
3. **Time rule on top:** alarm only if "Falling" holds for about 1 s, which suppresses single-frame false alarms.
4. **Comparison for the report:** the Step 2 hand-written rules, and optionally a keypoint classifier, on the same robot-camera test clips.

Files: `ml/runs/mnv3_v1/` (best.pt, history.csv, test_metrics.json, confusion_test.png, train.log).
