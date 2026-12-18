# Fall classifier CNN (Tana)

A **fine-tuned MobileNetV3-Large** that classifies a **person crop** as Falling / Sitting / Sleeping / Standing.
For the robot, **fallen = Falling**. It is meant to sit behind a person detector:

```
camera frame ──▶ person detector (stock YOLO11 pose or MediaPipe) ──▶ square crop of each person
             ──▶ this CNN ──▶ Person.fallen
```

This fits the `caregiver` contract `FallDetector.detect(frame) -> list[Person]`, so the stock pose model can keep providing the keypoints.
It is **not wired in yet**: the next step is a live test on the robot camera.

## Result (test split, 2,208 crops, used once)
**Accuracy 88.1 %, macro-F1 0.874.** Fallen vs not: **recall 0.863** (252/292 falls found), **precision 0.816** (57 false alarms).
Main fall confusion: Falling ↔ Sitting. Sleeping is rarely confused with Falling.
Details: [step5_training_report.md](step5_training_report.md), confusion matrix: [step5_confusion_test.png](step5_confusion_test.png).

## Data
Roboflow Universe "Fall Detection" by Evvin, **CC BY 4.0**: https://universe.roboflow.com/evvin/fall-detection-acou5
(forked, re-exported without rotation/grayscale augmentation; 9,535 images, YOLOv11 format).
**The images are not in git.** Put the export in `experiments/data/` (ignored by git).

Our cleaning (see [step4_data_report.md](step4_data_report.md)):
- **Re-split by group**, because 20 % of Roboflow's test images were also in train/valid and video frames were spread over all splits.
- Removed 775 rotated photos labelled "Standing".
- Crops keep the body shape (black padding, no stretching), 224×224.

## Files
| File | What |
|---|---|
| `make_crops.py` | Roboflow YOLO export → leak-free person-crop dataset |
| `sample_grid.py` | grid of random crops per class, to check labels by eye |
| `train_cnn.py` | transfer learning: frozen backbone for 2 epochs, then full fine-tune; class weights; safe augmentation (no 90° rotations) |
| `runs/mnv3_v1/best.pt` | trained weights (17 MB), classes, input size, normalisation |
| `runs/mnv3_v1/` | history.csv, test_metrics.json, confusion_test.png, train.log |

## Run (from the repo root, inside `pixi shell`; needs torch + torchvision)
```bash
python experiments/tana/fall_cnn/make_crops.py experiments/data/fall_roboflow experiments/data/fall_crops
python experiments/tana/fall_cnn/sample_grid.py experiments/data/fall_crops/train grid.jpg
python experiments/tana/fall_cnn/train_cnn.py --data experiments/data/fall_crops --out experiments/tana/fall_cnn/runs/new
```
About 30 min on a MacBook Air M4 (Apple GPU / MPS).

## Load the model
```python
import torch, torch.nn as nn
from torchvision import models, transforms
ck = torch.load('experiments/tana/fall_cnn/runs/mnv3_v1/best.pt', map_location='cpu')
m = models.mobilenet_v3_large()
m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(ck['classes']))
m.load_state_dict(ck['state_dict']).eval()
tf = transforms.Compose([transforms.ToPILImage(), transforms.Resize((ck['size'], ck['size'])),
                         transforms.ToTensor(), transforms.Normalize(ck['mean'], ck['std'])])
# crop_rgb: person box + 10 % margin, pasted in the middle of a black square (see make_crops.square_crop)
probs = m(tf(crop_rgb)[None]).softmax(1)[0]          # order: ck['classes']
fallen = ck['classes'][probs.argmax()] == 'Falling'
```

## Known limits
- Trained on normal photos; the robot camera is about 10 cm above the floor and has not been tested yet.
- Some overfitting (train 98 % vs validation 88 %).
- One frame cannot tell "fell" from "sat down on the floor". Add a time rule (Falling for about 1 s) and a probability threshold chosen on validation.
