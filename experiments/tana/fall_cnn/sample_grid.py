"""Save a grid of random crops per class, to check labels by eye.

    pixi run python ml/sample_grid.py data/fall_crops/train docs/fall_detection/crops_train_grid.jpg
"""
import os
import random
import sys

import cv2
import numpy as np

root, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
tile = 110
rows = []
for c in sorted(os.listdir(root)):
    files = sorted(os.listdir(f'{root}/{c}'))
    pick = random.Random(1).sample(files, min(n, len(files)))
    imgs = [cv2.resize(cv2.imread(f'{root}/{c}/{f}'), (tile, tile)) for f in pick]
    imgs += [np.zeros((tile, tile, 3), np.uint8)] * (n - len(imgs))
    label = np.full((tile, 130, 3), 255, np.uint8)
    cv2.putText(label, c, (5, tile // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    rows.append(np.hstack([label] + imgs))
os.makedirs(os.path.dirname(out), exist_ok=True)
cv2.imwrite(out, np.vstack(rows))
print(out)
