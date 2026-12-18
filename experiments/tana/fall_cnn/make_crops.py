"""Build a person-crop classification dataset from the Roboflow YOLO export.

    pixi run python ml/make_crops.py data/fall_roboflow data/fall_crops

Why not use Roboflow's own train/valid/test split?
  The dataset was merged from many sources. Checking image contents showed that
  195 of the 958 test images also appear in train/valid, and many images are
  consecutive frames of the same video spread over all splits. A model tested
  on such a split looks far better than it really is (it already saw the
  pictures). So we:
    1. put images into GROUPS: identical picture (same dHash) or frames of the
       same video (file name like  "<name>_mp4-0123_jpg...")
    2. split by GROUP (70 / 15 / 15), so a group is never in two splits
    3. drop 'Standing' boxes that are wider than tall (w/h > 1.2): checked by
       eye, these are 90-degree rotated photos (775 crops)
    4. cut out every labelled person (box + 10 % margin), pad to a square with
       black so the body shape is NOT stretched, resize to 224x224

Output:
  <out>/{train,val,test}/{Falling,Sitting,Sleeping,Standing}/*.jpg
  <out>/crops.csv   one row per crop: split, class, group, source image, box size
"""
import collections
import csv
import os
import random
import re
import sys

import cv2
import numpy as np

NAMES = ['Falling', 'Sitting', 'Sleeping', 'Standing']
SIZE = 224          # CNN input size
MARGIN = 0.10       # extra border around each box (fraction of box size)
MIN_BOX = 24        # skip people smaller than this (pixels, in the 640x640 image)
ROTATED_STANDING = 1.2  # Standing box wider than tall by this = rotated photo, skip
SPLIT = {'train': 0.70, 'val': 0.15, 'test': 0.15}
SEED = 0

VIDEO_RE = re.compile(r'^(.+?_(?:mp4|avi|mov|mkv))-\d+', re.IGNORECASE)


def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((small[:, 1:] > small[:, :-1]).flatten()).tobytes()


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def square_crop(img, box):
    """Box (x1,y1,x2,y2) + margin, padded to a square with black, resized."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * MARGIN; x2 += bw * MARGIN
    y1 -= bh * MARGIN; y2 += bh * MARGIN
    rx1, ry1 = max(int(x1), 0), max(int(y1), 0)
    rx2, ry2 = min(int(round(x2)), w), min(int(round(y2)), h)
    if rx2 - rx1 < 2 or ry2 - ry1 < 2:
        return None
    region = img[ry1:ry2, rx1:rx2]
    rh, rw = region.shape[:2]
    side = max(rh, rw)
    # paste the box area in the middle of a black square: shape is kept,
    # a lying person stays wide and a standing person stays tall
    canvas = np.zeros((side, side, 3), np.uint8)
    oy, ox = (side - rh) // 2, (side - rw) // 2
    canvas[oy:oy + rh, ox:ox + rw] = region
    return cv2.resize(canvas, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def main():
    src, out = sys.argv[1], sys.argv[2]
    images = []          # (path, label_path, name)
    for s in ('train', 'valid', 'test'):
        for f in sorted(os.listdir(f'{src}/{s}/images')):
            stem = os.path.splitext(f)[0]
            images.append((f'{src}/{s}/images/{f}', f'{src}/{s}/labels/{stem}.txt', f))

    # 1. groups
    uf = UnionFind()
    by_hash = {}
    for path, _, name in images:
        uf.find(path)
        h = dhash(cv2.imread(path, cv2.IMREAD_GRAYSCALE))
        if h in by_hash:
            uf.union(path, by_hash[h])
        else:
            by_hash[h] = path
        m = VIDEO_RE.match(name)
        if m:
            uf.union(path, 'video:' + m.group(1).lower())
    groups = collections.defaultdict(list)
    for path, _, _ in images:
        groups[uf.find(path)].append(path)

    # 2. split by group (shuffle groups, fill train/val/test by image count)
    keys = sorted(groups)
    random.Random(SEED).shuffle(keys)
    total = len(images)
    split_of, filled = {}, collections.Counter()
    for k in keys:
        for s in ('train', 'val', 'test'):
            if filled[s] < SPLIT[s] * total or s == 'test':
                break
        for p in groups[k]:
            split_of[p] = s
        filled[s] += len(groups[k])
    gid = {k: i for i, k in enumerate(keys)}

    # 3. crops
    rows, counts, skipped = [], collections.Counter(), collections.Counter()
    for s in SPLIT:
        for c in NAMES:
            os.makedirs(f'{out}/{s}/{c}', exist_ok=True)
    for i, (path, lab, name) in enumerate(images):
        img = cv2.imread(path)
        h, w = img.shape[:2]
        s = split_of[path]
        for j, line in enumerate(open(lab)):
            p = line.split()
            if len(p) != 5:
                skipped['not a box'] += 1
                continue
            c = NAMES[int(p[0])]
            cx, cy, bw, bh = (float(v) for v in p[1:])
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            if bw * w < MIN_BOX or bh * h < MIN_BOX:
                skipped['too small'] += 1
                continue
            if c == 'Standing' and (bw * w) / (bh * h) > ROTATED_STANDING:
                # checked by eye: these are 90-degree rotated photos of standing
                # people. They would teach "a horizontal person can be Standing".
                skipped['rotated Standing'] += 1
                continue
            crop = square_crop(img, box)
            if crop is None:
                skipped['outside image'] += 1
                continue
            fname = f'{i:05d}_{j}.jpg'
            cv2.imwrite(f'{out}/{s}/{c}/{fname}', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append([s, c, gid[uf.find(path)], name, f'{bw * w:.0f}', f'{bh * h:.0f}', fname])
            counts[(s, c)] += 1
        if i % 1000 == 0:
            print(f'{i}/{len(images)} images')

    with open(f'{out}/crops.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['split', 'class', 'group', 'source_image', 'box_w', 'box_h', 'file'])
        wr.writerows(rows)

    print(f'\nimages {total}, groups {len(groups)} '
          f'(largest group {max(len(v) for v in groups.values())} images)')
    print('images per split:', dict(filled))
    print(f'{"":6s}' + ''.join(f'{c:>10s}' for c in NAMES) + '     total')
    for s in SPLIT:
        n = [counts[(s, c)] for c in NAMES]
        print(f'{s:6s}' + ''.join(f'{v:10d}' for v in n) + f'{sum(n):10d}')
    print('skipped:', dict(skipped))


if __name__ == '__main__':
    main()
