"""Fine-tune a pretrained CNN (MobileNetV3-Large, ImageNet weights) on person crops.

    pixi run python ml/train_cnn.py --data data/fall_crops --out ml/runs/mnv3_v1

Classes: Falling, Sitting, Sleeping, Standing (folder names). For the robot,
"fallen" = predicted class Falling.

Training plan (transfer learning)
  1. epochs 1..freeze_epochs: backbone frozen, only the new last layer learns
  2. then the whole network learns with a smaller learning rate
  - class weights (Falling is only ~13 % of the crops)
  - safe augmentation only: left-right flip, small rotation (+-10 deg), small
    zoom, colour jitter. NO 90-degree rotation: a rotated standing person looks
    like a fallen person.
  - the checkpoint with the best validation macro-F1 is kept; the test split is
    used ONCE at the end.

Outputs in --out:
  best.pt            weights + class names + input size
  history.csv        loss / accuracy / F1 per epoch
  test_metrics.json  per-class precision/recall/F1, fallen-vs-not metrics
  confusion_test.png confusion matrix on the test split
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]   # ImageNet


def make_transforms(size):
    train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, scale=(0.9, 1.1), translate=(0.05, 0.05)),
        transforms.ColorJitter(0.3, 0.3, 0.2, 0.03),
        transforms.RandomGrayscale(p=0.1),     # some source photos are black and white
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, test


def build_model(n_classes):
    m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n_classes)
    return m


def set_backbone_trainable(model, trainable):
    for p in model.features.parameters():
        p.requires_grad = trainable


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def prf(cm):
    """Per-class precision, recall, F1 from a confusion matrix (rows = true)."""
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return prec, rec, f1


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        out = model(x.to(device)).float().softmax(1).cpu()
        ys += y.tolist()
        ps += out.argmax(1).tolist()
        probs.append(out)
    return np.array(ys), np.array(ps), torch.cat(probs).numpy()


def save_confusion_png(cm, names, path, title):
    import cv2
    n, cell, left, top = len(names), 90, 120, 60
    img = np.full((top + n * cell + 20, left + n * cell + 20, 3), 255, np.uint8)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    for i in range(n):
        for j in range(n):
            v = norm[i, j]
            col = (int(255 - 200 * v), int(255 - 120 * v), 255) if i != j else \
                  (int(255 - 200 * v), 255, int(255 - 200 * v))
            x0, y0 = left + j * cell, top + i * cell
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), col, -1)
            cv2.rectangle(img, (x0, y0), (x0 + cell, y0 + cell), (180, 180, 180), 1)
            cv2.putText(img, f'{cm[i, j]}', (x0 + 10, y0 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(img, f'{v * 100:.0f}%', (x0 + 10, y0 + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 60), 1)
        cv2.putText(img, names[i][:9], (5, top + i * cell + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.putText(img, names[i][:9], (left + i * cell + 5, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(img, title + '  (rows = true, cols = predicted)', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/fall_crops')
    ap.add_argument('--out', default='ml/runs/mnv3_v1')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--freeze-epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)       # head-only phase
    ap.add_argument('--lr-finetune', type=float, default=2e-4)
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print('device:', device)

    t_train, t_test = make_transforms(args.size)
    ds = {s: datasets.ImageFolder(f'{args.data}/{s}', t_train if s == 'train' else t_test)
          for s in ('train', 'val', 'test')}
    names = ds['train'].classes
    assert all(ds[s].classes == names for s in ds), 'class folders differ between splits'
    counts = np.bincount(ds['train'].targets, minlength=len(names))
    print('classes:', dict(zip(names, counts.tolist())))
    loaders = {s: DataLoader(ds[s], batch_size=args.batch, shuffle=(s == 'train'),
                             num_workers=args.workers, persistent_workers=args.workers > 0)
               for s in ds}

    # weight = inverse frequency, normalised so the average weight is 1
    w = counts.sum() / (len(names) * counts)
    print('class weights:', dict(zip(names, np.round(w, 2).tolist())))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                  label_smoothing=0.05)

    model = build_model(len(names)).to(device)
    fall_idx = names.index('Falling')
    best_f1, history = -1.0, []

    for epoch in range(1, args.epochs + 1):
        if epoch == 1:
            set_backbone_trainable(model, False)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                    lr=args.lr, weight_decay=1e-4)
            sched = None
            print(f'phase 1: backbone frozen for {args.freeze_epochs} epochs')
        if epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr_finetune, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs - args.freeze_epochs)
            print('phase 2: whole network fine-tuned')

        model.train()
        t0, tot_loss, n_seen, correct = time.time(), 0.0, 0, 0
        for x, y in loaders['train']:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(y)
            n_seen += len(y)
            correct += (out.argmax(1) == y).sum().item()
        if sched:
            sched.step()

        yv, pv, _ = predict(model, loaders['val'], device)
        cm = confusion(yv, pv, len(names))
        _, rec, f1 = prf(cm)
        macro_f1 = float(f1.mean())
        row = {'epoch': epoch, 'train_loss': tot_loss / n_seen, 'train_acc': correct / n_seen,
               'val_acc': float((yv == pv).mean()), 'val_macro_f1': macro_f1,
               'val_fall_recall': float(rec[fall_idx]), 'val_fall_f1': float(f1[fall_idx]),
               'sec': time.time() - t0}
        history.append(row)
        print(f"ep {epoch:2d}  loss {row['train_loss']:.3f}  train {row['train_acc']:.3f}  "
              f"val acc {row['val_acc']:.3f}  macroF1 {macro_f1:.3f}  "
              f"fall R {row['val_fall_recall']:.3f} F1 {row['val_fall_f1']:.3f}  ({row['sec']:.0f} s)",
              flush=True)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save({'state_dict': model.state_dict(), 'classes': names, 'size': args.size,
                        'arch': 'mobilenet_v3_large', 'mean': MEAN, 'std': STD,
                        'epoch': epoch}, f'{args.out}/best.pt')

    with open(f'{args.out}/history.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0]))
        wr.writeheader()
        wr.writerows(history)

    # ---- final test, once, with the best checkpoint ----
    ck = torch.load(f'{args.out}/best.pt', map_location=device)
    model.load_state_dict(ck['state_dict'])
    yt, pt, prob = predict(model, loaders['test'], device)
    cm = confusion(yt, pt, len(names))
    prec, rec, f1 = prf(cm)
    # fallen (Falling) vs not fallen (everything else)
    tp = int(((yt == fall_idx) & (pt == fall_idx)).sum())
    fp = int(((yt != fall_idx) & (pt == fall_idx)).sum())
    fn = int(((yt == fall_idx) & (pt != fall_idx)).sum())
    tn = int(((yt != fall_idx) & (pt != fall_idx)).sum())
    fb_p = tp / max(tp + fp, 1)
    fb_r = tp / max(tp + fn, 1)
    metrics = {
        'best_epoch': ck['epoch'], 'test_images': int(len(yt)),
        'accuracy': float((yt == pt).mean()), 'macro_f1': float(f1.mean()),
        'per_class': {n: {'precision': float(prec[i]), 'recall': float(rec[i]), 'f1': float(f1[i]),
                          'support': int(cm[i].sum())} for i, n in enumerate(names)},
        'fallen_vs_not': {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': fb_p,
                          'recall': fb_r, 'f1': 2 * fb_p * fb_r / max(fb_p + fb_r, 1e-9)},
        'confusion': cm.tolist(), 'classes': names,
    }
    with open(f'{args.out}/test_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    save_confusion_png(cm, names, f'{args.out}/confusion_test.png',
                       f'test, best epoch {ck["epoch"]}')
    np.save(f'{args.out}/test_probs.npy', prob)

    print('\n=== TEST (used once) ===')
    print(f"accuracy {metrics['accuracy']:.3f}   macro-F1 {metrics['macro_f1']:.3f}   (best epoch {ck['epoch']})")
    for n in names:
        p = metrics['per_class'][n]
        print(f"  {n:9s} P {p['precision']:.3f}  R {p['recall']:.3f}  F1 {p['f1']:.3f}  (n={p['support']})")
    fb = metrics['fallen_vs_not']
    print(f"fallen vs not: precision {fb['precision']:.3f}  recall {fb['recall']:.3f}  F1 {fb['f1']:.3f}"
          f"   (missed falls {fn}, false alarms {fp})")
    print('confusion (rows=true):', names)
    print(cm)


if __name__ == '__main__':
    main()
