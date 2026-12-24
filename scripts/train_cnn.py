"""Train the experimental ultrasound classifier (ResNet18, transfer learning).

Fixes over v1:
  * near-duplicate frames are grouped (perceptual hash) and kept on the same side of the split,
    so validation accuracy is not inflated by the same scan appearing in train and validation;
  * augmentation is actually applied to training only (v1 overwrote the shared dataset's transform,
    which switched augmentation off for training too);
  * fixed seeds, and a held-out report with sensitivity and specificity, not just accuracy.

Expects data/images/infected/*.jpg and data/images/notinfected/*.jpg.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "images"
OUT = ROOT / "models" / "resnet18_pcos.pth"
SEED, EPOCHS, BATCH, LR = 7, 10, 32, 1e-3
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_T = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                              transforms.RandomRotation(10), transforms.ToTensor(), NORM])
EVAL_T = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), NORM])


def ahash(path: Path) -> int:
    g = np.asarray(Image.open(path).convert("L").resize((8, 8)), dtype=float)
    bits = (g > g.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def grouped_split(items: list[tuple[Path, int]], val_frac: float = 0.2):
    """Images whose 64-bit average hashes differ by <= 4 bits go in the same group."""
    hashes = [ahash(p) for p, _ in items]
    group = list(range(len(items)))
    for i in range(len(items)):
        for j in range(i):
            if bin(hashes[i] ^ hashes[j]).count("1") <= 4:
                group[i] = group[j]
                break
    groups = sorted(set(group))
    random.Random(SEED).shuffle(groups)
    val_groups = set(groups[: int(len(groups) * val_frac)])
    train = [it for it, g in zip(items, group) if g not in val_groups]
    val = [it for it, g in zip(items, group) if g in val_groups]
    return train, val, len(items) - len(groups)


class Frames(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def main() -> None:
    torch.manual_seed(SEED)
    classes = ["infected", "notinfected"]  # index 0 = PCOS, as the app expects
    items = [(p, k) for k, c in enumerate(classes) for p in sorted((DATA / c).glob("*")) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    train, val, dupes = grouped_split(items)
    print(f"{len(items)} images, {dupes} near-duplicates grouped; train {len(train)}, validation {len(val)}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights="IMAGENET1K_V1")
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(dev)
    opt = torch.optim.Adam(model.fc.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    tl = DataLoader(Frames(train, TRAIN_T), batch_size=BATCH, shuffle=True)
    vl = DataLoader(Frames(val, EVAL_T), batch_size=BATCH)
    best = -1.0
    for epoch in range(EPOCHS):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            loss_fn(model(x.to(dev)), y.to(dev)).backward()
            opt.step()
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for x, y in vl:
                preds += model(x.to(dev)).argmax(1).cpu().tolist()
                ys += y.tolist()
        preds, ys = np.array(preds), np.array(ys)
        sens = float(((preds == 0) & (ys == 0)).sum() / max(1, (ys == 0).sum()))
        spec = float(((preds == 1) & (ys == 1)).sum() / max(1, (ys == 1).sum()))
        bal = (sens + spec) / 2
        print(f"epoch {epoch + 1}: sensitivity {sens:.2%} specificity {spec:.2%}")
        if bal > best:
            best = bal
            torch.save(model.state_dict(), OUT)
            report = {"sensitivity": sens, "specificity": spec, "validation_images": len(val), "near_duplicates": dupes}
    (ROOT / "reports" / "cnn_report.json").write_text(json.dumps(report, indent=2))
    print("saved", OUT)


if __name__ == "__main__":
    main()
