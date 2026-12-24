"""Experimental ultrasound classifier (ResNet18) with Grad-CAM.

Shown separately and never folded into the main estimate: the bundled weights come from a public
image set whose train/test split could not be checked here (public PCOS ultrasound sets are known
to contain near-duplicate frames), so its accuracy is unverified.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "resnet18_pcos.pth"
CLASSES = ("infected", "notinfected")  # torchvision ImageFolder order used in training: index 0 = PCOS
_MEAN, _STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def load(path: Path = WEIGHTS):
    import torch
    import torch.nn as nn
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def looks_like_ultrasound(img: Image.Image) -> bool:
    """Ultrasound frames are close to greyscale. A colourful photo is almost certainly not one."""
    hsv = np.asarray(img.convert("RGB").resize((128, 128)).convert("HSV"), dtype=float)
    return float(hsv[..., 1].mean()) < 40


def _tensor(img: Image.Image):
    import torch

    arr = np.asarray(img.convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    arr = (arr - _MEAN) / _STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).float().unsqueeze(0)


def predict(model, img: Image.Image) -> dict:
    """Probability for the PCOS class, and a Grad-CAM heatmap over the last convolutional block."""
    import torch

    acts, grads = {}, {}
    layer = model.layer4[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    try:
        x = _tensor(img).requires_grad_(True)
        out = model(x)
        prob = float(torch.softmax(out.detach(), 1)[0, 0])
        model.zero_grad()
        out[0, 0].backward()
        weights = grads["g"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts["a"]).sum(1))[0].detach().numpy()
    finally:
        h1.remove()
        h2.remove()
    cam = cam / cam.max() if cam.max() > 0 else cam
    heat = Image.fromarray(np.uint8(cam * 255)).resize((224, 224), Image.BILINEAR)
    return {"prob": prob, "overlay": overlay(img, np.asarray(heat) / 255.0)}


def overlay(img: Image.Image, cam: np.ndarray) -> Image.Image:
    base = np.asarray(img.convert("RGB").resize((224, 224)), dtype=float) / 255.0
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    heat = np.stack([r, g, b], -1)
    return Image.fromarray(np.uint8(255 * (0.55 * base + 0.45 * heat)))
