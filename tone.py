"""Single-exposure correction orthogonal to a per-channel photometric nuisance space."""
import csv
from pathlib import Path

import torch
from torch import nn

from response import smooth

# Prefixes of [1, B, B(1-B)] give matched controls with 0, 1, 2 and 3 moments.
TONE = ("plain", "dc", "affine", "quadratic")
SPACE = (-2, -1)


def remove(x, basis):
    """Weighted Gram-Schmidt. Each basis pair is (direction, normalized dual)."""
    for direction, dual in basis:
        x = x - direction * (x * dual).sum(SPACE, keepdim=True)
    return x


def tone_features(low, baseline):
    """Build the image-dependent projection once; all four heads share this input."""
    b = baseline.clamp(0, 1)
    pair = torch.cat((low, b), dim=1)
    features = torch.cat((pair, 4 * (pair - smooth(pair))), dim=1)
    # w <= min(B, 1-B) leaves room for a bounded update in either direction.
    w = b * (1 - b)
    basis = []
    for column in (torch.ones_like(b), b, w):
        direction = remove(column, basis)
        weighted = w * direction
        norm2 = (weighted * direction).sum(SPACE, keepdim=True)
        # A constant channel or an entirely saturated image can be rank deficient.
        dual = weighted / norm2.clamp_min(1e-8)
        basis.append((direction, dual))
    return features, (w, b, basis)


def correction(field, parts, mode):
    """The box limit uses one scale per channel, preserving all annihilated moments."""
    w, _, basis = parts
    residual = remove(field, basis[:TONE.index(mode)])
    scale = residual.abs().amax(SPACE, keepdim=True).clamp_min(1)
    return w * (residual / scale)


class ToneHead(nn.Module):
    """The field predictor never sees a normal-light image or another gain probe."""

    def __init__(self, mode="quadratic"):
        super().__init__()
        if mode not in TONE:
            raise ValueError(mode)
        self.mode = mode
        self.net = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, parts):
        field = self.net(features).float()
        return parts[1] + correction(field, parts, self.mode)


def rank_weight(input_mean, dataset):
    """Smoothed upper-tail rank of one image among the training inputs only."""
    path = Path(__file__).resolve().parent / "course/tone/calibration.csv"
    with path.open(newline="") as stream:
        values = [float(r["input_mean"]) for r in csv.DictReader(stream) if r["set"] == dataset]
    if not values:
        raise ValueError(f"No input distribution for {dataset}")
    return (1 + sum(v >= input_mean for v in values)) / (len(values) + 1)
