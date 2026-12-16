"""Controlled exposure tests on local scikit-image sample photographs."""
import csv

import numpy as np
import torch
from PIL import Image
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from enhance import ROOT, load_nano, predict, uint8

OUT = ROOT / "results"
SCENES = ("chelsea", "coffee", "astronaut")


def exposures(rgb):
    h, w = rgb.shape[:2]
    y, x = np.ogrid[0:1:complex(h), 0:1:complex(w)]
    yield "ramp", 0.08 + 0.85 * x
    yield "spot", 0.10 + 0.90 * np.exp(-((x - 0.55)**2 + (y - 0.45)**2) / 0.12)
    yield "dark", np.full((h, w), 0.14)
    yield "side", 0.12 + 0.76 / (1 + np.exp(12 * (x + 0.4 * y - 0.6)))


def compare(model, rgb):
    x, raw, delta, steps = predict(model, rgb)
    variants = {name: x + step[..., None] * delta for name, step in steps.items()}
    protected = variants["guard"]
    if not (np.isfinite(protected).all() and protected.min() >= -1e-6 and
            protected.max() <= 1 + 1e-6):
        raise ValueError("Out-of-gamut result before quantization")
    return {"input": rgb, "nano": uint8(raw),
            "half": uint8((x + raw.clip(0, 1)) / 2),
            **{key: uint8(value) for key, value in variants.items()}}


def saturation(rgb):
    return 100 * (rgb.max(axis=2) == 255).mean()


def measure(target, prediction):
    return [peak_signal_noise_ratio(target, prediction, data_range=255),
            structural_similarity(target, prediction, data_range=255, channel_axis=-1),
            saturation(prediction)]


def main():
    torch.set_num_threads(4)
    model = load_nano()
    OUT.mkdir(exist_ok=True)
    print(f"Multinex-Nano | CPU | torch {torch.__version__} | {model.param_count()} parameters")
    print(f"LOL-v1 weights | strict load | {model.K_L} luminance + {model.K_C} color maps")
    print("Paired simulation: PSNR (dB) / SSIM / pixels with max RGB = 255 (%)")
    print("Profile  Scene       |        Original Nano       |        Local guard")
    rows = []
    for name in SCENES:
        gt = getattr(data, name)()
        for profile, light in exposures(gt):
            low = np.floor(gt * light[..., None] + 0.5).astype(np.uint8)
            variants = compare(model, low)
            scores = {key: measure(gt, output) for key, output in variants.items()}
            for key, score in scores.items():
                rows.append([profile, name, key, *score])
            values = [f"{p:6.2f} / {s:.4f} / {c:6.2f}" for p, s, c in
                      (scores["nano"], scores["guard"])]
            print(f"{profile:<8} {name:<11} | " + " | ".join(values))
            for tag in ("input", "nano", "guard"):
                Image.fromarray(variants[tag]).save(OUT / f"{profile}_{name}_{tag}.png")

    # A real twilight photograph has no paired reference. Only report saturation.
    night = compare(model, data.rocket())
    print("Real dusk photo (rocket) | saturation only, no paired reference")
    for key in ("input", "nano", "guard"):
        Image.fromarray(night[key]).save(OUT / f"rocket_{key}.png")
        print(f"  {key:6} {saturation(night[key]):.3f}%")
    with (OUT / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["profile", "scene", "method", "psnr_db", "ssim", "saturation_pct"])
        writer.writerows(rows)
    print("Saved results/metrics.csv and comparison images.")


if __name__ == "__main__":
    main()
