"""Cache full-frame Multinex responses for LOL-v2 training images only."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from enhance import ROOT, load_model

SEED = 2026


def setup(dataset):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA PyTorch.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | CUDA {torch.version.cuda}")
    out = ROOT / "results" / dataset
    out.mkdir(parents=True, exist_ok=True)
    return out


def pairs(split, dataset):
    folder = ROOT / "data/LOLv2" / ("Real_captured" if dataset == "real" else "Synthetic") / split
    if dataset == "synthetic":
        low = {p.stem: p for p in (folder / "Low").glob("*.png")}
        gt = {p.stem: p for p in (folder / "Normal").glob("*.png")}
        if low.keys() != gt.keys() or len(low) != {"Train": 900, "Test": 100}[split]:
            raise ValueError(f"Check synthetic pairs at {folder}")
        return [(i, low[i], gt[i]) for i in sorted(low)]
    low = {int(p.stem[3:]): p for p in (folder / "Low").glob("low*.png")}
    gt = {int(p.stem[6:]): p for p in (folder / "Normal").glob("normal*.png")}
    expected = {"Train": set(range(1, 690)), "Test": set(range(690, 790))}[split]
    if low.keys() != expected or gt.keys() != expected:
        raise ValueError(f"Check {folder}: {len(low)} low, {len(gt)} normal, expected {len(expected)} pairs")
    return [(i, low[i], gt[i]) for i in sorted(low)]


def split_ids(dataset):
    ids = np.random.default_rng(SEED).permutation(len(pairs("Train", dataset)))
    n = 64 if dataset == "real" else 100
    return np.sort(ids[n:]), np.sort(ids[:n])  # zero-based indices in sorted training pairs


def backbone(dataset):
    name = f"Multinex_LOL-v2-{dataset}"
    model = load_model(name).requires_grad_(False).to("cuda", memory_format=torch.channels_last)
    print(f"Frozen: {name} | {sum(p.numel() for p in model.parameters()):,} parameters | strict load")
    return model


def rgb(path: Path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def tensor(image):
    return torch.from_numpy(image).cuda().float().permute(2, 0, 1)[None] / 255


@torch.no_grad()
def probe(model, x):
    # Synthetic gain probes in RGB code space, all derived from the same low image.
    gains = torch.cat([0.5 * x, x, (2 * x).clamp_max(1)])
    outputs = model(gains.contiguous(memory_format=torch.channels_last))
    return torch.cat([x, *outputs.chunk(3)], dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real", "synthetic"), default="real")
    dataset = parser.parse_args().dataset
    out = setup(dataset)
    model = backbone(dataset)
    rows = pairs("Train", dataset)
    train, val = split_ids(dataset)
    h, w = rgb(rows[0][1]).shape[:2]
    print(f"LOL-v2 {dataset} | Train {len(train)} | Validation {len(val)} | {w}x{h} | gains 0.5 / 1 / 2")
    # Store targets separately. Only the 12 input/response channels enter the network.
    x_file = np.lib.format.open_memmap(out / "features.npy", "w+", "float16", (len(rows), h, w, 12))
    y_file = np.lib.format.open_memmap(out / "targets.npy", "w+", "uint8", (len(rows), h, w, 3))
    start = time.perf_counter()
    for n, (_, lo, hi) in enumerate(rows, 1):
        x = probe(model, tensor(rgb(lo)))
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite response: {lo.name}")
        x_file[n - 1] = x[0].permute(1, 2, 0).half().cpu().numpy()
        y_file[n - 1] = rgb(hi)
        if n == 1 or n % 100 == 0 or n == len(rows):
            print(f"{n:3}/{len(rows)} pairs | {3*n:4} full-frame responses | {time.perf_counter()-start:6.1f} s")
    x_file.flush()
    y_file.flush()
    print(f"Peak CUDA memory {torch.cuda.max_memory_allocated()/2**20:.0f} MiB. Ready for training.")


if __name__ == "__main__":
    main()
