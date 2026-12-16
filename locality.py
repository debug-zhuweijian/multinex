"""Measure drift from the frozen image in 32-pixel windows. No reference is used."""
import csv

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_gpu import load_head
from exposures import ROOT, backbone, pairs, probe, rgb, setup, tensor
from flux import TRANSPORT
from response import response_features


def statistics(change):
    """RMS across RGB and space; first reduce within each window for the local RMS."""
    rms = change.square().mean((1, 2, 3)).sqrt()
    local = F.avg_pool2d(change, 32, stride=8).square().mean((1, 2, 3)).sqrt()
    ratio = torch.where(rms > 0, local / rms, torch.zeros_like(local))
    return torch.stack((rms, local, ratio), dim=1)


@torch.inference_mode()
def main():
    torch.backends.cudnn.allow_tf32 = False
    with (ROOT / "results/locality.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "id", "method", "rms", "local_rms", "ratio"])
        for dataset in ("real", "synthetic"):
            out = setup(dataset)
            model = backbone(dataset)
            heads = [load_head(m, out) for m in TRANSPORT]
            rows = []
            for key, low, _ in pairs("Test", dataset):
                features, parts = response_features(probe(model, tensor(rgb(low))))
                baseline = parts[1].clamp(0, 1)
                raw = torch.cat([head(features, parts) for head in heads])
                row = statistics(raw - baseline).cpu().numpy()
                rows.append(row)
                for method, values in zip(TRANSPORT, row):
                    writer.writerow([dataset, key, method, *values])
            print(f"{dataset}: {len(rows)} frames, 32x32 windows / stride 8, pre-clip change")
            print("method     pixel RMS    window RMS   window / pixel (mean of ratios)")
            for name, means in zip(TRANSPORT, np.mean(rows, axis=0)):
                print(f"{name:8}   {means[0]:.7f}    {means[1]:.7f}    {means[2]:.4f}")


if __name__ == "__main__":
    main()
