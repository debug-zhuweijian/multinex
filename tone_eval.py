"""Evaluate a frozen-backbone correction and its sensitivity to reference rendering."""
import argparse
import csv
import time

import numpy as np
from PIL import Image
import torch

from benchmark_gpu import load_head, metric, paired_gain
from enhance import ROOT, uint8
from exposures import SEED, backbone, pairs, probe, rgb, setup, tensor
from response import response_features
from tone import TONE, ToneHead, correction, tone_features

BETA = 0.4


def test_pairs(dataset):
    if dataset not in ("mill", "phone"):
        return [(str(idx), str(idx), "", lo, ref) for idx, lo, ref in pairs("Test", dataset)]
    camera = "DSLR" if dataset == "mill" else "smartphone"
    base = ROOT / f"data/MILLs-{camera}/test"
    rows = []
    for path in sorted((base / "input").glob("Test*-*.png")):
        scene, level = path.stem.split("-")
        ref = base / "gt" / (scene + ".png")
        if not ref.is_file():
            raise FileNotFoundError(ref)
        rows.append((path.stem, scene, int(level), path, ref))
    # The publisher excludes one corrupted capture, Test13-9.
    expected = {f"Test{s}-{k}" for s in range(13, 21) for k in range(1, 11)}
    if dataset == "mill":
        expected.remove("Test13-9")
    if {row[0] for row in rows} != expected:
        raise ValueError(f"Expected the {len(expected)} official MILLs-{camera} test inputs")
    return rows


def ensemble(model, x):
    """D4 reference: invert each geometric transform, average before clamping."""
    views = [(), (2,), (3,), (2, 3)]
    batch = torch.cat([x.flip(axes) for axes in views])
    y = model(batch.contiguous(memory_format=torch.channels_last))
    yt = model(batch.transpose(2, 3).contiguous(memory_format=torch.channels_last))
    y = (y + yt.transpose(2, 3)) / 2
    return torch.stack([v.flip(axes) for v, axes in zip(y.chunk(4), views)]).mean(0).clamp(0, 1)


def scores(pred, base, target):
    """Score only after inference. The target never enters the model or projection."""
    quality = metric(pred, target)
    delta = pred - base
    dims = (1, 2, 3)
    gain = (delta * (2 * (target - base) - delta)).mean(dims)
    # Exact supremum for independent channel coefficients |beta_c| <= BETA.
    curve = target * (1 - target)
    inner = (delta * curve).mean((2, 3)).abs().mean(1)
    radius = 2 * BETA * inner
    rms = delta.square().mean(dims).sqrt()
    alignment = inner / (rms * curve.square().mean().sqrt()).clamp_min(1e-12)
    moments = [(delta * col).mean((2, 3)).abs().amax(1)
               for col in (1, base, base * (1 - base))]
    extra = torch.stack([gain, radius, alignment, rms, *moments], 1)
    return np.column_stack((quality[:, :2], extra.cpu().numpy()))


def predict(model, heads, x, flux=None):
    # Only the historical comparison uses the off-center exposures.
    b = model(x.contiguous(memory_format=torch.channels_last)).clamp(0, 1)
    features, parts = tone_features(x, b)
    predictions = {"frozen": b}
    if flux is not None:
        predictions["D4"] = ensemble(model, x)
        predictions["flux"] = flux(*response_features(probe(model, x))).clamp(0, 1)
    for name, head in heads.items():
        predictions[name] = head(features, parts)
    # Is the projection also useful if the predictor never saw it while training?
    plain_field = heads["plain"].net(features)
    predictions["post"] = b + correction(plain_field, parts, "quadratic")
    return predictions


def show(rows, names, groups):
    # Repeated levels within a MILL scene are averaged before resampling scenes.
    units = list(dict.fromkeys(groups))
    values = np.array([rows[np.array(groups) == key].mean(0) for key in units])
    diff, ci = paired_gain(values[:, :, 0], np.random.default_rng(SEED))
    print(f"{len(units)} sampling units | equal weight | reference curve radius beta={BETA}")
    print("method       PSNR    SSIM    dPSNR   paired 95% CI    align    robust wins / images")
    for i, name in enumerate(names):
        p, s, _, _, a = values[:, i, :5].mean(0)
        wins = (rows[:, i, 2] > rows[:, i, 3]).sum()
        print(f"{name:10} {p:7.3f}  {s:.4f}  {diff[:,i].mean():+6.3f} "
              f"[{ci[0,i]:+6.3f},{ci[1,i]:+6.3f}]  {a:.5f}      {wins:3d} / {len(rows)}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real", "synthetic", "mill", "phone"), required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    source = "real" if args.dataset in ("mill", "phone") else args.dataset
    out = setup(args.dataset)
    train_dir = ROOT / "results" / source
    run = train_dir if args.seed == SEED else train_dir / f"seed{args.seed}"
    model = backbone(source)
    heads = {}
    for name in TONE:
        net = ToneHead(name)
        net.load_state_dict(torch.load(run / (name + ".pt"), map_location="cpu", weights_only=True))
        heads[name] = net.eval().to("cuda", memory_format=torch.channels_last)
    flux = load_head("flux", train_dir) if args.seed == SEED else None
    files = test_pairs(args.dataset)
    print(f"Test: {args.dataset} | {len(files)} pairs | trained: {source} | seed {args.seed}")
    print("Native RGB | single-exposure heads | no reference matching | no test adaptation")
    output = out / "tone_images"
    output.mkdir(exist_ok=True)
    rows, groups = [], []
    start = time.perf_counter()
    dest = out / f"tone_test_{args.seed}.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "scene", "level", "method", "psnr_db", "ssim", "mse_gain", "radius",
                         "alignment", "rms", "moment_0", "moment_1", "moment_2"])
        for idx, (key, scene, level, low, ref) in enumerate(files, 1):
            preds = predict(model, heads, tensor(rgb(low)), flux)
            pred = torch.cat(list(preds.values()))
            if pred.amin() < -1e-6 or pred.amax() > 1 + 1e-6:
                raise ValueError(f"Out of range: {key}")
            result = scores(pred, preds["frozen"], tensor(rgb(ref)))
            if not np.isfinite(result).all():
                raise ValueError(f"Non-finite score: {key}")
            rows.append(result)
            groups.append(scene)
            for name, row in zip(preds, result):
                writer.writerow([key, scene, level, name, *row])
                if args.seed == SEED and name in ("frozen", "plain", "quadratic"):
                    image = uint8(preds[name][0].permute(1, 2, 0).cpu().numpy())
                    Image.fromarray(image).save(output / f"{key}_{name}.png")
            if idx % 25 == 0 or idx == len(files):
                print(f"  {idx:3d}/{len(files)} full frames | {len(preds)*idx:4d} scores | "
                      f"{time.perf_counter()-start:6.1f} s")
    show(np.array(rows, dtype=np.float64), list(preds), groups)
    print(f"Peak CUDA memory {torch.cuda.max_memory_allocated()/2**20:.0f} MiB | {dest.parent.name}/{dest.name}")


if __name__ == "__main__":
    main()
