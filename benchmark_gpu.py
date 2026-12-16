"""Evaluate validation-selected heads on a complete LOL-v2 test split."""
import argparse
import csv
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from enhance import step_maps, uint8
from exposures import SEED, backbone, pairs, probe, rgb, setup, tensor
from flux import TRANSPORT, FluxHead
from response import MODES, Router, descriptor, response_features


def metric(pred, target):
    """Float RGB PSNR and SSIM with an 11x11 valid Gaussian window (sigma 1.5)."""
    psnr = -10 * (pred - target).square().mean((1, 2, 3)).log10()
    coord = torch.arange(-5, 6, device=pred.device, dtype=pred.dtype)
    kernel = torch.softmax(-0.5 * (coord / 1.5).square(), dim=0).view(1, 1, 1, 11)
    expanded = target.expand_as(pred)
    fields = torch.cat([pred, expanded, pred.square(), expanded.square(), pred * expanded])
    blurred = F.conv2d(fields.flatten(0, 1).unsqueeze(1), kernel)
    blurred = F.conv2d(blurred, kernel.transpose(2, 3))
    mx, my, xx, yy, xy = blurred.reshape(-1, 3, *blurred.shape[-2:]).chunk(5)
    ssim = ((2 * mx * my + 0.01**2) * (2 * (xy - mx * my) + 0.03**2)
            / ((mx.square() + my.square() + 0.01**2)
               * (xx - mx.square() + yy - my.square() + 0.03**2)))
    sat = (pred.amax(1) >= 254.5 / 255).float().mean((1, 2)) * 100
    return torch.stack([psnr, ssim.mean((1, 2, 3)), sat], 1).cpu().numpy()


def load_head(mode, out):
    head = FluxHead(mode) if mode in TRANSPORT else Router(mode)
    head.load_state_dict(torch.load(out / f"{mode}.pt", weights_only=True, map_location="cpu"))
    return head.eval().to("cuda", memory_format=torch.channels_last)


def infer(model, heads, image):
    stack = probe(model, tensor(image))
    fields, parts = response_features(stack, descriptor(stack[:, :, ::8, ::8]))
    frozen = parts[1]
    # Reuse the original CPU highlight limiter on the same unquantized backbone output.
    x = image.astype(np.float32) / 255
    d = frozen[0].permute(1, 2, 0).cpu().numpy().clip(min=0) - x
    limited = x + d * step_maps(x, d)["guard"][..., None]
    guard = torch.from_numpy(limited).cuda().permute(2, 0, 1)[None]
    variants = [frozen.clamp(0, 1), guard] + [head(fields, parts) for head in heads.values()]
    return torch.cat(variants)


def paired_gain(rows, rng):
    delta = rows - rows[:, :1]
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    ci = np.quantile(delta[indices].mean(1), [0.025, 0.975], axis=0)
    return delta, ci


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("real", "synthetic"), default="real")
    parser.add_argument("--probe-study", action="store_true", help="Benchmark the initial and refined groups")
    args = parser.parse_args()
    out = setup(args.dataset)
    torch.backends.cudnn.allow_tf32 = False
    model = backbone(args.dataset)
    modes = MODES if args.probe_study else TRANSPORT
    heads = {m: load_head(m, out) for m in modes}
    names = ("frozen", "guard", *heads)
    files = pairs("Test", args.dataset)
    h, w = rgb(files[0][1]).shape[:2]
    print(f"LOL-v2 {args.dataset} | {len(files)} full image pairs | {w}x{h} | RGB | no GT correction")
    print(f"Frozen backbone + {len(heads)} trained heads + analytic guard | 3 shared probes")
    output = out / "images"
    output.mkdir(exist_ok=True)
    rows = []
    start = time.perf_counter()
    filename = "test.csv" if args.probe_study else "transport_test.csv"
    with (out / filename).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "method", "psnr_db", "ssim", "saturation_pct",
                         "max_channel_mean_shift_raw", "max_channel_mean_shift_clipped"])
        for index, (key, lo, hi) in enumerate(files, 1):
            raw = infer(model, heads, rgb(lo))
            predictions = raw.clamp(0, 1)
            shifts = [((v - v[:1]).mean((2, 3))).abs().amax(1).cpu().numpy()
                      for v in (raw, predictions)]
            scores = metric(predictions, tensor(rgb(hi)))
            if not np.isfinite(scores).all():
                raise ValueError(f"Check image pair {key}")
            rows.append(scores)
            for method, score, before, after in zip(names, scores, *shifts):
                writer.writerow([key, method, *score, before, after])
            keep = ("frozen", "split", "scene") if args.probe_study else ("frozen", "free", "flux")
            for name in keep:
                pixels = predictions[names.index(name)].permute(1, 2, 0).cpu().numpy()
                Image.fromarray(uint8(pixels)).save(output / f"{str(key).zfill(5)}_{name}.png")
            if index % 25 == 0:
                print(f"  test {index:3d}/{len(files)} | {index * len(names):4d} scores | {time.perf_counter()-start:5.1f} s")
    rows = np.stack(rows).astype(np.float64)
    delta, ci = paired_gain(rows[:, :, 0], np.random.default_rng(SEED))
    print("method     PSNR dB     SSIM   sat.%    dPSNR    95% paired CI    wins/100")
    for i, name in enumerate(names):
        p, s, a = rows[:, i].mean(0)
        print(f"{name:8}   {p:7.3f}   {s:.4f}  {a:6.3f}   {delta[:,i].mean():+6.3f}"
              f"  [{ci[0,i]:+6.3f},{ci[1,i]:+6.3f}]   {sum(delta[:,i]>0):3}")
    print(f"Peak CUDA memory {torch.cuda.max_memory_allocated()/2**20:.0f} MiB | results/{args.dataset}/{filename}")


if __name__ == "__main__":
    main()
