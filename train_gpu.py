"""Train matched exposure heads. Test images are never read here."""
import argparse
import csv
import time

import numpy as np
import torch

from exposures import SEED, setup, split_ids
from flux import TRANSPORT, FluxHead
from response import INITIAL, REFINED, Router, response_features, descriptor
from tone import TONE, ToneHead, tone_features

EPOCHS, BATCH, PATCH = 32, 16, 160


def batches(features, targets, indices, context, rng=None, *, tone=False):
    train = rng is not None
    order = rng.permutation(indices) if train else indices
    bs = BATCH if train else 4
    for start in range(0, len(order), bs):
        x, y = [], []
        for i in order[start:start + bs]:
            a, b = features[i], targets[i]
            if train:
                row = rng.integers(a.shape[0] - PATCH + 1)
                col = rng.integers(a.shape[1] - PATCH + 1)
                flip = rng.choice([-1, 1])
                region = np.s_[row:row+PATCH, col:col+PATCH]
                a, b = a[region][:, ::flip], b[region][:, ::flip]
            # Cache order: low, minus, center, plus. The tone heads only see low and center.
            x.append(np.concatenate((a[..., :3], a[..., 6:9]), axis=-1) if tone else a)
            y.append(b)
        inputs = torch.from_numpy(np.stack(x)).cuda().float().permute(0, 3, 1, 2)
        target = torch.from_numpy(np.stack(y)).cuda().float().permute(0, 3, 1, 2) / 255
        if tone:
            yield tone_features(*inputs.chunk(2, dim=1)), target
        else:
            stats = context[order[start:start + bs]] if context is not None else None
            yield response_features(inputs, stats), target


def objective(pred, target):
    diff = pred - target
    robust = torch.sqrt(diff.square() + 1e-6).mean()
    edges = (diff.diff(dim=-1).abs().mean() + diff.diff(dim=-2).abs().mean()) / 2
    return robust + 0.15 * edges


@torch.no_grad()
def validation(heads, valid):
    scores = torch.zeros(len(heads) + 1, device="cuda")
    errors = torch.zeros_like(scores)
    size = 0
    for (features, parts), gt in valid:
        preds = [parts[1]] + [head(features, parts) for head in heads.values()]
        for k, pred in enumerate(preds):
            mse = (pred.clamp(0, 1) - gt).square().mean((1, 2, 3))
            scores[k] += (-10 * mse.log10()).sum()
            errors[k] += mse.sum()
        size += gt.size(0)
    return (scores / size).tolist(), (errors / size).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groups = {"initial": INITIAL, "refined": REFINED, "transport": TRANSPORT, "tone": TONE}
    parser.add_argument("group", choices=groups, default="transport", nargs="?")
    parser.add_argument("--dataset", choices=("real", "synthetic"), default="real")
    parser.add_argument("--seed", type=int, default=SEED, help="Initialization and crops; split stays fixed")
    args = parser.parse_args()
    group = args.group
    modes = groups[group]
    tone = group == "tone"
    out = setup(args.dataset)
    xs = np.load(out / "features.npy", mmap_mode="r")
    ys = np.load(out / "targets.npy", mmap_mode="r")
    train, val = split_ids(args.dataset)
    assert len(xs) == len(ys) == len(train) + len(val)
    if args.seed != SEED:
        out = out / f"seed{args.seed}"
        out.mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    heads = {}
    cls = ToneHead if tone else (FluxHead if group == "transport" else Router)
    for mode in modes:
        torch.manual_seed(args.seed)  # identical initialization, independent parameters
        head = cls(mode)
        heads[mode] = head.to("cuda", memory_format=torch.channels_last)
    params = [p for head in heads.values() for p in head.parameters()]
    optim = torch.optim.AdamW(params, lr=0.0006, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, EPOCHS, eta_min=0.00002)
    best = {key: (-np.inf, 0) for key in heads}
    count = sum(p.numel() for p in heads[modes[-1]].parameters())
    print(f"LOL-v2 {args.dataset} | {len(train)} train / {len(val)} val | batch {BATCH} | {PATCH}x{PATCH} | seed {args.seed}")
    print(f"{len(heads)} independent heads x {count:,} trainable parameters | {EPOCHS} epochs | AdamW")
    if tone:
        print("Single exposure | matched MSE loss | checkpoint: minimum validation MSE")
    context = None
    if group == "refined":
        # A fixed 8-pixel grid is enough to estimate global scene statistics.
        grid = np.stack([a[::8, ::8] for a in xs])
        context = descriptor(torch.from_numpy(grid).cuda().float().permute(0, 3, 1, 2))
    print("                        Validation PSNR (dB) - full frames")
    print("epoch  updates    loss  " + " ".join(f"{m:>8}" for m in ("frozen", *modes)) + "    time")
    start, step = time.perf_counter(), 0
    with (out / f"{group}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        columns = ["epoch", "step", "lr", *["loss_" + m for m in heads],
                   "psnr_frozen", *["psnr_" + m for m in heads]]
        if tone:
            columns += ["mse_frozen", *["mse_" + m for m in heads]]
        writer.writerow(columns)
        for epoch in range(1, EPOCHS + 1):
            losses = torch.zeros(len(heads), device="cuda")
            for (features, parts), gt in batches(xs, ys, train, context, rng, tone=tone):
                optim.zero_grad(set_to_none=True)
                for i, head in enumerate(heads.values()):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = head(features, parts)
                    loss = (pred - gt).square().mean() if tone else objective(pred, gt)
                    loss.backward()
                    losses[i] += loss.detach() * len(gt)
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
                optim.step()
                step += 1
            scores, errors = validation(heads, batches(xs, ys, val, context, tone=tone))
            means = (losses / len(train)).tolist()
            writer.writerow([epoch, step, optim.param_groups[0]["lr"], *means, *scores,
                             *(errors if tone else [])])
            f.flush()
            selection = [-m for m in errors[1:]] if tone else scores[1:]
            for mode, score in zip(heads, selection):
                if score > best[mode][0]:
                    best[mode] = (score, epoch)
                    torch.save(heads[mode].state_dict(), out / (mode + ".pt"))
            if epoch == 1 or epoch % 2 == 0:
                values = " ".join(f"{s:8.3f}" for s in scores)
                print(f"{epoch:3d}    {step:5d}   {means[-1]:.5f} {values} {time.perf_counter()-start:6.1f}s")
            scheduler.step()
    print("Best val epoch | " + "  ".join(f"{m}: {e}" for m, (_, e) in best.items()))
    print(f"Peak CUDA memory {torch.cuda.max_memory_allocated()/2**20:.0f} MiB | loss column = {modes[-1]}")


if __name__ == "__main__":
    main()
