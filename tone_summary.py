"""Reduce scores across runs first, then across images or independent scenes."""
import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = ROOT / "course" / "tone"
SEEDS = (2026, 2027, 2028)
METHODS = ("frozen", "D4", "flux", "plain", "dc", "affine", "post", "quadratic")


def audit():
    """One mean per image in [0,1], computed without subsampling the RGB planes."""
    from exposures import pairs, rgb
    out = ROOT / "results" / "split_means.csv"
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "split", "id", "input_mean", "ref_mean"])
        for dataset in ("real", "synthetic"):
            for split in ("Train", "Test"):
                for key, low, high in pairs(split, dataset):
                    w.writerow([dataset, split, key, rgb(low).mean()/255, rgb(high).mean()/255])
    print(out)


def read_split(path):
    with path.open(newline="") as fh:
        stats = list(csv.DictReader(fh))
    for dataset in ("real", "synthetic"):
        for split in ("Train", "Test"):
            a = np.array([[float(r["input_mean"]), float(r["ref_mean"])] for r in stats
                          if (r["set"], r["split"]) == (dataset, split)])
            print(dataset, split, len(a), "RGB means (input, ref)", a.mean(0).round(6))


def prepare_inputs():
    """Separate deployment inputs from the full diagnostic split table."""
    from exposures import split_ids, rgb
    from tone_eval import test_pairs
    with (ROOT / "results/split_means.csv").open(newline="") as fh:
        stats = list(csv.DictReader(fh))
    for train, name in ((True, "calibration"), (False, "inputs")):
        with (ROOT / "results" / (name + ".csv")).open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["set", "id", "input_mean"])
            for dataset in ("real", "synthetic"):
                which = "Train" if train else "Test"
                rows = [r for r in stats if r["set"] == dataset and r["split"] == which]
                for i in (split_ids(dataset)[0] if train else range(len(rows))):
                    writer.writerow([dataset, rows[i]["id"], rows[i]["input_mean"]])
            if not train:
                for dataset in ("mill", "phone"):
                    for key, _, _, x, _ in test_pairs(dataset):
                        writer.writerow([dataset, key, rgb(x).mean() / 255])


def scores_path(dataset, seed, local):
    if local:
        return ROOT / "results" / dataset / f"tone_test_{seed}.csv"
    return FILES / f"{dataset}_{seed}.csv"


def reduce_runs(dataset, local=False):
    """Return per-unit means. Seeds are repeated fits, not independent observations."""
    images = {}
    for seed in SEEDS:
        with scores_path(dataset, seed, local).open(newline="") as stream:
            for row in csv.DictReader(stream):
                psnr, ssim, gain, radius, align, rms = (
                    float(row[k]) for k in ("psnr_db", "ssim", "mse_gain", "radius", "alignment", "rms"))
                key = (row["scene"], row["id"])
                runs = images.setdefault(key, {}).setdefault(row["method"], {})
                if seed in runs:
                    raise ValueError(f"Duplicate: {key}, {row['method']}, {seed}")
                runs[seed] = np.array([psnr, ssim, gain, radius, align, gain > radius,
                                       gain > 0, abs(gain) <= radius and radius > 0, rms])
    if len(images) != {"mill": 79, "phone": 80}.get(dataset, 100):
        raise ValueError(f"Missing {dataset} images")
    units = {}
    for (scene, idx), methods in images.items():
        values = []
        for name in METHODS:
            runs = methods[name]
            required = SEEDS[:1] if name in ("D4", "flux") else SEEDS
            if set(runs) != set(required):
                raise ValueError(f"Missing run: {idx}, {name}")
            values.append(np.mean(list(runs.values()), axis=0))
        units.setdefault(scene, []).append(values)
    return np.array([np.mean(rows, axis=0) for rows in units.values()])


def rank_effects(dataset, local=False):
    """Recompute PSNR for any scalar step from the measured sufficient statistics.

    Columns: unscaled, constant 1/2, input rank, all within-scene permutations in expectation.
    For LOL-v2 the permutation pool is the whole test split, with one observation per image.
    """
    from tone import rank_weight
    camera = dataset in ("mill", "phone")
    with (FILES / "inputs.csv").open(newline="") as f:
        alpha = {r["id"]: rank_weight(float(r["input_mean"]), "real" if camera else dataset)
                 for r in csv.DictReader(f) if r["set"] == dataset}
    per_seed = []
    for seed in SEEDS:
        with scores_path(dataset, seed, local).open(newline="") as f:
            rows = list(csv.DictReader(f))
        base = {r["id"]: 10 ** (-float(r["psnr_db"]) / 10) for r in rows if r["method"] == "frozen"}
        cases = [r for r in rows if r["method"] == "quadratic"]
        groups = {}
        for r in cases:
            pool = r["scene"] if camera else dataset
            groups.setdefault(pool, []).append(alpha[r["id"]])
        effects = []
        for r in cases:
            key = r["id"]
            pool = groups[r["scene"] if camera else dataset]
            scales = np.array([1., .5, alpha[key], *pool])
            power = float(r["rms"]) ** 2
            gain = scales * float(r["mse_gain"]) + scales * (1 - scales) * power
            db = -10 * np.log10(1 - gain / base[key])
            effects.append([*db[:3], db[3:].mean()])
        per_seed.append(effects)
    return cases, alpha, np.mean(per_seed, axis=0)


def summarize(dataset, local=False):
    data = reduce_runs(dataset, local)
    n = len(data)
    take = np.random.default_rng(2026).integers(n, size=(10000, n))
    print(f"\n{dataset} | {n} units | PSNR, SSIM, dPSNR [95%], gain x1e4, radius x1e4,"
          " alignment, robust win %, win %, flip %, rms")
    for name, rows in zip(METHODS, data.transpose(1, 0, 2)):
        diff = rows[:, 0] - data[:, 0, 0]
        a, b = np.quantile(diff[take].mean(1), (0.025, 0.975))
        p, s, g, r, cos, robust, win, flip, rms = rows.mean(0)
        print(f"{name:10} {p:.4f} {s:.5f} {diff.mean():+.4f} [{a:+.4f},{b:+.4f}]"
              f" {1e4*g:+.4f} {1e4*r:.4f} {cos:.5f} {100*robust:.2f} {100*win:.2f}"
              f" {100*flip:.2f} {rms:.6f}")
    for control in ("dc", "affine", "post"):
        for col, criterion in ((0, "PSNR"), (4, "alignment")):
            diff = data[:, -1, col] - data[:, METHODS.index(control), col]
            ci = np.quantile(diff[take].mean(1), (0.025, 0.975))
            print(f"quadratic - {control} | {criterion} {diff.mean():+.5f} {ci.round(5)}")
    cases, _, effects = rank_effects(dataset, local)
    scenes = np.array([r["scene"] for r in cases])
    by_scene = np.stack([effects[scenes == sid].mean(0) for sid in dict.fromkeys(scenes)])
    improvements = np.column_stack((by_scene, by_scene[:, 2] - by_scene[:, 3]))
    print("dPSNR: quadratic, half, rank, permutation expectation, rank - permutation")
    print(improvements.mean(0).round(5))
    print(np.quantile(improvements[take].mean(1), (0.025, 0.975), axis=0).round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true", help="Recompute the input and split tables from PNGs")
    mode.add_argument("--local", action="store_true", help="Use newly evaluated runs in results/")
    args = parser.parse_args()
    if args.audit:
        audit()
        prepare_inputs()
        read_split(ROOT / "results" / "split_means.csv")
    else:
        read_split(FILES / "split_means.csv")
        for name in ("real", "synthetic", "mill", "phone"):
            summarize(name, args.local)
