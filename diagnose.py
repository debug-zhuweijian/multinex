"""Inspect paired benchmark contrasts or decompose errors on saved 8-bit images."""
import argparse
import csv

import numpy as np

from benchmark_gpu import paired_gain
from exposures import ROOT, SEED, pairs, rgb


def published():
    """Reproduce secondary comparisons from the published image-level results."""
    for filename in ("real_eval.csv", "syn_eval.csv"):
        with (ROOT / "course" / filename).open(newline="") as f:
            scores = {}
            for row in csv.DictReader(f):
                scores.setdefault(row["method"], {})[row["id"]] = float(row["psnr_db"])
        ids = scores["flux"].keys()
        if len(ids) != 100 or any(s.keys() != ids for s in scores.values()):
            raise ValueError("Expected matched images across methods")
        print(filename, "| flux minus control, PSNR (dB), paired 95% CI")
        for control in ("frozen", "free", "demean", "mono"):
            rows = np.array([[scores[control][i], scores["flux"][i]] for i in ids])
            delta, ci = paired_gain(rows, np.random.default_rng(SEED))
            print(f"{control:7} {delta[:, 1].mean():+.5f}  [{ci[0,1]:+.5f}, {ci[1,1]:+.5f}]")


def measure(pred, reference):
    error = (pred.astype(np.float64) - reference) / 255
    means = error.mean((0, 1))
    bias = np.mean(means**2)
    centered = np.mean((error - means)**2)
    gradient = sum(np.abs(np.diff(error, axis=axis)).mean() for axis in (0, 1)) / 2
    return np.array([means.mean(), bias, centered, bias + centered, gradient])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published", action="store_true", help="Use only course/*.csv")
    if parser.parse_args().published:
        published()
        return
    filename = ROOT / "results" / "diagnostics.csv"
    with filename.open("w", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["mean_error", "bias_sq", "centered_mse", "mse", "gradient_mae"]
        writer.writerow(["dataset", "id", "method", *columns])
        for dataset in ("real", "synthetic"):
            folder = ROOT / "results" / dataset / "images"
            methods = ["frozen", "free", "flux"]
            if dataset == "real":
                methods.append("split")
            stats = {name: [] for name in methods}
            for key, _, target in pairs("Test", dataset):
                ref = rgb(target)
                for name in methods:
                    pred = rgb(folder / f"{str(key).zfill(5)}_{name}.png")
                    row = measure(pred, ref)
                    writer.writerow([dataset, key, name, *row])
                    stats[name].append(row)
            means = {k: np.mean(v, axis=0) for k, v in stats.items()}
            print(dataset, *columns)
            for name, row in means.items():
                print(f"{name:7}", *(f"{v:11.8f}" for v in row))
            if dataset == "real":
                excess = means["split"] - means["frozen"]
                print(f"Bias fraction of the excess MSE: {excess[1]/excess[3]:.2%}")


if __name__ == "__main__":
    main()
