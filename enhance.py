"""Enhance a single RGB image with Nano or a fitted full-size tone correction."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent


def load_model(name):
    # Only import the released architecture. BasicSR's training stack is not used.
    config = yaml.safe_load((ROOT / f"Options/{name}.yaml").read_text(encoding="utf-8"))
    opts = config["network_g"]
    arch = opts.pop("type")
    path = ROOT / f"basicsr/models/archs/{arch}_arch.py"
    spec = importlib.util.spec_from_file_location(arch, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    weights = torch.load(ROOT / f"pretrained_weights/{name}.pth", map_location="cpu",
                         weights_only=True)
    # Recover the trained width instead of repeating the training-time budget search.
    opts.update(base_channels=weights["params"]["illum_stem.weight"].shape[0],
                width_mult=1.0, target_params=None)
    model = getattr(module, arch)(**opts)
    model.load_state_dict(weights["params"], strict=True)
    return model.eval()


def load_nano():
    return load_model("Multinex-Nano_LOL-v1")


def step_maps(x, delta):
    """Per-pixel safe step, its soft expectation and the neighborhood correction."""
    # 负向增量已在黑端对齐。只由正向增量决定离白端的最短可行步长。
    distance = np.divide(1 - x, delta, out=np.full_like(x, 2), where=delta > 0)
    t = np.minimum(distance.min(axis=2), 2)
    # U ~ Uniform[0, 2] 时 E[min(t, U)] 的闭式解，无须采样或重复推理。
    soft = t * (1 - t / 4)
    hard = np.minimum(t, 1)
    sigma = 16
    local = soft * gaussian_filter(soft, sigma, mode="reflect")
    # 步长缺口经高斯核累积；2πσ² 将加权均值换算为近似的加权总量。
    mass = gaussian_filter(1 - hard, sigma, mode="reflect") * (2 * np.pi * sigma**2)
    gate = -np.expm1(-mass)
    return {"hard": hard, "soft": soft, "always": local,
            "guard": hard + gate * (local - hard)}


@torch.inference_mode()
def predict(model, rgb):
    x = rgb.astype(np.float32) / 255
    tensor = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).contiguous()
    raw = model(tensor)[0].permute(1, 2, 0).numpy()
    # 仅截黑端，保留超过 1 的幅度。避免某个零通道的负修正锁死其余通道。
    delta = np.maximum(raw, 0) - x
    return x, raw, delta, step_maps(x, delta)


def uint8(image):
    return (image.clip(0, 1) * 255 + 0.5).astype(np.uint8)


@torch.inference_mode()
def apply_tone(image, dataset, ranked=False):
    from tone import ToneHead, rank_weight, tone_features
    path = ROOT / "results" / dataset / "quadratic.pt"
    if not path.exists():
        raise FileNotFoundError(f"Train the correction first: python train_gpu.py tone --dataset {dataset}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(f"Multinex_LOL-v2-{dataset}").to(device)
    head = ToneHead()
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    head = head.eval().to(device)
    x = torch.tensor(image, device=device).float().permute(2, 0, 1)[None] / 255
    base = model(x).clamp(0, 1)
    corrected = head(*tone_features(x, base))
    predictions = [("frozen", base), ("quadratic", corrected), ("half", (base + corrected) / 2)]
    if ranked:
        weight = rank_weight(image.mean() / 255, dataset)
        predictions.append(("rank", base + weight * (corrected - base)))
    return [(k, v[0].permute(1, 2, 0).cpu().numpy()) for k, v in predictions]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--tone", choices=("real", "synthetic"), help="Use the corresponding trained head")
    parser.add_argument("--rank", action="store_true", help="Scale the tone correction by input brightness rank")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.rank and not args.tone:
        parser.error("--rank requires --tone real or --tone synthetic")
    torch.set_num_threads(4)
    with Image.open(args.image) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    if args.tone:
        results = apply_tone(rgb, args.tone, ranked=args.rank)
    else:
        x, raw, delta, steps = predict(load_nano(), rgb)
        results = [("nano", raw), ("guard", x + steps["guard"][..., None] * delta)]
    args.out.mkdir(parents=True, exist_ok=True)
    for label, result in results:
        path = args.out / f"{args.image.stem}_{label}.png"
        Image.fromarray(uint8(result)).save(path)
        print(path)


if __name__ == "__main__":
    main()
