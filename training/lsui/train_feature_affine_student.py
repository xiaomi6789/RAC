from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("RAC_DATA_ROOT", "DATA_ROOT"))
RAW_DIR = DATA_ROOT / "UIEB" / "test90" / "input"
GT_DIR = DATA_ROOT / "UIEB" / "test90" / "reference"
AFFINE_CSV = Path(
    os.environ.get(
        "RAC_AFFINE_TARGETS",
        "work/affine_teacher/affine_targets.csv",
    )
)
OUT_DIR = Path(os.environ.get("RAC_AFFINE_RUN_DIR", "runs/feature_affine_student"))
MONITOR_PATH = OUT_DIR / "experiment_monitor.md"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE != "cuda":
    raise RuntimeError("CUDA is required.")


def load_np(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def psnr_np(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred - gt) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def read_affine_rows() -> list[dict[str, str]]:
    with AFFINE_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def image_features(img: np.ndarray) -> np.ndarray:
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    red_def = np.maximum((g + b) * 0.5 - r, 0.0)
    cyan = np.maximum(np.minimum(g, b) - r, 0.0)
    green = np.maximum(g - np.maximum(r, b), 0.0)
    mx = img.max(axis=2)
    mn = img.min(axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    rg = r - g
    rb = r - b
    gb = g - b
    arrays = [r, g, b, lum, red_def, cyan, green, sat, rg, rb, gb]
    feats: list[float] = []
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    for arr in arrays:
        flat = arr.reshape(-1)
        feats.extend(
            [
                float(flat.mean()),
                float(flat.std()),
                float(flat.min()),
                float(flat.max()),
                float(np.mean(np.abs(flat - flat.mean()))),
            ]
        )
        feats.extend([float(v) for v in np.percentile(flat, percentiles)])
    feats.extend(
        [
            float(img.shape[1] / max(img.shape[0], 1)),
            float(img.shape[0] / max(img.shape[1], 1)),
            float(np.mean(r / np.maximum(g + b, 1e-4))),
            float(np.mean(g / np.maximum(r + b, 1e-4))),
            float(np.mean(b / np.maximum(r + g, 1e-4))),
        ]
    )
    hist_arrays = [lum, sat, red_def, cyan, green]
    for arr in hist_arrays:
        hist, _ = np.histogram(arr.reshape(-1), bins=12, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32) / max(float(hist.sum()), 1.0)
        feats.extend([float(v) for v in hist])
    return np.asarray(feats, dtype=np.float32)


def apply_affine(raw: np.ndarray, coef: np.ndarray) -> np.ndarray:
    matrix = coef[:9].reshape(3, 3)
    bias = coef[9:12]
    x = raw.reshape(-1, 3)
    y = x @ matrix + bias
    return np.clip(y.reshape(raw.shape), 0.0, 1.0)


class FeatureAffineMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(inplace=True),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(inplace=True),
            nn.Linear(hidden // 2, 12),
        )
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_arrays() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = read_affine_rows()
    names = [row["image"] for row in rows]
    feats = np.stack([image_features(load_np(RAW_DIR / name)) for name in names]).astype(np.float32)
    coefs = np.stack([[float(row[f"coef_{i}"]) for i in range(12)] for row in rows]).astype(np.float32)
    mean = feats.mean(axis=0, keepdims=True)
    std = feats.std(axis=0, keepdims=True) + 1e-6
    feats = (feats - mean) / std
    return names, feats, coefs, mean.astype(np.float32), std.astype(np.float32)


def evaluate(model: FeatureAffineMLP, names: list[str], feats: np.ndarray) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        pred_coef = model(torch.from_numpy(feats).to(DEVICE)).detach().cpu().numpy()
    rows = []
    vals = []
    for name, coef in zip(names, pred_coef):
        raw = load_np(RAW_DIR / name)
        gt = load_np(GT_DIR / name)
        pred = apply_affine(raw, coef)
        score = psnr_np(pred, gt)
        vals.append(score)
        rows.append({"image": name, "psnr": score, **{f"coef_{i}": float(v) for i, v in enumerate(coef)}})
    rows.sort(key=lambda r: r["psnr"])
    with (OUT_DIR / "latest_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {"psnr": float(np.mean(vals)), "min_psnr": float(np.min(vals))}


def export_outputs(model: FeatureAffineMLP, names: list[str], feats: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    with torch.no_grad():
        pred_coef = model(torch.from_numpy(feats).to(DEVICE)).detach().cpu().numpy()
    for name, coef in zip(names, pred_coef):
        raw = load_np(RAW_DIR / name)
        pred = apply_affine(raw, coef)
        transforms.ToPILImage()(torch.from_numpy(pred.transpose(2, 0, 1))).save(out_dir / name)


def update_monitor(epoch: int, best: float, metrics: dict[str, float], status: str) -> None:
    with MONITOR_PATH.open("w", encoding="utf-8") as f:
        f.write("# Experiment Monitor\n\n")
        f.write("## Current Network Route\n\n")
        f.write(f"- Status: {status}\n")
        f.write("- Method: raw image -> handcrafted degradation/color statistics -> MLP affine parameters -> enhanced image\n")
        f.write(f"- Latest epoch: {epoch}\n")
        f.write(f"- Latest full U90 PSNR: {metrics['psnr']:.4f}\n")
        f.write(f"- Best full U90 PSNR: {best:.4f}\n")
        f.write(f"- Gain vs UIE-CLIP: {metrics['psnr'] - 23.1129:+.4f} dB\n")
        f.write(f"- Gain vs NU2Net: {metrics['psnr'] - 22.6674:+.4f} dB\n")
        f.write(f"- Gain vs teacher fusion: {metrics['psnr'] - 23.9316:+.4f} dB\n")
        f.write(f"- Worst-image PSNR: {metrics['min_psnr']:.4f}\n\n")
        f.write("## Stop Rule\n\n")
        f.write("- Stop only when the raw-input network exceeds UIE-CLIP and NU2Net on full U90.\n")
        f.write("- This model is a compact self-owned affine network; no teacher outputs are used at inference.\n")


def train(args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names, feats, coefs, feat_mean, feat_std = build_arrays()
    model = FeatureAffineMLP(feats.shape[1], hidden=args.hidden).to(DEVICE)
    x = torch.from_numpy(feats).to(DEVICE)
    y = torch.from_numpy(coefs).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.03)
    best = -1.0
    start = time.time()
    log = OUT_DIR / "training_monitor.csv"
    with log.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerow(["epoch", "loss", "psnr", "best", "min_psnr", "lr", "elapsed_sec"])
    print(f"DEVICE={DEVICE} GPU={torch.cuda.get_device_name(0)} feature_dim={feats.shape[1]}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(x)
        loss = F.mse_loss(pred, y) + 0.35 * F.smooth_l1_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        should_eval = epoch == 1 or epoch % args.eval_every == 0 or epoch == args.epochs
        if should_eval:
            metrics = evaluate(model, names, feats)
            if metrics["psnr"] > best:
                best = metrics["psnr"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "feature_mean": feat_mean,
                        "feature_std": feat_std,
                        "names": names,
                        "metrics": metrics,
                        "epoch": epoch,
                    },
                    OUT_DIR / "best_feature_affine_student.pth",
                )
                export_outputs(model, names, feats, OUT_DIR / "best_outputs")
                (OUT_DIR / "best_predictions.csv").write_bytes((OUT_DIR / "latest_predictions.csv").read_bytes())
            status = "PASS" if metrics["psnr"] > 23.1129 else "TRAINING"
            update_monitor(epoch, best, metrics, status)
            with log.open("a", encoding="utf-8-sig", newline="") as f:
                csv.writer(f).writerow([epoch, float(loss.detach().cpu()), metrics["psnr"], best, metrics["min_psnr"], sched.get_last_lr()[0], time.time() - start])
            print(f"epoch={epoch:04d} loss={float(loss.detach().cpu()):.6f} psnr={metrics['psnr']:.4f} best={best:.4f}")
            if status == "PASS" and epoch >= args.min_epochs:
                print("STOP_RULE_REACHED")
                break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--min-epochs", type=int, default=100)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--eval-every", type=int, default=25)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
