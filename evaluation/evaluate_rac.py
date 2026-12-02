from __future__ import annotations

"""Evaluate one RAC output folder with the frozen project metric definitions."""

import argparse
import csv
import json
import math
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ssim as torch_ssim

from uciqe_uiqm import getUCIQE, getUIQM


SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_map(folder: Path) -> dict[str, Path]:
    return {
        path.stem: path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUFFIXES
    }


def load_rgb(path: Path) -> tuple[torch.Tensor, np.ndarray]:
    with Image.open(path) as image:
        rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(rgb_u8).permute(2, 0, 1).float() / 255.0
    return tensor, rgb_u8


def resize(tensor: torch.Tensor, size: int) -> torch.Tensor:
    if size <= 0 or tensor.shape[-2:] == (size, size):
        return tensor
    return F.interpolate(
        tensor.unsqueeze(0),
        size=(size, size),
        mode="bilinear",
        align_corners=False,
    )[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    predictions = image_map(args.pred_dir)
    if not predictions:
        raise FileNotFoundError(f"No images in {args.pred_dir}")
    references = image_map(args.gt_dir) if args.gt_dir is not None else {}
    names = sorted(predictions)
    if references:
        missing = [name for name in names if name not in references]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} references, e.g. {missing[:3]}")

    device = torch.device(args.device)
    perceptual = lpips.LPIPS(net="alex").to(device).eval() if references else None
    rows: list[dict[str, float | str]] = []
    with torch.inference_mode():
        for index, name in enumerate(names, start=1):
            pred, pred_u8 = load_rgb(predictions[name])
            row: dict[str, float | str] = {
                "image": name,
                "UCIQE": float(getUCIQE(pred_u8)),
                "UIQM": float(getUIQM(pred_u8)),
            }
            if references and perceptual is not None:
                ref, _ = load_rgb(references[name])
                pred_256 = resize(pred, args.size).clamp(0, 1).unsqueeze(0).to(device)
                ref_256 = resize(ref, args.size).clamp(0, 1).unsqueeze(0).to(device)
                mse = float(torch.mean((pred_256 - ref_256) ** 2))
                row["PSNR"] = 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
                row["SSIM"] = float(
                    torch_ssim(pred_256, ref_256, data_range=1.0, size_average=True)
                )
                row["LPIPS"] = float(
                    perceptual(pred_256 * 2.0 - 1.0, ref_256 * 2.0 - 1.0).mean()
                )
            rows.append(row)
            print(f"[{index}/{len(names)}] {name}", flush=True)

    metric_names = [key for key in rows[0] if key != "image"]
    summary = {"N": len(rows)}
    summary.update(
        {metric: float(np.mean([float(row[metric]) for row in rows])) for metric in metric_names}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".per_image.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(summary)


if __name__ == "__main__":
    main()
