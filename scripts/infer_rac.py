from __future__ import annotations

"""Minimal RAC folder-inference entry with the reported final calibration.

Example:
    python scripts/infer_rac.py --input images --output-dir outputs \
      --checkpoint checkpoints/rac_lsui_test400.pth
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.fsc import RACWithFSC  # noqa: E402
from rac_network import load_rac_checkpoint  # noqa: E402


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(item for item in path.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES)


def load_rgb(path: Path, size: int) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    if size > 0 and tensor.shape[-2:] != (size, size):
        tensor = F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)
    return tensor


def save_rgb(tensor: torch.Tensor, path: Path, already_uint8_quantized: bool) -> None:
    scaled = tensor.detach().clamp(0.0, 1.0).float().cpu()[0].permute(1, 2, 0).numpy() * 255.0
    # Pre-FSC uses Stage61/ToPIL truncation. FSC returns an already quantized
    # uint8/255 tensor, so +0.5 only protects it from float32 representation.
    if already_uint8_quantized:
        scaled = scaled + 0.5
    rgb = scaled.astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen RAC inference chain.")
    parser.add_argument("--input", type=Path, required=True, help="Input image or image folder.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=256, help="Square inference size; 0 keeps native size.")
    parser.add_argument(
        "--no-final-calibration",
        action="store_true",
        help="Diagnostic only: disable RAC's frozen zero-parameter final calibration.",
    )
    args = parser.parse_args()

    paths = image_paths(args.input)
    if not paths:
        raise FileNotFoundError(f"no supported image found under {args.input}")
    device = torch.device(args.device)
    backbone = load_rac_checkpoint(args.checkpoint, map_location="cpu").to(device).eval()
    use_final_calibration = not args.no_final_calibration
    model = RACWithFSC(backbone).to(device).eval() if use_final_calibration else backbone

    with torch.inference_mode():
        for index, source_path in enumerate(paths, start=1):
            raw = load_rgb(source_path, args.size).to(device)
            output = model(raw, raw)["output"]
            relative = source_path.name if args.input.is_file() else source_path.relative_to(args.input)
            destination = (args.output_dir / relative).with_suffix(".png")
            save_rgb(output, destination, already_uint8_quantized=use_final_calibration)
            print(f"[{index}/{len(paths)}] {source_path} -> {destination}", flush=True)


if __name__ == "__main__":
    main()
