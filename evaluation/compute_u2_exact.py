from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_GET_UCIQE = None
_GET_UIQM = None


def initialize_metric_worker(metric_file: str) -> None:
    global _GET_UCIQE, _GET_UIQM
    spec = importlib.util.spec_from_file_location("locked_official_uciqe_uiqm", metric_file)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official metric module: {metric_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _GET_UCIQE = module.getUCIQE
    _GET_UIQM = module.getUIQM


def measure_image(item: tuple[str, np.ndarray]) -> dict[str, object]:
    if _GET_UCIQE is None or _GET_UIQM is None:
        raise RuntimeError("official metric worker is not initialized")
    name, rgb = item
    return {
        "image": name,
        "UCIQE_U2": float(_GET_UCIQE(rgb)),
        "UIQM_U2": float(_GET_UIQM(rgb)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute locked U2-Eval UCIQE/UIQM values for an output folder.")
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--u2-code-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--metric-workers", type=int, default=1)
    args = parser.parse_args()

    paths = sorted(
        path for path in args.pred_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No prediction images found in {args.pred_dir}")

    metric_file = args.u2_code_dir / "basicsr" / "metrics" / "uciqe_uiqm.py"
    if not metric_file.is_file():
        raise FileNotFoundError(f"missing official U metric module: {metric_file}")
    items = (
        (path.name, np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))
        for path in paths
    )
    rows: list[dict[str, object]] = []
    if args.metric_workers <= 1:
        initialize_metric_worker(str(metric_file.resolve()))
        measured = map(measure_image, items)
    else:
        executor = ProcessPoolExecutor(
            max_workers=args.metric_workers,
            initializer=initialize_metric_worker,
            initargs=(str(metric_file.resolve()),),
        )
        measured = executor.map(measure_image, items, chunksize=2)
    for index, row in enumerate(measured, start=1):
        rows.append(row)
        if index % 50 == 0 or index == len(paths):
            print({"label": args.label, "progress": f"{index}/{len(paths)}"}, flush=True)
    if args.metric_workers > 1:
        executor.shutdown(wait=True)

    summary = {
        "label": args.label,
        "N": len(rows),
        "UCIQE_U2": float(np.mean([float(row["UCIQE_U2"]) for row in rows])),
        "UIQM_U2": float(np.mean([float(row["UIQM_U2"]) for row in rows])),
        "pred_dir": str(args.pred_dir),
    }
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
