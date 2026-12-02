from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch_msssim import ssim as torch_ssim


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
REFERENCE_METRICS = ("PSNR", "SSIM", "LPIPS", "UCIQE", "UIQM")
_GET_UCIQE = None
_GET_UIQM = None


def natural_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def safe_name(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_") or "method"


def image_map(folder: Path) -> dict[str, Path]:
    return {
        path.stem: path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }


def load_image(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1)).float()


def resize_tensor(tensor: torch.Tensor, size: int) -> torch.Tensor:
    if tuple(tensor.shape[-2:]) == (size, size):
        return tensor
    return F.interpolate(
        tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
    ).squeeze(0)


def load_inventory(path: Path, package_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for source in csv.DictReader(handle):
            row: dict[str, Any] = dict(source)
            row["N"] = int(source["N"])
            row["pred_dir"] = package_root / Path(source["relative_pred_dir"])
            for metric in REFERENCE_METRICS:
                row[f"reference_{metric}"] = float(source[f"reference_{metric}"])
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initialize_u2_worker(metric_file: str) -> None:
    global _GET_UCIQE, _GET_UIQM
    spec = importlib.util.spec_from_file_location("frozen_u2_metrics", metric_file)
    if spec is None or spec.loader is None:
        raise ImportError(metric_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _GET_UCIQE = module.getUCIQE
    _GET_UIQM = module.getUIQM


def measure_u2(path_text: str) -> tuple[str, float, float]:
    if _GET_UCIQE is None or _GET_UIQM is None:
        raise RuntimeError("U2 metric worker is not initialized")
    path = Path(path_text)
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return path.stem, float(_GET_UCIQE(rgb)), float(_GET_UIQM(rgb))


@torch.inference_mode()
def evaluate_reference_metrics(
    pred_map: dict[str, Path],
    gt_map: dict[str, Path],
    names: list[str],
    lpips_metric: torch.nn.Module,
    device: torch.device,
    size: int,
    batch_size: int,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    sums = {"PSNR": 0.0, "SSIM": 0.0, "LPIPS": 0.0}
    rows: list[dict[str, object]] = []
    for start in range(0, len(names), batch_size):
        batch_names = names[start : start + batch_size]
        pred = torch.stack(
            [resize_tensor(load_image(pred_map[name]), size) for name in batch_names]
        ).to(device)
        ref = torch.stack(
            [resize_tensor(load_image(gt_map[name]), size) for name in batch_names]
        ).to(device)
        pred = pred.clamp(0.0, 1.0)
        ref = ref.clamp(0.0, 1.0)
        mse = torch.mean((pred - ref) ** 2, dim=(1, 2, 3))
        psnr = torch.where(
            mse <= 1e-12,
            torch.full_like(mse, 99.0),
            10.0 * torch.log10(1.0 / mse),
        )
        ssim = torch_ssim(pred, ref, data_range=1.0, size_average=False)
        lpips_values = lpips_metric(pred * 2.0 - 1.0, ref * 2.0 - 1.0).reshape(-1)
        values = {
            "PSNR": psnr.detach().cpu().numpy(),
            "SSIM": ssim.detach().cpu().numpy(),
            "LPIPS": lpips_values.detach().cpu().numpy(),
        }
        for index, name in enumerate(batch_names):
            row: dict[str, object] = {"image": name}
            for metric, array in values.items():
                value = float(array[index])
                row[metric] = value
                sums[metric] += value
            rows.append(row)
    return {key: value / len(names) for key, value in sums.items()}, rows


def evaluate_u2(
    pred_map: dict[str, Path],
    names: list[str],
    metric_file: Path,
    workers: int,
    executor: ProcessPoolExecutor | None,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    path_texts = [str(pred_map[name]) for name in names]
    if workers <= 1:
        initialize_u2_worker(str(metric_file))
        measured = map(measure_u2, path_texts)
    else:
        if executor is None:
            raise RuntimeError("missing U2 executor")
        measured = executor.map(measure_u2, path_texts, chunksize=2)
    per_image = {name: (uciqe, uiqm) for name, uciqe, uiqm in measured}
    return {
        "UCIQE": float(np.mean([value[0] for value in per_image.values()])),
        "UIQM": float(np.mean([value[1] for value in per_image.values()])),
    }, per_image


def validate_result(result: dict[str, float], inventory: dict[str, Any], tolerance: float) -> None:
    for metric in REFERENCE_METRICS:
        actual = float(result[metric])
        expected = float(inventory[f"reference_{metric}"])
        if abs(actual - expected) > tolerance:
            raise RuntimeError(
                f"{inventory['label']} {metric} differs from frozen reference: "
                f"actual={actual:.12f}, expected={expected:.12f}, tolerance={tolerance}"
            )


def main() -> None:
    package_default = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Recalculate the selected LSUI Test400 table with one frozen five-metric protocol."
    )
    parser.add_argument("--package-root", type=Path, default=package_default)
    parser.add_argument("--inventory-csv", type=Path, default=None)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--metric-file", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--u2-workers", type=int, default=4)
    parser.add_argument("--expected", type=int, default=400)
    parser.add_argument("--tolerance", type=float, default=5e-5)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    package_root = args.package_root.resolve()
    inventory_path = args.inventory_csv or (
        package_root
        / "06_external_reproduction"
        / "provenance"
        / "selected_method_inventory.csv"
    )
    gt_dir = args.gt_dir or package_root / "02_data" / "official_test400" / "GT"
    metric_file = args.metric_file or (
        package_root
        / "05_unified_evaluation"
        / "u2_reference"
        / "basicsr"
        / "metrics"
        / "uciqe_uiqm.py"
    )
    out_root = args.out_root or package_root / "work" / "selected_main_table_recalculation"

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.hub.set_dir(str(package_root / "01_environment" / "torch_cache" / "hub"))

    inventory = load_inventory(inventory_path, package_root)
    gt_map = image_map(gt_dir)
    names = sorted(gt_map, key=natural_key)
    if len(names) != args.expected:
        raise RuntimeError(f"Expected {args.expected} GT images, found {len(names)}")
    for row in inventory:
        if row["N"] != args.expected:
            raise RuntimeError(f"Unexpected N for {row['label']}: {row['N']}")
        pred_map = image_map(row["pred_dir"])
        missing = [name for name in names if name not in pred_map]
        if missing:
            raise RuntimeError(f"{row['label']} misses {len(missing)} images: {missing[:5]}")

    import lpips

    lpips_metric = lpips.LPIPS(net="alex").to(device).eval()
    metrics_dir = out_root / "metrics"
    tables_dir = out_root / "tables"
    reports_dir = out_root / "reports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    executor = None
    if args.u2_workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=args.u2_workers,
            initializer=initialize_u2_worker,
            initargs=(str(metric_file.resolve()),),
        )

    completed: list[dict[str, object]] = []
    try:
        for index, row in enumerate(inventory, 1):
            label = str(row["label"])
            summary_path = metrics_dir / f"{safe_name(label)}.summary.json"
            per_image_path = metrics_dir / f"{safe_name(label)}.per_image.csv"
            if summary_path.exists() and not args.force:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
                result = {key: float(payload["metrics"][key]) for key in REFERENCE_METRICS}
                print(f"resume {index}/{len(inventory)} {label}", flush=True)
            else:
                print(f"start {index}/{len(inventory)} {label}", flush=True)
                pred_map = image_map(row["pred_dir"])
                reference, per_image_rows = evaluate_reference_metrics(
                    pred_map,
                    gt_map,
                    names,
                    lpips_metric,
                    device,
                    args.size,
                    args.batch_size,
                )
                u2, per_image_u2 = evaluate_u2(
                    pred_map, names, metric_file, args.u2_workers, executor
                )
                result = {**reference, **u2}
                for item in per_image_rows:
                    uciqe, uiqm = per_image_u2[str(item["image"])]
                    item["UCIQE"] = uciqe
                    item["UIQM"] = uiqm
                write_csv(per_image_path, per_image_rows)
                payload = {
                    "label": label,
                    "N": len(names),
                    "pred_dir": str(row["pred_dir"]),
                    "metrics": result,
                }
                summary_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"done {index}/{len(inventory)} {label}: {result}", flush=True)
            validate_result(result, row, args.tolerance)
            completed.append(
                {
                    "label": label,
                    "N": args.expected,
                    **result,
                    "evidence": row["evidence"],
                    "checkpoint_scope": row["checkpoint_scope"],
                    "venue_year": row["venue_year"],
                    "lsui_relation": row["lsui_relation"],
                    "reproduction_route": row["reproduction_route"],
                }
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    ordered = sorted(completed, key=lambda item: float(item["PSNR"]), reverse=True)
    write_csv(tables_dir / "selected_main_table_recalculated.csv", ordered)
    report = {
        "status": "complete",
        "N_methods": len(ordered),
        "protocol": "LSUI Official Test400 historical main-table five-metric protocol",
        "rows": ordered,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "selected_main_table_recalculated.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "methods": len(ordered)}, indent=2))


if __name__ == "__main__":
    main()
