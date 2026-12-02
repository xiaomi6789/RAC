#!/usr/bin/env python3
"""Build deterministic per-image statistical evidence for the RAC supplement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SEED = 20260725
BOOTSTRAP_SAMPLES = 20_000


def read_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = {}
        for row in csv.DictReader(handle):
            image = row["image"].removesuffix(".png")
            rows[image] = row
    return rows


def bootstrap_mean_ci(
    values: np.ndarray,
    *,
    seed: int = SEED,
    samples: int = BOOTSTRAP_SAMPLES,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = []
    chunk_size = 1_000
    for start in range(0, samples, chunk_size):
        count = min(chunk_size, samples - start)
        indices = rng.integers(0, values.size, size=(count, values.size))
        means.append(values[indices].mean(axis=1))
    lower, upper = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(lower), float(upper)


def paired_statistics(
    ours: dict[str, dict[str, str]],
    comparator: dict[str, dict[str, str]],
    metric: str,
    *,
    lower_is_better: bool = False,
) -> tuple[dict[str, float | int | str], list[dict[str, float | str]]]:
    names = sorted(set(ours) & set(comparator))
    ours_values = np.asarray([float(ours[name][metric]) for name in names])
    comparator_values = np.asarray(
        [float(comparator[name][metric]) for name in names]
    )
    raw_delta = ours_values - comparator_values
    oriented_gain = -raw_delta if lower_is_better else raw_delta
    ci_lower, ci_upper = bootstrap_mean_ci(oriented_gain)
    record: dict[str, float | int | str] = {
        "metric": metric,
        "n": len(names),
        "ours_mean": float(ours_values.mean()),
        "comparator_mean": float(comparator_values.mean()),
        "oriented_mean_gain": float(oriented_gain.mean()),
        "bootstrap_95ci_lower": ci_lower,
        "bootstrap_95ci_upper": ci_upper,
        "oriented_median_gain": float(np.median(oriented_gain)),
        "q1_gain": float(np.quantile(oriented_gain, 0.25)),
        "q3_gain": float(np.quantile(oriented_gain, 0.75)),
        "win_count": int(np.count_nonzero(oriented_gain > 0)),
        "win_rate": float(np.mean(oriented_gain > 0)),
        "gain_definition": (
            "comparator - RAC" if lower_is_better else "RAC - comparator"
        ),
    }
    paired_rows = [
        {
            "image": name,
            f"RAC_{metric}": float(ours[name][metric]),
            f"comparator_{metric}": float(comparator[name][metric]),
            f"oriented_gain_{metric}": float(oriented_gain[index]),
        }
        for index, name in enumerate(names)
    ]
    return record, paired_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def merge_paired_rows(
    metric_rows: list[list[dict[str, float | str]]],
) -> list[dict[str, float | str]]:
    merged: dict[str, dict[str, float | str]] = {}
    for rows in metric_rows:
        for row in rows:
            image = str(row["image"])
            merged.setdefault(image, {"image": image}).update(
                {key: value for key, value in row.items() if key != "image"}
            )
    return [merged[name] for name in sorted(merged)]


def normalize_rac_rows(
    rows: dict[str, dict[str, str]],
    metrics: list[str],
) -> list[dict[str, object]]:
    return [
        {
            "image": f"{name}.png",
            "method": "RAC",
            **{metric: float(rows[name][metric]) for metric in metrics},
        }
        for name in sorted(rows)
    ]


def plot_histogram(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    title: str,
    xlabel: str,
    color: str,
    annotation: str,
) -> None:
    axis.hist(
        values,
        bins=24,
        color=color,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.92,
    )
    axis.axvline(0, color="#333333", linewidth=0.9, linestyle="--")
    axis.axvline(values.mean(), color="#8b1a1a", linewidth=1.1)
    axis.set_title(title, fontsize=8.4, pad=3)
    axis.set_xlabel(xlabel, fontsize=7.2)
    axis.set_ylabel("Images", fontsize=7.2)
    axis.tick_params(labelsize=6.7, length=2.5)
    axis.grid(axis="y", color="#dddddd", linewidth=0.45, alpha=0.75)
    axis.text(
        0.97,
        0.94,
        annotation,
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.88,
              "edgecolor": "#bbbbbb", "linewidth": 0.45},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lsui-rac", type=Path, required=True)
    parser.add_argument("--lsui-ssuie", type=Path, required=True)
    parser.add_argument("--uieb-rac", type=Path, required=True)
    parser.add_argument("--uieb-bemmc", type=Path, required=True)
    parser.add_argument("--rfb-scan", type=Path, required=True)
    parser.add_argument("--c60-rac", type=Path, required=True)
    parser.add_argument("--u45-rac", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lsui_rac = read_rows(args.lsui_rac)
    lsui_ssuie = read_rows(args.lsui_ssuie)
    uieb_rac = read_rows(args.uieb_rac)
    uieb_bemmc = read_rows(args.uieb_bemmc)
    rfb_rows = read_rows(args.rfb_scan)
    c60_rac = read_rows(args.c60_rac)
    u45_rac = read_rows(args.u45_rac)

    summary: dict[str, object] = {
        "bootstrap_seed": SEED,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "gain_convention": "positive values favor RAC",
    }

    lsui_records = []
    lsui_paired = []
    for metric, lower_is_better in [
        ("PSNR", False),
        ("SSIM", False),
        ("LPIPS", True),
    ]:
        record, rows = paired_statistics(
            lsui_rac,
            lsui_ssuie,
            metric,
            lower_is_better=lower_is_better,
        )
        lsui_records.append(record)
        lsui_paired.append(rows)
    summary["LSUI_Test400_RAC_vs_SS_UIE"] = lsui_records

    uieb_records = []
    uieb_paired = []
    for metric in ["PSNR", "SSIM", "UCIQE", "UIQM"]:
        record, rows = paired_statistics(uieb_rac, uieb_bemmc, metric)
        uieb_records.append(record)
        uieb_paired.append(rows)
    summary["UIEB_Test90_RAC_vs_BEMMC"] = uieb_records

    fallback_gain = np.asarray(
        [float(row["fallback_gain_db"]) for row in rfb_rows.values()]
    )
    roi_mse_gain = np.asarray(
        [float(row["roi_mse_gain"]) for row in rfb_rows.values()]
    )
    rfb_ci_lower, rfb_ci_upper = bootstrap_mean_ci(fallback_gain)
    rfb_summary = {
        "n": int(fallback_gain.size),
        "mean_global_psnr_gain_db": float(fallback_gain.mean()),
        "bootstrap_95ci_lower_db": rfb_ci_lower,
        "bootstrap_95ci_upper_db": rfb_ci_upper,
        "median_global_psnr_gain_db": float(np.median(fallback_gain)),
        "q1_global_psnr_gain_db": float(np.quantile(fallback_gain, 0.25)),
        "q3_global_psnr_gain_db": float(np.quantile(fallback_gain, 0.75)),
        "positive_global_gain_count": int(np.count_nonzero(fallback_gain > 0)),
        "positive_global_gain_rate": float(np.mean(fallback_gain > 0)),
        "positive_selected_roi_mse_gain_count": int(
            np.count_nonzero(roi_mse_gain > 0)
        ),
        "positive_selected_roi_mse_gain_rate": float(np.mean(roi_mse_gain > 0)),
        "minimum_global_psnr_gain_db": float(fallback_gain.min()),
        "maximum_global_psnr_gain_db": float(fallback_gain.max()),
        "diagnostic_boundary": (
            "Same frozen checkpoint; pre-RFB versus post-RFB network response. "
            "Ground truth is used only for retrospective measurement and fixed "
            "ROI scanning, never by inference."
        ),
    }
    summary["RFB_same_checkpoint_Test400"] = rfb_summary

    with (args.output_dir / "statistical_evidence_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    flat_summary = []
    for dataset, comparator, records in [
        ("LSUI Test400", "SS-UIE", lsui_records),
        ("UIEB Test90", "BEMMC", uieb_records),
    ]:
        for record in records:
            flat_summary.append(
                {"dataset": dataset, "comparator": comparator, **record}
            )
    write_csv(args.output_dir / "statistical_evidence_summary.csv", flat_summary)
    write_csv(
        args.output_dir / "lsui_rac_vs_ssuie_per_image.csv",
        merge_paired_rows(lsui_paired),
    )
    write_csv(
        args.output_dir / "uieb_rac_vs_bemmc_per_image.csv",
        merge_paired_rows(uieb_paired),
    )
    write_csv(
        args.output_dir / "rac_uieb_test90_per_image.csv",
        normalize_rac_rows(uieb_rac, ["PSNR", "SSIM", "UCIQE", "UIQM"]),
    )
    write_csv(
        args.output_dir / "rac_c60_per_image.csv",
        normalize_rac_rows(c60_rac, ["UCIQE", "UIQM"]),
    )
    write_csv(
        args.output_dir / "rac_u45_per_image.csv",
        normalize_rac_rows(u45_rac, ["UCIQE", "UIQM"]),
    )
    write_csv(
        args.output_dir / "rfb_same_checkpoint_test400_per_image.csv",
        [
            {
                "image": image,
                "pre_rfb_psnr": float(row["pre_rfb_psnr"]),
                "post_rfb_psnr": float(
                    row.get("final_psnr") or row["post_rfb_psnr"]
                ),
                "fallback_gain_db": float(row["fallback_gain_db"]),
                "roi_mse_gain": float(row["roi_mse_gain"]),
                "effective_gate_mean": float(row["effective_gate_mean"]),
                "effective_gate_max": float(row["effective_gate_max"]),
            }
            for image, row in sorted(rfb_rows.items())
        ],
    )

    lsui_psnr_gain = np.asarray(
        [
            float(row["oriented_gain_PSNR"])
            for row in merge_paired_rows(lsui_paired)
        ]
    )
    uieb_psnr_gain = np.asarray(
        [
            float(row["oriented_gain_PSNR"])
            for row in merge_paired_rows(uieb_paired)
        ]
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(7.15, 2.35))
    plot_histogram(
        axes[0],
        lsui_psnr_gain,
        title="(a) LSUI Test400: RAC vs. SS-UIE",
        xlabel=r"Paired PSNR gain (dB)",
        color="#3f7cac",
        annotation=(
            f"mean {lsui_psnr_gain.mean():+.3f} dB\n"
            f"wins {np.mean(lsui_psnr_gain > 0) * 100:.1f}%"
        ),
    )
    plot_histogram(
        axes[1],
        uieb_psnr_gain,
        title="(b) UIEB Test90: RAC vs. BEMMC",
        xlabel=r"Paired PSNR gain (dB)",
        color="#5b8e7d",
        annotation=(
            f"mean {uieb_psnr_gain.mean():+.3f} dB\n"
            f"wins {np.mean(uieb_psnr_gain > 0) * 100:.1f}%"
        ),
    )
    plot_histogram(
        axes[2],
        fallback_gain,
        title="(c) Test400: same-checkpoint RFB",
        xlabel=r"Post-RFB $-$ pre-RFB PSNR (dB)",
        color="#c98b5b",
        annotation=(
            f"mean {fallback_gain.mean():+.3f} dB\n"
            f"positive {np.mean(fallback_gain > 0) * 100:.1f}%"
        ),
    )
    figure.tight_layout(w_pad=1.15)
    figure.savefig(
        args.output_dir / "fig_statistical_evidence.pdf",
        bbox_inches="tight",
        pad_inches=0.025,
    )
    figure.savefig(
        args.output_dir / "fig_statistical_evidence.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
