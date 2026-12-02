from __future__ import annotations

import argparse
import copy
import csv
import inspect
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from train_general_dadf_unet import DADFGeneralUNet  # noqa: E402


def read_names(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


RESAMPLE_MODES = {
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
    "nearest": Image.Resampling.NEAREST,
}

RAC_FIXED_FEATURE_ARGS: dict[str, object] = {
    "tail_local_structure_router": True,
    "tail_local_router_bias": -4.0,
    "degradation_guided_controller": True,
    "degradation_color_head": True,
    "local_chroma_head": True,
    "raw_fallback_head": True,
    "raw_fallback_gate_bias": -4.0,
    "raw_global_fallback_head": True,
    "raw_global_fallback_gate_bias": -4.5,
}


def load_rgb(path: Path, size: int | None, resize: bool, resample: str = "bicubic") -> torch.Tensor:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if resize and size is not None:
            image = image.resize((size, size), RESAMPLE_MODES[resample])
        arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.detach().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    image = Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def portable_metadata(value: object) -> object:
    """Convert argparse metadata to weights-only-safe built-in containers."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): portable_metadata(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [portable_metadata(item) for item in value]
    if isinstance(value, list):
        return [portable_metadata(item) for item in value]
    return value


def checkpoint_args(path: Path) -> dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a mapping: {path}")
    for key in ("architecture", "arch_args", "args"):
        args = checkpoint.get(key)
        if isinstance(args, dict):
            return dict(args)
    raise ValueError(f"Checkpoint lacks architecture metadata: {path}")


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint must be a mapping: {path}")
    for key in ("state_dict", "model"):
        state = checkpoint.get(key)
        if isinstance(state, dict) and all(torch.is_tensor(value) for value in state.values()):
            return state
    raise ValueError(f"Cannot read checkpoint state from {path}")


def parse_lr_schedule(schedule: str) -> dict[int, float]:
    out: dict[int, float] = {}
    if not schedule.strip():
        return out
    for item in schedule.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"Invalid lr schedule item: {item!r}. Use epoch:lr, e.g. 41:2e-5")
        epoch_text, lr_text = item.split(":", 1)
        epoch = int(epoch_text.strip())
        lr = float(lr_text.strip())
        if epoch < 1:
            raise ValueError(f"Invalid lr schedule epoch: {epoch}")
        if lr <= 0:
            raise ValueError(f"Invalid lr schedule value: {lr}")
        out[epoch] = lr
    return out


def build_model_from_args(saved_args: dict[str, object], device: torch.device) -> DADFGeneralUNet:
    sig = inspect.signature(DADFGeneralUNet.__init__)
    kwargs: dict[str, object] = {}
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if name in saved_args:
            kwargs[name] = saved_args[name]
        elif name in RAC_FIXED_FEATURE_ARGS:
            kwargs[name] = RAC_FIXED_FEATURE_ARGS[name]
        elif param.default is not inspect._empty:
            kwargs[name] = param.default
    return DADFGeneralUNet(**kwargs).to(device)


def edge_strength(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    dx = F.pad(torch.abs(lum[..., :, 1:] - lum[..., :, :-1]), (0, 1, 0, 0))
    dy = F.pad(torch.abs(lum[..., 1:, :] - lum[..., :-1, :]), (0, 0, 0, 1))
    return torch.clamp(dx + dy, 0.0, 1.0)


def luma(x: torch.Tensor) -> torch.Tensor:
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def chroma(x: torch.Tensor) -> torch.Tensor:
    y = luma(x)
    return x - y.repeat(1, 3, 1, 1)


def saturation(x: torch.Tensor) -> torch.Tensor:
    return torch.amax(x, dim=1, keepdim=True) - torch.amin(x, dim=1, keepdim=True)


def bandpass_luma(x: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    lum = luma(x)
    low = F.avg_pool2d(lum, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
    return torch.clamp(lum - low, -1.0, 1.0)


def tail_diagnosis_weight(source: torch.Tensor, ref: torch.Tensor, pool: int, top_frac: float) -> torch.Tensor:
    color_gap = torch.mean(torch.abs(source - ref), dim=1, keepdim=True)
    sat_gap = torch.abs(saturation(source) - saturation(ref))
    luma_gap = torch.abs(luma(source) - luma(ref))
    contrast_gap = torch.abs(bandpass_luma(source, pool) - bandpass_luma(ref, pool))
    edge_gap = torch.abs(edge_strength(source) - edge_strength(ref))
    risk = 0.25 * color_gap + 0.20 * sat_gap + 0.20 * luma_gap + 0.20 * contrast_gap + 0.20 * edge_gap
    risk = F.avg_pool2d(risk, kernel_size=pool, stride=1, padding=pool // 2)
    if top_frac > 0:
        flat = risk.flatten(1)
        k = max(1, int(flat.shape[1] * top_frac))
        threshold = torch.topk(flat.detach(), k, dim=1).values[:, -1].view(-1, 1, 1, 1)
        risk = risk * (risk.detach() >= threshold).float()
    return risk / risk.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)


def read_sample_weights(path: Path, names: list[str]) -> torch.Tensor:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or "name" not in rows[0] or "weight" not in rows[0]:
        raise ValueError(f"Sample-weight CSV must contain name and weight columns: {path}")
    weight_by_name = {row["name"].strip(): float(row["weight"]) for row in rows}
    missing = [name for name in names if name not in weight_by_name]
    if missing:
        raise ValueError(f"Sample-weight CSV is missing {len(missing)} training names, e.g. {missing[:3]}")
    weights = torch.tensor([weight_by_name[name] for name in names], dtype=torch.double)
    if not torch.isfinite(weights).all() or torch.any(weights <= 0):
        raise ValueError("All sample weights must be finite and positive")
    return weights


def blur(x: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    pad = kernel_size // 2
    return F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)


def laplacian_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    detail_x = x - blur(x, kernel_size=5)
    detail_y = y - blur(y, kernel_size=5)
    lum_x = luma(x) - blur(luma(x), kernel_size=5)
    lum_y = luma(y) - blur(luma(y), kernel_size=5)
    return F.l1_loss(detail_x, detail_y) + 0.5 * F.l1_loss(lum_x, lum_y)


def multiscale_l1_loss(x: torch.Tensor, y: torch.Tensor, levels: int = 3) -> torch.Tensor:
    loss = F.l1_loss(x, y)
    weight = 0.5
    cur_x = x
    cur_y = y
    for _ in range(1, levels):
        cur_x = F.avg_pool2d(cur_x, kernel_size=2, stride=2, ceil_mode=True)
        cur_y = F.avg_pool2d(cur_y, kernel_size=2, stride=2, ceil_mode=True)
        loss = loss + weight * F.l1_loss(cur_x, cur_y)
        weight *= 0.5
    return loss


def ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 3, 1, 1)
    mu_y = F.avg_pool2d(y, 3, 1, 1)
    sigma_x = F.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
    )
    return torch.clamp((1.0 - ssim) * 0.5, 0.0, 1.0).mean()


def psnr_tensor(x: torch.Tensor, y: torch.Tensor) -> float:
    mse = torch.mean((x.detach().float() - y.detach().float()) ** 2).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


@dataclass
class BatchSample:
    raw: torch.Tensor
    ref: torch.Tensor
    target: torch.Tensor
    name: str


class NamedTargetPairs(Dataset[BatchSample]):
    def __init__(
        self,
        names: list[str],
        raw_dir: Path,
        ref_dir: Path,
        target_mode: str,
        target_dir: Path | None,
        size: int,
        resize: bool,
        resample: str,
        augment: bool,
    ) -> None:
        self.names = names
        self.raw_dir = raw_dir
        self.ref_dir = ref_dir
        self.target_mode = target_mode
        self.target_dir = target_dir
        self.size = size
        self.resize = resize
        self.resample = resample
        self.augment = augment
        if target_mode == "teacher" and target_dir is None:
            raise ValueError("target_mode=teacher requires target_dir")

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, idx: int) -> BatchSample:
        name = self.names[idx]
        raw = load_rgb(self.raw_dir / name, self.size, self.resize, self.resample)
        ref = load_rgb(self.ref_dir / name, self.size, self.resize, self.resample)
        if self.target_mode == "ref":
            target = ref
        else:
            assert self.target_dir is not None
            target = load_rgb(self.target_dir / name, self.size, self.resize, self.resample)
        if self.augment and random.random() < 0.5:
            raw = torch.flip(raw, dims=[2])
            ref = torch.flip(ref, dims=[2])
            target = torch.flip(target, dims=[2])
        return BatchSample(raw=raw, ref=ref, target=target, name=name)


def collate(samples: list[BatchSample]) -> dict[str, object]:
    return {
        "raw": torch.stack([s.raw for s in samples], dim=0),
        "ref": torch.stack([s.ref for s in samples], dim=0),
        "target": torch.stack([s.target for s in samples], dim=0),
        "name": [s.name for s in samples],
    }


def forward_output(model: DADFGeneralUNet, raw: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    out = model(raw, base)
    if isinstance(out, dict):
        return out["output"].clamp(0.0, 1.0)
    return out.clamp(0.0, 1.0)


@torch.no_grad()
def evaluate(
    model: DADFGeneralUNet,
    dataset: NamedTargetPairs,
    device: torch.device,
    out_dir: Path,
    batch_size: int,
    num_workers: int,
    save_outputs: bool,
) -> dict[str, float]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate)
    rows: list[dict[str, object]] = []
    psnr_ref: list[float] = []
    psnr_target: list[float] = []
    l1_ref: list[float] = []
    l1_target: list[float] = []
    output_dir = out_dir / "outputs"
    for batch in loader:
        raw = batch["raw"].to(device)
        ref = batch["ref"].to(device)
        target = batch["target"].to(device)
        pred = forward_output(model, raw, raw)
        names = batch["name"]
        for i, name in enumerate(names):
            pr = pred[i : i + 1]
            rr = ref[i : i + 1]
            tt = target[i : i + 1]
            row = {
                "name": name,
                "psnr_ref": psnr_tensor(pr, rr),
                "psnr_target": psnr_tensor(pr, tt),
                "l1_ref": float(torch.mean(torch.abs(pr - rr)).item()),
                "l1_target": float(torch.mean(torch.abs(pr - tt)).item()),
            }
            rows.append(row)
            psnr_ref.append(float(row["psnr_ref"]))
            psnr_target.append(float(row["psnr_target"]))
            l1_ref.append(float(row["l1_ref"]))
            l1_target.append(float(row["l1_target"]))
            if save_outputs:
                save_rgb(pred[i], output_dir / name)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "psnr_ref", "psnr_target", "l1_ref", "l1_target"])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "psnr_ref": float(np.mean(psnr_ref)) if psnr_ref else 0.0,
        "psnr_target": float(np.mean(psnr_target)) if psnr_target else 0.0,
        "l1_ref": float(np.mean(l1_ref)) if l1_ref else 0.0,
        "l1_target": float(np.mean(l1_target)) if l1_target else 0.0,
    }
    with (out_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    return summary


def train(args: argparse.Namespace) -> None:
    if args.accum_steps < 1:
        raise ValueError("--accum-steps must be >= 1")
    if args.train_weight_power <= 0:
        raise ValueError("--train-weight-power must be > 0")
    if args.adaptive_teacher_ref_target and args.target_mode != "teacher":
        raise ValueError("--adaptive-teacher-ref-target requires --target-mode teacher")
    if args.adaptive_teacher_psnr_high <= args.adaptive_teacher_psnr_low:
        raise ValueError("adaptive teacher PSNR high threshold must exceed low threshold")
    if not 0.0 <= args.ema_decay < 1.0:
        raise ValueError("--ema-decay must be in [0, 1)")
    if args.random_init and args.student_init is not None:
        raise ValueError("--random-init cannot be combined with --student-init")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    saved_args = checkpoint_args(args.c20b_init)
    model = build_model_from_args(saved_args, device)
    init_path: Path | None = None
    if not args.random_init:
        init_path = args.student_init if args.student_init is not None else args.c20b_init
        init_state = checkpoint_state(init_path)
        model.load_state_dict(init_state, strict=True)
    if args.trainable_patterns:
        patterns = [item.strip() for item in args.trainable_patterns.split(",") if item.strip()]
        for name, param in model.named_parameters():
            param.requires_grad = any(pattern in name for pattern in patterns)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    param_count = sum(p.numel() for p in model.parameters())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}")
    print(f"loaded_arch_from={args.c20b_init}")
    if args.random_init:
        print(f"loaded_weights_from=random_init(seed={args.seed})")
    else:
        print(f"loaded_weights_from={init_path}")
    print(f"params={param_count:,}")
    print(f"trainable_params={trainable_count:,}")
    if args.arch_check_only:
        return

    train_names = read_names(args.train_list)
    val_names = read_names(args.val_list)
    train_ds = NamedTargetPairs(
        train_names,
        args.train_raw_dir,
        args.train_ref_dir,
        args.target_mode,
        args.train_teacher_dir,
        args.size,
        args.resize,
        args.resample,
        augment=not args.no_augment,
    )
    val_ds = NamedTargetPairs(
        val_names,
        args.val_raw_dir,
        args.val_ref_dir,
        args.val_target_mode,
        args.val_teacher_dir,
        args.size,
        args.resize,
        args.resample,
        augment=False,
    )
    sampler = None
    if args.train_weight_csv is not None:
        sample_weights = read_sample_weights(args.train_weight_csv, train_names)
        sample_weights = torch.pow(sample_weights, args.train_weight_power)
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_names), replacement=True)
        print(
            f"sample_weights={args.train_weight_csv} min={float(sample_weights.min()):.4f} "
            f"max={float(sample_weights.max()):.4f} mean={float(sample_weights.mean()):.4f}"
        )
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(not args.no_shuffle and sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    ema_model = None
    ema_updates = 0
    if args.ema_decay > 0:
        ema_model = copy.deepcopy(model).eval()
        for param in ema_model.parameters():
            param.requires_grad_(False)
        print(f"ema_decay={args.ema_decay:.8f}")
    lr_schedule = parse_lr_schedule(args.lr_schedule)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best_metric_value = -float("inf") if args.select_metric in {"psnr_target", "psnr_ref"} else float("inf")
    monitor_path = args.out_dir / "training_monitor.csv"
    with monitor_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "lr", "train_loss", "val_l1_target", "val_psnr_target", "val_l1_ref", "val_psnr_ref"],
        )
        writer.writeheader()

    for epoch in range(1, args.epochs + 1):
        if epoch in lr_schedule:
            for group in opt.param_groups:
                group["lr"] = lr_schedule[epoch]
        current_lr = float(opt.param_groups[0]["lr"])
        model.train()
        losses: list[float] = []
        opt.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            raw = batch["raw"].to(device, non_blocking=True)
            ref = batch["ref"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                pred = forward_output(model, raw, raw)
                if args.adaptive_teacher_ref_target:
                    teacher = target.detach()
                    teacher_mse = torch.mean((teacher - ref) ** 2, dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
                    teacher_psnr = -10.0 * torch.log10(teacher_mse)
                    quality = torch.clamp(
                        (teacher_psnr - args.adaptive_teacher_psnr_low)
                        / (args.adaptive_teacher_psnr_high - args.adaptive_teacher_psnr_low),
                        0.0,
                        1.0,
                    )
                    keep = args.adaptive_teacher_keep_min + (
                        args.adaptive_teacher_keep_max - args.adaptive_teacher_keep_min
                    ) * quality
                    target = keep * teacher + (1.0 - keep) * ref
                l1 = torch.mean(torch.sqrt((pred - target) ** 2 + 1e-6))
                mse = F.mse_loss(pred, target)
                edge = F.l1_loss(edge_strength(pred), edge_strength(target))
                ssim = ssim_loss(pred, target)
                lap = laplacian_loss(pred, target)
                ms_l1 = multiscale_l1_loss(pred, target)
                lum = F.l1_loss(luma(pred), luma(target))
                chr_loss = F.l1_loss(chroma(pred), chroma(target))
                sat_loss = F.l1_loss(saturation(pred), saturation(ref))
                pred_low = F.avg_pool2d(
                    pred, args.lowfreq_pool, stride=1, padding=args.lowfreq_pool // 2
                )
                ref_low = F.avg_pool2d(
                    ref, args.lowfreq_pool, stride=1, padding=args.lowfreq_pool // 2
                )
                lowfreq_color = F.l1_loss(pred_low, ref_low)

                hard_color_loss = pred.new_tensor(0.0)
                if args.w_hard_color > 0:
                    hard_pred_low = F.avg_pool2d(
                        pred, args.hard_color_pool, stride=1, padding=args.hard_color_pool // 2
                    )
                    hard_ref_low = F.avg_pool2d(
                        ref, args.hard_color_pool, stride=1, padding=args.hard_color_pool // 2
                    )
                    color_map = torch.mean(torch.abs(hard_pred_low - hard_ref_low), dim=1, keepdim=True)
                    sat_map = torch.abs(saturation(hard_pred_low) - saturation(hard_ref_low))
                    hard_map = color_map + 0.5 * sat_map
                    flat = hard_map.flatten(1)
                    k = max(1, int(flat.shape[1] * args.hard_color_top_frac))
                    threshold = torch.topk(flat.detach(), k, dim=1).values[:, -1].view(-1, 1, 1, 1)
                    hard_mask = (hard_map.detach() >= threshold).float()
                    hard_weight = hard_mask / hard_mask.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                    hard_lowfreq = torch.mean(hard_weight * torch.abs(hard_pred_low - hard_ref_low))
                    hard_sat = torch.mean(hard_weight * torch.abs(saturation(pred) - saturation(ref)))
                    hard_chroma = torch.mean(hard_weight * torch.abs(chroma(pred) - chroma(ref)))
                    hard_color_loss = hard_lowfreq + 0.50 * hard_sat + 0.35 * hard_chroma

                tail_loss = pred.new_tensor(0.0)
                if args.w_tail_diagnosis > 0:
                    risk = tail_diagnosis_weight(
                        pred.detach(), ref, args.tail_diagnosis_pool, args.tail_diagnosis_top_frac
                    ).detach()
                    pred_color = torch.mean(torch.abs(pred - ref), dim=1, keepdim=True)
                    pred_sat = torch.abs(saturation(pred) - saturation(ref))
                    pred_luma = torch.abs(luma(pred) - luma(ref))
                    pred_contrast = torch.abs(
                        bandpass_luma(pred, args.tail_diagnosis_pool)
                        - bandpass_luma(ref, args.tail_diagnosis_pool)
                    )
                    pred_edge = torch.abs(edge_strength(pred) - edge_strength(ref))
                    tail_loss = (
                        0.28 * torch.mean(risk * pred_color)
                        + 0.22 * torch.mean(risk * pred_sat)
                        + 0.20 * torch.mean(risk * pred_luma)
                        + 0.20 * torch.mean(risk * pred_contrast)
                        + 0.22 * torch.mean(risk * pred_edge)
                    )
                ref_l1 = torch.mean(torch.sqrt((pred - ref) ** 2 + 1e-6))
                ref_mse = F.mse_loss(pred, ref)
                ref_ssim = ssim_loss(pred, ref)
                loss = (
                    l1
                    + args.w_mse * mse
                    + args.w_edge * edge
                    + args.w_ssim * ssim
                    + args.w_lap * lap
                    + args.w_ms_l1 * ms_l1
                    + args.w_luma * lum
                    + args.w_chroma * chr_loss
                    + args.w_saturation * sat_loss
                    + args.w_lowfreq_color * lowfreq_color
                    + args.w_hard_color * hard_color_loss
                    + args.w_tail_diagnosis * tail_loss
                    + args.w_ref_l1 * ref_l1
                    + args.w_ref_mse * ref_mse
                    + args.w_ref_ssim * ref_ssim
                )
            scaler.scale(loss / args.accum_steps).backward()
            reached_limit = args.max_steps > 0 and step >= args.max_steps
            should_step = step % args.accum_steps == 0 or step == len(loader) or reached_limit
            if should_step:
                if args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if ema_model is not None:
                    ema_updates += 1
                    decay = min(args.ema_decay, (1.0 + ema_updates) / (10.0 + ema_updates))
                    with torch.no_grad():
                        for ema_param, model_param in zip(ema_model.parameters(), model.parameters()):
                            ema_param.mul_(decay).add_(model_param.detach(), alpha=1.0 - decay)
                        for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
                            if torch.is_floating_point(ema_buffer):
                                ema_buffer.mul_(decay).add_(model_buffer.detach(), alpha=1.0 - decay)
                            else:
                                ema_buffer.copy_(model_buffer)
            losses.append(float(loss.detach().cpu().item()))
            if args.max_steps > 0 and step >= args.max_steps:
                break

        eval_dir = args.out_dir / f"epoch_{epoch:03d}"
        eval_model = ema_model if ema_model is not None else model
        summary = evaluate(
            eval_model,
            val_ds,
            device,
            eval_dir,
            batch_size=args.eval_batch_size,
            num_workers=args.num_workers,
            save_outputs=(epoch == args.epochs or epoch % args.save_outputs_every == 0),
        )
        train_loss = float(np.mean(losses)) if losses else 0.0
        with monitor_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["epoch", "lr", "train_loss", "val_l1_target", "val_psnr_target", "val_l1_ref", "val_psnr_ref"],
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "lr": current_lr,
                    "train_loss": train_loss,
                    "val_l1_target": summary["l1_target"],
                    "val_psnr_target": summary["psnr_target"],
                    "val_l1_ref": summary["l1_ref"],
                    "val_psnr_ref": summary["psnr_ref"],
                }
        )
        print(
            f"epoch={epoch:03d} lr={current_lr:.8g} loss={train_loss:.6f} "
            f"val_l1_target={summary['l1_target']:.6f} val_psnr_target={summary['psnr_target']:.4f} "
            f"val_l1_ref={summary['l1_ref']:.6f} val_psnr_ref={summary['psnr_ref']:.4f}"
        )
        checkpoint = {
            "model": eval_model.state_dict(),
            "raw_model": model.state_dict() if ema_model is not None else None,
            "arch_args": saved_args,
            "args": saved_args,
            "train_args": portable_metadata(vars(args)),
            "epoch": epoch,
            "params": param_count,
            "val_summary": summary,
            "model_kind": "UIEB_A035_C20BStyle_SingleNet",
            "ema_updates": ema_updates,
        }
        torch.save(checkpoint, args.out_dir / "latest_checkpoint.pth")
        if args.save_checkpoints_every > 0 and (epoch % args.save_checkpoints_every == 0 or epoch == args.epochs):
            periodic_dir = args.out_dir / "checkpoints"
            periodic_dir.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint, periodic_dir / f"epoch_{epoch:03d}_checkpoint.pth")
        selected_value = summary[args.select_metric]
        improved = selected_value > best_metric_value if args.select_metric.startswith("psnr_") else selected_value < best_metric_value
        if improved:
            best_metric_value = selected_value
            torch.save(checkpoint, args.out_dir / "best_checkpoint.pth")

    print(f"best_{args.select_metric}={best_metric_value:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c20b-init", type=Path, required=True)
    parser.add_argument("--student-init", type=Path, default=None)
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--train-raw-dir", type=Path, required=True)
    parser.add_argument("--train-ref-dir", type=Path, required=True)
    parser.add_argument("--train-list", type=Path, required=True)
    parser.add_argument("--train-weight-csv", type=Path, default=None)
    parser.add_argument("--train-weight-power", type=float, default=1.0)
    parser.add_argument("--val-raw-dir", type=Path, required=True)
    parser.add_argument("--val-ref-dir", type=Path, required=True)
    parser.add_argument("--val-list", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-mode", choices=["ref", "teacher"], default="ref")
    parser.add_argument("--train-teacher-dir", type=Path, default=None)
    parser.add_argument("--adaptive-teacher-ref-target", action="store_true")
    parser.add_argument("--adaptive-teacher-psnr-low", type=float, default=20.0)
    parser.add_argument("--adaptive-teacher-psnr-high", type=float, default=30.0)
    parser.add_argument("--adaptive-teacher-keep-min", type=float, default=0.10)
    parser.add_argument("--adaptive-teacher-keep-max", type=float, default=0.85)
    parser.add_argument("--val-target-mode", choices=["ref", "teacher"], default="ref")
    parser.add_argument("--val-teacher-dir", type=Path, default=None)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--resize", action="store_true", default=True)
    parser.add_argument("--no-resize", dest="resize", action="store_false")
    parser.add_argument("--resample", choices=sorted(RESAMPLE_MODES), default="bicubic")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--w-mse", type=float, default=0.25)
    parser.add_argument("--w-edge", type=float, default=0.20)
    parser.add_argument("--w-ssim", type=float, default=0.35)
    parser.add_argument("--w-lap", type=float, default=0.0)
    parser.add_argument("--w-ms-l1", type=float, default=0.0)
    parser.add_argument("--w-luma", type=float, default=0.0)
    parser.add_argument("--w-chroma", type=float, default=0.0)
    parser.add_argument("--w-saturation", type=float, default=0.0)
    parser.add_argument("--w-lowfreq-color", type=float, default=0.0)
    parser.add_argument("--lowfreq-pool", type=int, default=31)
    parser.add_argument("--w-hard-color", type=float, default=0.0)
    parser.add_argument("--hard-color-top-frac", type=float, default=0.12)
    parser.add_argument("--hard-color-pool", type=int, default=31)
    parser.add_argument("--w-tail-diagnosis", type=float, default=0.0)
    parser.add_argument("--tail-diagnosis-top-frac", type=float, default=0.18)
    parser.add_argument("--tail-diagnosis-pool", type=int, default=15)
    parser.add_argument("--w-ref-l1", type=float, default=0.0)
    parser.add_argument("--w-ref-mse", type=float, default=0.0)
    parser.add_argument("--w-ref-ssim", type=float, default=0.0)
    parser.add_argument("--select-metric", choices=["l1_target", "psnr_target", "l1_ref", "psnr_ref"], default="l1_target")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-outputs-every", type=int, default=5)
    parser.add_argument("--save-checkpoints-every", type=int, default=0)
    parser.add_argument("--lr-schedule", type=str, default="")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--seed", type=int, default=20260620)
    parser.add_argument("--arch-check-only", action="store_true")
    parser.add_argument("--trainable-patterns", type=str, default="")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
