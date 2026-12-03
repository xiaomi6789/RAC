# RAC: Risk-Aware Control for Reliable Underwater Image Enhancement

Official code and reproducibility resources for **Risk-Aware Control (RAC)**, a
backbone-agnostic controller for underwater image enhancement. RAC determines
how much of a base enhancement to accept, where, and at what scale, rather than
applying an unconditional correction at every pixel.

The repository includes the reference network, trained checkpoints, inference
and evaluation tools, training configuration, and machine-readable result
records.

> **Release scope.** The two trained result checkpoints are distributed through
> GitHub Releases. Training code and reference commands are included for
> transparency, but the fixed random-initialization checkpoint and the
> independent-seed trained checkpoints are not distributed. This repository
> therefore targets reproduction of the reported test scores rather than exact
> from-scratch retraining.

## Repository contents

- `rac_network.py`, `modules/`, `priors/`: checkpoint-compatible RAC and its six physical-prior maps.
- `checkpoints/`: local destination for the metadata-minimal checkpoints
  distributed through GitHub Releases.
- `scripts/infer_rac.py`: one-output-per-input inference; the reported final calibration is enabled by default.
- `scripts/smoke_test.py`: safe loading, strict state matching, parameter-count,
  and finite-forward checks for the two primary result checkpoints.
- `evaluation/evaluate_rac.py`: PSNR, SSIM, LPIPS, UCIQE, and UIQM evaluation.
- `training/`: exact reference trainers, fixed sampling lists, and the LSUI schedule.
- `configs/`: machine-readable training and evaluation boundaries.
- `results/`: formal aggregate results; complete RAC per-image records for
  LSUI, UIEB, C60, and U45; paired LSUI/UIEB comparator records; the
  same-checkpoint RFB intervention scan; and deterministic bootstrap summaries.
- `results/seed_stability/`: formal LSUI and UIEB multi-seed summaries.
- `CHECKSUMS_SHA256.txt`: checkpoint integrity hashes.
- `CHECKPOINT_CLEANING_AUDIT.json`: tensor-level equivalence record between the
  original training artifacts and the metadata-minimal release checkpoints.
- `STATISTICAL_EVIDENCE_SHA256.txt`: integrity hashes for the result records
  and the deterministic statistical-evidence builder.
- `ENVIRONMENT_TESTED.md`: versions measured during final validation.

Public datasets, reference images, and third-party baseline outputs are not
redistributed. Users must obtain them from their respective public sources and
place them under the canonical `DATA_ROOT` layout below.

## Quick start: checkpoints

The checkpoints are distributed as GitHub Release assets rather than tracked
Git files. Download the assets and place them in `checkpoints/`.

Required for the headline results and smoke test:

```text
checkpoints/
  rac_lsui_test400.pth
  rac_uieb_test90.pth
```

## Environment and smoke test

Validated versions and hardware are listed in `ENVIRONMENT_TESTED.md`. For the
tested CUDA 12.6 build, install the PyTorch wheels first:

```bash
python -m pip install torch==2.7.1+cu126 torchvision==0.22.1+cu126 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements_minimal.txt
python scripts/smoke_test.py
```

The smoke test deserializes the two primary checkpoints with
`torch.load(..., weights_only=True)`, strictly loads every state dictionary, and
verifies 3,865,908 parameters, 80 state tensors, and a finite forward pass.

## Checkpoint schema and safety

Each release checkpoint contains exactly two top-level entries:

```text
state_dict    # 80 CPU float32 tensors
architecture  # 15 numeric RAC constructor arguments
```

Training paths, `Path` objects, optimizer state, epochs, command-line
arguments, notes, and validation summaries were removed. `rac_network.py`
validates the field set and checks `architecture.width` against the first
convolution before strict loading. The state keys, shapes, dtypes, and raw
tensor hashes are unchanged from the source artifacts; the comparison is
recorded in `CHECKPOINT_CLEANING_AUDIT.json`.

## Dataset layout

Prepare public datasets outside this repository using this single canonical
layout:

```text
DATA_ROOT/
  LSUI/
    train/input/
    train/reference/
    test400/input/
    test400/reference/
  UIEB/
    train800/input/
    train800/reference/
    test90/input/
    test90/reference/
  C60/input/
  U45/input/
```

The supplied name lists contain filenames and determine which training images
are sampled or monitored. If an official download uses different folder names,
map or link it to this layout. LSUI Test400 and UIEB Test90 must not be used for
training or checkpoint selection.

## Inference

LSUI example:

```bash
python scripts/infer_rac.py \
  --input DATA_ROOT/LSUI/test400/input \
  --output-dir outputs/lsui \
  --checkpoint checkpoints/rac_lsui_test400.pth \
  --size 256
```

UIEB example:

```bash
python scripts/infer_rac.py \
  --input DATA_ROOT/UIEB/test90/input \
  --output-dir outputs/uieb \
  --checkpoint checkpoints/rac_uieb_test90.pth \
  --size 256
```

`--no-final-calibration` is a diagnostic flag and does not reproduce the reported RAC scores.

For C60/U45, use the UIEB checkpoint. The formal cross-dataset protocol internally evaluates at 256 x 256 and restores the single result to the input size before computing no-reference metrics.

## Evaluation

Paired evaluation:

```bash
python evaluation/evaluate_rac.py \
  --pred-dir outputs/lsui \
  --gt-dir DATA_ROOT/LSUI/test400/reference \
  --output work/lsui_rac \
  --size 256
```

No-reference evaluation:

```bash
python evaluation/evaluate_rac.py \
  --pred-dir outputs/c60 \
  --output work/c60_rac \
  --size 0
```

The evaluator writes `<output>.per_image.csv` and `<output>.summary.json`. Formal aggregate values are stored in `results/formal_results.json`.

## Per-image statistical evidence

Machine-readable per-image statistics are provided in `results/`:

- `results/lsui_rac_vs_ssuie_per_image.csv` (400 paired images);
- `results/uieb_rac_vs_bemmc_per_image.csv` (90 paired images);
- `results/ssuie_lsui_test400_per_image.csv` and
  `bemmc_uieb_test90_per_image.csv` (the comparator-side unified metric
  records used to rebuild the paired files);
- `results/rfb_same_checkpoint_test400_per_image.csv` (400 controlled
  pre-RFB/post-RFB responses);
- `results/statistical_evidence_summary.json` and `.csv` (mean gain, median,
  quartiles, win count, and percentile-bootstrap 95% confidence interval);
- `results/rac_uieb_test90_per_image.csv`, `rac_c60_per_image.csv`, and
  `rac_u45_per_image.csv` (complete RAC records).

`evaluation/build_statistical_evidence.py` fixes the bootstrap seed to
`20260725` and uses 20,000 paired resamples. Positive oriented gains always
favor RAC; for LPIPS the script therefore computes comparator minus RAC. The
RFB scan is a same-checkpoint functional diagnostic. Ground truth is used only
for retrospective measurement and fixed ROI scanning, never at inference.

```bash
python evaluation/build_statistical_evidence.py \
  --lsui-rac results/rac_lsui_test400_per_image.csv \
  --lsui-ssuie results/ssuie_lsui_test400_per_image.csv \
  --uieb-rac results/rac_uieb_test90_per_image.csv \
  --uieb-bemmc results/bemmc_uieb_test90_per_image.csv \
  --rfb-scan results/rfb_same_checkpoint_test400_per_image.csv \
  --c60-rac results/rac_c60_per_image.csv \
  --u45-rac results/rac_u45_per_image.csv \
  --output-dir work/statistical_evidence
```

## Reproduction boundaries

- Both formal models start from seed `20260627` and update the full network.
- The LSUI training-side monitor contains 600 images that also belong to the training partition; it is not a disjoint test set.
- The UIEB sampling list contains all 800 unique Train800 images, repeated to 1,919 entries by a fixed schedule. Its training-side monitor contains 204 unique training images, repeated to 380 entries.
- Official Test400 and Test90 are excluded from optimization and checkpoint selection.
- C60 and U45 use the same frozen UIEB-trained checkpoint without fine-tuning, test-time adaptation, augmentation, or metric-guided candidate selection.
- Every reported test image receives exactly one deterministic output.

Exact commands are provided in `TRAINING_COMMANDS.md`.

## Citation

If you use RAC in your research, please cite:

```bibtex
@inproceedings{cao2027rac,
  title={Enhance What You Can Trust: Risk-Aware Control for Reliable Underwater Image Enhancement},
  author={Cao, Yue and Mi, Baochao and Zhang, Liguo and Li, Sizhao and Zhang, Yu and Zhou, Wei and Chen, Zhenghao},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027},
  url={https://github.com/xiaomi6789/RAC}
}
```
