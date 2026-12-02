# Exact Reference Training Commands

`DATA_ROOT` follows the canonical layout in `README.md`. Public images are not
included in this archive. All selection lists and schedules are included.

The random-initialization checkpoint used below is intentionally not distributed
with the public release. The public checkpoint assets target reproduction of the
reported test scores; the commands remain for protocol transparency.

## LSUI

```bash
python training/lsui/train_clean_randominit_val600_a14style.py \
  --train-names-list training/lsui/lsui_train3879_full_official_train_for_v2_val600_learning_20260627.txt \
  --eval-names-list training/lsui/lsui_internal_val600_val539_plus61_testlike_20260627.txt \
  --raw-dir DATA_ROOT/LSUI/train/input \
  --ref-dir DATA_ROOT/LSUI/train/reference \
  --init-checkpoint checkpoints/rac_random_init_seed20260627.pth \
  --seed 20260627 --out-dir runs/lsui --size 256 --resize-mode tensor \
  --epochs 120 --batch 4 --num-workers 2 --eval-num-workers 2 \
  --lr 1.2e-4 --weight-decay 1e-4 \
  --layerwise-lr-policy deepcore_v1 --layerwise-deepcore-scale 1.00 \
  --layerwise-bridge-scale 0.90 --layerwise-aux-scale 0.85 \
  --layerwise-stable-scale 0.40 --layerwise-default-scale 0.95 \
  --layerwise-stable-freeze-epochs 0 --init-anchor-policy none \
  --c20b-delta-guide-policy none --w-mse 9.0 --w-l1 1.0 --w-ssim 0.45 \
  --w-y-mse 1.2 --w-edge 0.03 --w-lpips 0.0 --w-fdl 0.0 \
  --grad-clip 0.9 --eval-every 5 --score-mode combo --ssim-impl msssim \
  --sample-weight-csv training/lsui/a14_style_val539_weights_source_attempt05_20260627.csv \
  --sample-weight-column weight --sample-weight-min 1.0 --sample-weight-max 5.2 \
  --weighted-epoch-mult 1.10 \
  --epoch-schedule-csv training/lsui/randominit_fulltrain3879_val600learn_v2_e120_schedule_20260627.csv \
  --progress-every 50 --save-eval-checkpoints --eval-no-export-images \
  --device cuda
```

## UIEB

```bash
python training/uieb/train_c20bstyle_student.py \
  --c20b-init checkpoints/rac_random_init_seed20260627.pth --random-init \
  --train-raw-dir DATA_ROOT/UIEB/train800/input \
  --train-ref-dir DATA_ROOT/UIEB/train800/reference \
  --train-list training/uieb/uieb105_train84_nav_successgap_balanced_1919_20260705.txt \
  --target-mode ref \
  --val-raw-dir DATA_ROOT/UIEB/train800/input \
  --val-ref-dir DATA_ROOT/UIEB/train800/reference \
  --val-list training/uieb/uieb105_103gate_select_preserve2_stable1_repair100_20260705.txt \
  --val-target-mode ref --out-dir runs/uieb --size 256 --resize --resample bicubic \
  --epochs 28 --batch-size 2 --eval-batch-size 4 \
  --lr 5e-5 --lr-schedule 9:3e-5,17:1e-5,25:5e-6 --weight-decay 1e-4 \
  --w-mse 0.70 --w-edge 0.05 --w-ssim 0.45 --w-lap 0.04 \
  --w-ms-l1 0.42 --w-luma 0.40 --w-chroma 0.06 \
  --select-metric psnr_ref --save-outputs-every 4 --save-checkpoints-every 4 \
  --seed 20260627 --device cuda --amp
```

The historical filenames encode internal experiment identifiers. They do not denote a reduced 84-image training set: the supplied UIEB training list contains all 800 unique Train800 images and 1,919 total entries.
