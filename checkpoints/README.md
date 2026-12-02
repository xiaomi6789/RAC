# Checkpoints

The model weights are distributed through the repository's GitHub Releases
page. Download the required files and place them in this directory before
running the smoke test or inference scripts.

Required for headline results:

```text
rac_lsui_test400.pth
rac_uieb_test90.pth
rac_random_init_seed20260627.pth
```

Optional for independent-seed results:

```text
rac_lsui_seed2026112501.pth
rac_lsui_seed2026112502.pth
rac_uieb_seed20261030.pth
rac_uieb_seed20261031.pth
```

All released model files expose only `state_dict` and numeric architecture
arguments. They can be loaded with `torch.load(..., weights_only=True)`.
