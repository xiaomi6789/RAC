# Checkpoints

The model weights are distributed through the repository's GitHub Releases
page. Download the required files and place them in this directory before
running the smoke test or inference scripts.

Required for headline results:

```text
rac_lsui_test400.pth
rac_uieb_test90.pth
```

Independent-seed trained models and the random-initialization checkpoint are
not distributed in this release. Their aggregate results remain available under
`results/seed_stability/`.

All released model files expose only `state_dict` and numeric architecture
arguments. They can be loaded with `torch.load(..., weights_only=True)`.
