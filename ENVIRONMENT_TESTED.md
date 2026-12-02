# Tested Environment

The versions below were read from the environment in which the release archive
was validated; they are not inferred compatibility ranges.

- Operating system: Windows 11 (`10.0.26200`)
- Python: `3.12.7`
- NumPy: `1.26.4`
- OpenCV Python: `5.0.0.93`
- Pillow: `11.0.0`
- PyTorch: `2.7.1+cu126`
- Torchvision: `0.22.1+cu126`
- pytorch-msssim: `1.0.0`
- lpips: `0.1.4`
- scikit-image: `0.26.0`
- SciPy: `1.11.4`
- CUDA runtime reported by PyTorch: `12.6`
- cuDNN reported by PyTorch: `90701`
- Validation GPU: NVIDIA GeForce RTX 3080 Laptop GPU

The release smoke test was executed with CPU tensors after safe
`torch.load(..., weights_only=True, map_location="cpu")` deserialization.
The pinned CUDA wheel tags in `requirements_minimal.txt` record the tested
environment exactly; users choosing a CPU-only or another CUDA build should
select the corresponding official PyTorch wheels.
