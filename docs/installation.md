# Installation

For the standalone NumPy metric, run `python -m pip install .`. The optional extra `.[path]` adds PyTorch for image paths. For experiments, start at the repository root on Linux with Python 3.11 or 3.12, a CUDA GPU and a compatible PyTorch build.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python check_measurement.py
python check_generation.py
python check_dependencies.py
```

The first two checks run offline on small models. The generation check runs the optimization and writes eleven images for each of five injection positions, then reads them back for attribution. The dependency check imports the three generator families and lists missing weights. The small models are confined to checks.

## Pretrained weights for image generation

The transfer experiments start from the public checkpoints for pMF, SiT and RAE. Download the following files relative to `runtime/generation/`, preserving capitalization. The benchmark generates all image pairs locally.

| Source | Required files |
|---|---|
| [Pixel Mean Flow](https://huggingface.co/Lyy0725/pMF/blob/main/pMF-L-16.pt) | `sources_root/pixel_mean_flow/assets/pMF-L-16.pt` |
| [SiT](https://huggingface.co/nyu-visionx/SiT-collections/blob/main/SiT-L-2-256.pt) | `checkpoints/SiT/d/SiT-L-2-256.pt` |
| [RAE collection](https://huggingface.co/nyu-visionx/RAE-collections/tree/main) | `checkpoints/RAE/` followed by the path of each [decoder](https://huggingface.co/nyu-visionx/RAE-collections/blob/main/decoders/dinov2/wReg_base/ViTXL_n08/model.pt), [normalization statistic](https://huggingface.co/nyu-visionx/RAE-collections/blob/main/stats/dinov2/wReg_base/imagenet1k/stat.pt) and [generation model](https://huggingface.co/nyu-visionx/RAE-collections/blob/main/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt) in the collection. See the [configuration](../runtime/generation/configs/generator/RAE/DiTDHXL-DINOv2-B.yaml) for exact paths. |

The loaders also resolve `facebook/dinov2-with-registers-base`, `stabilityai/sd-vae-ft-mse`, OpenAI CLIP ViT-B/32 and ViT-L/14, and OpenCLIP `convnext_large_d` with `laion2b_s26b_b102k_augreg`. Allow model downloads or prepopulate the caches. Record exact checkpoint hashes and software versions when reporting results.

[Run the benchmarks](benchmarks.md) · [Back to the overview](../README.md)
