"""Compute source profiles and endpoint text similarities from regenerated PNGs."""
import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor
from run import GEN, SOURCES
from attribution_vergence.path import measure_path

sys.path[:0] = [str(GEN), str(GEN / "sources_root")]
from adv_exp_excecute.scripts.vlm.vlm_adversarial_pipeline import (
    IMAGENETTE_CLASS_IDS, build_vlm_victim, refined_Label,
)


def images(folder, label, sample, device):
    stem = f"{label}_{refined_Label[label].replace(' ', '_')}_s{sample}"
    filenames = [folder / "clean" / f"{stem}_clean.png"]
    filenames.extend(folder / f"adversarial_step{i}" / f"{stem}_step{i}.png" for i in range(9))
    filenames.append(folder / "adversarial" / f"{stem}_adv.png")
    sequence = []
    for filename in filenames:
        with Image.open(filename) as img:
            sequence.append(to_tensor(img.convert("RGB")))
    return torch.stack(sequence).unsqueeze(1).to(device)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="One completed run.py generate directory")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--intervals", type=int, default=10)
    args = cli.parse_args()
    folder = args.folder.resolve()
    source = next(name for name in SOURCES if folder.name.startswith(name + "_"))
    if not (folder / "COMPLETE").exists():
        raise ValueError("The generation run has not completed")
    pairs = [(label, i) for label in IMAGENETTE_CLASS_IDS for i in range(10)]
    result = {}
    for name in [source] + [s for s in SOURCES if s != source]:
        task, _ = build_vlm_victim(name, args.device, "original_sim_min")
        wrapper = task.vlm
        if name == "convnext_large_d":
            layers = [module for key, module in wrapper.clip_model.visual.trunk.named_modules()
                      if key.endswith(".conv_dw")]
        else:
            layers = [block.self_attn for block in wrapper.model.vision_model.encoder.layers]
        if len(layers) != dict(zip(SOURCES, (12, 24, 36)))[name]:
            raise ValueError("Unexpected source architecture")
        encoder = ImageEncoder(task).eval()
        similarities, scores = [], []
        with torch.no_grad():
            text = wrapper.encode_text([refined_Label[k] for k in IMAGENETTE_CLASS_IDS])
        for label, sample in pairs:
            path = images(folder / "datasets", label, sample, args.device)
            if name == source:
                scores.append(measure_path(encoder, layers, path, args.intervals)[0])
            with torch.no_grad():
                features = encoder(path[-1])
                similarities.append(torch.cosine_similarity(features, text[IMAGENETTE_CLASS_IDS.index(label)][None]).item())
        if name == source:
            result["V"] = np.stack(scores)
        result[name] = np.array(similarities)
        del layers, encoder, task, wrapper, _
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("Nonfinite profile")
    np.savez_compressed(folder / f"profiles_{args.intervals}.npz", pairs=pairs, **result)


class ImageEncoder(torch.nn.Module):
    def __init__(self, task):
        super().__init__()
        self.task = task

    def forward(self, x):
        return self.task.forward(x)


if __name__ == "__main__":
    main()
