"""Check constant inputs and live path gradients on small models."""
import numpy as np
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel
from attribution_vergence import module_vergence, vergence
from attribution_vergence.path import measure_path


def main():
    torch.manual_seed(0)
    model = CLIPVisionModel(CLIPVisionConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, patch_size=4, image_size=16)).eval()
    class Vision(torch.nn.Module):
        def forward(self, x):
            return model(x).pooler_output
    x = torch.randn(3, 2, 3, 16, 16)
    conv = torch.nn.Conv2d(3, 3, 3, groups=3, padding=1)
    for encoder, layer in [(Vision().eval(), model.vision_model.encoder.layers[0].self_attn),
                           (torch.nn.Sequential(conv, torch.nn.Flatten()).eval(), conv)]:
        y = measure_path(encoder, [layer], x, intervals=2)
        assert y.shape == (2, 1) and np.isfinite(y).all() and np.any(y != 0)
        np.testing.assert_allclose(measure_path(encoder, [layer], x[:1].repeat(2,1,1,1,1), 2), 0)
    assert np.isnan(vergence([[1], [-1]]))
    np.testing.assert_allclose(module_vergence([[[[1], [-1]], [[1], [1]]]]), [1])
    print('Measurement checks passed.')


if __name__ == '__main__':
    main()
