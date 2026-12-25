"""Image adapters for the shared interpret runtime."""
import numpy as np
import torch

from interpret import AttentionAttributionSite, SiteSpec, TensorBinding, reduce_locals
from interpret.layer_property import ConfigLayerAttributionProperty
from interpret.measurement import measure_path as measure_sites
from interpret.site_spec import OutputTokenSpec
from interpret.sites import CapturedTensors


class VisionAttentionSite(AttentionAttributionSite):
    """Bind unmasked CLIP vision self-attention without replacing its forward pass."""

    def __init__(self, name, layer):
        spec = SiteSpec(name, name, name, (
            TensorBinding("q", layer.q_proj),
            TensorBinding("k", layer.k_proj),
            TensorBinding("v", layer.v_proj),
            TensorBinding("out", layer.out_proj, side="input", selector=(0,), gradient=True),
        ))
        super().__init__(spec, module_input_key="v", module_output_key="out",
                         routing_key="weights", output_tokens=OutputTokenSpec())
        self.layer = layer

    def observe(self, captured):
        values = dict(captured.values)
        def heads(key):
            x = values[key]
            return x.reshape(*x.shape[:2], self.layer.num_heads, -1).transpose(1, 2)
        values["weights"] = ((heads("q") * self.layer.scale) @ heads("k").transpose(-1, -2)).softmax(-1)
        torch.testing.assert_close(values["weights"] @ heads("v"), heads("out"), atol=2e-4, rtol=2e-4)
        return super().observe(CapturedTensors(values, captured.gradients))


class ImageProperty:
    def __init__(self, layer, index):
        self.layer = layer
        self.name = f"layer_{index}"
        conv = isinstance(layer, torch.nn.Conv2d)
        if conv and layer.groups != layer.in_channels:
            raise ValueError("Expected a depthwise convolution")
        self._config = dict(name=self.name, layer_index=index,
                            operator_type="conv2d" if conv else "attention")

    def create_attribution_site(self):
        if isinstance(self.layer, torch.nn.Conv2d):
            return ConfigLayerAttributionProperty(layer_module=self.layer,
                                                  **self._config).create_attribution_site()
        return VisionAttentionSite(self.name, self.layer)


def measure_path(encoder, layers, path, intervals=10, *, metric="V_A"):
    """Reduce local measurements for [steps, batch, channels, height, width] to [batch, sites]."""
    if encoder.training or not layers:
        raise ValueError("Pass an evaluation-mode encoder and at least one layer")
    with torch.no_grad():
        clean = encoder(path[0]).detach()

    def displacement(features, count, samples):
        return (features.reshape(count, samples, -1) - clean).norm(dim=-1)

    scores = []
    for index, layer in enumerate(layers):
        prop = ImageProperty(layer, index)
        local, _ = measure_sites(
            encoder, path, [prop], objective=displacement, sample_ids=range(len(clean)),
            objective_name="embedding_displacement", n_steps=intervals,
            stream_batch_size=1, strategy="streaming_field",
        )
        values = reduce_locals(local[prop.name])["all"].metrics[metric]
        scores.append(values.detach().cpu().numpy())
    return np.stack(scores, axis=-1)
