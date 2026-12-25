"""Offline integration test for the original generation loop and image writer."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import torch
from PIL import Image

GEN = Path(__file__).resolve().parent / "runtime/generation"
sys.path[:0] = [str(GEN), str(GEN / "sources_root")]
from mf_adv.cfg_mode import CFGMode
from mf_adv import generators
from adv_exp_excecute.scripts.vlm import vlm_adversarial_pipeline as pipeline
from measure_images import images as load_path
from attribution_vergence.path import measure_path


class SmallFlow:
    cfg_mode = CFGMode.INTERNAL

    def prepare_imagenet_label_context(self, labels):
        return {"labels": labels}

    def generate_initial_latents(self, batch_size, seed):
        return torch.rand(batch_size, 3, 16, 16, generator=torch.Generator().manual_seed(seed))

    def get_total_inference_step(self):
        return 50

    def sketch_step(self, x, t, num_step, guidance_context):
        return x * .99**num_step

    def one_step(self, x, t, context):
        return x * .99

    def decode(self, x):
        return x.clamp(0, 1)


class SmallEncoder:
    def forward(self, x):
        return x.mean(dim=(2, 3))

    def extract_language_feature(self, labels):
        return torch.tensor([[1., 0., 0.]] * len(labels))


def check():
    torch.manual_seed(0)
    layer = torch.nn.Conv2d(3, 3, 3, padding=1, groups=3)
    probe = torch.nn.Sequential(layer, torch.nn.Flatten()).eval()
    encoder = SmallEncoder()
    victim = pipeline.build_vlm_victim_descriptor(task=encoder, attack_type="original_sim_min")
    pipeline.build_generator = lambda config, device: SmallFlow()
    pipeline.build_vlm_victim = lambda *args: (encoder, victim)
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        outputs = []
        for index, t in enumerate([0., .2, .4, .6, .8]):
            recorder = pipeline.ExperimentRecorder(project_name="test", experiment_type="flow",
                experiment_id=str(index), log_root=temp, enable_source_backup=False, config={})
            result = pipeline.run_vlm_adversarial_attack(
                image_ids=[0], generator_config={}, attack_type="original_sim_min",
                num_samples_per_class=1, device="cpu", steps=10, step_size=.15,
                budget_all=.05, timestep_add_perturb=t, beta=.5, recorder=recorder, verbose=True)
            assert result[0]["success"], result
            dataset = Path(recorder.get_path("dataset"))
            paths = ["clean"] + [f"adversarial_step{i}" for i in range(9)] + ["adversarial"]
            images = []
            for path in paths:
                with Image.open(next((dataset / path).glob("*.png"))) as img:
                    images.append(img.tobytes())
            assert images[0] != images[-1]
            path = load_path(dataset, 0, 0, "cpu")
            assert path.shape == (11, 1, 3, 16, 16)
            values = measure_path(probe, [layer], path, intervals=10)
            assert values.shape == (1, 1) and 0 < abs(values.item()) < 10
            outputs.append(images[0])
        assert len(set(outputs)) == 1
    print("Offline smoke test passed: five injection positions, eleven images each.")


if __name__ == "__main__":
    check()
