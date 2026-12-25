"""Import the three image generators and encoders without loading pretrained weights."""
from measure_images import GEN, build_vlm_victim
from mf_adv import generators
from pmf import pixelMeanFlow
from models import SiT_models
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from stage1 import RAE
from stage2.models.DDT import DiTwDDTHead
from surrogate_models.openclip_loader import OpenCLIPWrapper
from surrogate_models.vlm_model_loader import load_clip_vlm
import open_clip
from run import WEIGHTS

assert "SiT-L/2" in SiT_models
assert ("convnext_large_d", "laion2b_s26b_b102k_augreg") in open_clip.list_pretrained()
print("Generator and encoder imports passed.")
for files in WEIGHTS.values():
    for path in files:
        print("Present" if (GEN / path).is_file() else "Missing", path)
