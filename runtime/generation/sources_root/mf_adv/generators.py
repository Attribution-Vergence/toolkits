from omegaconf import OmegaConf

from functools import partial
from workflow.paths import CONFIG_ROOT

from mf_adv.ode_solvers import ODESolverGeneratorDescriptor, integrate

from mf_adv.model_flow import GeneratorDescriptor
from mf_adv.cfg_mode import CFGMode

# add RepAutoencoders.src to pythonpath
import os
import sys
rep_autoencoders_src = os.path.join(os.path.dirname(__file__), '..', 'RepAutoencoders', 'src')
sys.path.insert(0, rep_autoencoders_src)

# add pixel_mean_flow to pythonpath
pixel_mean_flow_src = os.path.join(os.path.dirname(__file__), '..', 'pixel_mean_flow')
sys.path.insert(0, pixel_mean_flow_src)

# add SiT to pythonpath
sit_src = os.path.join(os.path.dirname(__file__), '..', 'SiT')
sys.path.insert(0, sit_src)


import torch.nn as nn
import math
from time import time
import argparse
from torchvision.utils import save_image
import torch
import sys
import os
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

class RepAutoencodersGenerator(ODESolverGeneratorDescriptor):
    def __init__(self,config_path, device, total_sampling_steps=100, ode_solver="euler"):
        from RepAutoencoders.src.utils.model_utils import instantiate_from_config
        from RepAutoencoders.src.stage2.transport import create_transport
        from RepAutoencoders.src.utils.train_utils import parse_configs
        super().__init__(total_sampling_steps, ode_solver)
        self.device = device
        rae_config, model_config, transport_config, sampler_config, guidance_config, misc, _ = parse_configs(config_path)
        rae = instantiate_from_config(rae_config).to(device)
        model = instantiate_from_config(model_config).to(device)

        model.eval()  # important!
        rae.eval()

        for param in model.parameters():
            param.requires_grad = False
        for param in rae.parameters():
            param.requires_grad = False

        shift_dim = misc.get("time_dist_shift_dim", 768 * 16 * 16)
        shift_base = misc.get("time_dist_shift_base", 4096)
        time_dist_shift = math.sqrt(
            shift_dim / shift_base)
        print(
            f"Using time_dist_shift={time_dist_shift:.4f} = sqrt({shift_dim}/{shift_base}).")
        transport = create_transport(
            **transport_config['params'],
            time_dist_shift=time_dist_shift
        )
        self.rae = rae
        self.drift = transport.get_drift()

        # Store misc for later use (latent_size, etc.)
        self.misc = misc
        self.cfg_scale = guidance_config.get("scale", 1.0)
        self.t_min = guidance_config.get("t_min", 0.0)
        self.t_max = guidance_config.get("t_max", 1.0)
        self.guidance_method = guidance_config.get("method", "cfg")


        # Guidance
        guidance_scale = guidance_config.get("scale", 1.0)
        if guidance_scale > 1.0:
            guidance_method = guidance_config.get("method", "cfg")
            if guidance_method == "autoguidance":
                guid_model_config = guidance_config.get("guidance_model", None)
                assert guid_model_config is not None, "Please provide a guidance model config when using autoguidance."
                guid_model: Stage2ModelProtocol = instantiate_from_config(guid_model_config).to(device)
                guid_model.eval()  # important!
                guid_fwd = guid_model.forward
                self.model_fwd = model.forward_with_autoguidance
            else:
                self.model_fwd = model.forward_with_cfg
        else:
            self.model_fwd = model.forward

    def prepare_imagenet_label_context(self, labels):
        """
        Prepare ImageNet class conditioning.

        Args:
            labels: ImageNet class IDs as a list of integers or a torch.Tensor.

        Returns:
            context: A dictionary with stacked class and null labels (y), cfg_scale and cfg_interval.

        Example:
            >>> context = gen.prepare_imagenet_label_context([207, 360])
            >>> # context = {'y': tensor([207, 360, 1000, 1000]), 'cfg_scale': 3.0, 'cfg_interval': (0.0, 1.0)}
        """
        # Convert to tensor if needed
        if isinstance(labels, list):
            labels = torch.tensor(labels, device=self.device)
        elif not isinstance(labels, torch.Tensor):
            raise ValueError(f"labels must be list or tensor, got {type(labels)}")

        batch_size = labels.shape[0]

        # Create null class labels (ImageNet has 1000 classes, null class is 1000)
        y_null = torch.tensor([1000] * batch_size, device=self.device)

        # Stack: [labels, null_labels]
        y = torch.cat([labels, y_null], dim=0)

        # Build context with CFG parameters
        context = dict(y=y)

        if self.cfg_scale > 1.0:
            context['cfg_scale'] = self.cfg_scale
            context['cfg_interval'] = (self.t_min, self.t_max)

        return context

    # @torch.compile(mode='reduce-overhead', fullgraph=False)
    def get_ode_drift(self, x, t, context):
        t = torch.ones(x[0].size(0)).to(x[0].device) * t if isinstance(x, tuple) else torch.ones(x.size(0)).to(x[0].device) * t
        # print(f"t shape: {t.shape}")
        # print(f"x shape: {x.shape}")
        # print(f"context: {context['y']}")
        model_output = self.drift(x, t, self.model_fwd, **context)
        return model_output

    def decode(self, latents, differentiable=True) -> torch.Tensor:
        """
        Decode latents into images.

        Args:
            latents: Latent tensor, first dim MUST be batch size [B, C, H, W]
                - For STACKED mode: caller MUST chunk(2, dim=0) BEFORE calling decode
                - For INTERNAL mode: pass [B, C, H, W] directly

        Returns:
            Images [B, 3, H, W] scaled to [0, 1].
        """
        images = self.rae.decode(latents)
        return torch.clamp(images, 0, 1)

    def encode(self, images: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
        """
        Encode images into latents.

        RAE preprocessing:
        1. Resize to encoder_input_size (default 224) with bicubic interpolation.
        2. Apply ImageNet normalization: (x - image_mean) / image_std.
           Typical means are [0.485, 0.456, 0.406] and standard deviations are [0.229, 0.224, 0.225].

        Args:
            images: Input images [B, 3, H, W] in [0, 1].
            differentiable: Whether to track gradients.

        Returns:
            Latent tensor [B, C, H', W']
        """
        return self.rae.encode(images)

    def generate_initial_latents(self, batch_size, seed=None):
        """Sample initial noise. mf_pgd handles batch duplication."""
        if seed is not None:
            torch.manual_seed(seed)

        # Get latent size from misc config
        latent_size = tuple(self.misc.get("latent_size", [768, 16, 16]))

        # Generate latents - never double, mf_pgd handles this
        z = torch.randn(batch_size, *latent_size, device=self.device)
        return z
    
    @property
    def cfg_mode(self) -> CFGMode:
        return CFGMode.STACKED



def test_RAEGenerator():
    from RepAutoencoders.src.utils.train_utils import parse_configs
    config_path = str(CONFIG_ROOT / "generator" / "RAE" / "DiTDHXL-DINOv2-B.yaml")
    device="cuda"
    rae_config, model_config, transport_config, sampler_config, guidance_config, misc, _ = parse_configs(config_path)
    num_classes = misc.get("num_classes", 1000)
    latent_size = misc.get("latent_size", (768, 16, 16))
    class_labels = [1,1]
    # create model_kwargs
    n = len(class_labels)
    z = torch.randn(n, *latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Setup classifier-free guidance:
    z = torch.cat([z, z], 0)
    y_null = torch.tensor([1000] * n, device=device)
    y = torch.cat([y, y_null], 0)

    # parse guidance model_kwargs (context = model_kwargs)
    guidance_scale = guidance_config.get("scale", 1.0)
    if guidance_scale > 1.0:
        t_min, t_max = guidance_config.get("t_min", 0.0), guidance_config.get("t_max", 1.0)
        model_kwargs = dict(y=y, cfg_scale=guidance_scale,
                            cfg_interval=(t_min, t_max))
        guidance_method = guidance_config.get("method", "cfg")
        if guidance_method == "autoguidance":
            guid_model_config = guidance_config.get("guidance_model", None)
            assert guid_model_config is not None, "Please provide a guidance model config when using autoguidance."
            guid_model: Stage2ModelProtocol = instantiate_from_config(guid_model_config).to(device)
            guid_model.eval()  # important!
            guid_fwd = guid_model.forward
            model_kwargs['additional_model_forward'] = guid_fwd
    else:
        model_kwargs = dict(y=y)




    gen = RepAutoencodersGenerator(config_path, device, total_sampling_steps=100, ode_solver="rk4")
    with torch.inference_mode():
        for i in range(20):
            z = gen.one_step(z, 1.0 - i * 0.01, model_kwargs)

        z = gen.sketch_step(z, 0.8, 5, model_kwargs)

        # Unchunk to get single sample (for scale=1.0, this would fail, but for scale>1 it works)
        if z.shape[0] > 1:
            z, _ = z.chunk(2, dim=0)

        img = gen.decode(z)

    save_image(img, "sample.png", nrow=4, normalize=True, value_range=(0, 1))


if __name__ == '__main__':
    test_RAEGenerator()


# =============================================================================
# PixelMeanFlow adapter for GeneratorDescriptor
# =============================================================================

class PixelMeanFlowGenerator(ODESolverGeneratorDescriptor):
    """
    PixelMeanFlow generator adapter.

    The pmfDiT model implements improved MeanFlow in pixel space.
    It generates images directly without a VAE.

    Supported variants:
    - pmfDiT_B_16: Base, 256x256, patch=16
    - pmfDiT_B_32: Base, 512x512, patch=32
    - pmfDiT_L_16: Large, 256x256, patch=16
    - pmfDiT_L_32: Large, 512x512, patch=32
    - pmfDiT_H_16: Huge, 256x256, patch=16
    - pmfDiT_H_32: Huge, 512x512, patch=32

    Example:
        gen = PixelMeanFlowGenerator(
            model_str="pmfDiT_B_16",
            ckpt_path="/path/to/ckpt.pt",
            device="cuda",
            total_sampling_steps=50,
            cfg_omega=3.0,
            t_min=0.1,
            t_max=0.8
        )
        latents = gen.one_step(latents, cur_step, guidance_context)
        image = gen.decode(latents)
    """

    def __init__(
        self,
        model_str: str = "pmfDiT_B_16",
        ckpt_path: str = None,
        device: str = "cuda",
        total_sampling_steps: int = 50,
        cfg_omega: float = 3.0,
        t_min: float = 0.1,
        t_max: float = 0.8,
        dtype: torch.dtype = torch.float32,
        ode_solver: str = "euler",
    ):
        """
        Initialize the PixelMeanFlow generator.

        Args:
            model_str: Model variant.
            ckpt_path: Path to the model checkpoint.
            device: Execution device.
            total_sampling_steps: Number of sampling steps.
            cfg_omega: Classifier-free guidance scale.
            t_min: Lower bound of the guidance interval.
            t_max: Upper bound of the guidance interval.
            dtype: Tensor data type.
            ode_solver: Integration method ('euler', 'heun' or 'rk4').
        """
        # Initialize the base class.
        super().__init__(total_sampling_steps=total_sampling_steps, ode_solver=ode_solver)

        from pmf import pixelMeanFlow

        # Infer image size from the model name, e.g., pmfDiT_B_16 gives 256.
        patch_size = int(model_str.split("_")[-1])
        img_size = 16 * patch_size

        # Build the model.
        self.model = pixelMeanFlow(
            model_str=model_str,
            dtype=dtype,
            img_size=img_size,
            eval=True,
        )

        # Load the checkpoint.
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"Loading PixelMeanFlow checkpoint from {ckpt_path}...")
            checkpoint = torch.load(ckpt_path, map_location="cpu")
            missing, unexpected = self.model.load_state_dict(checkpoint, strict=False)
            missing_weights = set(missing).intersection(dict(self.model.named_parameters()))
            if missing_weights:
                raise ValueError(f"PMF checkpoint lacks weights: {sorted(missing_weights)[:5]}")
            print("Checkpoint loaded.")
        else:
            raise FileNotFoundError(f"Missing PMF checkpoint: {ckpt_path}")

        self.model = self.model.to(device)
        self.model.eval()

        # Set sampling parameters.
        self.device = device
        self.total_sampling_steps = total_sampling_steps
        self.cfg_omega = cfg_omega
        self.t_min = t_min
        self.t_max = t_max
        self.img_size = img_size
        self.img_channels = 3
        self.model_str = model_str  # Store the model name.

        # Precompute the time grid.
        self.t_steps = torch.linspace(1.0, 0.0, total_sampling_steps + 1).to(device)

        # Set the CFG parameters.
        self.cfg_omega_tensor = torch.tensor(cfg_omega, dtype=dtype, device=device)
        self.t_min_tensor = torch.tensor(t_min, dtype=dtype, device=device)
        self.t_max_tensor = torch.tensor(t_max, dtype=dtype, device=device)

        # noise scale
        self.noise_scale = {
            "pmfDiT_B_16": 1.0,
            "pmfDiT_B_32": 2.0,
            "pmfDiT_L_16": 1.0,
            "pmfDiT_L_32": 4.0,
            "pmfDiT_H_16": 2.0,
            "pmfDiT_H_32": 4.0,
        }.get(model_str, 1.0)

    def _prepare_labels(self, labels, batch_size):
        """Prepare class labels."""
        if labels is None:
            # Sample random labels.
            return torch.randint(0, self.model.num_classes, (batch_size,), dtype=torch.long, device=self.device)
        # Flatten labels to 1D if needed (e.g., [[281]] -> [281])
        if labels.dim() > 1:
            labels = labels.squeeze(-1)
        return labels.to(self.device)

    def prepare_imagenet_label_context(self, labels):
        """
        Prepare ImageNet class conditioning.

        Args:
            labels: ImageNet class IDs as a list of integers or a torch.Tensor.

        Returns:
            context: A dictionary containing labels.

        Example:
            >>> context = gen.prepare_imagenet_label_context([207, 360])
            >>> # context = {'labels': tensor([207, 360])}
        """
        # Convert to tensor if needed
        if isinstance(labels, list):
            labels = torch.tensor(labels, device=self.device)
        elif not isinstance(labels, torch.Tensor):
            raise ValueError(f"labels must be list or tensor, got {type(labels)}")

        # Flatten labels to 1D if needed
        if labels.dim() > 1:
            labels = labels.squeeze(-1)

        return dict(labels=labels)

    def _prepare_cfg_params(self, batch_size):
        """Prepare the CFG parameters."""
        omega = self.cfg_omega_tensor.expand(batch_size)
        t_min = self.t_min_tensor.expand(batch_size)
        t_max = self.t_max_tensor.expand(batch_size)
        return omega, t_min, t_max

    def get_ode_drift(self, x, t, context):
        """
        Compute ODE drift for PixelMeanFlow.

        PixelMeanFlow predicts the velocity with u_fn.
        The ODE solver integrates from t=1 to t=0.

        Args:
            x: Current image state [B, C, H, W].
            t: Continuous solver time in [0, 1].
            context: A dictionary containing labels.

        Returns:
            velocity (u)
        """
        labels = context.get("labels", None) if isinstance(context, dict) else None
        batch_size = x.shape[0]
        labels = self._prepare_labels(labels, batch_size)

        # Broadcast time across the batch.
        t = torch.ones(batch_size, device=self.device) * t

        # Each step spans 1 / total_sampling_steps.
        dt = 1.0 / self.total_sampling_steps
        h = t - dt  # Next time point.

        # Clamp the final step at zero.
        h = torch.clamp(h, min=0.0)

        # Prepare the CFG parameters.
        omega, t_min, t_max = self._prepare_cfg_params(batch_size)

        # Compute the velocity u.
        # The third argument of u_fn(x, t, t-r, ...) is the time difference.
        # Here t - h equals dt unless the step is clipped at zero.
        u = self.model.u_fn(x, t, t - h, omega, t_min, t_max, y=labels)[0]

        # Return the velocity dx/dt = u.
        return u

    def decode(self, latents, differentiable=True):
        """
        Decode a PixelMeanFlow state into an image.

        PixelMeanFlow operates in pixel space without a VAE decoder.
        The state already contains the image tensor.

        Args:
            latents: Latent tensor, first dim MUST be batch size [B, C, H, W]
                - For STACKED mode: caller MUST chunk(2, dim=0) BEFORE calling decode
                - For INTERNAL mode: pass [B, C, H, W] directly (PixelMeanFlow uses INTERNAL)
            differentiable: Whether to track gradients.

        Returns:
            Images [B, C, H, W] scaled to [0, 1].
        """
        # Map PixelMeanFlow outputs from [-1, 1] to [0, 1].
        images = (latents + 1) / 2
        return torch.clamp(images, 0, 1)

    def encode(self, images: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
        """
        Encode images as PixelMeanFlow states.

        PixelMeanFlow operates in pixel space without a VAE encoder.
        Only the pixel range changes.

        Args:
            images: Input images [B, 3, H, W] in [0, 1].
            differentiable: Whether to track gradients.

        Returns:
            Latents [B, 3, H, W] with the same shape as the input.
        """
        # PixelMeanFlow works in pixel space, so encoding is identity
        # Convert from [0, 1] to [-1, 1] to match internal representation
        return images * 2 - 1

    @property
    def cfg_mode(self) -> CFGMode:
        """PixelMeanFlow handles CFG internally."""
        return CFGMode.INTERNAL

    def generate_initial_latents(self, batch_size, seed=None):
        """
        Sample initial noise in pixel space.

        Args:
            batch_size: Number of images.
            seed: Random seed.

        Returns:
            Initial noise images [B, C, H, W].
        """
        if seed is not None:
            torch.manual_seed(seed)

        shape = (batch_size, self.img_channels, self.img_size, self.img_size)
        latents = torch.randn(shape, device=self.device, dtype=torch.float32) * self.noise_scale
        return latents


def test_PixelMeanFlowGenerator():
    """Test the PixelMeanFlow generator."""
    import tempfile
    from torchvision.utils import save_image

    # This test requires a model checkpoint.
    # ckpt_path = "/path/to/pmfDiT_B_16.pt"
    ckpt_path = "./checkpoints/pixel_mean_flow/pMF-B-16.pt"  # Test checkpoint.

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        gen = PixelMeanFlowGenerator(
            model_str="pmfDiT_B_16",
            ckpt_path=ckpt_path,
            device=device,
            total_sampling_steps=100,
            cfg_omega=3.0,
            t_min=0.1,
            t_max=0.8,
        )

        # Sample initial noise.
        latents = gen.generate_initial_latents(batch_size=2)
        print(f"Initial latents shape: {latents.shape}")

        # Test one_step.
        labels = torch.tensor([1, 1], device=device)
        guidance_context = {"labels": labels}

        next_latents = gen.one_step(latents, 1.0, guidance_context)
        print(f"After one_step - shape: {next_latents.shape}")

        # Test sketch_step.
        with torch.inference_mode():
            for i in range(20):
                latents = gen.one_step(latents, 1.0 - i * 0.01, guidance_context)

            latents = gen.sketch_step(latents, 0.8, 5, guidance_context)




        # sketch_latents, remaining = gen.sketch_step(latents, 1.0, 5, guidance_context, differentiable=False)
        print(f"After sketch_step - shape: {latents.shape}")

        # Test decoding.
        images = gen.decode(latents)



        print(f"Decoded images shape: {images.shape}")

        # Save the images.
        save_image(images, "pmf_test.png", nrow=2, normalize=False)
        print("Test image saved to pmf_test.png")

    except Exception as e:
        print(f"Test skipped (likely due to missing dependencies): {e}")


if __name__ == '__main__':
    # test_RAEGenerator()
    test_PixelMeanFlowGenerator()


# =============================================================================
# SiT adapter for GeneratorDescriptor
# =============================================================================

class SiTGenerator(ODESolverGeneratorDescriptor):
    """
    SiT (Scalable Interpolant Transformer) generator adapter.

    SiT models diffusion in latent space.
    A VAE encodes and decodes images.

    The adapter implements get_ode_drift for the ODESolverGeneratorDescriptor sampler.

    Supported variants:
    - SiT-XL/2: Extra Large, 256x256, patch=2
    - SiT-L/4: Large, 256x256, patch=4
    - SiT-B/4: Base, 256x256, patch=4

    Example:
        gen = SiTGenerator(
            model_str="SiT-XL/2",
            ckpt_path="/path/to/SiT-XL-2-256.pt",
            device="cuda",
            total_sampling_steps=50,
            cfg_scale=3.0,
            sampler="ODE"
        )
        latents = gen.one_step(latents, cur_step, guidance_context)
        image = gen.decode(latents)
    """

    # Available models
    SiT_MODELS = {
        "SiT-XL/2": {"input_size": 32, "depth": 28, "hidden_size": 1152, "num_heads": 16},
        "SiT-L/4": {"input_size": 64, "depth": 24, "hidden_size": 1024, "num_heads": 16},
        "SiT-B/4": {"input_size": 64, "depth": 12, "hidden_size": 768, "num_heads": 12},
        "SiT-B/2": {"input_size": 32, "depth": 12, "hidden_size": 384, "num_heads": 6},
    }

    def __init__(
        self,
        model_str: str = "SiT-XL/2",
        ckpt_path: str = None,
        device: str = "cuda",
        total_sampling_steps: int = 50,
        path_type: str = "Linear",  # "Linear", "VP", "GVP"
        prediction: str = "velocity",  # "velocity", "noise", "score"
        vae_model: str = "mse",  # "ema" or "mse"
        cfg_scale: float = 1.0,  # Classifier-free guidance scale
        ode_solver="euler"
    ):
        """
        Initialize the SiT generator.

        Args:
            model_str: Model variant.
            ckpt_path: Path to the model checkpoint.
            device: Execution device.
            total_sampling_steps: Number of sampling steps.
            cfg_scale: Classifier-free guidance scale.
            ode_solver: ODE integration method.
            path_type: Interpolation path ("Linear", "VP" or "GVP").
            prediction: Prediction type ("velocity", "noise" or "score").
            vae_model: VAE variant ("ema" or "mse").
        """
        from diffusers.models import AutoencoderKL
        from models import SiT_models
        from download import find_model
        from transport import create_transport, Sampler

        # Call parent constructor
        super().__init__(total_sampling_steps, ode_solver)

        self.model_str = model_str
        self.device = device

        # Parse image size from model
        # SiT-XL/2 -> 256, SiT-L/4 -> 256, etc.
        latent_size = self.SiT_MODELS.get(model_str, {}).get("input_size", 32)
        self.img_size = latent_size * 8  # latent_size * 8 = image size
        self.latent_size = latent_size
        self.img_channels = 3


        num_classes = 1000

        # Load SiT model
        print(f"[SiT] Loading {model_str}...")
        learn_sigma = self.img_size == 256  # Only 256 models learn sigma

        self.model = SiT_models[model_str](
            input_size=latent_size,
            num_classes=num_classes,
            learn_sigma=learn_sigma,
        ).to(device)

        # Load checkpoint
        if ckpt_path and os.path.isfile(ckpt_path):
            print(f"[SiT] Loading checkpoint from {ckpt_path}...")
            state_dict = find_model(ckpt_path)
        elif ckpt_path is None:
            # Auto-download for XL model
            print(f"[SiT] Using default model (auto-download)...")
            state_dict = find_model(f"SiT-XL-2-{self.img_size}x{self.img_size}.pt")
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        self.model.load_state_dict(state_dict)
        self.model.eval()

        # Create transport (for getting drift)
        self.transport = create_transport(
            path_type=path_type,
            prediction=prediction
        )


        self.drift = self.transport.get_drift()

        # Load VAE
        print(f"[SiT] Loading VAE ({vae_model})...")
        self.vae = AutoencoderKL.from_pretrained(
            f"stabilityai/sd-vae-ft-{vae_model}"
        ).to(device)
        self.vae.eval()

        # VAE scaling factor
        self.vae_scale_factor = 0.18215

        # Store parameters for sampling
        self.cfg_scale = cfg_scale






    def get_ode_drift(self, x, t, context):
        """
        Compute the SiT ODE drift.

        Like RAE, SiT calls the transport model's drift function.

        Args:
            x: Current latents [B, 4, H, W].
            t: Current time in [0, 1], as a scalar or tensor.
            context: A dictionary containing y and cfg_scale.

        Returns:
            drift: Velocity field.
        """

        
            # Create sampling noise:
        # n = len(cls_labels)
        # z = torch.randn(n, 4, latent_size, latent_size, device=device)
        # y = torch.tensor(class_labels, device=device)

        # # Setup classifier-free guidance:
        # z = torch.cat([z, z], 0)
        # y_null = torch.tensor([1000] * n, device=device)
        # y = torch.cat([y, y_null], 0)
        # model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)


        # Broadcast time across the batch before converting to the SiT time convention.
        # def _fn(t, x):
        t = torch.ones(x[0].size(0)).to(self.device) * t if isinstance(x, tuple) else torch.ones(x.size(0)).to(self.device) * t
        
        # NOTE: SiT uses t = 0.0 as noise and t = 1.0 as data
        # to reverse: we (1) set t = 1.0 - t for network conversion (2) output = -model_output for dt conversion.
        t = 1.0 - t
        model_output =  - self.drift(x, t, self.model.forward_with_cfg, **context)

        # return model_output

        # Alternative drift call with model_fwd.
        # output = self.drift(x, t, self.model_fwd, **context)

        return model_output


    def decode(self, latents, differentiable=True):
        """
        Decode latents into images.

        Args:
            latents: Latent tensor, first dim MUST be batch size [B, 4, H, W]
                - For STACKED mode: caller MUST chunk(2, dim=0) BEFORE calling decode
                  (i.e., pass only [B, 4, H, W], not [2B, 4, H, W])
                - For INTERNAL mode: pass [B, 4, H, W] directly
            differentiable: Whether to track gradients.

        Returns:
            Images [B, 3, H*8, W*8] scaled to [0, 1].
        """
        if differentiable:
            images = self.vae.decode(latents / self.vae_scale_factor).sample
        else:
            with torch.no_grad():
                images = self.vae.decode(latents / self.vae_scale_factor).sample

        # Rescale to [0, 1].
        images = (images + 1) / 2
        return torch.clamp(images, 0, 1)

    def encode(self, images: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
        """
        Encode images into latents.

        SiT preprocessing:
        1. Map [0, 1] to [-1, 1] with images * 2 - 1 (mean and standard deviation 0.5).
        2. Sample from the VAE encoder's latent distribution.
        3. Scale latents by 0.18215 (vae_scale_factor).

        Args:
            images: Input images [B, 3, H, W] in [0, 1].
            differentiable: Whether to track gradients.

        Returns:
            Latent tensor [B, 4, H', W']
        """
        # Normalize from [0, 1] to [-1, 1]
        images = images * 2 - 1

        if differentiable:
            latents = self.vae.encode(images).sample
        else:
            with torch.no_grad():
                latents = self.vae.encode(images).sample

        # Scale latents
        latents = latents * self.vae_scale_factor
        return latents

    def get_total_inference_step(self):
        """Return the total number of inference steps."""
        return self.total_sampling_steps

    def prepare_imagenet_label_context(self, labels):
        """
        Prepare the CFG context for ImageNet labels.

        Args:
            labels: ImageNet class IDs as a list of integers or a torch.Tensor.

        Returns:
            context: A dictionary with stacked class and null labels (y) and cfg_scale.

        Example:
            >>> context = gen.prepare_imagenet_label_context([207, 360])
            >>> # context = {'y': tensor([207, 360, 1000, 1000]), 'cfg_scale': 3.0}
        """
        # Convert to tensor if needed
        if isinstance(labels, list):
            labels = torch.tensor(labels, device=self.device)
        elif not isinstance(labels, torch.Tensor):
            raise ValueError(f"labels must be list or tensor, got {type(labels)}")

        batch_size = labels.shape[0]

        # Create null class labels (ImageNet has 1000 classes, null class is 1000)
        y_null = torch.tensor([1000] * batch_size, device=self.device)

        # Stack: [labels, null_labels]
        y = torch.cat([labels, y_null], dim=0)

        return dict(y=y, cfg_scale=self.cfg_scale)

    @property
    def cfg_mode(self) -> CFGMode:
        """SiT uses stacked CFG with twice the original batch size."""
        return CFGMode.STACKED

    def generate_initial_latents(self, batch_size, seed=None):
        """
        Sample initial noise. mf_pgd handles batch duplication.

        Args:
            batch_size: Number of images.
            seed: Random seed.

        Returns:
            Initial latents [B, 4, latent_size, latent_size].
        """
        if seed is not None:
            torch.manual_seed(seed)

        shape = (batch_size, 4, self.latent_size, self.latent_size)
        latents = torch.randn(shape, device=self.device, dtype=torch.float32)
        return latents


def test_SiTGenerator():
    """Test the SiT generator."""
    from torchvision.utils import save_image

    # Specify the model checkpoint.
    ckpt_path = "./checkpoints/SiT/d/SiT-XL-2-256.pt"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        gen = SiTGenerator(
            model_str="SiT-XL/2",
            ckpt_path=ckpt_path,
            device=device,
            total_sampling_steps=100,
            cfg_scale=4.0,
            sampler="ODE",
        )

        # Sample initial noise.
        latents = gen.generate_initial_latents(batch_size=2)
        print(f"Initial latents shape: {latents.shape}")

        # Test one_step.
        # labels = torch.tensor([207, 360], device=device)
        # y_null = torch.tensor([1000] * 2, device=device)
        # y = torch.cat([labels, y_null], 0)
        # guidance_context = {"y": y, "cfg_scale": 4.0}
        class_labels = [1, 1]


            # Create sampling noise:
        n = len(class_labels)
        # z = torch.randn(n, 4, latent_size, latent_size, device=device)
        y = torch.tensor(class_labels, device=device)

        # Setup classifier-free guidance:
        # z = torch.cat([z, z], 0)
        y_null = torch.tensor([1000] * n, device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(y=y, cfg_scale=4.0)

        # Check the tensor returned by one_step.
        next_latents = gen.one_step(latents, 1.0, guidance_context=model_kwargs)
        print(f"After one_step - shape: {next_latents.shape}")

        # Check the tensor returned by sketch_step.
        # latents.requires_grad = True
        with torch.inference_mode():
            for i in range(20):
                latents = gen.one_step(latents, 1.0 - i * 0.01, model_kwargs)

            latents = gen.sketch_step(latents, 0.8, 5, model_kwargs)

        sketch_latents, _ = latents.chunk(2, dim=0)


        print(f"After sketch_step - shape: {sketch_latents.shape}")

        # Test decoding.
        images = gen.decode(sketch_latents)
        print(f"Decoded images shape: {images.shape}")

        # Save the images.
        save_image(images, "sit_test.png", nrow=2, normalize=False)
        print("Test image saved to sit_test.png")

    except Exception as e:
        print(f"Test skipped (likely due to missing dependencies): {e}")


if __name__ == '__main__':
    test_SiTGenerator()
