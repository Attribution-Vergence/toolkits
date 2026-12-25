from abc import abstractmethod
from functools import partial
from typing import Tuple

import torch
import torch.nn as nn


# ----------------------------
# 1. Dummy Score Network (replace with a trained model in practice)
# ----------------------------
class DummyScoreNet(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim + 1, 256),
            nn.ReLU(),
            nn.Linear(256, dim)
        )

    def forward(self, x, t):
        # t: scalar or [B], x: [B, dim]
        if t.dim() == 0:  # if t is a scalar
            t = t.expand(x.shape[0])  # expand to have same first dimension as x
        t_emb = t.view(-1, 1)  # time embedding, shape [B, 1]
        xt = torch.cat([x, t_emb], dim=-1)  # concatenate x and t, shape [B, dim+1]
        return self.net(xt)


# ----------------------------
# 2. VP-SDE coefficient functions
# ----------------------------
def get_vp_beta(t, beta_min=0.1, beta_max=20.0):
    """Linear schedule"""
    return beta_min + t * (beta_max - beta_min)


def get_vp_beta_tilde(t, beta_min=0.1, beta_max=20.0):
    """Alternative beta schedule"""
    return beta_min + 0.5 * (beta_max - beta_min) * torch.sin(t * torch.pi / 2)


# ----------------------------
# 3. Drift functions for probability flow ODE
# dx/dt = f(t) x - 0.5 * g(t)^2 * score(x, t)
# For VP-SDE: f(t) = -0.5 * beta(t), g(t) = sqrt(beta(t))
# So drift = -0.5 * beta(t) * (x + score(x, t))
# ----------------------------
def get_ode_drift(vpsde, x, t, score_fn):
    beta_t = vpsde(t)
    # Ensure beta_t has the correct shape for subsequent calculations
    if beta_t.dim() == 1 and beta_t.shape[0] == x.shape[0]:
        # beta_t has shape [B], needs to be expanded to [B, 1] to multiply with each feature dimension of x
        beta_t = beta_t.unsqueeze(-1)
    drift = -0.5 * beta_t * (x + score_fn(x, t))
    return drift


# ----------------------------
# 4. Different sampler implementations
# ----------------------------

def euler_step(v_pred_func, x, t0, dt):
    # t = t0.repeat(x.shape[0] if not )
    drift = v_pred_func(x, t0)
    x1 = x + drift * dt
    return x1


def heun_step(v_pred_func, x, t0, dt):
    # t = t0.repeat(x.shape[0])
    drift = v_pred_func(x, t0)

    # Prediction step (Euler)
    x_pred = x + drift * dt

    # Correction step: use drift at t+dt
    t_next = (t0 + dt) #.repeat(x.shape[0])

    drift_next = v_pred_func(x_pred, t_next)

    # Heun's formula: x_{n+1} = x_n + 0.5 * dt * (f_n + f_{n+1})
    x1 = x + 0.5 * dt * (drift + drift_next)
    return x1


def rk4_step(v_pred_func, x, t0, dt):
    # t = t0.repeat(x.shape[0])

    # RK4 stages
    k1 = v_pred_func(x, t0)

    t_mid1 = t0 + dt / 2
    x_mid1 = x + k1 * dt / 2
    k2 = v_pred_func(x_mid1, t_mid1)

    t_mid2 = t0 + dt / 2
    x_mid2 = x + k2 * dt / 2
    k3 = v_pred_func(x_mid2, t_mid2)

    t_next = t0 + dt
    x_next = x + k3 * dt
    k4 = v_pred_func(x_next, t_next)

    # Combine stages
    x1 = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return x1


def get_sampling_function(name):
    if name == 'euler':
        return euler_step

    if name == 'heun':
        return heun_step

    if name == 'rk4':
        return rk4_step

    raise NotImplementedError()


def integrate(v_pred_func, x, t0, t1,  num_steps=1000, device="cuda", solver="euler"):
    dt = (t1 - t0) / num_steps
    timesteps = torch.linspace(t0, t1, num_steps + 1, device=device)
    func = get_sampling_function(name=solver)
    for i in range(num_steps):
        x = func(v_pred_func, x, timesteps[i], dt)
    return x


# ----------------------------
# 6. Torch compiler optimization
# ----------------------------
def compile_score_model(score_model, mode='reduce-overhead', differentiate=True):
    """
    Compile score model using torch.compile for acceleration

    Args:
        score_model: The score network to compile
        mode: Compilation mode ('reduce-overhead', 'max-autotune', etc.)
        differentiate: Whether the compiled function should be differentiable

    Returns:
        Compiled score model
    """
    # Set torch compile options
    torch._dynamo.config.suppress_errors = True

    # Compile the model with specified settings
    compiled_model = torch.compile(score_model, mode=mode, fullgraph=False)

    # # Set differentiable attribute if needed
    # if not differentiate:
    #     # When not differentiable, we can use more aggressive optimizations
    #     compiled_model = torch.compile(score_model, mode=mode, fullgraph=False, dynamic=True)

    return compiled_model


from mf_adv.model_flow import GeneratorDescriptor
from mf_adv.cfg_mode import CFGMode


class ODESolverGeneratorDescriptor(GeneratorDescriptor):
    """
    Generator descriptor based on ODE solvers for diffusion models
    """

    def __init__(self, total_sampling_steps=100, ode_solver="euler"):
        self.total_sampling_steps = total_sampling_steps
        self.ode_solver = ode_solver

        # self.one_step = compile_score_model(self.one_step)
        # self.sketch_step = compile_score_model(self.sketch_step)
        self.dt = - 1.0 / total_sampling_steps # From 1 to 0

    @abstractmethod
    def get_ode_drift(self, x, t, context):
        pass

    def one_step(self, latents, cur_step, guidance_context) -> torch.Tensor:
        """
        Perform one step of ODE integration using the selected original sampler
        """

        return get_sampling_function(self.ode_solver)(partial(self.get_ode_drift, context=guidance_context), latents,
                                                      cur_step, self.dt)

    def sketch_step(self, latents, cur_t, num_step, guidance_context, differentiable=True, target_t = 0.0) -> torch.Tensor:
        """
        Perform a sketch step by jumping multiple steps at once using the selected sketch sampler
        """
        device = latents.device if not isinstance(latents, Tuple) else latents[0].device
        if not differentiable:
            with torch.no_grad():
                return integrate(partial(self.get_ode_drift, context=guidance_context), latents, cur_t, target_t, num_step,
                                 device, solver=self.ode_solver)
        return integrate(partial(self.get_ode_drift, context=guidance_context), latents, cur_t, target_t, num_step,
                         device, solver=self.ode_solver)

    def get_total_inference_step(self):
        return self.total_sampling_steps

    def get_velocity_field(self, latents: torch.Tensor, t: float, guidance_context: dict) -> torch.Tensor:
        """
        Get velocity field at given latents and time t.

        Args:
            latents: Current latents [B, C, H, W]
            t: Current timestep in [0, 1.0]
            guidance_context: Guidance context

        Returns:
            Velocity tensor same shape as latents
        """
        return self.get_ode_drift(latents, t, guidance_context)



# ----------------------------
# 8. Cross-validation test
# ----------------------------
if __name__ == "__main__":
    # Pairwise testing script to test the integrate function
    import torch
    import numpy as np
    from functools import partial
    
    # Fix random seeds to ensure reproducible results
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create test data
    dim = 64
    batch_size = 4
    x_init = torch.randn(batch_size, dim)
    t0, t1 = 1.0, 0.0  # integrate from t=1 to t=0
    num_steps = 20
    device = torch.device('cpu')
    
    print("Starting pairwise test for integrate function")
    print(f"Test parameters: dim={dim}, batch_size={batch_size}, num_steps={num_steps}")
    
    # Define test drift function
    def test_drift(x, t, context=None):
        # Simple linear drift function for testing
        return -0.5 * x
    
    # Test different ODE solvers
    solvers = ['euler', 'heun', 'rk4']
    results = {}
    
    for solver in solvers:
        print(f"\nTesting {solver} solver")
        
        # Reset initial values to ensure consistency
        torch.manual_seed(42)
        np.random.seed(42)
        x_test = torch.randn(batch_size, dim)
        
        # Perform integration
        result = integrate(partial(test_drift, context=None), x_test, t0, t1, num_steps, device, solver)
        results[solver] = result
        
        print(f"{solver} result shape: {result.shape}")
        print(f"{solver} result mean: {result.mean().item():.6f}")
        print(f"{solver} result std: {result.std().item():.6f}")
    
    # Compare differences between different solver results
    print("\nComparing differences between different solver results:")
    solvers_list = list(results.keys())
    for i in range(len(solvers_list)):
        for j in range(i + 1, len(solvers_list)):
            solver1, solver2 = solvers_list[i], solvers_list[j]
            diff = torch.abs(results[solver1] - results[solver2]).mean()
            max_diff = torch.abs(results[solver1] - results[solver2]).max()
            print(f"{solver1} vs {solver2} - Mean difference: {diff.item():.8f}, Max difference: {max_diff.item():.8f}")
    
    # Test the effect of different step counts
    print("\nTesting the effect of different step counts (using Euler solver):")
    step_counts = [10, 20, 50, 100]
    step_results = {}
    
    for steps in step_counts:
        torch.manual_seed(42)
        np.random.seed(42)
        x_test = torch.randn(batch_size, dim)
        
        result = integrate(partial(test_drift, context=None), x_test, t0, t1, steps, device,'euler')
        step_results[steps] = result
        
        print(f"Steps {steps}: Mean={result.mean().item():.6f}, Std={result.std().item():.6f}")
    
    # Compare differences between results with different step counts
    print("\nDifferences between results with different step counts:")
    steps_list = list(step_results.keys())
    for i in range(len(steps_list)):
        for j in range(i + 1, len(steps_list)):
            steps1, steps2 = steps_list[i], steps_list[j]
            diff = torch.abs(step_results[steps1] - step_results[steps2]).mean()
            print(f"{steps1} vs {steps2} - Mean difference: {diff.item():.8f}")
    
    print("\nPairwise test completed!")
