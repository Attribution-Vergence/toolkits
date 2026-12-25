"""Endpoint-inclusive path scheduling, shared by current and V2."""

from typing import Callable, List, Tuple
import numpy as np
import torch

SUPPORTED_RIEMANN_METHODS = ['riemann_left', 'riemann_right', 'riemann_middle', 'riemann_trapezoid']

def gauss_legendre_builders() -> Tuple[Callable[[int], List[float]], Callable[[int], List[float]]]:
    def step_sizes(n: int) -> List[float]:
        assert n > 0, "The number of steps has to be larger than zero"
        return (0.5 * np.polynomial.legendre.leggauss(n)[1]).tolist()

    def alphas(n: int) -> List[float]:
        assert n > 0, "The number of steps has to be larger than zero"
        return (0.5 * (1.0 + np.polynomial.legendre.leggauss(n)[0])).tolist()

    return step_sizes, alphas


def path_observation_alphas(n_steps: int, method: str) -> List[float]:
    """Return ``n_steps + 1`` ordered observations including both endpoints.

    Conductance/Vergence updates are finite transitions between adjacent module
    states, not independent quadrature samples. They must therefore observe the
    exact segment baseline (alpha 0) and input (alpha 1). For Gauss-Legendre we
    retain its interior-node concentration and add the two required endpoints;
    the other methods use an endpoint-inclusive linear partition because their
    left/right/midpoint-only grids cannot close a state transition path.

    A single-segment caller receives both endpoints. The complete-path
    scheduler concatenates adjacent refined segments after dropping each later
    segment's alpha-0 point, so a shared trajectory corner is observed once.
    """

    if int(n_steps) < 1:
        raise ValueError("n_steps must be at least 1 for an endpoint-to-endpoint path.")
    n_steps = int(n_steps)
    if method == "gausslegendre" and n_steps > 1:
        _, interior_alphas = gauss_legendre_builders()
        return [0.0, *interior_alphas(n_steps - 1), 1.0]
    if method != "gausslegendre" and method not in SUPPORTED_RIEMANN_METHODS:
        raise ValueError(f"Invalid integral approximation method name: {method}")
    return torch.linspace(0.0, 1.0, n_steps + 1).tolist()


def refine_piecewise_path(
    path_samples: torch.Tensor,
    *,
    n_steps: int,
    method: str,
) -> torch.Tensor:
    """Refine ``[P,B,...]`` path knots without duplicating shared endpoints."""

    if not torch.is_tensor(path_samples):
        raise TypeError("path_samples must be a torch.Tensor with shape [P,B,...].")
    if path_samples.ndim < 3:
        raise ValueError("path_samples must include path, sample, and feature axes.")
    if path_samples.shape[0] < 2:
        raise ValueError("path_samples must contain at least two path endpoints.")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1 per path segment.")

    # alpha=0 is represented once by the first path knot. Every segment
    # then contributes its remaining n_steps observations, including its
    # right endpoint. This makes the full path endpoint-inclusive while
    # removing duplicate evaluations at piecewise-linear corners.
    alphas = path_observation_alphas(n_steps, method)[1:]
    alpha_tensor = torch.tensor(
        alphas,
        device=path_samples.device,
        dtype=path_samples.dtype,
    )
    alpha_shape = (1, len(alphas), 1) + (1,) * (path_samples.ndim - 2)
    starts = path_samples[:-1].unsqueeze(1)
    deltas = (path_samples[1:] - path_samples[:-1]).unsqueeze(1)
    refined_segments = starts + deltas * alpha_tensor.view(alpha_shape)
    refined_segments = refined_segments.reshape(
        -1,
        path_samples.shape[1],
        *path_samples.shape[2:],
    )
    return torch.cat((path_samples[:1], refined_segments), dim=0)

