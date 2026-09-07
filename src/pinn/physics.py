"""Mathematical physics and analytical solutions for the 1D Heat Equation."""
from __future__ import annotations

import math
from typing import Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from src.pinn.config import PhysicsConfig


def analytical_solution(
    x: Union[np.ndarray, torch.Tensor],
    t: Union[np.ndarray, torch.Tensor],
    alpha: float = 0.4
) -> Union[np.ndarray, torch.Tensor]:
    """Calculate the exact analytical solution of the 1D transient heat equation.

    PDE: ∂u/∂t = α ∂²u/∂x²
    Domain: x ∈ [0, 1], t ∈ [0, 1]
    IC: u(x, 0) = sin(πx)
    BC: u(0, t) = u(1, t) = 0

    Exact solution:
        u(x, t) = sin(πx) * exp(-α * π² * t)

    Parameters
    ----------
    x : np.ndarray or torch.Tensor
        Spatial coordinates.
    t : np.ndarray or torch.Tensor
        Temporal coordinates.
    alpha : float
        Thermal diffusivity coefficient (default: 0.4).

    Returns
    -------
    np.ndarray or torch.Tensor
        Analytical temperature values.
    """
    if isinstance(x, torch.Tensor):
        pi = torch.tensor(math.pi, dtype=x.dtype, device=x.device)
        return torch.sin(pi * x) * torch.exp(-alpha * (pi ** 2) * t)
    else:
        return np.sin(np.pi * x) * np.exp(-alpha * (np.pi ** 2) * t)


def analytical_derivatives(
    x: Union[np.ndarray, torch.Tensor],
    t: Union[np.ndarray, torch.Tensor],
    alpha: float = 0.4
) -> Tuple[Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor], Union[np.ndarray, torch.Tensor]]:
    """Compute exact analytical derivatives ∂u/∂t, ∂u/∂x, and ∂²u/∂x²."""
    if isinstance(x, torch.Tensor):
        pi = torch.tensor(math.pi, dtype=x.dtype, device=x.device)
        u_t = -alpha * (pi ** 2) * torch.sin(pi * x) * torch.exp(-alpha * (pi ** 2) * t)
        u_x = pi * torch.cos(pi * x) * torch.exp(-alpha * (pi ** 2) * t)
        u_xx = -(pi ** 2) * torch.sin(pi * x) * torch.exp(-alpha * (pi ** 2) * t)
        return u_t, u_x, u_xx
    else:
        u_t = -alpha * (np.pi ** 2) * np.sin(np.pi * x) * np.exp(-alpha * (np.pi ** 2) * t)
        u_x = np.pi * np.cos(np.pi * x) * np.exp(-alpha * (np.pi ** 2) * t)
        u_xx = -(np.pi ** 2) * np.sin(np.pi * x) * np.exp(-alpha * (np.pi ** 2) * t)
        return u_t, u_x, u_xx


def compute_derivatives(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute u(x,t) and its autograd derivatives ∂u/∂t, ∂u/∂x, ∂²u/∂x² using automatic differentiation.

    Parameters
    ----------
    model : nn.Module
        Neural network predicting u(x, t).
    x : torch.Tensor
        Spatial coordinates with requires_grad=True, shape (N, 1).
    t : torch.Tensor
        Temporal coordinates with requires_grad=True, shape (N, 1).

    Returns
    -------
    u, u_t, u_x, u_xx : torch.Tensor
        Predicted field and partial derivatives.
    """
    u = model(x, t)

    # First derivative with respect to t: ∂u/∂t
    u_t = torch.autograd.grad(
        outputs=u,
        inputs=t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]

    # First derivative with respect to x: ∂u/∂x
    u_x = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]

    # Second derivative with respect to x: ∂²u/∂x²
    u_xx = torch.autograd.grad(
        outputs=u_x,
        inputs=x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    return u, u_t, u_x, u_xx


def pde_residual(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    alpha: float = 0.4
) -> torch.Tensor:
    """Compute the governing 1D heat equation residual using PyTorch autograd.

    Residual:
        f = ∂u/∂t - α ∂²u/∂x²

    For exact physical satisfaction, f(x, t) = 0.
    """
    _, u_t, _, u_xx = compute_derivatives(model, x, t)
    residual = u_t - alpha * u_xx
    return residual


class HeatEquation1D:
    """Physics manager for the 1D Heat Equation problem."""

    def __init__(self, config: PhysicsConfig | None = None) -> None:
        if config is None:
            config = PhysicsConfig()
        self.config = config
        self.alpha = config.alpha
        self.x_min = config.x_min
        self.x_max = config.x_max
        self.t_min = config.t_min
        self.t_max = config.t_max

    def analytical(
        self,
        x: Union[np.ndarray, torch.Tensor],
        t: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        return analytical_solution(x, t, self.alpha)

    def residual(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        return pde_residual(model, x, t, self.alpha)
