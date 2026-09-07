"""Tests for mathematical physics, analytical solutions, and autograd PDE residuals."""
from __future__ import annotations

import math
import numpy as np
import pytest
import torch
import torch.nn as nn
from src.pinn.physics import (
    analytical_solution,
    analytical_derivatives,
    pde_residual,
    compute_derivatives,
)


def test_analytical_solution_initial_condition():
    x = np.linspace(0.0, 1.0, 50)
    t = np.zeros_like(x)
    u_0 = analytical_solution(x, t, alpha=0.4)
    u_expected = np.sin(np.pi * x)
    assert np.allclose(u_0, u_expected, atol=1e-7)


def test_analytical_solution_boundary_conditions():
    t = np.linspace(0.0, 1.0, 50)
    x_left = np.zeros_like(t)
    x_right = np.ones_like(t)

    u_left = analytical_solution(x_left, t, alpha=0.4)
    u_right = analytical_solution(x_right, t, alpha=0.4)

    assert np.allclose(u_left, 0.0, atol=1e-7)
    assert np.allclose(u_right, 0.0, atol=1e-7)


def test_analytical_derivatives_pde_satisfaction():
    x = np.linspace(0.1, 0.9, 20)
    t = np.linspace(0.1, 0.9, 20)
    alpha = 0.4
    u_t, u_x, u_xx = analytical_derivatives(x, t, alpha=alpha)

    # Governing PDE: u_t - alpha * u_xx == 0
    pde_res = u_t - alpha * u_xx
    assert np.allclose(pde_res, 0.0, atol=1e-7)


class MockAnalyticalModel(nn.Module):
    """Exact analytical surrogate model to verify autograd derivative extraction."""
    def __init__(self, alpha: float = 0.4):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        if t is None:
            x_in = x[:, 0:1]
            t_in = x[:, 1:2]
        else:
            x_in = x
            t_in = t
        pi = torch.tensor(math.pi, dtype=x_in.dtype, device=x_in.device)
        return torch.sin(pi * x_in) * torch.exp(-self.alpha * (pi ** 2) * t_in)


def test_autograd_derivatives_against_exact():
    alpha = 0.4
    model = MockAnalyticalModel(alpha=alpha)

    x = torch.tensor([[0.25], [0.5], [0.75]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([[0.1], [0.3], [0.5]], dtype=torch.float32, requires_grad=True)

    u, u_t, u_x, u_xx = compute_derivatives(model, x, t)
    u_t_exact, u_x_exact, u_xx_exact = analytical_derivatives(x, t, alpha=alpha)

    assert torch.allclose(u_t, u_t_exact, atol=1e-5)
    assert torch.allclose(u_x, u_x_exact, atol=1e-5)
    assert torch.allclose(u_xx, u_xx_exact, atol=1e-5)

    # Residual on analytical solution must be identically zero
    res = pde_residual(model, x, t, alpha=alpha)
    assert torch.allclose(res, torch.zeros_like(res), atol=1e-5)
