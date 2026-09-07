"""Point sampling routines for domain collocation, initial, and boundary points."""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import torch
from scipy.stats import qmc
from src.pinn.config import PhysicsConfig, SamplingConfig


class PointSampler:
    """Generates training collocation points and evaluation grids for the 1D Heat Equation."""

    def __init__(
        self,
        physics_config: PhysicsConfig | None = None,
        sampling_config: SamplingConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.physics = physics_config if physics_config is not None else PhysicsConfig()
        self.sampling = sampling_config if sampling_config is not None else SamplingConfig()
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def sample_collocation(
        self,
        n_points: int | None = None,
        method: str | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample interior domain points (x, t) in (x_min, x_max) x (t_min, t_max)."""
        n = n_points if n_points is not None else self.sampling.collocation_points
        m = method if method is not None else self.sampling.sampling_method

        if m == "lhs":
            sampler = qmc.LatinHypercube(d=2, seed=self.seed)
            sample = sampler.random(n=n)
            # Scale to domain
            x = self.physics.x_min + sample[:, 0:1] * (self.physics.x_max - self.physics.x_min)
            t = self.physics.t_min + sample[:, 1:2] * (self.physics.t_max - self.physics.t_min)
        else:
            x = self.rng.uniform(self.physics.x_min, self.physics.x_max, size=(n, 1))
            t = self.rng.uniform(self.physics.t_min, self.physics.t_max, size=(n, 1))

        x_tensor = torch.tensor(x, dtype=torch.float32, requires_grad=True)
        t_tensor = torch.tensor(t, dtype=torch.float32, requires_grad=True)
        return x_tensor, t_tensor

    def sample_initial(
        self,
        n_points: int | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample initial condition points at t = t_min."""
        n = n_points if n_points is not None else self.sampling.initial_points
        x = np.linspace(self.physics.x_min, self.physics.x_max, n).reshape(-1, 1)
        t = np.full_like(x, self.physics.t_min)
        u_exact = np.sin(np.pi * x)

        x_tensor = torch.tensor(x, dtype=torch.float32)
        t_tensor = torch.tensor(t, dtype=torch.float32)
        u_tensor = torch.tensor(u_exact, dtype=torch.float32)
        return x_tensor, t_tensor, u_tensor

    def sample_boundary(
        self,
        n_points: int | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample boundary condition points at x = x_min and x = x_max."""
        n = n_points if n_points is not None else self.sampling.boundary_points
        n_half = n // 2

        t_b = np.linspace(self.physics.t_min, self.physics.t_max, n_half).reshape(-1, 1)
        # Left boundary x = x_min
        x_left = np.full_like(t_b, self.physics.x_min)
        u_left = np.zeros_like(t_b)

        # Right boundary x = x_max
        x_right = np.full_like(t_b, self.physics.x_max)
        u_right = np.zeros_like(t_b)

        x_all = np.vstack([x_left, x_right])
        t_all = np.vstack([t_b, t_b])
        u_all = np.vstack([u_left, u_right])

        x_tensor = torch.tensor(x_all, dtype=torch.float32)
        t_tensor = torch.tensor(t_all, dtype=torch.float32)
        u_tensor = torch.tensor(u_all, dtype=torch.float32)
        return x_tensor, t_tensor, u_tensor

    def generate_eval_grid(
        self,
        nx: int = 101,
        nt: int = 101
    ) -> Dict[str, np.ndarray | torch.Tensor]:
        """Create a structured 2D spatio-temporal evaluation grid."""
        x_grid = np.linspace(self.physics.x_min, self.physics.x_max, nx)
        t_grid = np.linspace(self.physics.t_min, self.physics.t_max, nt)
        X, T = np.meshgrid(x_grid, t_grid)

        x_flat = X.flatten()[:, None]
        t_flat = T.flatten()[:, None]

        x_tensor = torch.tensor(x_flat, dtype=torch.float32)
        t_tensor = torch.tensor(t_flat, dtype=torch.float32)

        return {
            "x_grid": x_grid,
            "t_grid": t_grid,
            "X": X,
            "T": T,
            "x_flat": x_flat,
            "t_flat": t_flat,
            "x_tensor": x_tensor,
            "t_tensor": t_tensor,
        }
