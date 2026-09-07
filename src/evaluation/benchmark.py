"""Unified benchmarking framework comparing Analytical vs PINN vs Finite Differences."""
from __future__ import annotations

import time
from typing import Any, Dict
import numpy as np
import torch
import torch.nn as nn

from src.baseline.finite_difference import CrankNicolson1D
from src.evaluation.metrics import compute_all_metrics
from src.pinn.physics import analytical_solution


class ModelBenchmark:
    """Runs a multi-model benchmark across Analytical, PINN, and Crank-Nicolson solvers."""

    def __init__(self, alpha: float = 0.4) -> None:
        self.alpha = alpha

    def evaluate_pinn(
        self,
        model: nn.Module,
        x_grid: np.ndarray,
        t_grid: np.ndarray,
        device: torch.device = torch.device("cpu")
    ) -> Tuple[np.ndarray, float]:
        """Evaluate PINN predictions on 2D space-time grid (shape: nt x nx)."""
        model.eval()
        nx = len(x_grid)
        nt = len(t_grid)
        X, T = np.meshgrid(x_grid, t_grid)
        x_flat = torch.tensor(X.flatten()[:, None], dtype=torch.float32).to(device)
        t_flat = torch.tensor(T.flatten()[:, None], dtype=torch.float32).to(device)

        start = time.perf_counter()
        with torch.no_grad():
            u_pred = model(x_flat, t_flat).cpu().numpy().reshape(nt, nx)
        runtime = time.perf_counter() - start

        return u_pred, runtime

    def run_benchmark(
        self,
        model: nn.Module,
        nx: int = 101,
        nt: int = 101,
        device: torch.device = torch.device("cpu")
    ) -> Dict[str, Any]:
        """Execute full quantitative benchmark comparison."""
        x = np.linspace(0.0, 1.0, nx)
        t = np.linspace(0.0, 1.0, nt)
        X, T = np.meshgrid(x, t)

        # 1. Analytical Ground Truth
        u_exact = analytical_solution(X, T, alpha=self.alpha)

        # 2. PINN Inference
        u_pinn, pinn_inference_time = self.evaluate_pinn(model, x, t, device=device)
        pinn_metrics = compute_all_metrics(u_exact, u_pinn)

        # 3. Crank-Nicolson Baseline
        fdm_solver = CrankNicolson1D(alpha=self.alpha)
        fdm_result = fdm_solver.solve(nx=nx, nt=nt)
        u_fdm = fdm_result.u
        fdm_metrics = compute_all_metrics(u_exact, u_fdm)

        return {
            "nx": nx,
            "nt": nt,
            "alpha": self.alpha,
            "grid": {"x": x, "t": t, "X": X, "T": T},
            "u_exact": u_exact,
            "u_pinn": u_pinn,
            "u_fdm": u_fdm,
            "pinn": {
                "metrics": pinn_metrics,
                "inference_time_seconds": pinn_inference_time,
            },
            "fdm": {
                "metrics": fdm_metrics,
                "solver_time_seconds": fdm_result.runtime_seconds,
                "r_mesh_ratio": fdm_result.r,
                "is_monotonic": fdm_result.is_monotonic_regime,
            }
        }
