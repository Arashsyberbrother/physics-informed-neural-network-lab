"""Tests for Crank-Nicolson finite difference baseline and stability analysis."""
from __future__ import annotations

import numpy as np
import pytest
from src.baseline.finite_difference import CrankNicolson1D
from src.evaluation.metrics import relative_l2_error, root_mean_squared_error
from src.pinn.physics import analytical_solution


def test_crank_nicolson_solution_accuracy():
    alpha = 0.4
    solver = CrankNicolson1D(alpha=alpha)
    res = solver.solve(nx=101, nt=101)

    X, T = np.meshgrid(res.x, res.t)
    u_exact = analytical_solution(X, T, alpha=alpha)

    rel_l2 = relative_l2_error(u_exact, res.u)
    rmse = root_mean_squared_error(u_exact, res.u)

    # For smooth initial condition, Crank-Nicolson with 101x101 should achieve < 1% error
    assert rel_l2 < 0.01
    assert rmse < 0.005


def test_crank_nicolson_mesh_ratio_and_monotonicity_flag():
    alpha = 0.4
    solver = CrankNicolson1D(alpha=alpha)

    # Coarse in space, fine in time: r = 0.4 * (1/1000) / (1/10)^2 = 0.4 * 0.001 / 0.01 = 0.04 <= 1 -> Monotonic
    res_fine_t = solver.solve(nx=11, nt=1001)
    assert res_fine_t.r < 1.0
    assert res_fine_t.is_monotonic_regime is True

    # Fine in space, coarse in time: r = 0.4 * (1/10) / (1/100)^2 = 0.4 * 0.1 / 0.0001 = 400 > 1 -> Oscillatory potential
    res_coarse_t = solver.solve(nx=101, nt=11)
    assert res_coarse_t.r > 1.0
    assert res_coarse_t.is_monotonic_regime is False


def test_crank_nicolson_boundary_adherence():
    solver = CrankNicolson1D(alpha=0.4)
    res = solver.solve(nx=51, nt=51)

    # Boundary values must be exactly 0.0
    assert np.allclose(res.u[:, 0], 0.0)
    assert np.allclose(res.u[:, -1], 0.0)
