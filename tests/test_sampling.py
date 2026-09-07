"""Tests for point sampling routines."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from src.pinn.config import PhysicsConfig, SamplingConfig
from src.pinn.sampling import PointSampler


def test_collocation_sampling_bounds():
    physics = PhysicsConfig(x_min=0.0, x_max=1.0, t_min=0.0, t_max=1.0)
    sampling = SamplingConfig(collocation_points=500, sampling_method="lhs")
    sampler = PointSampler(physics, sampling, seed=42)

    x_f, t_f = sampler.sample_collocation()

    assert x_f.shape == (500, 1)
    assert t_f.shape == (500, 1)
    assert x_f.requires_grad
    assert t_f.requires_grad

    assert torch.all(x_f >= 0.0) and torch.all(x_f <= 1.0)
    assert torch.all(t_f >= 0.0) and torch.all(t_f <= 1.0)


def test_initial_sampling_values():
    physics = PhysicsConfig()
    sampling = SamplingConfig(initial_points=100)
    sampler = PointSampler(physics, sampling)

    x_0, t_0, u_0 = sampler.sample_initial()

    assert x_0.shape == (100, 1)
    assert t_0.shape == (100, 1)
    assert u_0.shape == (100, 1)

    assert torch.allclose(t_0, torch.zeros_like(t_0))
    expected_u0 = torch.sin(torch.tensor(np.pi) * x_0)
    assert torch.allclose(u_0, expected_u0, atol=1e-5)


def test_boundary_sampling_values():
    physics = PhysicsConfig()
    sampling = SamplingConfig(boundary_points=100)
    sampler = PointSampler(physics, sampling)

    x_b, t_b, u_b = sampler.sample_boundary()

    assert x_b.shape == (100, 1)
    assert t_b.shape == (100, 1)
    assert u_b.shape == (100, 1)

    assert torch.allclose(u_b, torch.zeros_like(u_b))
    # Half on x=0, half on x=1
    left = x_b[:50]
    right = x_b[50:]
    assert torch.allclose(left, torch.zeros_like(left))
    assert torch.allclose(right, torch.ones_like(right))


def test_eval_grid_generation():
    sampler = PointSampler()
    grid = sampler.generate_eval_grid(nx=21, nt=11)

    assert grid["X"].shape == (11, 21)
    assert grid["T"].shape == (11, 21)
    assert grid["x_tensor"].shape == (11 * 21, 1)
    assert grid["t_tensor"].shape == (11 * 21, 1)
