"""Tests for PINN neural network architecture and forward pass."""
from __future__ import annotations

import pytest
import torch
from src.pinn.config import ModelConfig
from src.pinn.model import PINN, get_activation, SineActivation


def test_model_forward_shapes():
    config = ModelConfig(input_dim=2, output_dim=1, hidden_layers=3, hidden_dim=32, activation="tanh")
    model = PINN(config)

    n_samples = 64
    x = torch.rand(n_samples, 1)
    t = torch.rand(n_samples, 1)

    # Test separate (x, t) inputs
    out1 = model(x, t)
    assert out1.shape == (n_samples, 1)

    # Test joint coords input
    coords = torch.cat([x, t], dim=-1)
    out2 = model(coords)
    assert out2.shape == (n_samples, 1)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_model_activations():
    for act_name in ["tanh", "sin", "gelu", "relu"]:
        config = ModelConfig(hidden_layers=2, hidden_dim=16, activation=act_name)
        model = PINN(config)
        x = torch.rand(10, 1)
        t = torch.rand(10, 1)
        out = model(x, t)
        assert out.shape == (10, 1)
        assert not torch.isnan(out).any()


def test_model_weights_initialized():
    config = ModelConfig(hidden_layers=2, hidden_dim=16, initializer="xavier_normal")
    model = PINN(config)
    for p in model.parameters():
        assert not torch.isnan(p).any()
        assert not torch.isinf(p).any()
