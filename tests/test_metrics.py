"""Tests for evaluation metrics."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from src.evaluation.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    relative_l2_error,
    max_absolute_error,
    compute_all_metrics,
)


def test_metric_identity():
    arr = np.random.randn(50, 50)
    assert mean_absolute_error(arr, arr) == 0.0
    assert mean_squared_error(arr, arr) == 0.0
    assert root_mean_squared_error(arr, arr) == 0.0
    assert relative_l2_error(arr, arr) == 0.0
    assert max_absolute_error(arr, arr) == 0.0


def test_known_values():
    u_true = np.array([1.0, 2.0, 3.0])
    u_pred = np.array([1.0, 2.5, 2.0])  # diff: [0.0, 0.5, -1.0]

    # Absolute diffs: [0.0, 0.5, 1.0] -> MAE = 1.5 / 3 = 0.5
    assert np.isclose(mean_absolute_error(u_true, u_pred), 0.5)

    # Squared diffs: [0.0, 0.25, 1.0] -> MSE = 1.25 / 3
    assert np.isclose(mean_squared_error(u_true, u_pred), 1.25 / 3.0)

    # Max diff: 1.0
    assert np.isclose(max_absolute_error(u_true, u_pred), 1.0)


def test_torch_tensor_interoperability():
    u_true = torch.tensor([1.0, 2.0, 3.0])
    u_pred = torch.tensor([1.1, 1.9, 3.2])
    metrics = compute_all_metrics(u_true, u_pred)

    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics
    assert "relative_l2" in metrics
    assert "max_absolute_error" in metrics
    assert all(isinstance(v, float) for v in metrics.values())
