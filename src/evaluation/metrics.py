"""Error metrics for scientific validation of numerical and neural PDE solutions."""
from __future__ import annotations

from typing import Dict, Union
import numpy as np
import torch


def _to_numpy(x: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def mean_absolute_error(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> float:
    """Compute Mean Absolute Error (MAE): (1/N) * sum(|u_true - u_pred|)."""
    yt = _to_numpy(u_true)
    yp = _to_numpy(u_pred)
    return float(np.mean(np.abs(yt - yp)))


def mean_squared_error(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> float:
    """Compute Mean Squared Error (MSE): (1/N) * sum((u_true - u_pred)^2)."""
    yt = _to_numpy(u_true)
    yp = _to_numpy(u_pred)
    return float(np.mean((yt - yp) ** 2))


def root_mean_squared_error(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> float:
    """Compute Root Mean Squared Error (RMSE): sqrt(MSE)."""
    return float(np.sqrt(mean_squared_error(u_true, u_pred)))


def relative_l2_error(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> float:
    """Compute Relative L2 Error: ||u_true - u_pred||_2 / ||u_true||_2."""
    yt = _to_numpy(u_true)
    yp = _to_numpy(u_pred)
    norm_diff = np.linalg.norm(yt - yp)
    norm_true = np.linalg.norm(yt)
    if norm_true == 0.0:
        return float(norm_diff)
    return float(norm_diff / norm_true)


def max_absolute_error(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> float:
    """Compute Maximum Absolute Error (L_infinity norm): max(|u_true - u_pred|)."""
    yt = _to_numpy(u_true)
    yp = _to_numpy(u_pred)
    return float(np.max(np.abs(yt - yp)))


def compute_all_metrics(
    u_true: Union[np.ndarray, torch.Tensor],
    u_pred: Union[np.ndarray, torch.Tensor]
) -> Dict[str, float]:
    """Compute all standard scientific validation error metrics."""
    return {
        "mae": mean_absolute_error(u_true, u_pred),
        "mse": mean_squared_error(u_true, u_pred),
        "rmse": root_mean_squared_error(u_true, u_pred),
        "relative_l2": relative_l2_error(u_true, u_pred),
        "max_absolute_error": max_absolute_error(u_true, u_pred),
    }
