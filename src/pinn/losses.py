"""Loss function components and weighted composite loss for PINN training."""
from __future__ import annotations

from typing import Dict, Tuple
import torch
import torch.nn as nn
from src.pinn.config import LossWeightsConfig
from src.pinn.physics import pde_residual


class PINNLoss(nn.Module):
    """Computes individual and composite weighted loss terms for 1D Heat Equation PINN."""

    def __init__(
        self,
        weights: LossWeightsConfig | None = None,
        alpha: float = 0.4
    ) -> None:
        super().__init__()
        self.weights = weights if weights is not None else LossWeightsConfig()
        self.alpha = alpha
        self.mse = nn.MSELoss()

    def forward(
        self,
        model: nn.Module,
        x_f: torch.Tensor,
        t_f: torch.Tensor,
        x_0: torch.Tensor,
        t_0: torch.Tensor,
        u_0: torch.Tensor,
        x_b: torch.Tensor,
        t_b: torch.Tensor,
        u_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute composite weighted loss and return scalar tensors and metric dict."""
        # 1. PDE Residual Loss: ||∂u/∂t - α ∂²u/∂x²||²
        residual = pde_residual(model, x_f, t_f, self.alpha)
        loss_pde = torch.mean(torch.square(residual))

        # 2. Initial Condition Loss: ||u(x_0, 0) - sin(πx_0)||²
        u_pred_0 = model(x_0, t_0)
        loss_ic = self.mse(u_pred_0, u_0)

        # 3. Boundary Condition Loss: ||u(x_b, t_b) - 0||²
        u_pred_b = model(x_b, t_b)
        loss_bc = self.mse(u_pred_b, u_b)

        # Weighted composite loss
        total_loss = (
            self.weights.pde_weight * loss_pde +
            self.weights.initial_weight * loss_ic +
            self.weights.boundary_weight * loss_bc
        )

        loss_dict = {
            "total_loss": total_loss.item(),
            "loss_pde": loss_pde.item(),
            "loss_ic": loss_ic.item(),
            "loss_bc": loss_bc.item(),
        }

        return total_loss, loss_dict
