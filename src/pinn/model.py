"""Neural network architectures for Physics-Informed Neural Networks."""
from __future__ import annotations

import math
from typing import Callable, Union
import torch
import torch.nn as nn
from src.pinn.config import ModelConfig


class SineActivation(nn.Module):
    """Sine activation function: f(x) = sin(x)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def get_activation(activation_name: str) -> nn.Module:
    """Return activation module from name."""
    act = activation_name.lower()
    if act == "tanh":
        return nn.Tanh()
    elif act == "sin" or act == "sine":
        return SineActivation()
    elif act == "gelu":
        return nn.GELU()
    elif act == "relu":
        return nn.ReLU()
    elif act == "silu":
        return nn.SiLU()
    else:
        raise ValueError(f"Unsupported activation function: {activation_name}")


class PINN(nn.Module):
    """Multi-Layer Perceptron (MLP) for Physics-Informed Neural Networks.

    Predicts the scalar field u(x, t) given spatial coordinate x and temporal coordinate t.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config

        activation_fn = get_activation(config.activation)

        layers = []
        # Input layer: (x, t) -> hidden_dim
        layers.append(nn.Linear(config.input_dim, config.hidden_dim))
        layers.append(activation_fn)

        # Hidden layers
        for _ in range(config.hidden_layers - 1):
            layers.append(nn.Linear(config.hidden_dim, config.hidden_dim))
            layers.append(activation_fn)

        # Output layer: hidden_dim -> u(x, t)
        layers.append(nn.Linear(config.hidden_dim, config.output_dim))

        self.network = nn.Sequential(*layers)
        self._initialize_weights(config.initializer)

    def _initialize_weights(self, initializer: str) -> None:
        """Initialize linear layer weights using specified scheme."""
        for module in self.network:
            if isinstance(module, nn.Linear):
                if initializer == "xavier_normal":
                    nn.init.xavier_normal_(module.weight)
                elif initializer == "xavier_uniform":
                    nn.init.xavier_uniform_(module.weight)
                elif initializer == "kaiming_normal":
                    nn.init.kaiming_normal_(module.weight, nonlinearity="tanh")
                nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass predicting u(x, t).

        Can accept:
          - x of shape (N, 1) and t of shape (N, 1), OR
          - x of shape (N, 2) where coords are [x, t] and t is None.
        """
        if t is not None:
            inputs = torch.cat([x, t], dim=-1)
        else:
            inputs = x
        return self.network(inputs)
