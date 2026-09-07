"""PINN module for solving and training partial differential equations."""
from src.pinn.config import (
    ExperimentConfig,
    ModelConfig,
    PhysicsConfig,
    SamplingConfig,
    LossWeightsConfig,
    TrainingConfig,
)
from src.pinn.model import PINN
from src.pinn.physics import (
    HeatEquation1D,
    analytical_solution,
    pde_residual,
)
from src.pinn.sampling import PointSampler
from src.pinn.losses import PINNLoss
from src.pinn.trainer import PINNTrainer

__all__ = [
    "ExperimentConfig",
    "ModelConfig",
    "PhysicsConfig",
    "SamplingConfig",
    "LossWeightsConfig",
    "TrainingConfig",
    "PINN",
    "HeatEquation1D",
    "analytical_solution",
    "pde_residual",
    "PointSampler",
    "PINNLoss",
    "PINNTrainer",
]
