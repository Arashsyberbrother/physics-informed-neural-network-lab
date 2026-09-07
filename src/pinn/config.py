"""Configuration system for Physics-Informed Neural Network experiments."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict
import yaml


@dataclass
class PhysicsConfig:
    """Parameters defining the physical domain and equation."""
    alpha: float = 0.4
    x_min: float = 0.0
    x_max: float = 1.0
    t_min: float = 0.0
    t_max: float = 1.0


@dataclass
class ModelConfig:
    """Configuration for the neural network architecture."""
    input_dim: int = 2
    output_dim: int = 1
    hidden_layers: int = 4
    hidden_dim: int = 64
    activation: str = "tanh"  # "tanh", "sin", "gelu", "relu"
    initializer: str = "xavier_normal"


@dataclass
class SamplingConfig:
    """Configuration for collocation and boundary point generation."""
    collocation_points: int = 10000
    boundary_points: int = 1000
    initial_points: int = 1000
    sampling_method: str = "lhs"  # "lhs" (Latin Hypercube) or "uniform"


@dataclass
class LossWeightsConfig:
    """Weights for the composite objective function."""
    pde_weight: float = 1.0
    boundary_weight: float = 1.0
    initial_weight: float = 1.0


@dataclass
class TrainingConfig:
    """Configuration for optimization and training loop."""
    epochs: int = 5000
    learning_rate: float = 1e-3
    optimizer: str = "adam"  # "adam", "lbfgs"
    weight_decay: float = 0.0
    lr_scheduler: str = "cosine"  # "none", "cosine", "step"
    log_interval: int = 100
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"


@dataclass
class ExperimentConfig:
    """Full experiment configuration aggregating all sub-components."""
    name: str = "heat_equation_baseline"
    seed: int = 42
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    loss: LossWeightsConfig = field(default_factory=LossWeightsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a nested dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExperimentConfig:
        """Create an ExperimentConfig instance from a nested dictionary."""
        physics_data = data.get("physics", {})
        model_data = data.get("model", {})
        sampling_data = data.get("sampling", {})
        loss_data = data.get("loss", {})
        training_data = data.get("training", {})

        return cls(
            name=data.get("name", "heat_equation_baseline"),
            seed=data.get("seed", 42),
            physics=PhysicsConfig(**physics_data),
            model=ModelConfig(**model_data),
            sampling=SamplingConfig(**sampling_data),
            loss=LossWeightsConfig(**loss_data),
            training=TrainingConfig(**training_data),
        )

    def save_yaml(self, path: Path | str) -> None:
        """Save configuration to a YAML file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def load_yaml(cls, path: Path | str) -> ExperimentConfig:
        """Load configuration from a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)
