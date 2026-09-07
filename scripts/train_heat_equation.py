"""Command-line script for training a Physics-Informed Neural Network on the 1D Heat Equation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pinn.config import ExperimentConfig
from src.pinn.trainer import PINNTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PINN on 1D Heat Equation"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/heat_equation/quick_experiment.yaml",
        help="Path to YAML experiment configuration file."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Root output directory for artifacts."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    output_dir = Path(args.output_dir)

    print("=" * 70)
    print("PHYSICS-INFORMED NEURAL NETWORK LAB: TRAINING")
    print(f"Loading experiment configuration: {config_path}")
    print("=" * 70)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    config = ExperimentConfig.load_yaml(config_path)
    trainer = PINNTrainer(config)

    print(f"Experiment Name : {config.name}")
    print(f"Device          : {trainer.device}")
    print(f"Seed            : {config.seed}")
    print(f"Physics (alpha) : {config.physics.alpha}")
    print(f"Hidden Layers   : {config.model.hidden_layers} x {config.model.hidden_dim} ({config.model.activation})")
    print(f"Collocation Pts : {config.sampling.collocation_points} ({config.sampling.sampling_method})")
    print(f"Epochs          : {config.training.epochs} (lr={config.training.learning_rate})")
    print("-" * 70)

    history = trainer.train(verbose=True)

    # Save artifacts
    checkpoints_dir = output_dir / "checkpoints"
    metrics_dir = output_dir / "metrics"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_file = checkpoints_dir / f"{config.name}_model.pt"
    trainer.save_checkpoint(checkpoint_file)

    # Also save as best_model.pt for easy reference
    trainer.save_checkpoint(checkpoints_dir / "best_model.pt")

    # Save training history JSON
    history_file = metrics_dir / f"{config.name}_history.json"
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Save configuration copy
    config.save_yaml(metrics_dir / f"{config.name}_config.yaml")

    print("\nTraining completed successfully.")
    print(f"Checkpoint saved : {checkpoint_file}")
    print(f"History saved    : {history_file}")


if __name__ == "__main__":
    main()
