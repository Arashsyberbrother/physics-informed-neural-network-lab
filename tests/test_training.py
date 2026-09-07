"""Tests for PINN training loop and checkpoint serialization."""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
import torch
from src.pinn.config import (
    ExperimentConfig,
    ModelConfig,
    SamplingConfig,
    TrainingConfig,
)
from src.pinn.trainer import PINNTrainer


def test_single_training_step_decreases_or_updates():
    config = ExperimentConfig(
        name="test_short_run",
        seed=123,
        model=ModelConfig(hidden_layers=2, hidden_dim=16),
        sampling=SamplingConfig(collocation_points=100, boundary_points=20, initial_points=20),
        training=TrainingConfig(epochs=20, learning_rate=0.01, optimizer="adam", log_interval=10, device="cpu"),
    )
    trainer = PINNTrainer(config)
    history = trainer.train(verbose=False)

    assert len(history["total_loss"]) == 20
    assert history["total_loss"][-1] < history["total_loss"][0]


def test_checkpoint_save_and_load(tmp_path: Path):
    config = ExperimentConfig(
        name="test_checkpoint",
        seed=42,
        model=ModelConfig(hidden_layers=2, hidden_dim=16),
        sampling=SamplingConfig(collocation_points=50, boundary_points=10, initial_points=10),
        training=TrainingConfig(epochs=5, device="cpu"),
    )
    trainer = PINNTrainer(config)
    trainer.train(verbose=False)

    ckpt_file = tmp_path / "model.pt"
    trainer.save_checkpoint(ckpt_file)
    assert ckpt_file.exists()

    new_trainer = PINNTrainer(config)
    new_trainer.load_checkpoint(ckpt_file)

    for p1, p2 in zip(trainer.model.parameters(), new_trainer.model.parameters()):
        assert torch.allclose(p1, p2)
