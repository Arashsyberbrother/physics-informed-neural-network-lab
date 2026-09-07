"""Trainer engine for training Physics-Informed Neural Networks."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.pinn.config import ExperimentConfig
from src.pinn.losses import PINNLoss
from src.pinn.model import PINN
from src.pinn.sampling import PointSampler


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds across libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested_device: str = "auto") -> torch.device:
    """Resolve compute device with fallback to CPU."""
    if requested_device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    elif requested_device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    elif requested_device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class PINNTrainer:
    """Orchestrates model optimization, loss tracking, and checkpointing."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        set_seed(config.seed)
        self.device = get_device(config.training.device)

        self.model = PINN(config.model).to(self.device)
        self.loss_fn = PINNLoss(config.loss, alpha=config.physics.alpha)
        self.sampler = PointSampler(config.physics, config.sampling, seed=config.seed)

        self.optimizer = self._init_optimizer()
        self.scheduler = self._init_scheduler()

        self.history: Dict[str, List[float]] = {
            "epoch": [],
            "total_loss": [],
            "loss_pde": [],
            "loss_ic": [],
            "loss_bc": [],
            "learning_rate": [],
        }
        self.best_loss = float("inf")
        self.training_time_seconds: float = 0.0

    def _init_optimizer(self) -> torch.optim.Optimizer:
        opt = self.config.training.optimizer.lower()
        lr = self.config.training.learning_rate
        wd = self.config.training.weight_decay
        if opt == "adam":
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif opt == "lbfgs":
            return torch.optim.LBFGS(self.model.parameters(), lr=lr, max_iter=20)
        else:
            raise ValueError(f"Unsupported optimizer: {opt}")

    def _init_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        sched = self.config.training.lr_scheduler.lower()
        if sched == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.epochs,
                eta_min=1e-6
            )
        elif sched == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=max(1, self.config.training.epochs // 4),
                gamma=0.5
            )
        return None

    def train(self, verbose: bool = True) -> Dict[str, List[float]]:
        """Run the complete optimization loop."""
        self.model.train()
        start_time = time.time()

        # Sample collocation, initial, and boundary points
        x_f, t_f = self.sampler.sample_collocation()
        x_0, t_0, u_0 = self.sampler.sample_initial()
        x_b, t_b, u_b = self.sampler.sample_boundary()

        # Move to target device
        x_f, t_f = x_f.to(self.device), t_f.to(self.device)
        x_0, t_0, u_0 = x_0.to(self.device), t_0.to(self.device), u_0.to(self.device)
        x_b, t_b, u_b = x_b.to(self.device), t_b.to(self.device), u_b.to(self.device)

        epochs = self.config.training.epochs
        log_interval = self.config.training.log_interval

        iterator = range(1, epochs + 1)
        if verbose:
            iterator = tqdm(iterator, desc=f"Training PINN on {self.device}")

        for epoch in iterator:
            self.optimizer.zero_grad()
            total_loss, loss_dict = self.loss_fn(
                self.model,
                x_f, t_f,
                x_0, t_0, u_0,
                x_b, t_b, u_b,
            )
            total_loss.backward()
            self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record history
            self.history["epoch"].append(epoch)
            self.history["total_loss"].append(loss_dict["total_loss"])
            self.history["loss_pde"].append(loss_dict["loss_pde"])
            self.history["loss_ic"].append(loss_dict["loss_ic"])
            self.history["loss_bc"].append(loss_dict["loss_bc"])
            self.history["learning_rate"].append(current_lr)

            if loss_dict["total_loss"] < self.best_loss:
                self.best_loss = loss_dict["total_loss"]

            if verbose and epoch % log_interval == 0:
                msg = (
                    f"Epoch {epoch:5d}/{epochs} | "
                    f"Total: {loss_dict['total_loss']:.4e} | "
                    f"PDE: {loss_dict['loss_pde']:.4e} | "
                    f"IC: {loss_dict['loss_ic']:.4e} | "
                    f"BC: {loss_dict['loss_bc']:.4e}"
                )
                if hasattr(iterator, "set_postfix_str"):
                    iterator.set_postfix_str(f"Loss: {loss_dict['total_loss']:.4e}")
                else:
                    print(msg)

        self.training_time_seconds = time.time() - start_time
        if verbose:
            print(f"Training completed in {self.training_time_seconds:.2f} s. Best Loss: {self.best_loss:.4e}")

        return self.history

    def save_checkpoint(self, checkpoint_path: Path | str) -> None:
        """Save model checkpoint, configuration, and training logs."""
        cp = Path(checkpoint_path)
        cp.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config.to_dict(),
            "history": self.history,
            "best_loss": self.best_loss,
            "training_time_seconds": self.training_time_seconds,
        }
        torch.save(payload, cp)

    def load_checkpoint(self, checkpoint_path: Path | str) -> None:
        """Load weights and training history from checkpoint."""
        payload = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(payload["model_state_dict"])
        self.history = payload.get("history", self.history)
        self.best_loss = payload.get("best_loss", self.best_loss)
        self.training_time_seconds = payload.get("training_time_seconds", 0.0)
