"""Command-line script for evaluating trained PINN models and generating scientific figures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.benchmark import ModelBenchmark
from src.pinn.config import ExperimentConfig
from src.pinn.model import PINN
from src.pinn.trainer import get_device
from src.visualization.plots import generate_all_figures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate PINN and generate validation figures"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="results/checkpoints/best_model.pt",
        help="Path to trained model checkpoint file."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory to save metrics and figures."
    )
    parser.add_argument(
        "--nx",
        type=int,
        default=101,
        help="Spatial evaluation grid resolution."
    )
    parser.add_argument(
        "--nt",
        type=int,
        default=101,
        help="Temporal evaluation grid resolution."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    print("=" * 70)
    print("PHYSICS-INFORMED NEURAL NETWORK LAB: QUANTITATIVE EVALUATION")
    print(f"Loading checkpoint: {checkpoint_path}")
    print("=" * 70)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = get_device("auto")
    payload = torch.load(checkpoint_path, map_location=device)
    config_dict = payload["config"]
    config = ExperimentConfig.from_dict(config_dict)

    model = PINN(config.model).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    history = payload.get("history", {})

    print(f"Loaded model architecture: {config.model.hidden_layers} layers, {config.model.hidden_dim} neurons/layer")
    print(f"Evaluation grid: {args.nx} (spatial) x {args.nt} (temporal)")

    benchmark = ModelBenchmark(alpha=config.physics.alpha)
    results = benchmark.run_benchmark(model=model, nx=args.nx, nt=args.nt, device=device)

    pinn_metrics = results["pinn"]["metrics"]
    fdm_metrics = results["fdm"]["metrics"]

    print("\n" + "=" * 70)
    print("QUANTITATIVE ERROR COMPARISON vs. ANALYTICAL SOLUTION")
    print("=" * 70)
    print(f"{'Metric':<25} | {'PINN Prediction':<20} | {'Crank-Nicolson FDM':<20}")
    print("-" * 70)
    print(f"{'Mean Absolute Error (MAE)':<25} | {pinn_metrics['mae']:<20.4e} | {fdm_metrics['mae']:<20.4e}")
    print(f"{'Mean Squared Error (MSE)':<25} | {pinn_metrics['mse']:<20.4e} | {fdm_metrics['mse']:<20.4e}")
    print(f"{'Root Mean Squared Error':<25} | {pinn_metrics['rmse']:<20.4e} | {fdm_metrics['rmse']:<20.4e}")
    print(f"{'Relative L2 Error':<25} | {pinn_metrics['relative_l2']:<20.4e} | {fdm_metrics['relative_l2']:<20.4e}")
    print(f"{'Maximum Absolute Error (L_inf)':<25} | {pinn_metrics['max_absolute_error']:<20.4e} | {fdm_metrics['max_absolute_error']:<20.4e}")
    print("-" * 70)
    print(f"{'Inference / Solve Time':<25} | {results['pinn']['inference_time_seconds']*1000:<17.2f} ms | {results['fdm']['solver_time_seconds']*1000:<17.2f} ms")
    print("=" * 70)

    # Save metrics JSON
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    eval_summary = {
        "config": config_dict,
        "grid": {"nx": args.nx, "nt": args.nt},
        "pinn": results["pinn"],
        "fdm": results["fdm"],
        "training_time_seconds": payload.get("training_time_seconds", 0.0),
        "best_loss": payload.get("best_loss", 0.0),
    }

    metrics_file = metrics_dir / "evaluation_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)
    print(f"\nSaved evaluation metrics: {metrics_file}")

    # Generate scientific figures
    print(f"Generating publication-quality figures in: {figures_dir}")
    fig_paths = generate_all_figures(results, history, figures_dir)
    for name, path in fig_paths.items():
        print(f"  [+] {name:<22}: {path}")

    print("\nEvaluation and visualization completed successfully.")


if __name__ == "__main__":
    main()
