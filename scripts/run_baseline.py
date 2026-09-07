"""Numerical baseline convergence study for the Crank-Nicolson finite difference scheme."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baseline.finite_difference import CrankNicolson1D
from src.evaluation.metrics import compute_all_metrics
from src.pinn.physics import analytical_solution


def run_convergence_study(alpha: float = 0.4) -> None:
    print("=" * 75)
    print("CRANK-NICOLSON FINITE DIFFERENCE CONVERGENCE STUDY (1D HEAT EQUATION)")
    print(f"Diffusivity alpha = {alpha}")
    print("=" * 75)
    print(f"{'Grid (Nx x Nt)':<15} | {'dx':<10} | {'dt':<10} | {'Mesh Ratio r':<12} | {'Rel L2':<12} | {'RMSE':<12} | {'Monotonic'}")
    print("-" * 75)

    resolutions = [
        (21, 21),
        (41, 41),
        (81, 81),
        (161, 161),
        (321, 321),
    ]

    solver = CrankNicolson1D(alpha=alpha)
    study_results = []

    for nx, nt in resolutions:
        result = solver.solve(nx=nx, nt=nt)
        X, T = np.meshgrid(result.x, result.t)
        u_exact = analytical_solution(X, T, alpha=alpha)
        metrics = compute_all_metrics(u_exact, result.u)

        row = {
            "nx": nx,
            "nt": nt,
            "dx": result.dx,
            "dt": result.dt,
            "r": result.r,
            "metrics": metrics,
            "runtime_seconds": result.runtime_seconds,
            "is_monotonic": result.is_monotonic_regime,
        }
        study_results.append(row)

        print(
            f"{f'{nx}x{nt}':<15} | "
            f"{result.dx:<10.4f} | "
            f"{result.dt:<10.4f} | "
            f"{result.r:<12.3f} | "
            f"{metrics['relative_l2']:<12.4e} | "
            f"{metrics['rmse']:<12.4e} | "
            f"{str(result.is_monotonic_regime):<10}"
        )

    print("=" * 75)
    print("Physical & Numerical Notes:")
    print("  - For Crank-Nicolson, A-stability guarantees stability in L2 norm for all r > 0.")
    print("  - However, when r = alpha*dt/dx^2 > 1, the high-frequency amplification factor is negative.")
    print("  - For our smooth initial condition u(x,0) = sin(pi*x), errors decrease monotonically at O(dx^2 + dt^2).")

    # Save baseline study metrics
    results_dir = Path("results/metrics")
    results_dir.mkdir(parents=True, exist_ok=True)
    baseline_file = results_dir / "fdm_convergence_study.json"
    with open(baseline_file, "w", encoding="utf-8") as f:
        json.dump(study_results, f, indent=2)
    print(f"\nSaved convergence study to: {baseline_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FDM Baseline Convergence Study")
    parser.add_argument("--alpha", type=float, default=0.4, help="Diffusivity coefficient")
    args = parser.parse_args()
    run_convergence_study(alpha=args.alpha)


if __name__ == "__main__":
    main()
