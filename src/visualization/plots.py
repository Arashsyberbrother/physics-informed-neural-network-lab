"""Publication-quality plotting functions for the Physics-Informed Neural Network Lab."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np


def set_plot_style() -> None:
    """Set clean, publication-quality matplotlib style parameters."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 14,
        "lines.linewidth": 1.8,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def plot_2d_heatmap(
    X: np.ndarray,
    T: np.ndarray,
    U: np.ndarray,
    title: str,
    output_path: Path | str,
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cbar_label: str = "Temperature $u(x, t)$"
) -> None:
    """Plot 2D spatiotemporal heatmap of temperature distribution."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    c = ax.pcolormesh(X, T, U, cmap=cmap, shading="auto", vmin=vmin, vmax=vmax)
    ax.set_xlabel("Spatial coordinate $x$ [dimensionless]")
    ax.set_ylabel("Temporal coordinate $t$ [dimensionless]")
    ax.set_title(title, pad=12)
    cbar = fig.colorbar(c, ax=ax)
    cbar.set_label(cbar_label, rotation=90, labelpad=12)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_absolute_error_heatmap(
    X: np.ndarray,
    T: np.ndarray,
    error: np.ndarray,
    output_path: Path | str,
    title: str = "Pointwise Absolute Error $|u_{\\mathrm{exact}} - u_{\\mathrm{PINN}}|$"
) -> None:
    """Plot 2D heatmap of pointwise absolute error using a perceptual colormap."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    c = ax.pcolormesh(X, T, error, cmap="magma", shading="auto")
    ax.set_xlabel("Spatial coordinate $x$ [dimensionless]")
    ax.set_ylabel("Temporal coordinate $t$ [dimensionless]")
    ax.set_title(title, pad=12)
    cbar = fig.colorbar(c, ax=ax)
    cbar.set_label("Absolute Error $|e(x, t)|$", rotation=90, labelpad=12)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_time_slices(
    x: np.ndarray,
    t: np.ndarray,
    u_exact: np.ndarray,
    u_pinn: np.ndarray,
    u_fdm: Optional[np.ndarray],
    time_points: List[float],
    output_path: Path | str
) -> None:
    """Compare temperature profiles along spatial coordinate x at multiple time slices."""
    set_plot_style()
    num_slices = len(time_points)
    fig, axes = plt.subplots(1, num_slices, figsize=(4 * num_slices, 3.8), dpi=300, sharey=True)
    if num_slices == 1:
        axes = [axes]

    for i, target_t in enumerate(time_points):
        ax = axes[i]
        idx = int(np.argmin(np.abs(t - target_t)))
        actual_t = t[idx]

        ax.plot(x, u_exact[idx, :], "k-", label="Analytical", linewidth=2.0)
        ax.plot(x, u_pinn[idx, :], "r--", label="PINN", linewidth=1.8)
        if u_fdm is not None:
            ax.plot(x, u_fdm[idx, :], "b:", label="FDM (C-N)", linewidth=2.0)

        ax.set_title(f"$t = {actual_t:.2f}$")
        ax.set_xlabel("Space $x$")
        if i == 0:
            ax.set_ylabel("Temperature $u(x, t)$")
            ax.legend(frameon=True, facecolor="white", edgecolor="none")

    fig.suptitle("Spatial Profile Evolution across Time Slices", y=1.02)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_loss(
    history: Dict[str, List[float]],
    output_path: Path | str
) -> None:
    """Plot multi-component training loss convergence on logarithmic scale."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

    epochs = history.get("epoch", list(range(1, len(history["total_loss"]) + 1)))
    ax.semilogy(epochs, history["total_loss"], "k-", label="Total Loss $\\mathcal{L}_{\\mathrm{total}}$", linewidth=2.0)
    ax.semilogy(epochs, history["loss_pde"], "b--", label="PDE Residual $\\mathcal{L}_{\\mathrm{pde}}$", linewidth=1.5)
    ax.semilogy(epochs, history["loss_ic"], "g-.", label="Initial Cond. $\\mathcal{L}_{\\mathrm{ic}}$", linewidth=1.5)
    ax.semilogy(epochs, history["loss_bc"], "m:", label="Boundary Cond. $\\mathcal{L}_{\\mathrm{bc}}$", linewidth=1.5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss [Log Scale]")
    ax.set_title("Physics-Informed Optimization Loss Convergence")
    ax.legend(frameon=True, facecolor="white", edgecolor="none")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_error_over_time(
    t: np.ndarray,
    u_exact: np.ndarray,
    u_pinn: np.ndarray,
    output_path: Path | str
) -> None:
    """Plot spatial RMSE and Relative L2 error evolution over time t."""
    set_plot_style()
    rmse_t = []
    rel_l2_t = []

    for idx in range(len(t)):
        true_slice = u_exact[idx, :]
        pred_slice = u_pinn[idx, :]
        diff = true_slice - pred_slice
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        norm_true = float(np.linalg.norm(true_slice))
        rel_l2 = float(np.linalg.norm(diff) / norm_true) if norm_true > 1e-8 else 0.0

        rmse_t.append(rmse)
        rel_l2_t.append(rel_l2)

    fig, ax1 = plt.subplots(figsize=(7, 4.5), dpi=300)
    ax2 = ax1.twinx()

    l1 = ax1.plot(t, rmse_t, "b-", label="Spatial RMSE", linewidth=2.0)
    l2 = ax2.plot(t, rel_l2_t, "r--", label="Spatial Rel $L_2$", linewidth=2.0)

    ax1.set_xlabel("Time $t$ [dimensionless]")
    ax1.set_ylabel("Spatial RMSE", color="b")
    ax2.set_ylabel("Spatial Relative $L_2$ Error", color="r")
    ax1.tick_params(axis="y", labelcolor="b")
    ax2.tick_params(axis="y", labelcolor="r")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)
    ax1.set_title("Temporal Evolution of Spatial Error Metrics")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def plot_baseline_comparison(
    pinn_metrics: Dict[str, float],
    fdm_metrics: Dict[str, float],
    output_path: Path | str
) -> None:
    """Bar chart comparing validation errors between PINN and Crank-Nicolson FDM."""
    set_plot_style()
    metrics_to_plot = ["mae", "rmse", "relative_l2", "max_absolute_error"]
    display_names = ["MAE", "RMSE", "Rel $L_2$", "$L_\\infty$ Max"]

    pinn_vals = [pinn_metrics[m] for m in metrics_to_plot]
    fdm_vals = [fdm_metrics[m] for m in metrics_to_plot]

    x = np.arange(len(display_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    ax.bar(x - width/2, pinn_vals, width, label="PINN", color="#d62728", alpha=0.85)
    ax.bar(x + width/2, fdm_vals, width, label="Crank-Nicolson FDM", color="#1f77b4", alpha=0.85)

    ax.set_ylabel("Error Value [Log Scale]")
    ax.set_yscale("log")
    ax.set_title("Quantitative Error Comparison: PINN vs. Classical FDM")
    ax.set_xticks(x)
    ax.set_xticklabels(display_names)
    ax.legend(frameon=True, facecolor="white")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)


def generate_all_figures(
    benchmark_data: Dict,
    history: Dict[str, List[float]],
    figures_dir: Path | str
) -> Dict[str, str]:
    """Generate and save all 7 publication-quality scientific figures."""
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    grid = benchmark_data["grid"]
    X, T = grid["X"], grid["T"]
    x, t = grid["x"], grid["t"]
    u_exact = benchmark_data["u_exact"]
    u_pinn = benchmark_data["u_pinn"]
    u_fdm = benchmark_data.get("u_fdm")
    abs_error = np.abs(u_exact - u_pinn)

    paths = {
        "analytical": fig_dir / "analytical_solution.png",
        "pinn": fig_dir / "pinn_solution.png",
        "absolute_error": fig_dir / "absolute_error.png",
        "solution_comparison": fig_dir / "solution_comparison.png",
        "training_loss": fig_dir / "training_loss.png",
        "error_over_time": fig_dir / "error_over_time.png",
        "baseline_comparison": fig_dir / "baseline_comparison.png",
    }

    # 1. Analytical Solution Heatmap
    plot_2d_heatmap(
        X, T, u_exact,
        title="Exact Analytical Solution: $u(x, t) = \\sin(\\pi x) \\exp(-\\alpha \\pi^2 t)$",
        output_path=paths["analytical"],
        vmin=0.0, vmax=1.0
    )

    # 2. PINN Solution Heatmap
    plot_2d_heatmap(
        X, T, u_pinn,
        title="Physics-Informed Neural Network Prediction $\\hat{u}(x, t)$",
        output_path=paths["pinn"],
        vmin=0.0, vmax=1.0
    )

    # 3. Absolute Error Heatmap
    plot_absolute_error_heatmap(
        X, T, abs_error,
        output_path=paths["absolute_error"]
    )

    # 4. Time Slice Comparisons
    time_slices = [0.0, 0.10, 0.25, 0.50, 1.0]
    plot_time_slices(
        x, t, u_exact, u_pinn, u_fdm,
        time_points=time_slices,
        output_path=paths["solution_comparison"]
    )

    # 5. Training Loss Curves
    if history and "total_loss" in history and len(history["total_loss"]) > 0:
        plot_training_loss(history, output_path=paths["training_loss"])

    # 6. Error Over Time
    plot_error_over_time(t, u_exact, u_pinn, output_path=paths["error_over_time"])

    # 7. Baseline Comparison
    if u_fdm is not None:
        plot_baseline_comparison(
            benchmark_data["pinn"]["metrics"],
            benchmark_data["fdm"]["metrics"],
            output_path=paths["baseline_comparison"]
        )

    return {k: str(v) for k, v in paths.items()}
