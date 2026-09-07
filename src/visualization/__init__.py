"""Scientific visualization package for PDE solutions and PINN diagnostics."""
from src.visualization.plots import (
    plot_2d_heatmap,
    plot_absolute_error_heatmap,
    plot_time_slices,
    plot_training_loss,
    plot_error_over_time,
    plot_baseline_comparison,
    generate_all_figures,
)

__all__ = [
    "plot_2d_heatmap",
    "plot_absolute_error_heatmap",
    "plot_time_slices",
    "plot_training_loss",
    "plot_error_over_time",
    "plot_baseline_comparison",
    "generate_all_figures",
]
