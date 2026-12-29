# Physics-Informed Neural Network Lab

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Arashsyberbrother/physics-informed-neural-network-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Arashsyberbrother/physics-informed-neural-network-lab/actions/workflows/ci.yml)

Benchmarking a PyTorch Physics-Informed Neural Network (PINN) against the exact analytical solution and a 2nd-order Crank–Nicolson finite-difference solver for the 1D transient heat equation:

$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in (0, 1),\; t \in (0, 1),\; \alpha = 0.4$$

with $u(x,0) = \sin(\pi x)$ and $u(0,t) = u(1,t) = 0$, whose exact solution is $u^*(x, t) = \sin(\pi x)\exp(-\alpha \pi^2 t)$.

## Results (101 × 101 Evaluation Grid)

![1D Heat Equation Benchmark Comparison](./results/figures/solution_comparison.png)

| Method | Relative $L_2$ Error | RMSE | MAE | Max Error ($L_\infty$) | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PINN (4×64 MLP, 2500 epochs)** | $9.062 \times 10^{-3}$ (0.91%) | $2.302 \times 10^{-3}$ | $1.876 \times 10^{-3}$ | $9.026 \times 10^{-3}$ | ~265 s (CPU train) |
| **Crank–Nicolson FDM** | $3.279 \times 10^{-5}$ (0.003%) | $8.331 \times 10^{-6}$ | $6.820 \times 10^{-6}$ | $1.752 \times 10^{-5}$ | ~18 ms |

Metrics are recorded in [`results/metrics/evaluation_metrics.json`](./results/metrics/evaluation_metrics.json).

## Setup & Usage

```bash
git clone https://github.com/Arashsyberbrother/physics-informed-neural-network-lab.git
cd physics-informed-neural-network-lab
python -m venv .venv && .venv\Scripts\activate   # or: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run tests and scripts:

```bash
# Run test suite (19 tests)
pytest

# Run Crank-Nicolson baseline study
python scripts/run_baseline.py

# Train PINN (quick: 500 epochs; research: 2500 epochs)
python scripts/train_heat_equation.py --config experiments/heat_equation/quick_experiment.yaml
python scripts/train_heat_equation.py --config experiments/heat_equation/research_experiment.yaml

# Evaluate saved checkpoint and regenerate plots
python scripts/evaluate_heat_equation.py --checkpoint results/checkpoints/heat_equation_research_model.pt
```

## Documentation

- [Mathematical formulation & autograd residuals](docs/mathematical_formulation.md)
- [Crank–Nicolson discretization & stability](docs/numerical_methods.md)

## Limitations & Notes

- **Accuracy & speed trade-off:** On this 1D linear problem, Crank–Nicolson is ~15,000× faster and ~275× more accurate than the PINN. PINNs are not competitive with classical solvers on low-dimensional linear forward PDEs; this benchmark is meant for studying autograd residuals, collocation sampling, and loss-balancing behavior.
- **Optimization:** Training uses unweighted Adam (`1e-3` with cosine decay) without L-BFGS fine-tuning or adaptive loss weights, which limits final accuracy to ~1% relative $L_2$.

## License

MIT — see [LICENSE](LICENSE).
