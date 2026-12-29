# Physics-Informed Neural Network Lab

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-31011/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13.0-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/Arashsyberbrother/physics-informed-neural-network-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Arashsyberbrother/physics-informed-neural-network-lab/actions/workflows/ci.yml)

A rigorous, reproducible computational physics and scientific machine learning laboratory benchmarking **Physics-Informed Neural Networks (PINNs)** against both exact analytical solutions and classical finite-difference numerical methods for partial differential equations (PDEs).

---

## Example Validation Result

![1D Heat Equation Benchmark Comparison](./results/figures/solution_comparison.png)

| Analytical Ground Truth | PINN Prediction | Pointwise Absolute Error |
| :---: | :---: | :---: |
| ![Analytical Ground Truth](./results/figures/analytical_solution.png) | ![PINN Prediction](./results/figures/pinn_solution.png) | ![Pointwise Absolute Error](./results/figures/absolute_error.png) |

| Metric | Analytical Benchmark | PINN Prediction (Research Model) | Crank–Nicolson FDM Baseline |
| :--- | :---: | :---: | :---: |
| **Relative $L_2$ Error** | 0.00% (Exact) | **$9.0619 \times 10^{-3}$ (0.91%)** | $3.2792 \times 10^{-5}$ (0.003%) |
| **Root Mean Squared Error (RMSE)** | 0.0000 | **$2.3021 \times 10^{-3}$** | $8.3307 \times 10^{-6}$ |
| **Mean Absolute Error (MAE)** | 0.0000 | **$1.8756 \times 10^{-3}$** | $6.8204 \times 10^{-6}$ |
| **Maximum Pointwise Error ($L_\infty$)** | 0.0000 | **$9.0255 \times 10^{-3}$** | $1.7521 \times 10^{-5}$ |

> **Validation Summary**: Across the $101 \times 101$ spatio-temporal evaluation grid ($N = 10,201$ verification points), the Physics-Informed Neural Network resolves the 1D transient heat equation with a relative $L_2$ error under 1% against the closed-form analytical benchmark $u^*(x, t) = \sin(\pi x) \exp(-\alpha \pi^2 t)$.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Motivation](#2-motivation)
3. [Scientific Background](#3-scientific-background)
4. [Heat Equation](#4-heat-equation)
5. [PINN Methodology](#5-pinn-methodology)
6. [Mathematical Formulation](#6-mathematical-formulation)
7. [Network Architecture](#7-network-architecture)
8. [Loss Function](#8-loss-function)
9. [Training Procedure](#9-training-procedure)
10. [Validation Method](#10-validation-method)
11. [Numerical Baseline](#11-numerical-baseline)
12. [Results](#12-results)
13. [Error Analysis](#13-error-analysis)
14. [Reproducibility](#14-reproducibility)
15. [Installation](#15-installation)
16. [Usage](#16-usage)
17. [Project Structure](#17-project-structure)
18. [Limitations](#18-limitations)
19. [Future Work](#19-future-work)
20. [References](#20-references)
21. [Citation](#21-citation)
22. [License](#22-license)

---

## 1. Project Overview

The **Physics-Informed Neural Network Lab** is an open-source scientific computing and deep learning project designed to demonstrate, benchmark, and critically evaluate the capability of neural networks to solve initial-boundary value problems (IBVPs) governed by partial differential equations.

Targeted as an undergraduate computational research portfolio project at the intersection of **Engineering, Computational Physics, Applied Mathematics, and Scientific Machine Learning (SciML)**, the laboratory implements:
- A PyTorch-based Physics-Informed Neural Network using exact automatic differentiation (autograd).
- A textbook analytical benchmark for ground-truth validation ($u^*(x, t) = \sin(\pi x) e^{-\alpha \pi^2 t}$).
- A classical 2nd-order implicit Crank-Nicolson finite difference baseline with stability and monotonicity analysis.
- Automated error evaluation metrics (MAE, MSE, RMSE, Relative $L_2$, $L_\infty$).
- Publication-quality scientific figures.
- Automated testing verifying derivative correctness, boundary constraints, and numerical convergence.

---

## 2. Motivation

Traditional computational physics relies extensively on classical grid-based numerical methods such as the Finite Difference Method (FDM), Finite Element Method (FEM), and Finite Volume Method (FVM). While exceptionally mature, highly optimized, and mathematically rigorous, classical methods face key challenges:
1. **Curse of Dimensionality**: High-dimensional state spaces (e.g. Boltzmann neutron transport, multi-species plasma kinetics, molecular dynamics) suffer exponential scaling in mesh generation and storage.
2. **Inverse Problems & Parameter Estimation**: Identifying unknown transport coefficients from sparse empirical sensor observations is often ill-posed and computationally arduous in standard numerical frameworks.
3. **Mesh Generation Overhead**: Discretizing intricate 3D CAD geometries requires complex, non-trivial unstructured meshing pipelines.

Physics-Informed Neural Networks (PINNs) provide a mesh-free paradigm where physical governing laws are directly embedded into the training loss via automatic differentiation. 

> **Scientific Positioning**: PINNs are **not** an automatic replacement for classical methods on well-conditioned, low-dimensional forward problems. On simple 1D linear diffusion problems, optimized classical solvers are orders of magnitude faster and achieve round-off precision. However, understanding the exact error behavior, optimization dynamics, and computational trade-offs of PINNs on a standard 1D benchmark is essential before applying them to complex inverse or coupled multiphysics problems.

---

## 3. Scientific Background

Scientific Machine Learning merges physical principles with modern data-driven architectures. Rather than treating neural networks as pure black-box regression models requiring extensive labelled datasets, PINNs constrain optimization to the manifold of physically admissible states by penalizing differential operator residuals:

$$
\mathcal{N}[u] = 0
$$

Through algorithmic automatic differentiation (autograd), gradients with respect to coordinates $(x, t)$ are evaluated via exact chain-rule propagation on computational graphs. While automatic differentiation avoids finite-difference truncation error in derivative evaluation, the PINN solution still incurs function approximation error (finite network capacity), optimization error (non-convex loss landscape), and generalization error (finite collocation sampling).

---

## 4. Heat Equation

We evaluate the canonical 1D transient heat conduction equation governing thermal diffusion through a homogeneous, isotropic medium:

$$
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in (0, 1), \quad t \in (0, 1)
$$

where:
- $u(x, t)$ represents the dimensionless temperature field.
- $\alpha$ is the thermal diffusivity coefficient (default: $\alpha = 0.4$).
- Initial Condition: $u(x, 0) = \sin(\pi x)$.
- Dirichlet Boundary Conditions: $u(0, t) = 0$ and $u(1, t) = 0$.

### Analytical Ground Truth
Using separation of variables, the unique closed-form analytical solution is:

$$
u^*(x, t) = \sin(\pi x) \exp(-\alpha \pi^2 t)
$$

---

## 5. PINN Methodology

The PINN methodology proceeds in four steps:
1. **Network Parameterization**: Represent the unknown field $u(x, t)$ by a multi-layer perceptron $\hat{u}_\theta(x, t)$ parameterized by synaptic weights and biases $\theta$.
2. **Continuous Spatio-Temporal Sampling**: Sample coordinates in the interior domain, at the initial boundary, and along spatial boundaries using Latin Hypercube Sampling (LHS).
3. **Autograd Differential Residuals**: Pass coordinate tensors through the network with gradient tracking enabled, evaluating $\partial \hat{u}_\theta/\partial t$ and $\partial^2 \hat{u}_\theta/\partial x^2$ with machine precision.
4. **Constrained Gradient Descent**: Formulate a composite multi-objective loss function and update $\theta$ via gradient descent (Adam) with learning rate annealing.

---

## 6. Mathematical Formulation

### Autograd Derivation
Let $\hat{u}_\theta(x, t)$ be the neural network output. Using PyTorch reverse-mode automatic differentiation:

$$
\frac{\partial \hat{u}_\theta}{\partial t} = \nabla_t \hat{u}_\theta(x, t)
$$

$$
\frac{\partial \hat{u}_\theta}{\partial x} = \nabla_x \hat{u}_\theta(x, t), \quad \frac{\partial^2 \hat{u}_\theta}{\partial x^2} = \nabla_x \left( \frac{\partial \hat{u}_\theta}{\partial x} \right)
$$

The governing PDE residual is:

$$
f_\theta(x, t) \equiv \frac{\partial \hat{u}_\theta}{\partial t} - \alpha \frac{\partial^2 \hat{u}_\theta}{\partial x^2}
$$

For an exact physical solution, $f_\theta(x, t) = 0$ everywhere in $\Omega = (0, 1) \times (0, 1)$.

---

## 7. Network Architecture

The default network architecture is a fully connected Multi-Layer Perceptron (MLP):
- **Input layer**: 2 neurons (spatial coordinate $x$, temporal coordinate $t$)
- **Hidden layers**: 4 hidden layers
- **Neurons per hidden layer**: 64 neurons
- **Activation function**: Hyperbolic Tangent ($\tanh$), ensuring continuous second derivatives $\mathcal{C}^2$
- **Output layer**: 1 neuron (predicted scalar temperature $\hat{u}_\theta$)
- **Weight Initialization**: Glorot / Xavier Normal initialization (`torch.nn.init.xavier_normal_`), biases set to zero.

All architectural hyperparameters are completely decoupled into `src/pinn/config.py` and configurable via YAML files.

---

## 8. Loss Function

The total objective function is a weighted linear combination of three distinct mean-squared error penalties:

$$
\mathcal{L}_{\text{total}} = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}}
$$

### 1. PDE Residual Loss ($N_f$ collocation points)

$$
\mathcal{L}_{\text{PDE}} = \frac{1}{N_f} \sum_{i=1}^{N_f} \left| \frac{\partial \hat{u}_\theta}{\partial t}(x_f^i, t_f^i) - \alpha \frac{\partial^2 \hat{u}_\theta}{\partial x^2}(x_f^i, t_f^i) \right|^2
$$

### 2. Initial Condition Loss ($N_0$ points at $t = 0$)

$$
\mathcal{L}_{\text{IC}} = \frac{1}{N_0} \sum_{j=1}^{N_0} \left| \hat{u}_\theta(x_0^j, 0) - \sin(\pi x_0^j) \right|^2
$$

### 3. Boundary Condition Loss ($N_b$ points at $x \in \{0, 1\}$)

$$
\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \sum_{k=1}^{N_b} \left( \left| \hat{u}_\theta(0, t_b^k) \right|^2 + \left| \hat{u}_\theta(1, t_b^k) \right|^2 \right)
$$

Weights are set to $\lambda_{\text{PDE}} = 1.0$, $\lambda_{\text{IC}} = 1.0$, $\lambda_{\text{BC}} = 1.0$ by default.

---

## 9. Training Procedure

- **Optimizer**: Adam ($\beta_1 = 0.9, \beta_2 = 0.999$, $\epsilon = 10^{-8}$)
- **Initial Learning Rate**: $\eta_0 = 10^{-3}$
- **Learning Rate Schedule**: Cosine Annealing decay down to $\eta_{\min} = 10^{-6}$
- **Point Sampling Strategy**: Latin Hypercube Sampling (LHS) via `scipy.stats.qmc` ensuring uniform space-filling properties without clustering.
- **Device Support**: Automatic hardware detection (`cuda`, `mps`, or `cpu`). Training on standard CPU completes in ~4.4 minutes.

---

## 10. Validation Method

We assess accuracy across a high-resolution, uniform spatio-temporal validation grid ($N_x = 101, N_t = 101$, total $N = 10,201$ verification points) against the exact analytical solution $u^*(x, t)$.

We compute five standard scientific error metrics over the $N$ evaluation points $(x_i, t_i)$:

- **Mean Absolute Error (MAE)**:
$$
\text{MAE} = \frac{1}{N} \sum_{i=1}^N \left| u^*(x_i, t_i) - \hat{u}_\theta(x_i, t_i) \right|
$$

- **Mean Squared Error (MSE)**:
$$
\text{MSE} = \frac{1}{N} \sum_{i=1}^N \left| u^*(x_i, t_i) - \hat{u}_\theta(x_i, t_i) \right|^2
$$

- **Root Mean Squared Error (RMSE)**:
$$
\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{N} \sum_{i=1}^N \left| u^*(x_i, t_i) - \hat{u}_\theta(x_i, t_i) \right|^2}
$$

- **Relative $L_2$ Error**:
$$
\text{Relative } L_2 = \frac{\|u^* - \hat{u}_\theta\|_2}{\|u^*\|_2} = \frac{\sqrt{\sum_{i=1}^N |u^*(x_i, t_i) - \hat{u}_\theta(x_i, t_i)|^2}}{\sqrt{\sum_{i=1}^N |u^*(x_i, t_i)|^2}}
$$

- **Maximum Absolute Error ($L_\infty$)**:
$$
L_\infty = \max_{1 \le i \le N} \left| u^*(x_i, t_i) - \hat{u}_\theta(x_i, t_i) \right|
$$

---

## 11. Numerical Baseline

We implement the 2nd-order implicit **Crank-Nicolson** finite difference scheme for comparison:

$$
\frac{u_i^{n+1} - u_i^n}{\Delta t} = \frac{\alpha}{2} \left[ \frac{u_{i+1}^{n+1} - 2u_i^{n+1} + u_{i-1}^{n+1}}{\Delta x^2} + \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2} \right]
$$

Letting $r = \frac{\alpha \Delta t}{\Delta x^2}$, the interior node system forms a tridiagonal system $\mathbf{A} \mathbf{u}^{n+1} = \mathbf{B} \mathbf{u}^n$ solved via banded linear elimination (`scipy.linalg.solve_banded`).

### Stability & Monotonicity Qualification

### 1. A-Stability (Unconditional $L_2$ Stability)
The von Neumann amplification factor for the linear diffusion equation is:

$$
\xi(\theta) = \frac{1 - 2r \sin^2(\theta/2)}{1 + 2r \sin^2(\theta/2)}, \quad \text{where } r = \frac{\alpha \Delta t}{\Delta x^2}
$$

Because $r > 0$ and $\sin^2(\theta/2) \ge 0$, it follows that $-1 < \xi(\theta) \le 1$ for all spatial wavenumbers $\theta = k \Delta x$ and all mesh ratios $r > 0$. Therefore, $|\xi(\theta)| \le 1$ unconditionally, proving that the Crank–Nicolson scheme is **A-stable** and unconditionally stable in the $L_2$ sense.

### 2. High-Frequency Amplification & Spurious Oscillations
Although stable, Crank–Nicolson is **not L-stable**. For the highest-frequency spatial Fourier mode ($\theta = \pi$, corresponding to grid-scale alternating modes), the amplification factor simplifies to:

$$
\xi(\pi) = \frac{1 - 2r}{1 + 2r}
$$

When $r > 1$, $\xi(\pi)$ becomes negative ($\xi(\pi) < 0$). In the limit:

$$
\text{as } r \to \infty, \quad \xi(\pi) \to -1, \quad \text{while } |\xi(\pi)| \to 1
$$

While the magnitude remains bounded by unity ($|\xi| \le 1$, preserving $L_2$ stability), the negative sign causes high-frequency error components to alternate in sign at consecutive time steps, yielding non-physical spurious oscillations rather than smooth monotonic decay.

### 3. Monotonicity Criterion
To guarantee strict monotonicity and prevent high-frequency oscillations for arbitrary initial conditions containing non-smooth data or sharp gradients, the mesh ratio must satisfy:

$$
r = \frac{\alpha \Delta t}{\Delta x^2} \le 1 \implies \Delta t \le \frac{\Delta x^2}{\alpha}
$$

This condition serves as a **sufficient monotonicity criterion**, *not* as the overall numerical stability condition (which remains unconditional).

### 4. Smooth Sine Initial Condition
For our canonical benchmark with initial condition $u(x, 0) = \sin(\pi x)$, only the fundamental Fourier mode ($\theta = \pi \Delta x \ll 1$) has non-zero amplitude; high-frequency modes ($\theta \approx \pi$) are absent. For this fundamental mode, $\xi(\theta) > 0$ remains strictly positive and smooth. Consequently, the scheme exhibits textbook second-order convergence $\mathcal{O}(\Delta x^2 + \Delta t^2)$ without visible spurious oscillations, even when operating in the non-monotonic parameter regime ($r = 40.0$).

---

## 12. Results

The following metrics represent actual empirical measurements obtained from running `scripts/train_heat_equation.py` and `scripts/evaluate_heat_equation.py` on the research configuration:

### Quantitative Comparison (Grid: $101 \times 101$, $N = 10,201$ points)

| Metric | PINN Prediction (Research Model) | Crank-Nicolson FDM Baseline |
|:---|:---:|:---:|
| **Mean Absolute Error (MAE)** | **$1.8756 \times 10^{-3}$** | $6.8204 \times 10^{-6}$ |
| **Mean Squared Error (MSE)** | **$5.2998 \times 10^{-6}$** | $6.9401 \times 10^{-11}$ |
| **Root Mean Squared Error (RMSE)** | **$2.3021 \times 10^{-3}$** | $8.3307 \times 10^{-6}$ |
| **Relative $L_2$ Error** | **$9.0619 \times 10^{-3}$ (0.91%)** | $3.2792 \times 10^{-5}$ (0.003%) |
| **Maximum Absolute Error ($L_\infty$)** | **$9.0255 \times 10^{-3}$** | $1.7521 \times 10^{-5}$ |
| **Inference / Solve Time**\* | **74.77 ms** | 18.44 ms |
| **Training Time (CPU)**\* | 264.85 s (~4.4 min) | *N/A (Direct solve)* |

*\* Measured on the development CPU; runtime is hardware- and environment-dependent.*

### Crank-Nicolson Convergence Study

Empirical convergence study generated by `scripts/run_baseline.py`:

| Grid ($N_x \times N_t$) | $\Delta x$ | $\Delta t$ | Mesh Ratio $r$ | Relative $L_2$ Error | RMSE | Monotonic Regime ($r \le 1$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $21 \times 21$ | 0.0500 | 0.0500 | 8.000 | $7.6028 \times 10^{-4}$ | $2.0043 \times 10^{-4}$ | False |
| $41 \times 41$ | 0.0250 | 0.0250 | 16.000 | $1.9916 \times 10^{-4}$ | $5.1319 \times 10^{-5}$ | False |
| $81 \times 81$ | 0.0125 | 0.0125 | 32.000 | $5.0992 \times 10^{-5}$ | $1.2985 \times 10^{-5}$ | False |
| $161 \times 161$ | 0.0063 | 0.0063 | 64.000 | $1.2903 \times 10^{-5}$ | $3.2661 \times 10^{-6}$ | False |
| $321 \times 321$ | 0.0031 | 0.0031 | 128.000 | $3.2453 \times 10^{-6}$ | $8.1901 \times 10^{-7}$ | False |

Halving $\Delta x$ and $\Delta t$ consistently reduces the RMSE by a factor of $\approx 3.98$, verifying second-order convergence $\mathcal{O}(\Delta x^2 + \Delta t^2)$.

---

## 13. Error Analysis

### Visual Diagnostics

1. **Training Loss Convergence**:
   ![Training Loss](results/figures/training_loss.png)
   Total loss converges smoothly across 2,500 epochs from $1.15 \times 10^{-1}$ down to $9.94 \times 10^{-5}$. The PDE residual, initial condition, and boundary condition components decay in tandem.

2. **Spatial Temperature Profiles Across Time Slices**:
   ![Solution Comparison](results/figures/solution_comparison.png)
   Profiles at $t = 0.0, 0.10, 0.25, 0.50, 1.0$ show good agreement between Analytical, PINN, and Crank-Nicolson solutions.

3. **Temporal Evolution of Spatial Error**:
   ![Error Over Time](results/figures/error_over_time.png)
   Spatial RMSE remains bounded below $0.003$ throughout the simulation duration.

4. **Comparative Error Summary**:
   ![Baseline Comparison](results/figures/baseline_comparison.png)

---

## 14. Reproducibility

This project adheres to strict reproducibility standards:
- **Deterministic Seeding**: Fixed random seeds (`seed: 42`) across Python `random`, NumPy, and PyTorch.
- **Self-Contained Configs**: Every experiment is serialized as a standalone YAML file.
- **Decoupled CLI Execution**: No graphical notebooks or interactive environments are required to execute or reproduce the benchmark.
- **Strict Verification**: All reported metrics and figures are generated directly from execution logs.

---

## 15. Installation

### Prerequisites
- Python 3.10 or 3.11
- Git

### Quick Setup

1. **Clone repository**:
```bash
git clone https://github.com/Arashsyberbrother/physics-informed-neural-network-lab.git
cd physics-informed-neural-network-lab
```

2. **Create virtual environment**:
```bash
python -m venv .venv
```

3. **Activate virtual environment**:
- **Windows** (PowerShell / Command Prompt):
```powershell
.venv\Scripts\activate
```
- **Linux / macOS**:
```bash
source .venv/bin/activate
```

4. **Install dependencies**:
```bash
pip install -r requirements.txt
```

---

## 16. Usage

### 1. Run Automated Test Suite
```bash
pytest tests/ -v
```

### 2. Run Crank-Nicolson Baseline Convergence Study
```bash
python scripts/run_baseline.py
```

### 3. Train PINN Model
```bash
# Quick experiment (~30 seconds on CPU):
python scripts/train_heat_equation.py --config experiments/heat_equation/quick_experiment.yaml

# Research experiment (~4.4 minutes on CPU):
python scripts/train_heat_equation.py --config experiments/heat_equation/research_experiment.yaml
```

### 4. Evaluate Checkpoint & Generate Publication Figures
```bash
python scripts/evaluate_heat_equation.py --checkpoint results/checkpoints/heat_equation_research_model.pt
```

All generated figures will be stored in `results/figures/` and metrics in `results/metrics/`.

---

## 17. Project Structure

```
physics-informed-neural-network-lab/
├── src/
│   ├── pinn/
│   │   ├── __init__.py
│   │   ├── config.py             # Type-safe dataclass configurations with YAML serialization
│   │   ├── model.py              # Configurable MLP with Xavier normal initialization
│   │   ├── physics.py            # Analytical solution and autograd PDE residuals
│   │   ├── sampling.py           # Latin Hypercube and uniform space-time samplers
│   │   ├── losses.py             # Modular loss terms (PDE residual, IC, BC)
│   │   └── trainer.py            # Training engine, history tracking, checkpointing
│   ├── baseline/
│   │   ├── __init__.py
│   │   └── finite_difference.py  # 2nd-order Crank-Nicolson FDM solver
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py            # Scientific error metrics (MAE, MSE, RMSE, Rel L2, L_inf)
│   │   └── benchmark.py          # Unified multi-model benchmarking engine
│   └── visualization/
│       ├── __init__.py
│       └── plots.py              # Publication-quality plotting routines
├── experiments/
│   └── heat_equation/
│       ├── quick_experiment.yaml    # Rapid testing configuration (500 epochs)
│       └── research_experiment.yaml # Benchmark configuration (2500 epochs)
├── notebooks/
│   └── heat_equation_walkthrough.ipynb # Interactive visual demonstration
├── tests/
│   ├── test_model.py             # MLP architecture and forward shapes
│   ├── test_physics.py           # Analytical derivatives and autograd PDE residuals
│   ├── test_sampling.py          # Spatial-temporal point distributions and bounds
│   ├── test_baseline.py          # Crank-Nicolson accuracy and monotonicity flag
│   ├── test_metrics.py           # Metric calculation and tensor interoperability
│   └── test_training.py          # Single-step and multi-step optimization tests
├── scripts/
│   ├── train_heat_equation.py    # CLI entry point for PINN training
│   ├── evaluate_heat_equation.py # CLI evaluation and figure generation
│   └── run_baseline.py           # CLI benchmark runner comparing FDM vs Analytical
├── results/
│   ├── checkpoints/              # Serialized PyTorch models (.pt)
│   ├── metrics/                  # Evaluation and convergence JSON records
│   └── figures/                  # Publication-ready 300 DPI figures
├── docs/
│   ├── mathematical_formulation.md # Mathematical derivation and autograd equations
│   └── numerical_methods.md        # Crank-Nicolson discretization and stability analysis
├── requirements.txt
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

---

## 18. Limitations

1. **Computational Overhead on Forward Problems**: For simple 1D linear diffusion, classical Crank-Nicolson executes in ~18 ms, whereas PINN optimization required ~265 seconds on CPU.
2. **Spectral Bias**: Neural networks with standard activation functions exhibit spectral bias, learning low-frequency components rapidly while struggling with steep gradients or discontinuities.
3. **Hyperparameter Sensitivity**: The convergence of PINNs depends on balancing loss weights ($\lambda_{\text{PDE}}, \lambda_{\text{IC}}, \lambda_{\text{BC}}$). Gradient magnitude imbalances can lead to sub-optimal local minima.
4. **Optimization Landscape**: Non-convex optimization via gradient descent does not provide strict convergence guarantees comparable to matrix inversion in classical linear boundary value problems.

---

## 19. Future Work

The modular architecture of this lab is designed to accommodate several natural extensions:
- **Inverse Problems**: Estimating unknown thermal diffusivity $\alpha$ from noisy internal temperature sensor measurements.
- **Wave and Poisson Equations**: Extending `src/pinn/physics.py` to hyperbolic (wave equation $\partial^2 u/\partial t^2 = c^2 \partial^2 u/\partial x^2$) and elliptic systems.
- **Adaptive Collocation Sampling**: Implementing Residual-Based Adaptive Refinement (RAR) to concentrate collocation points in regions of high PDE residual.
- **Self-Adaptive Loss Weighting**: Implementing soft attention or gradient-norm adaptive balancing to dynamically tune $\lambda_{\text{PDE}}, \lambda_{\text{IC}}, \lambda_{\text{BC}}$.
- **Internal Heat Generation**: Modeling steady-state and transient volumetric source terms $S(x)$ representative of nuclear fuel pin conduction.

---

## 20. References

1. **Raissi, M., Perdikaris, P., & Karniadakis, G. E.** (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707. [DOI: 10.1016/j.jcp.2018.10.045](https://doi.org/10.1016/j.jcp.2018.10.045)
2. **Karniadakis, G. E., Kevrekidis, I. G., Lu, L., Perdikaris, P., Wang, S., & Yang, L.** (2021). Physics-informed machine learning. *Nature Reviews Physics*, 3(6), 422–440. [DOI: 10.1038/s42254-021-00314-5](https://doi.org/10.1038/s42254-021-00314-5)
3. **Lagaris, I. E., Likas, A., & Fotiadis, D. I.** (1998). Artificial neural networks for solving ordinary and partial differential equations. *IEEE Transactions on Neural Networks*, 9(5), 987–1000. [DOI: 10.1109/72.712178](https://doi.org/10.1109/72.712178)
4. **Crank, J., & Nicolson, P.** (1947). A practical method for numerical evaluation of solutions of partial differential equations of the heat-conduction type. *Mathematical Proceedings of the Cambridge Philosophical Society*, 43(1), 50–67. [DOI: 10.1017/S0305004100023197](https://doi.org/10.1017/S0305004100023197)
5. **Wang, S., Teng, Y., & Perdikaris, P.** (2021). Understanding and mitigating gradient pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081. [DOI: 10.1137/20M1336062](https://doi.org/10.1137/20M1336062)

---

## 21. Citation

If you use this benchmark, code, or methodology in academic research or coursework, please cite:

```bibtex
@software{pinn_heat_lab_2026,
  author = {Mohammadrezaei, Arash},
  title = {Physics-Informed Neural Network Lab: 1D Heat Equation Benchmark},
  year = {2026},
  url = {https://github.com/Arashsyberbrother/physics-informed-neural-network-lab},
  version = {0.1.0}
}
```

---

## 22. License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
