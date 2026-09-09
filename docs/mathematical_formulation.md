# Mathematical Formulation: 1D Transient Heat Equation and PINN Discretization

## 1. Governing Partial Differential Equation

The one-dimensional transient heat conduction equation describing thermal diffusion in a homogeneous, isotropic, slab geometry without volumetric heat sources is given by:

$$\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in (0, L), \quad t \in (0, T)$$

where:
- $u(x, t)$ is the spatial-temporal temperature distribution $[K]$ (or normalized dimensionless temperature).
- $\alpha = \frac{k}{\rho c_p}$ is the thermal diffusivity $[\text{m}^2/\text{s}]$, with $k$ denoting thermal conductivity, $\rho$ mass density, and $c_p$ specific heat capacity.
- $x \in [0, 1]$ is the normalized spatial coordinate.
- $t \in [0, 1]$ is the normalized temporal duration.

### 1.1 Initial and Boundary Conditions

We specify a Dirichlet Initial-Boundary Value Problem (IBVP):
- **Initial Condition (IC)** at $t = 0$:
  $$u(x, 0) = u_0(x) = \sin(\pi x), \quad \forall x \in [0, 1]$$
- **Dirichlet Boundary Conditions (BC)** at $x = 0$ and $x = 1$:
  $$u(0, t) = 0, \quad u(1, t) = 0, \quad \forall t \in [0, 1]$$

---

## 2. Analytical Ground Truth Solution

By the separation of variables $u(x, t) = X(x) T(t)$:
$$\frac{T'(t)}{\alpha T(t)} = \frac{X''(x)}{X(x)} = -\lambda^2$$

Applying the homogeneous Dirichlet conditions $X(0) = X(1) = 0$, the spatial eigenfunctions and eigenvalues are:
$$X_n(x) = \sin(n \pi x), \quad \lambda_n = n \pi, \quad n \in \mathbb{N}^+$$

The temporal decay corresponds to:
$$T_n(t) = \exp(-\alpha (n\pi)^2 t)$$

Given the fundamental harmonic initial condition $u(x, 0) = \sin(\pi x)$ ($n = 1$), the unique analytical solution is:

$$u^*(x, t) = \sin(\pi x) \exp(-\alpha \pi^2 t)$$

### Exact Analytical Derivatives
To verify the automatic differentiation engine, the analytical derivatives are:
$$\frac{\partial u^*}{\partial t} = -\alpha \pi^2 \sin(\pi x) \exp(-\alpha \pi^2 t)$$
$$\frac{\partial u^*}{\partial x} = \pi \cos(\pi x) \exp(-\alpha \pi^2 t)$$
$$\frac{\partial^2 u^*}{\partial x^2} = -\pi^2 \sin(\pi x) \exp(-\alpha \pi^2 t)$$

Substituting into the differential operator:
$$\mathcal{N}[u^*] \equiv \frac{\partial u^*}{\partial t} - \alpha \frac{\partial^2 u^*}{\partial x^2} = \left(-\alpha \pi^2 \sin(\pi x) + \alpha \pi^2 \sin(\pi x)\right) \exp(-\alpha \pi^2 t) \equiv 0$$

---

## 3. Physics-Informed Neural Network (PINN) Formulation

A neural network parameterized by synaptic weights and biases $\theta$ acts as a universal function approximator:
$$u_\theta(x, t) \approx u(x, t)$$

### 3.1 Automatic Differentiation Residual
Rather than approximating spatial and temporal derivatives via truncated numerical stencils (e.g. finite differences), PINNs leverage algorithmic automatic differentiation (autograd) via the chain rule to evaluate exact spatial and temporal gradients with machine precision:

$$f_\theta(x, t) \equiv \frac{\partial u_\theta}{\partial t} - \alpha \frac{\partial^2 u_\theta}{\partial x^2}$$

While autograd avoids finite-difference truncation error in derivative evaluation, the PINN solution remains subject to function approximation error (finite network capacity), optimization error (non-convex loss landscape), and generalization error (finite collocation sampling).

### 3.2 Multi-Objective Loss Function
The network parameters $\theta^*$ are determined by minimizing the composite loss:
$$\theta^* = \arg\min_\theta \mathcal{L}_{\text{total}}(\theta)$$

$$\mathcal{L}_{\text{total}} = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}}$$

where:
1. **PDE Residual Loss**: Enforces governing physical laws across $N_f$ interior domain collocation points:
   $$\mathcal{L}_{\text{PDE}} = \frac{1}{N_f} \sum_{i=1}^{N_f} \left| \frac{\partial u_\theta}{\partial t}(x_f^i, t_f^i) - \alpha \frac{\partial^2 u_\theta}{\partial x^2}(x_f^i, t_f^i) \right|^2$$

2. **Initial Condition Loss**: Enforces the initial temperature profile across $N_0$ initial points:
   $$\mathcal{L}_{\text{IC}} = \frac{1}{N_0} \sum_{j=1}^{N_0} \left| u_\theta(x_0^j, 0) - \sin(\pi x_0^j) \right|^2$$

3. **Boundary Condition Loss**: Enforces Dirichlet wall conditions across $N_b$ boundary points:
   $$\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \sum_{k=1}^{N_b} \left( |u_\theta(0, t_b^k)|^2 + |u_\theta(1, t_b^k)|^2 \right)$$
