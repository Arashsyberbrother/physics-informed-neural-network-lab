# Numerical Methods & Classical Finite Difference Benchmark

## 1. The Crank-Nicolson Discretization

The classical baseline implements the Crank-Nicolson finite difference scheme, an implicit method that averages the spatial central difference operator at time level $n$ and $n+1$:

$$\frac{u_i^{n+1} - u_i^n}{\Delta t} = \frac{\alpha}{2} \left[ \frac{u_{i+1}^{n+1} - 2u_i^{n+1} + u_{i-1}^{n+1}}{\Delta x^2} + \frac{u_{i+1}^n - 2u_i^n + u_{i-1}^n}{\Delta x^2} \right]$$

Defining the dimensionless mesh ratio:
$$r = \frac{\alpha \Delta t}{\Delta x^2}$$

Rearranging for interior nodes $i = 1, \dots, N_x-2$:
$$-\frac{r}{2} u_{i-1}^{n+1} + (1 + r) u_i^{n+1} - \frac{r}{2} u_{i+1}^{n+1} = \frac{r}{2} u_{i-1}^n + (1 - r) u_i^n + \frac{r}{2} u_{i+1}^n$$

In matrix form:
$$\mathbf{A} \mathbf{u}^{n+1} = \mathbf{B} \mathbf{u}^n + \mathbf{b}_{\text{bc}}$$

where $\mathbf{A}$ and $\mathbf{B}$ are tridiagonal matrices of size $(N_x - 2) \times (N_x - 2)$, and $\mathbf{b}_{\text{bc}} = \mathbf{0}$ for homogeneous Dirichlet boundary conditions.

---

## 2. Stability and Monotonicity Analysis

1. **A-Stability (Unconditional $L_2$ Stability)**:
   Assuming Fourier spatial modes $u_j^n = \xi^n e^{i k j \Delta x}$, the von Neumann amplification factor is:
   $$\xi(\theta) = \frac{1 - 2r \sin^2(\theta/2)}{1 + 2r \sin^2(\theta/2)}, \quad \theta = k \Delta x$$
   Since $r > 0$ and $\sin^2(\theta/2) \ge 0$, it follows that $-1 < \xi(\theta) \le 1$ for all spatial wavenumbers $\theta$ and all mesh ratios $r > 0$. Thus, $|\xi(\theta)| \le 1$ unconditionally. Crank–Nicolson is **A-stable** for the linear diffusion equation (unconditionally stable in the $L_2$ sense).

2. **High-Frequency Amplification & Spurious Oscillations**:
   A critical nuance in numerical analysis is that Crank–Nicolson is **not L-stable**:
   $$\lim_{r \to \infty} \xi(\pi) = \lim_{r \to \infty} \frac{1 - 2r}{1 + 2r} = -1$$
   For the highest-frequency spatial Fourier mode ($\theta = \pi$), the amplification factor simplifies to $\xi(\pi) = \frac{1 - 2r}{1 + 2r}$, which becomes negative when $r > 1$. As $r \to \infty$, $\xi(\pi) \to -1$ while $|\xi(\pi)| \to 1$. While the magnitude remains bounded by unity ($|\xi| \le 1$) preserving $L_2$ stability, the alternating negative sign produces non-physical temporal oscillations across consecutive time steps.

3. **Monotonicity Criterion**:
   To guarantee strict monotonicity and prevent high-frequency oscillations for arbitrary initial conditions containing non-smooth data or sharp gradients, the mesh ratio must satisfy:
   $$r = \frac{\alpha \Delta t}{\Delta x^2} \le 1 \implies \Delta t \le \frac{\Delta x^2}{\alpha}$$
   This condition serves as a **sufficient monotonicity criterion**, *not* as the general stability condition (which remains unconditional).

4. **Smooth Initial Condition**:
   For smooth initial conditions such as $u(x, 0) = \sin(\pi x)$, where only the fundamental Fourier mode $\theta = \pi \Delta x \ll 1$ has non-zero amplitude, high-frequency oscillatory modes are absent. For this fundamental mode, $\xi(\theta) > 0$ decays smoothly, and the scheme exhibits textbook second-order convergence $\mathcal{O}(\Delta x^2 + \Delta t^2)$ without visible oscillation even when $r > 1$.

---

## 3. Error Metrics Formulation

To quantitatively evaluate and compare solutions across the spatio-temporal domain $\Omega = [0, 1] \times [0, 1]$ discretized on a grid of $N = N_x \times N_t$ evaluation points:

1. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |u^*(x_i, t_i) - \hat{u}(x_i, t_i)|$$

2. **Mean Squared Error (MSE)**:
   $$\text{MSE} = \frac{1}{N} \sum_{i=1}^N |u^*(x_i, t_i) - \hat{u}(x_i, t_i)|^2$$

3. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\text{MSE}}$$

4. **Relative $L_2$ Error**:
   $$\text{Rel } L_2 = \frac{\sqrt{\sum_{i=1}^N |u^*(x_i, t_i) - \hat{u}(x_i, t_i)|^2}}{\sqrt{\sum_{i=1}^N |u^*(x_i, t_i)|^2}}$$

5. **Maximum Absolute Error ($L_\infty$)**:
   $$L_\infty = \max_{1 \le i \le N} |u^*(x_i, t_i) - \hat{u}(x_i, t_i)|$$
