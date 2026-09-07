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

### 2.1 Von Neumann Stability (A-Stability)
Assuming Fourier grid modes $u_j^n = \xi^n e^{i k j \Delta x}$, the amplification factor $\xi$ is:
$$\xi(\theta) = \frac{1 - 2r \sin^2(\theta/2)}{1 + 2r \sin^2(\theta/2)}, \quad \theta = k \Delta x$$

Since $r > 0$ and $\sin^2(\theta/2) \ge 0$:
$$-1 < \xi(\theta) \le 1, \quad \forall r > 0, \; \forall \theta$$

Thus, $|\xi(\theta)| \le 1$ unconditionally. The scheme is **A-stable** and unconditionally stable in the $L_2$ norm.

### 2.2 Potential Spurious Oscillations (Non-Monotonicity)
A critical nuance often omitted in introductory texts is that Crank-Nicolson is **not L-stable**:
$$\lim_{r \to \infty} \xi(\pi) = \lim_{r \to \infty} \frac{1 - 2r}{1 + 2r} = -1$$
Specifically, as r → ∞, ξ → −1, while |ξ| → 1.


Specifically, as $r \to \infty$, $\xi \to -1$, while $|\xi| \to 1$ (\xi \to -1, while |\xi| \to 1), $\xi \to -1$, while $|\xi| \to 1$.

For high-frequency spatial modes ($\theta = \pi$), if  > 1$, the amplification factor $\xi(\pi) < 0$. While the magnitude satisfies $|\xi| \le 1$ preserving $ stability, the negative sign causes the solution to flip signs at consecutive time steps, generating non-physical temporal oscillations.

To preserve **monotonicity** and prevent spurious oscillations for arbitrary initial conditions containing high spatial frequencies, the time step must satisfy:
$$r = \frac{\alpha \Delta t}{\Delta x^2} \le 1 \implies \Delta t \le \frac{\Delta x^2}{\alpha}$$

For smooth initial conditions (such as $u(x, 0) = \sin(\pi x)$, where only the lowest Fourier mode $\theta = \pi \Delta x \ll 1$ has non-zero amplitude), the scheme remains remarkably accurate and stable even when $r > 1$.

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
