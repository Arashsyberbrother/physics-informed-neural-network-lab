"""Crank-Nicolson finite difference solver for the 1D Heat Equation.

Mathematical & Stability Considerations:
----------------------------------------
The 1D transient heat conduction equation:
    ∂u/∂t = α ∂²u/∂x²
is discretized using the Crank-Nicolson scheme (trapezoidal in time, second-order central difference in space):
    (u_i^{n+1} - u_i^n) / Δt = (α / 2) [ (u_{i+1}^{n+1} - 2u_i^{n+1} + u_{i-1}^{n+1}) / Δx² + (u_{i+1}^n - 2u_i^n + u_{i-1}^n) / Δx² ]

Letting the diffusion mesh ratio be:
    r = α Δt / Δx²

The system for interior points i = 1, ..., Nx-2 takes the tridiagonal matrix form:
    A u^{n+1} = B u^n

where:
    A = tridiag(-r/2, 1 + r, -r/2)
    B = tridiag(r/2, 1 - r, r/2)

Stability and Monotonicity Qualification:
-----------------------------------------
1. A-Stability: The von Neumann amplification factor is:
       ξ(θ) = [1 - 2r sin²(θ/2)] / [1 + 2r sin²(θ/2)]
   Since |ξ(θ)| ≤ 1 for all wave numbers θ = k Δx and all r > 0, the scheme is
   A-stable (unconditionally stable in the L2 sense).
2. Spurious Oscillations: For high-frequency modes (θ = π), ξ(π) = (1 - 2r) / (1 + 2r).
   For large mesh ratios (r -> inf), ξ → −1, while |ξ| → 1.
   When r > 1, ξ(π) < 0. Although the amplitude is bounded by 1 (|ξ| <= 1), the alternating sign
   causes spurious non-physical temporal oscillations (loss of monotonicity) unless:
       r ≤ 1  ==>  Δt ≤ Δx² / α
   For smooth initial conditions (e.g. u(x,0) = sin(πx)), high frequencies are absent,
   yielding excellent accuracy, but the criterion remains a fundamental theoretical bound.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy.linalg import solve_banded


@dataclass
class FDMResult:
    """Stores output from finite difference simulation."""
    x: np.ndarray
    t: np.ndarray
    u: np.ndarray
    nx: int
    nt: int
    dx: float
    dt: float
    r: float
    runtime_seconds: float
    is_monotonic_regime: bool


class CrankNicolson1D:
    """Crank-Nicolson finite difference solver for 1D Heat Equation."""

    def __init__(
        self,
        alpha: float = 0.4,
        x_span: Tuple[float, float] = (0.0, 1.0),
        t_span: Tuple[float, float] = (0.0, 1.0),
    ) -> None:
        self.alpha = alpha
        self.x_min, self.x_max = x_span
        self.t_min, self.t_max = t_span

    def solve(
        self,
        nx: int = 101,
        nt: int = 101,
        initial_fn=None,
    ) -> FDMResult:
        """Solve 1D heat equation with Dirichlet BCs u(x_min, t) = u(x_max, t) = 0.

        Parameters
        ----------
        nx : int
            Number of spatial grid points.
        nt : int
            Number of temporal grid points.
        initial_fn : callable, optional
            Function u0(x) specifying initial condition. Defaults to sin(πx).

        Returns
        -------
        FDMResult
            Simulation results containing solution field, grid, and runtime metrics.
        """
        start_time = time.perf_counter()

        x = np.linspace(self.x_min, self.x_max, nx)
        t = np.linspace(self.t_min, self.t_max, nt)
        dx = (self.x_max - self.x_min) / (nx - 1)
        dt = (self.t_max - self.t_min) / (nt - 1)
        r = self.alpha * dt / (dx ** 2)

        # Monotonicity check
        is_monotonic_regime = bool(r <= 1.0)

        # Initialize solution matrix: shape (nt, nx)
        u = np.zeros((nt, nx), dtype=np.float64)

        # Apply initial condition
        if initial_fn is None:
            u[0, :] = np.sin(np.pi * x)
        else:
            u[0, :] = initial_fn(x)

        # Boundary conditions at all t
        u[:, 0] = 0.0
        u[:, -1] = 0.0

        # Number of internal spatial points
        m = nx - 2
        if m < 1:
            raise ValueError("Grid must have at least 3 spatial points.")

        # Construct tridiagonal matrix A in banded form for scipy.linalg.solve_banded
        # Form: shape (3, m), row 0 is upper diag, row 1 is main diag, row 2 is lower diag
        ab = np.zeros((3, m), dtype=np.float64)
        ab[0, 1:] = -r / 2.0      # upper diagonal (starts at col 1)
        ab[1, :] = 1.0 + r         # main diagonal
        ab[2, :-1] = -r / 2.0     # lower diagonal (ends at col m-2)

        # Time-stepping loop
        for n in range(nt - 1):
            u_inner = u[n, 1:-1]

            # Right hand side: B * u^n
            b_rhs = (1.0 - r) * u_inner
            b_rhs[:-1] += (r / 2.0) * u_inner[1:]
            b_rhs[1:] += (r / 2.0) * u_inner[:-1]

            # Boundary conditions contribute to RHS at endpoints (u=0 here)
            # b_rhs[0] += (r / 2.0) * (u[n+1, 0] + u[n, 0])
            # b_rhs[-1] += (r / 2.0) * (u[n+1, -1] + u[n, -1])

            # Solve A * u^{n+1} = b_rhs
            u_next_inner = solve_banded((1, 1), ab, b_rhs)
            u[n + 1, 1:-1] = u_next_inner

        runtime = time.perf_counter() - start_time

        return FDMResult(
            x=x,
            t=t,
            u=u,
            nx=nx,
            nt=nt,
            dx=dx,
            dt=dt,
            r=r,
            runtime_seconds=runtime,
            is_monotonic_regime=is_monotonic_regime,
        )
