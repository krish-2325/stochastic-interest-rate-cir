"""
cir_model.py
============
Cox-Ingersoll-Ross (1985) short-rate model.

Standalone module extracted from the main Colab notebook for reuse.
"""

import numpy as np


class CIRModel:
    """
    Cox-Ingersoll-Ross (1985) short-rate model.

    Implements the closed-form bond pricing formula and yield curve
    construction. All computations are vectorised over maturity.

    The model SDE is:
        dr_t = κ(θ - r_t) dt + σ√r_t dW_t

    The zero-coupon bond price is:
        P(t, T) = A(τ) · exp(-B(τ) · r_t)

    Parameters
    ----------
    kappa : float
        Mean-reversion speed κ > 0.
    theta : float
        Long-run mean θ > 0.
    sigma : float
        Volatility coefficient σ > 0.

    References
    ----------
    Cox, J.C., Ingersoll, J.E., Ross, S.A. (1985).
    A Theory of the Term Structure of Interest Rates.
    Econometrica, 53(2), 385-407.
    """

    def __init__(self, kappa: float, theta: float, sigma: float):
        if kappa <= 0 or theta <= 0 or sigma <= 0:
            raise ValueError("All parameters must be strictly positive.")
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.h = np.sqrt(kappa**2 + 2 * sigma**2)  # auxiliary constant h = √(κ² + 2σ²)

    # ── Bond pricing ──────────────────────────────────────────────────────────

    def B(self, tau: np.ndarray) -> np.ndarray:
        """
        Maturity-loading function B(τ).

        B(τ) = 2(e^{hτ} - 1) / [(κ+h)(e^{hτ}-1) + 2h]
        """
        tau = np.atleast_1d(tau).astype(float)
        exp_ht = np.exp(np.minimum(self.h * tau, 200))  # guard numerical overflow
        denom = (self.kappa + self.h) * (exp_ht - 1) + 2 * self.h
        return 2 * (exp_ht - 1) / denom

    def log_A(self, tau: np.ndarray) -> np.ndarray:
        """
        Log of the affine scaling term ln A(τ).

        ln A(τ) = (2κθ/σ²) · ln[ 2h·exp((κ+h)τ/2) / ((κ+h)(e^{hτ}-1)+2h) ]
        """
        tau = np.atleast_1d(tau).astype(float)
        exp_ht = np.exp(np.minimum(self.h * tau, 200))
        denom = (self.kappa + self.h) * (exp_ht - 1) + 2 * self.h
        inner = 2 * self.h * np.exp((self.kappa + self.h) * tau / 2) / denom
        inner = np.maximum(inner, 1e-300)  # guard log(0)
        return (2 * self.kappa * self.theta / self.sigma**2) * np.log(inner)

    def bond_price(self, tau: np.ndarray, r0: float) -> np.ndarray:
        """
        Zero-coupon bond price P(0, τ) given short rate r0.

        P(0, τ) = A(τ) · exp(-B(τ) · r0)
        """
        return np.exp(self.log_A(tau) - self.B(tau) * r0)

    def yield_curve(self, tau: np.ndarray, r0: float) -> np.ndarray:
        """
        Continuously-compounded yield y(τ) from short rate r0.

        y(τ) = [B(τ)·r0 - ln A(τ)] / τ

        Parameters
        ----------
        tau : array-like
            Maturities in years.
        r0 : float
            Current short rate (3M yield proxy).

        Returns
        -------
        np.ndarray
            Yield for each maturity in tau.
        """
        tau = np.atleast_1d(tau).astype(float)
        r0 = max(r0, 1e-8)  # strict positivity guard
        return (self.B(tau) * r0 - self.log_A(tau)) / tau

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def feller_condition(self) -> dict:
        """
        Check whether the Feller condition 2κθ ≥ σ² holds.

        When satisfied, the short rate is strictly positive almost surely.
        """
        lhs = 2 * self.kappa * self.theta
        rhs = self.sigma**2
        return {
            "2kθ": round(lhs, 6),
            "σ²": round(rhs, 8),
            "satisfied": lhs >= rhs,
        }

    def simulate(
        self,
        r0: float,
        T: float,
        dt: float = 1 / 252,
        n_paths: int = 1000,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Simulate CIR paths via the Milstein discretisation scheme.

        The Milstein scheme adds a second-order correction term:
            r_{t+1} = r_t + κ(θ-r_t)dt + σ√r_t·√dt·Z + ¼σ²dt(Z²-1)

        Parameters
        ----------
        r0 : float
            Initial short rate.
        T : float
            Time horizon in years.
        dt : float
            Time step (default: 1/252 = 1 trading day).
        n_paths : int
            Number of Monte Carlo paths.
        seed : int
            Random seed for reproducibility.

        Returns
        -------
        np.ndarray
            Shape (n_paths, n_steps+1) array of simulated paths.
        """
        rng = np.random.default_rng(seed)
        n_steps = int(T / dt)
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = r0
        sqrt_dt = np.sqrt(dt)

        for t in range(n_steps):
            r = np.maximum(paths[:, t], 0)
            sqrt_r = np.sqrt(r)
            z = rng.standard_normal(n_paths)
            # Milstein correction: ¼σ²(Z²-1)dt
            paths[:, t + 1] = (
                r
                + self.kappa * (self.theta - r) * dt
                + self.sigma * sqrt_r * sqrt_dt * z
                + 0.25 * self.sigma**2 * dt * (z**2 - 1)
            )
            paths[:, t + 1] = np.maximum(paths[:, t + 1], 0)

        return paths

    def __repr__(self) -> str:
        fc = self.feller_condition()
        return (
            f"CIRModel(κ={self.kappa:.6f}, θ={self.theta:.6f}, σ={self.sigma:.6f}) "
            f"| Feller: {'✓' if fc['satisfied'] else '✗'} "
            f"(2κθ={fc['2kθ']}, σ²={fc['σ²']})"
        )
