"""
cir_plus_plus.py
================
CIR++ model: CIR base + level-dependent deterministic shift function.

Standalone module extracted from the main Colab notebook for reuse.
"""

import numpy as np
from sklearn.linear_model import Ridge

from cir_model import CIRModel


class CIRPlusPlus:
    """
    CIR++ model (Brigo & Mercurio, 2001).

    Augments the base CIR yield with a deterministic level-dependent shift:

        ŷ_CIR++(τ, r_t) = ŷ_CIR(τ, r_t) + φ(τ, r_t)

    where the shift function is:

        φ(τ, r_t) = a(τ) + b(τ) · r_t

    Coefficients a(τ) and b(τ) are calibrated by regressing training-period
    residuals [y_obs(τ,t) - y_CIR(τ,r₀,t)] on the short rate level r₀.

    This captures the regime-dependent relationship between the short rate
    level and the shape of the yield curve — something the single-factor
    CIR cannot represent.

    Only the 3M rate r₀ is required at prediction time, maintaining the
    prediction constraint of the challenge.

    Parameters
    ----------
    cir_model : CIRModel
        A calibrated base CIR model instance.

    References
    ----------
    Brigo, D., Mercurio, F. (2001).
    Interest Rate Models — Theory and Practice. Springer.
    """

    def __init__(self, cir_model: CIRModel):
        self.cir = cir_model
        self.regressors: dict = {}   # j_pred → fitted Ridge regressor
        self.maturities: np.ndarray | None = None
        self.is_fitted: bool = False

    def fit(
        self,
        train_yields: np.ndarray,
        train_r0: np.ndarray,
        maturities: np.ndarray,
        mat_cols_idx: list,
        alpha: float = 1e-3,
    ) -> "CIRPlusPlus":
        """
        Calibrate level-dependent shift functions from training data.

        Parameters
        ----------
        train_yields : np.ndarray, shape (N, M_full)
            Full training yield matrix.
        train_r0 : np.ndarray, shape (N,)
            Short rate proxy (3M yield) for each training day.
        maturities : np.ndarray
            Target maturity values in years.
        mat_cols_idx : list of int
            Column indices in train_yields corresponding to each maturity.
        alpha : float
            Ridge regularisation strength (default 1e-3).

        Returns
        -------
        self
        """
        self.maturities = maturities
        self.mat_cols_idx = mat_cols_idx

        for j_pred, (j_data, tau) in enumerate(zip(mat_cols_idx, maturities)):
            # Step 1: compute CIR base predictions on training set
            cir_preds = np.array(
                [self.cir.yield_curve(np.array([tau]), r0)[0] for r0 in train_r0]
            )

            # Step 2: compute residuals (observed - predicted)
            resids = train_yields[:, j_data] - cir_preds

            # Step 3: regress residuals on short rate level
            # φ(τ, r₀) = a(τ) + b(τ)·r₀  ← linear in r₀
            X = np.column_stack([np.ones(len(train_r0)), train_r0])
            reg = Ridge(alpha=alpha).fit(X, resids)
            self.regressors[j_pred] = reg

        self.is_fitted = True
        return self

    def predict(self, test_r0: np.ndarray) -> np.ndarray:
        """
        Predict the yield curve for each test-period 3M rate.

        Parameters
        ----------
        test_r0 : np.ndarray, shape (N_test,)
            3M short rate for each test day (sole input).

        Returns
        -------
        np.ndarray, shape (N_test, M)
            Predicted yields for each maturity and test date.
        """
        if not self.is_fitted:
            raise RuntimeError("Call .fit() before .predict()")

        N = len(test_r0)
        M = len(self.maturities)
        preds = np.zeros((N, M))

        for j_pred, tau in enumerate(self.maturities):
            # Base CIR prediction
            cir_preds = np.array(
                [self.cir.yield_curve(np.array([tau]), r0)[0] for r0 in test_r0]
            )
            # Level-dependent shift
            X_test = np.column_stack([np.ones(N), test_r0])
            phi = self.regressors[j_pred].predict(X_test)
            preds[:, j_pred] = cir_preds + phi

        return preds

    def shift_summary(self) -> None:
        """Print the intercept a(τ) and slope b(τ) for each maturity."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted yet.")
        print(f"{'Maturity (Y)':<14} {'a(τ) [intercept]':>18} {'b(τ) [slope]':>14}")
        print("-" * 48)
        for j_pred, tau in enumerate(self.maturities):
            reg = self.regressors[j_pred]
            print(f"{tau:<14.2f} {reg.intercept_:>18.6f} {reg.coef_[1]:>14.4f}")

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted else "not fitted"
        n_mats = len(self.maturities) if self.maturities is not None else 0
        return f"CIRPlusPlus(base={self.cir}, maturities={n_mats}, status={status})"
