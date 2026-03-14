"""Causal forest model wrapper using econml."""

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor


def fit_causal_forest(
    X: pd.DataFrame,
    T: np.ndarray,
    Y: np.ndarray,
    n_estimators: int = 1000,
    min_samples_leaf: int = 10,
    max_depth: int = 4,
    mc_iters: int = 5,
    cv: int = 5,
    seed: int = 42,
) -> CausalForestDML:
    """Fit a CausalForestDML with binary treatment."""
    est = CausalForestDML(
        model_y=GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=seed
        ),
        model_t=GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=seed
        ),
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_depth=max_depth,
        discrete_treatment=True,
        mc_iters=mc_iters,
        cv=cv,
        random_state=seed,
    )
    est.fit(Y, T, X=X, W=None)
    return est


def estimate_cate(
    est: CausalForestDML,
    X: pd.DataFrame,
) -> np.ndarray:
    """Return CATE point estimates."""
    return est.effect(X).flatten()


def estimate_cate_intervals(
    est: CausalForestDML,
    X: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Return CATE confidence intervals."""
    lb, ub = est.effect_interval(X, alpha=alpha)
    return lb.flatten(), ub.flatten()
