"""Simulate VANISH-like trial data for causal forest analysis."""

import numpy as np
import pandas as pd


FEATURE_NAMES = [
    "age",
    "apache_ii",
    "lactate",
    "potassium",
    "map_baseline",
    "creatinine",
]


def simulate_vanish(
    n: int = 408,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic VANISH trial data.

    Returns (X, T, Y, tau) where tau is the true CATE.
    """
    rng = np.random.default_rng(seed)

    # Covariates matching typical septic shock patients
    age = rng.normal(65, 12, n).clip(18, 95)
    apache_ii = rng.normal(22, 7, n).clip(5, 45)
    lactate = rng.exponential(3.5, n).clip(0.5, 20)
    potassium = rng.normal(4.2, 0.8, n).clip(2.5, 7.0)
    map_baseline = rng.normal(55, 10, n).clip(30, 90)
    creatinine = rng.exponential(1.8, n).clip(0.3, 10)

    X = pd.DataFrame(
        {
            "age": age,
            "apache_ii": apache_ii,
            "lactate": lactate,
            "potassium": potassium,
            "map_baseline": map_baseline,
            "creatinine": creatinine,
        }
    )

    # Binary treatment: 1 = vasopressin, 0 = norepinephrine
    T = rng.binomial(1, 0.5, n).astype(float)

    # True CATE: potassium is the dominant modifier
    # Low K+ -> benefit from vasopressin; high K+ -> harm
    tau = 0.3 - 0.15 * (potassium - 4.0) - 0.02 * (creatinine - 2.0)

    # Baseline outcome probability (mortality ~40%)
    logit_base = (
        -1.0
        + 0.01 * (age - 65)
        + 0.03 * (apache_ii - 22)
        + 0.05 * lactate
        - 0.01 * map_baseline
        + 0.1 * creatinine
    )
    prob = _sigmoid(logit_base + tau * T)
    Y = rng.binomial(1, prob).astype(float)

    return X, T, Y, tau


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
