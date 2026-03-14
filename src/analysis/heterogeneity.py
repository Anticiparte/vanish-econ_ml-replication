"""Heterogeneity tests and subgroup analysis."""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau


def quintile_heterogeneity_test(
    cate: np.ndarray,
    Y: np.ndarray,
    T: np.ndarray,
) -> dict:
    """Test treatment effect heterogeneity by CATE quintiles.

    Returns quintile-level stats and Kendall tau test.
    """
    quintiles = pd.qcut(cate, 5, labels=False) + 1
    results = []

    for q in range(1, 6):
        mask = quintiles == q
        y_t1 = Y[(mask) & (T == 1)]
        y_t0 = Y[(mask) & (T == 0)]
        diff = y_t1.mean() - y_t0.mean() if len(y_t1) > 0 and len(y_t0) > 0 else np.nan
        results.append(
            {
                "quintile": q,
                "n": mask.sum(),
                "mean_cate": cate[mask].mean(),
                "observed_diff": diff,
                "y_treated": y_t1.mean() if len(y_t1) > 0 else np.nan,
                "y_control": y_t0.mean() if len(y_t0) > 0 else np.nan,
            }
        )

    df = pd.DataFrame(results)
    tau_stat, tau_pval = kendalltau(df["quintile"], df["observed_diff"])

    return {
        "quintiles": df,
        "kendall_tau": tau_stat,
        "kendall_pvalue": tau_pval,
    }


def subgroup_analysis(
    X: pd.DataFrame,
    cate: np.ndarray,
    potassium_col: str = "potassium",
) -> pd.DataFrame:
    """Stratify CATE by clinical potassium categories."""
    k = X[potassium_col]
    categories = pd.cut(
        k,
        bins=[0, 3.5, 4.5, 5.5, 10],
        labels=["hypokalemia", "normal", "mild_hyper", "hyperkalemia"],
    )

    df = pd.DataFrame({"category": categories, "cate": cate})
    return (
        df.groupby("category", observed=True)
        .agg(n=("cate", "count"), mean_cate=("cate", "mean"), std_cate=("cate", "std"))
        .reset_index()
    )


def cate_correlation(
    cate_estimated: np.ndarray,
    cate_true: np.ndarray,
) -> dict:
    """Correlation between estimated and true CATE."""
    corr = np.corrcoef(cate_estimated, cate_true)[0, 1]
    tau, pval = kendalltau(cate_estimated, cate_true)
    return {"pearson": corr, "kendall_tau": tau, "kendall_pvalue": pval}
