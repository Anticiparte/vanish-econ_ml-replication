"""Publication-quality plots for causal forest results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIGDIR = Path(__file__).resolve().parents[2] / "outputs" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    }
)


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list[str],
    save: bool = True,
) -> plt.Figure:
    """Horizontal bar chart of causal forest feature importances."""
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(range(len(idx)), importances[idx], color="#2196F3")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Feature Importance")
    ax.set_title("CATE Heterogeneity Drivers")
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "feature_importance.png", bbox_inches="tight")
    return fig


def plot_cate_distribution(
    cate: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    """Distribution of estimated CATE values."""
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(cate, bins=30, kde=True, ax=ax, color="#4CAF50", alpha=0.7)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="No effect")
    ax.axvline(cate.mean(), color="black", linestyle="-", linewidth=1.5, label=f"Mean={cate.mean():.3f}")
    ax.set_xlabel("CATE (Vasopressin - Norepinephrine)")
    ax.set_title("Distribution of Estimated Treatment Effects")
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "cate_distribution.png", bbox_inches="tight")
    return fig


def plot_cate_vs_potassium(
    potassium: np.ndarray,
    cate: np.ndarray,
    cate_true: np.ndarray | None = None,
    save: bool = True,
) -> plt.Figure:
    """Scatter plot of CATE vs potassium level."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(potassium, cate, alpha=0.4, s=20, label="Estimated CATE", color="#2196F3")
    if cate_true is not None:
        ax.scatter(potassium, cate_true, alpha=0.3, s=20, label="True CATE", color="#FF9800")
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("Baseline Potassium (mEq/L)")
    ax.set_ylabel("CATE")
    ax.set_title("Treatment Effect Heterogeneity by Potassium Level")
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "cate_vs_potassium.png", bbox_inches="tight")
    return fig


def plot_quintile_effects(
    quintile_df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Bar chart of observed treatment differences by CATE quintile."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#F44336" if d < 0 else "#4CAF50" for d in quintile_df["observed_diff"]]
    ax.bar(quintile_df["quintile"], quintile_df["observed_diff"], color=colors)
    ax.set_xlabel("CATE Quintile (1=lowest, 5=highest)")
    ax.set_ylabel("Observed Treatment Difference")
    ax.set_title("Treatment Effect by Predicted CATE Quintile")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "quintile_effects.png", bbox_inches="tight")
    return fig


def plot_subgroup_cate(
    subgroup_df: pd.DataFrame,
    save: bool = True,
) -> plt.Figure:
    """Bar chart of mean CATE by potassium subgroup."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#F44336" if m < 0 else "#4CAF50" for m in subgroup_df["mean_cate"]]
    ax.bar(subgroup_df["category"], subgroup_df["mean_cate"], yerr=subgroup_df["std_cate"], color=colors, capsize=4)
    ax.set_xlabel("Potassium Category")
    ax.set_ylabel("Mean CATE")
    ax.set_title("Treatment Effect by Potassium Subgroup")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "subgroup_cate.png", bbox_inches="tight")
    return fig


def plot_cate_calibration(
    cate_true: np.ndarray,
    cate_estimated: np.ndarray,
    pearson_r: float,
    save: bool = True,
) -> plt.Figure:
    """Scatter plot of estimated vs true CATE for calibration."""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(cate_true, cate_estimated, alpha=0.4, s=15)
    lims = [min(cate_true.min(), cate_estimated.min()),
            max(cate_true.max(), cate_estimated.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("True CATE")
    ax.set_ylabel("Estimated CATE")
    ax.set_title(f"CATE Calibration (r={pearson_r:.2f})")
    fig.tight_layout()
    if save:
        fig.savefig(FIGDIR / "cate_calibration.png", bbox_inches="tight")
    return fig
