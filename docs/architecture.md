# Architecture: VANISH Causal Forest Replication

## Overview

Replication of heterogeneous treatment effect analysis from the
VANISH trial (vasopressin vs norepinephrine in septic shock) using
causal forests via `econml.CausalForestDML`.

## Project Structure

```
vanish-econ_ml-replication/
├── src/
│   ├── data/
│   │   └── simulate.py          # VANISH-like trial data generation
│   ├── models/
│   │   └── causal_forest.py     # CausalForestDML wrapper
│   └── analysis/
│       ├── heterogeneity.py     # Quintile tests, subgroup analysis
│       └── visualization.py     # Publication-quality plots
├── notebooks/
│   └── 01_vanish_replication.ipynb  # Main analysis notebook
├── outputs/
│   └── figures/                 # Generated plots
├── references/                  # Original papers (PDFs)
├── reports/
│   ├── slides.md                # Marp presentation (funding pitch)
│   └── slides.pdf               # Exported PDF
├── docs/
│   ├── architecture.md          # This file
│   └── guide.md                 # Results interpretation
├── pyproject.toml               # Dependencies (uv)
└── README.md
```

## Module Responsibilities

| Module | Role |
|--------|------|
| `src/data/simulate.py` | Generate n=408 synthetic patients with 6 covariates, binary treatment, binary outcome, and known true CATE |
| `src/models/causal_forest.py` | Fit `CausalForestDML` with GBM nuisance models, estimate CATE and confidence intervals |
| `src/analysis/heterogeneity.py` | Kendall tau quintile test, potassium subgroup stratification, CATE correlation metrics |
| `src/analysis/visualization.py` | Feature importance, CATE distribution, CATE vs potassium, quintile effects, subgroup bars |

## Data Flow

```mermaid
flowchart TD
    A[simulate_vanish] -->|X, T, Y, tau| B[fit_causal_forest]
    B -->|CausalForestDML| C[estimate_cate]
    C -->|CATE array| D[heterogeneity tests]
    C -->|CATE array| E[SHAP analysis]
    C -->|CATE array| F[visualization]

    D --> D1[quintile_heterogeneity_test]
    D --> D2[subgroup_analysis]
    D --> D3[cate_correlation]

    E --> E1[shap.summary_plot]

    F --> F1[feature_importance]
    F --> F2[cate_distribution]
    F --> F3[cate_vs_potassium]
    F --> F4[quintile_effects]
    F --> F5[subgroup_cate]
    F --> F6[cate_calibration]

    D1 -->|Kendall tau p-value| G[outputs/figures/]
    F1 --> G
    F2 --> G
    F3 --> G
    F4 --> G
    F5 --> G
    F6 --> G
    E1 --> G

    style A fill:#E3F2FD,stroke:#1565C0
    style B fill:#FFF3E0,stroke:#E65100
    style C fill:#FFF3E0,stroke:#E65100
    style D fill:#E8F5E9,stroke:#2E7D32
    style E fill:#F3E5F5,stroke:#6A1B9A
    style F fill:#FCE4EC,stroke:#C62828
    style G fill:#F5F5F5,stroke:#424242
```

## Model Architecture

```mermaid
flowchart LR
    subgraph Nuisance["First Stage (Nuisance)"]
        MY[GBM: Y ~ X] --> RY[Residual Y]
        MT[GBM: T ~ X] --> RT[Residual T]
    end

    subgraph CF["Second Stage (Causal Forest)"]
        RY --> CFDML[CausalForestDML<br/>n_trees=1000]
        RT --> CFDML
        CFDML --> CATE[CATE per patient]
    end

    subgraph Analysis
        CATE --> FI[Feature Importance]
        CATE --> QT[Quintile Test]
        CATE --> SG[Subgroup Analysis]
        CATE --> SH[SHAP Values]
    end

    style Nuisance fill:#E3F2FD,stroke:#1565C0
    style CF fill:#FFF3E0,stroke:#E65100
    style Analysis fill:#E8F5E9,stroke:#2E7D32
```

## Key Design Decisions

- **Simulated data**: No real patient data available; synthetic data
  matches published VANISH demographics and outcome rates
- **DML framework**: Double machine learning handles confounding via
  nuisance model residualization before forest fitting
- **GBM nuisance models**: Flexible enough for non-linear confounding
  without overfitting on n=408
- **No Docker**: Local-only reproduction; `uv sync` handles env
- **Separate src/notebooks**: Reusable code in `src/`, narrative in
  notebooks

## Dependencies

- `econml` - causal forest implementation
- `scikit-learn` - nuisance models (GBM)
- `scipy` - statistical tests (Kendall tau)
- `shap` - model interpretability
- `matplotlib` / `seaborn` - visualization
- `pandas` / `numpy` - data handling
