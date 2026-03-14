# VANISH Trial: Causal Forest Replication

Heterogeneous treatment effect analysis of vasopressin vs
norepinephrine in septic shock using causal forests (`econml`).

## Quick Start

```bash
uv sync
uv pip install -e .
uv run jupyter notebook notebooks/01_vanish_replication.ipynb
```

## What This Does

The VANISH trial found no average treatment difference between
vasopressin and norepinephrine. This replication shows that the
null average hides clinically significant heterogeneity:

- **Potassium** is the #1 driver of treatment effect variation
- Low K+ patients benefit from vasopressin (CATE > 0)
- High K+ patients do not (CATE < 0)
- Heterogeneity is statistically confirmed (Kendall p = 0.017)

## Project Structure

```
├── src/                 # installable package (uv pip install -e .)
│   ├── data/            # simulated trial data (n=408)
│   ├── models/          # CausalForestDML wrapper
│   └── analysis/        # heterogeneity tests + visualization
├── notebooks/           # main analysis notebook
├── outputs/figures/     # generated plots (regenerable via notebook)
├── references/          # original VANISH paper (Gordon et al., JAMA 2016)
├── reports/             # slides (Marp markdown)
└── docs/                # architecture, guides
```

See [docs/architecture.md](docs/architecture.md) for full details.

## Requirements

- Python >= 3.12 (arm64 native on Apple Silicon)
- All deps managed via `uv`
- Lint: `uv run ruff check src/`
