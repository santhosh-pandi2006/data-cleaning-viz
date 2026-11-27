# Project Conventions (`data-cleaning-viz`)

## Directory Structure
- `data/raw/` — Immutable raw input datasets. Never modify or overwrite files here.
- `data/processed/` — Cleaned, transformed, and analysis-ready datasets.
- `src/` — Reusable, modular Python code (data loading, cleaning, transformation, and plotting utilities).
- `notebooks/` — Exploratory data analysis and visualization notebooks importing helpers from `src/`.
- `reports/figures/` — Exported publication-ready figures and charts.

## Coding Standards
- **Style**: Follow PEP 8 conventions (4-space indentation, `snake_case` for functions/variables, `CapWords` for classes, clear docstrings, and type hints where helpful).
- **Modularity**: Keep reusable data-cleaning, feature-engineering, and visualization logic inside modular functions in `src/` rather than duplicating code in notebooks.

## Data & Output Rules
- **Cleaned Datasets**: Always save all cleaned and processed datasets to `data/processed/`.
- **Visualizations**: Export all charts and figures to `reports/figures/` at **300 DPI** (`dpi=300`, e.g., `fig.savefig(..., dpi=300, bbox_inches="tight")`).
