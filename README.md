# E-Commerce Retail Sales: Data Cleaning & Visual Storytelling

An end-to-end, modular Python analytics pipeline that generates a realistic dirty e-commerce dataset, systematically audits and cleans data quality defects, logs every transformation step, exports publication-ready 300-DPI visualizations, and presents business insights in an executed Jupyter Notebook.

---

## Executive Dashboard Preview

![E-Commerce Retail Sales Executive Dashboard](reports/figures/executive_dashboard.png)

---

## Project Architecture

```text
data-cleaning-viz/
├── AGENTS.md                              # Project conventions & coding standards
├── README.md                              # Project documentation & key findings
├── requirements.txt                       # Core Python dependencies
├── data/
│   ├── raw/
│   │   └── raw_retail_sales.csv           # Immutable raw dirty dataset (1,500 rows)
│   └── processed/
│       └── cleaned_retail_sales.csv       # Analysis-ready cleaned dataset (1,323 rows)
├── notebooks/
│   └── data_cleaning_and_storytelling.ipynb  # Executed EDA, audit & storytelling notebook
├── reports/
│   ├── cleaning_log.json                  # Structured audit log of cleaning transformations
│   └── figures/                           # Exported 300-DPI PNG charts
│       ├── 01_monthly_revenue_trend.png
│       ├── 02_category_performance.png
│       ├── 03_price_outlier_comparison.png
│       ├── 04_region_category_heatmap.png
│       └── executive_dashboard.png
└── src/
    ├── generate_raw_data.py               # Synthetic dirty e-commerce dataset generator
    ├── clean_data.py                      # Modular 6-step data cleaning & enrichment pipeline
    └── visualize.py                       # Reusable Matplotlib/Seaborn charts & 2x2 dashboard
```

---

## Setup Instructions

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the pipeline scripts**:
   ```powershell
   # 1. Generate the synthetic dirty raw dataset (1,500 rows)
   python src/generate_raw_data.py

   # 2. Clean, impute, Winsorize, and engineer features (outputs CSV + JSON log)
   python src/clean_data.py

   # 3. Generate standalone 300-DPI charts and the 2x2 executive dashboard
   python src/visualize.py
   ```

4. **Explore the executed notebook**:
   ```powershell
   jupyter notebook notebooks/data_cleaning_and_storytelling.ipynb
   ```

---

## Cleaning Methodology

Implemented in [`src/clean_data.py`](src/clean_data.py) and audited in [`reports/cleaning_log.json`](reports/cleaning_log.json):

| Step | Transformation | Impact Observed |
| :--- | :--- | :--- |
| **1. Deduplication** | Removed exact duplicate rows and duplicate `transaction_id` entries (`keep="first"`). | **90** exact duplicate rows removed (`1,500` → `1,410`). |
| **2. Text & Customer Normalization** | Stripped leading/trailing/extra internal whitespace and applied title casing to `category`, `sub_category`, `region`, and `payment_method`; filled missing `customer_id` with `"Guest"`. | **113** missing `customer_id` values imputed; canonicalized category & region labels. |
| **3. Mixed Date Parsing** | Explicitly parsed `YYYY-MM-DD` and `DD/MM/YYYY` formats and dropped unparseable strings (`N/A`, `TBD`, `invalid_date`, `2025-13-45`, `31/02/2025`, `unknown`). | **53** invalid-date rows removed (`1,410` → `1,357`). |
| **4. Quantity Filtering & Imputation** | Dropped rows with `quantity <= 0`; imputed missing `unit_price` with `sub_category` median; imputed missing `discount_pct` with `0.0`. | **34** non-positive quantity rows removed (`1,357` → `1,323`); **102** `unit_price` and **104** `discount_pct` nulls imputed. |
| **5. 1.5× IQR Winsorization** | Capped extreme upper outliers rather than dropping high-volume orders. | **85** `quantity` values capped at `6.0` (from max `1,200`); **138** `unit_price` values capped at `$412.85` (from max `$99,802.05`). |
| **6. Feature Engineering** | Derived `gross_sales`, `net_revenue` (`quantity * unit_price * (1 - discount_pct / 100)`), `order_month` (`YYYY-MM`), and `day_of_week`. | **4** new analytical columns added (`14` total columns, `0` remaining nulls). |

---

## Key Findings

- **Revenue Scale & Order Economics**: Across **1,323** valid transactions (`2024-01-01` to `2025-12-31`), cleaned **gross sales** totaled **$483,133.55** and **net revenue** totaled **$445,311.39**, yielding an overall **average order value (AOV) of $336.59**.
- **Seasonal Q4 Surge**: Monthly net revenue averaged **$18,555**, dipping to a trough in **Sep '24 ($13,021)** before surging in Q4 to an all-time peak in **Dec '24 ($25,559, +38% above monthly average)**, with strong repeat Q4 momentum in **Nov '25 ($22,400)**.
- **Category Concentration & High-Ticket Drivers**: **Electronics** dominates both total revenue (**$200,905.33**, **45.1%** share) and AOV (**$618.17**), followed by **Home & Kitchen** (**$80,071.34**, **$337.85** AOV). **Sports & Outdoors** achieves a higher AOV (**$285.41**) than **Clothing** (**$242.90**) despite fewer orders (`170` vs. `286`).
- **Regional Performance**: **West ($99,952.95)** and **South ($99,951.77)** are virtually tied as top regions, with **South × Electronics ($54,679)** representing the single highest-revenue regional segment, while **Central ($54,401.92)** lags substantially across categories.
- **Outlier Mitigation Stability**: Winsorizing `unit_price` at **$412.85** reduced skewness from **9.96** to **1.11** and prevented extreme anomalies (`$12k–$99.8k`) from inflating the mean (`$1,006.64` → `$144.61`), while keeping the core median intact (`$99.82` → `$101.49`).

---

## Standalone Figures

- [Monthly Revenue Trend](reports/figures/01_monthly_revenue_trend.png)
- [Category Performance (Revenue & AOV)](reports/figures/02_category_performance.png)
- [Unit Price Outlier Comparison (Raw vs. Cleaned)](reports/figures/03_price_outlier_comparison.png)
- [Region × Category Revenue Heatmap](reports/figures/04_region_category_heatmap.png)
