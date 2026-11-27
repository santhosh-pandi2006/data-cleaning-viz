"""Audit the raw retail sales dataset and write a baseline Markdown report.

Inspects ``data/raw/raw_retail_sales.csv`` without modifying it and outputs
``reports/data_audit_report.md`` covering shape, data types, duplicate counts,
missingness, unique categorical values, date format anomalies, and numeric
IQR bounds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "category",
    "sub_category",
    "region",
    "payment_method",
)
NUMERIC_COLUMNS: tuple[str, ...] = ("quantity", "unit_price", "discount_pct")


def compute_audit_summary(raw_path: Path) -> dict[str, Any]:
    """Compute baseline data quality metrics for ``raw_retail_sales.csv``."""
    df = pd.read_csv(raw_path)
    df_raw_text = pd.read_csv(raw_path, keep_default_na=False)
    n_rows, n_cols = df.shape

    dtype_rows = [
        {"column": col, "dtype": str(dtype), "non_null": int(df[col].notna().sum())}
        for col, dtype in df.dtypes.items()
    ]

    exact_dups = int(df.duplicated(keep="first").sum())
    txn_dups = int(df["transaction_id"].duplicated(keep="first").sum())

    null_rows = []
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        null_pct = (null_cnt / n_rows) * 100.0 if n_rows else 0.0
        null_rows.append(
            {
                "column": col,
                "null_count": null_cnt,
                "null_pct": round(null_pct, 2),
            }
        )

    categorical_stats = []
    for col in CATEGORICAL_COLUMNS:
        raw_series = df[col].dropna().astype(str)
        canonical_series = raw_series.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
        sample_variants = sorted(set(raw_series.unique()) - set(canonical_series.unique()))[:6]
        categorical_stats.append(
            {
                "column": col,
                "raw_unique": int(raw_series.nunique()),
                "canonical_unique": int(canonical_series.nunique()),
                "sample_variants": sample_variants,
            }
        )

    date_str = df_raw_text["order_date"].astype(str).str.strip()
    iso_pattern = int(date_str.str.match(r"^\d{4}-\d{2}-\d{2}$").sum())
    dmy_pattern = int(date_str.str.match(r"^\d{2}/\d{2}/\d{4}$").sum())
    other_dates = int(
        (~date_str.str.match(r"^(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})$")).sum()
    )
    parsed_iso = pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")
    parsed_dmy = pd.to_datetime(date_str, format="%d/%m/%Y", errors="coerce")
    unparseable_dates = int(parsed_iso.fillna(parsed_dmy).isna().sum())

    numeric_stats = []
    for col in NUMERIC_COLUMNS:
        series = df[col].dropna().astype(float)
        q1 = float(series.quantile(0.25))
        median = float(series.quantile(0.50))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        upper_outliers = int((series > upper_bound).sum())
        lower_outliers = int((series < lower_bound).sum())
        numeric_stats.append(
            {
                "column": col,
                "count": int(len(series)),
                "min": round(float(series.min()), 2),
                "q1": round(q1, 2),
                "median": round(median, 2),
                "q3": round(q3, 2),
                "max": round(float(series.max()), 2),
                "iqr": round(iqr, 2),
                "lower_iqr_bound": round(lower_bound, 2),
                "upper_iqr_bound": round(upper_bound, 2),
                "lower_outliers": lower_outliers,
                "upper_outliers": upper_outliers,
            }
        )

    return {
        "input_file": str(raw_path),
        "rows": int(n_rows),
        "columns": int(n_cols),
        "dtypes": dtype_rows,
        "exact_duplicates": exact_dups,
        "duplicate_transaction_ids": txn_dups,
        "nulls": null_rows,
        "categoricals": categorical_stats,
        "dates": {
            "iso_pattern": iso_pattern,
            "dmy_pattern": dmy_pattern,
            "other_non_date_strings": other_dates,
            "total_unparseable": unparseable_dates,
        },
        "numerics": numeric_stats,
        "non_positive_quantity": int((df["quantity"] <= 0).sum()),
    }


def format_audit_markdown(summary: dict[str, Any]) -> str:
    """Render the audit summary dictionary as a structured Markdown report."""
    lines: list[str] = [
        "# Raw Retail Sales Data Audit Report",
        "",
        f"- **Source Dataset**: `{summary['input_file']}`",
        f"- **Shape**: **{summary['rows']:,} rows × {summary['columns']} columns**",
        f"- **Exact Duplicate Rows**: **{summary['exact_duplicates']}** "
        f"({summary['exact_duplicates'] / summary['rows']:.2%})",
        f"- **Duplicate `transaction_id` Entries**: **{summary['duplicate_transaction_ids']}** "
        f"({summary['duplicate_transaction_ids'] / summary['rows']:.2%})",
        f"- **Invalid Non-Positive `quantity` (`<= 0`)**: **{summary['non_positive_quantity']}** rows",
        "",
        "## 1. Schema, Data Types & Missingness",
        "",
        "| Column | Pandas Dtype | Non-Null Count | Null Count | Null % |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]

    null_lookup = {item["column"]: item for item in summary["nulls"]}
    for item in summary["dtypes"]:
        null_info = null_lookup[item["column"]]
        lines.append(
            f"| `{item['column']}` | `{item['dtype']}` | {item['non_null']:,} | "
            f"{null_info['null_count']:,} | {null_info['null_pct']:.2f}% |"
        )

    dates = summary["dates"]
    lines.extend(
        [
            "",
            "> **Note**: Under default `pd.read_csv()` parsing, `\"N/A\"` strings in "
            "`order_date` are read as `NaN`; inspecting raw text reveals "
            f"**{dates['total_unparseable']}** total unparseable dates "
            f"({dates['iso_pattern']} `YYYY-MM-DD`-shaped, {dates['dmy_pattern']} "
            f"`DD/MM/YYYY`-shaped, and {dates['other_non_date_strings']} non-date strings).",
            "",
            "## 2. Categorical Consistency Audit",
            "",
            "| Column | Raw Unique Values | Canonical Unique Values | Sample Dirty Variants |",
            "| :--- | ---: | ---: | :--- |",
        ]
    )

    for cat in summary["categoricals"]:
        variants = (
            ", ".join(f"`{repr(v)}`" for v in cat["sample_variants"])
            if cat["sample_variants"]
            else "_None_"
        )
        lines.append(
            f"| `{cat['column']}` | {cat['raw_unique']} | "
            f"{cat['canonical_unique']} | {variants} |"
        )

    lines.extend(
        [
            "",
            "## 3. Numeric Distributions & 1.5× IQR Outlier Bounds",
            "",
            "| Column | Count | Min | Q1 | Median | Q3 | Max | IQR | Lower Bound (`Q1 - 1.5*IQR`) | Upper Bound (`Q3 + 1.5*IQR`) | Lower Outliers | Upper Outliers |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for num in summary["numerics"]:
        lines.append(
            f"| `{num['column']}` | {num['count']:,} | {num['min']:,.2f} | "
            f"{num['q1']:,.2f} | {num['median']:,.2f} | {num['q3']:,.2f} | "
            f"{num['max']:,.2f} | {num['iqr']:,.2f} | {num['lower_iqr_bound']:,.2f} | "
            f"{num['upper_iqr_bound']:,.2f} | {num['lower_outliers']} | {num['upper_outliers']} |"
        )

    lines.append("")
    return "\n".join(lines)


def write_audit_report(raw_path: Path, report_path: Path) -> dict[str, Any]:
    """Audit ``raw_path`` and write the Markdown report to ``report_path``."""
    summary = compute_audit_summary(raw_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_audit_markdown(summary), encoding="utf-8")
    return summary


def main() -> None:
    """Entry point for generating ``reports/data_audit_report.md``."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "raw_retail_sales.csv"
    report_path = project_root / "reports" / "data_audit_report.md"

    summary = write_audit_report(raw_path, report_path)
    print(
        f"Audit report saved to {report_path} "
        f"({summary['rows']:,} rows x {summary['columns']} columns)"
    )


if __name__ == "__main__":
    main()
