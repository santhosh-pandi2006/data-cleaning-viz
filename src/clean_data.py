"""Clean and enrich the raw retail sales dataset.

Reads ``data/raw/raw_retail_sales.csv``, applies deduplication, text
normalization, mixed-format date parsing, invalid-quantity filtering,
groupwise/default imputation, 1.5 * IQR upper-bound Winsorization, and
feature engineering, then writes ``data/processed/cleaned_retail_sales.csv``
and ``reports/cleaning_log.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


TEXT_COLUMNS: tuple[str, ...] = (
    "category",
    "sub_category",
    "region",
    "payment_method",
)


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove exact duplicate rows and duplicate ``transaction_id`` entries."""
    before_exact = len(df)
    deduped = df.drop_duplicates(keep="first").copy()
    exact_removed = before_exact - len(deduped)

    before_txn = len(deduped)
    deduped = deduped.drop_duplicates(subset=["transaction_id"], keep="first").copy()
    txn_removed = before_txn - len(deduped)

    return deduped, {
        "exact_duplicates": int(exact_removed),
        "duplicate_transaction_ids": int(txn_removed),
    }


def normalize_text_and_customers(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Strip whitespace and fix title casing; fill missing ``customer_id``."""
    cleaned = df.copy()
    for col in TEXT_COLUMNS:
        cleaned[col] = (
            cleaned[col]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
            .str.title()
        )

    missing_customers = int(cleaned["customer_id"].isna().sum())
    cleaned["customer_id"] = cleaned["customer_id"].fillna("Guest")
    return cleaned, {"customer_id": missing_customers}


def parse_and_filter_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Parse mixed ``YYYY-MM-DD`` and ``DD/MM/YYYY`` dates and drop invalid rows."""
    cleaned = df.copy()
    raw_dates = cleaned["order_date"].astype("string").str.strip()

    parsed_iso = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
    parsed_dmy = pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")
    cleaned["order_date"] = parsed_iso.fillna(parsed_dmy)

    invalid_count = int(cleaned["order_date"].isna().sum())
    cleaned = cleaned.dropna(subset=["order_date"]).copy()
    return cleaned, invalid_count


def filter_quantity_and_impute(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, dict[str, int]]:
    """Drop non-positive quantities and impute ``unit_price`` and ``discount_pct``."""
    before_qty = len(df)
    cleaned = df[df["quantity"] > 0].copy()
    dropped_qty = before_qty - len(cleaned)

    missing_price = int(cleaned["unit_price"].isna().sum())
    sub_medians = cleaned.groupby("sub_category")["unit_price"].transform("median")
    cleaned["unit_price"] = (
        cleaned["unit_price"]
        .fillna(sub_medians)
        .fillna(cleaned["unit_price"].median())
    )

    missing_discount = int(cleaned["discount_pct"].isna().sum())
    cleaned["discount_pct"] = cleaned["discount_pct"].fillna(0.0)

    return (
        cleaned,
        int(dropped_qty),
        {
            "unit_price": missing_price,
            "discount_pct": missing_discount,
        },
    )


def winsorize_upper_iqr(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("quantity", "unit_price"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cap extreme upper outliers in ``columns`` using the 1.5 * IQR rule."""
    cleaned = df.copy()
    stats: dict[str, Any] = {}

    for col in columns:
        series = cleaned[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        upper_bound = round(q3 + 1.5 * iqr, 2)

        capped_mask = series > upper_bound
        capped_count = int(capped_mask.sum())
        max_before = float(series.max())

        cleaned[col] = series.clip(upper=upper_bound)
        max_after = float(cleaned[col].max())

        stats[col] = {
            "count": capped_count,
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "upper_bound": upper_bound,
            "max_before_cap": round(max_before, 2),
            "max_after_cap": round(max_after, 2),
        }

    return cleaned, stats


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``gross_sales``, ``net_revenue``, ``order_month``, and ``day_of_week``."""
    enriched = df.copy()
    enriched["gross_sales"] = (enriched["quantity"] * enriched["unit_price"]).round(2)
    enriched["net_revenue"] = (
        enriched["quantity"]
        * enriched["unit_price"]
        * (1.0 - enriched["discount_pct"] / 100.0)
    ).round(2)
    enriched["order_month"] = enriched["order_date"].dt.strftime("%Y-%m")
    enriched["day_of_week"] = enriched["order_date"].dt.day_name()
    return enriched


def clean_retail_data(
    input_path: Path,
    output_path: Path,
    log_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the full cleaning pipeline and save CSV + JSON log outputs."""
    raw_df = pd.read_csv(input_path)
    initial_rows = len(raw_df)

    # 1. Remove exact duplicates and duplicate transaction_id entries
    df, dup_stats = remove_duplicates(raw_df)

    # 2. Normalize text columns and fill missing customer_id
    df, customer_imputes = normalize_text_and_customers(df)

    # 3. Parse mixed-format dates and drop unparseable dates
    df, invalid_dates_removed = parse_and_filter_dates(df)

    # 4. Drop quantity <= 0 and impute unit_price & discount_pct
    df, non_positive_qty_removed, numeric_imputes = filter_quantity_and_impute(df)

    # 5. Winsorize extreme upper outliers using 1.5 * IQR
    df, outlier_stats = winsorize_upper_iqr(df, columns=("quantity", "unit_price"))

    # 6. Engineer derived sales and time features
    df = engineer_features(df)
    df = df.reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, date_format="%Y-%m-%d")

    total_removed = (
        dup_stats["exact_duplicates"]
        + dup_stats["duplicate_transaction_ids"]
        + invalid_dates_removed
        + non_positive_qty_removed
    )
    nulls_imputed = {**customer_imputes, **numeric_imputes}
    total_imputed = sum(nulls_imputed.values())
    total_capped = sum(item["count"] for item in outlier_stats.values())

    cleaning_log: dict[str, Any] = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "initial_rows": int(initial_rows),
        "final_rows": int(len(df)),
        "rows_removed": {
            **dup_stats,
            "unparseable_order_dates": invalid_dates_removed,
            "non_positive_quantity": non_positive_qty_removed,
            "total_rows_removed": int(total_removed),
        },
        "nulls_imputed": {
            **nulls_imputed,
            "total_nulls_imputed": int(total_imputed),
        },
        "outliers_capped": {
            **outlier_stats,
            "total_outliers_capped": int(total_capped),
        },
        "engineered_columns": [
            "gross_sales",
            "net_revenue",
            "order_month",
            "day_of_week",
        ],
    }

    with log_path.open("w", encoding="utf-8") as fh:
        json.dump(cleaning_log, fh, indent=2)

    return df, cleaning_log


def main() -> None:
    """Entry point for cleaning ``data/raw/raw_retail_sales.csv``."""
    project_root = Path(__file__).resolve().parent.parent
    input_path = project_root / "data" / "raw" / "raw_retail_sales.csv"
    output_path = project_root / "data" / "processed" / "cleaned_retail_sales.csv"
    log_path = project_root / "reports" / "cleaning_log.json"

    df, log = clean_retail_data(input_path, output_path, log_path)
    print(f"Cleaned dataset saved to {output_path} ({len(df)} rows, {df.shape[1]} columns)")
    print(f"Cleaning summary saved to {log_path}")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
