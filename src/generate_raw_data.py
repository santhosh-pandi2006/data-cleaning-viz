"""Generate a realistic dirty e-commerce retail sales dataset.

Creates ``data/raw/raw_retail_sales.csv`` with 1,500 rows containing
intentional data quality defects for downstream cleaning and EDA.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


CATALOG: dict[str, list[tuple[str, float, float]]] = {
    "Electronics": [
        ("Headphones", 25.0, 250.0),
        ("Smartwatch", 80.0, 450.0),
        ("Laptop", 450.0, 1800.0),
        ("Bluetooth Speaker", 30.0, 220.0),
        ("Tablet", 150.0, 900.0),
    ],
    "Clothing": [
        ("T-Shirt", 12.0, 45.0),
        ("Jeans", 35.0, 120.0),
        ("Jacket", 60.0, 260.0),
        ("Sneakers", 45.0, 180.0),
        ("Dress", 40.0, 190.0),
    ],
    "Home & Kitchen": [
        ("Coffee Maker", 35.0, 240.0),
        ("Blender", 28.0, 180.0),
        ("Cookware Set", 65.0, 350.0),
        ("Air Purifier", 75.0, 320.0),
        ("Desk Lamp", 18.0, 95.0),
    ],
    "Beauty & Personal Care": [
        ("Moisturizer", 14.0, 75.0),
        ("Perfume", 40.0, 185.0),
        ("Hair Dryer", 25.0, 160.0),
        ("Serum", 18.0, 95.0),
    ],
    "Sports & Outdoors": [
        ("Yoga Mat", 15.0, 70.0),
        ("Running Shoes", 55.0, 210.0),
        ("Camping Tent", 90.0, 420.0),
        ("Water Bottle", 10.0, 45.0),
    ],
    "Books & Stationery": [
        ("Hardcover Novel", 14.0, 38.0),
        ("Notebook Set", 8.0, 32.0),
        ("Art Supplies", 16.0, 90.0),
        ("Technical Guide", 28.0, 85.0),
    ],
}

REGIONS: list[str] = ["North", "South", "East", "West", "Central"]
PAYMENT_METHODS: list[str] = [
    "Credit Card",
    "Debit Card",
    "UPI",
    "Net Banking",
    "Cash on Delivery",
    "Digital Wallet",
]
DISCOUNT_TIERS: list[float] = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
INVALID_DATES: list[str] = [
    "N/A",
    "TBD",
    "invalid_date",
    "2025-13-45",
    "31/02/2025",
    "unknown",
]


def _corrupt_text_format(
    values: np.ndarray,
    rng: np.random.Generator,
    defect_rate: float = 0.28,
) -> list[str]:
    """Inject inconsistent casing and trailing/leading whitespace into strings."""
    result: list[str] = []
    for val in values:
        text = str(val)
        if rng.random() < defect_rate:
            style = rng.choice(["lower", "upper", "title_trail", "lower_trail", "both_pad"])
            if style == "lower":
                text = text.lower()
            elif style == "upper":
                text = text.upper()
            elif style == "title_trail":
                text = f"{text}  "
            elif style == "lower_trail":
                text = f"{text.lower()} "
            else:
                text = f" {text.upper()} "
        result.append(text)
    return result


def _format_dirty_dates(
    timestamps: pd.DatetimeIndex,
    rng: np.random.Generator,
    ddmmyyyy_rate: float = 0.35,
    invalid_rate: float = 0.04,
) -> list[str]:
    """Format dates with mixed YYYY-MM-DD, DD/MM/YYYY, and invalid strings."""
    formatted: list[str] = []
    for ts in timestamps:
        roll = rng.random()
        if roll < invalid_rate:
            formatted.append(str(rng.choice(INVALID_DATES)))
        elif roll < invalid_rate + ddmmyyyy_rate:
            formatted.append(ts.strftime("%d/%m/%Y"))
        else:
            formatted.append(ts.strftime("%Y-%m-%d"))
    return formatted


def generate_dirty_retail_data(
    total_rows: int = 1500,
    duplicate_rate: float = 0.06,
    missing_rate: float = 0.08,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic dirty e-commerce sales DataFrame.

    Args:
        total_rows: Exact number of rows in the output DataFrame.
        duplicate_rate: Target fraction of exact duplicate rows.
        missing_rate: Target fraction of missing values in ``customer_id``,
            ``unit_price``, and ``discount_pct``.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with 10 columns and intentional data quality defects.
    """
    rng = np.random.default_rng(seed)
    n_duplicates = round(total_rows * duplicate_rate)
    n_base = total_rows - n_duplicates

    categories = list(CATALOG.keys())
    cat_probs = [0.24, 0.22, 0.18, 0.14, 0.12, 0.10]
    chosen_categories = rng.choice(categories, size=n_base, p=cat_probs)

    sub_categories: list[str] = []
    unit_prices = np.empty(n_base, dtype=float)
    for idx, cat in enumerate(chosen_categories):
        items = CATALOG[str(cat)]
        sub_cat, low_price, high_price = items[int(rng.integers(0, len(items)))]
        sub_categories.append(sub_cat)
        unit_prices[idx] = round(float(rng.uniform(low_price, high_price)), 2)

    transaction_ids = [f"TXN-{100001 + i}" for i in range(n_base)]
    customer_pool = [f"CUST-{i:04d}" for i in range(1, 451)]
    customer_ids = rng.choice(customer_pool, size=n_base).astype(object)

    start_date = pd.Timestamp("2024-01-01")
    end_date = pd.Timestamp("2025-12-31")
    day_offsets = rng.integers(0, (end_date - start_date).days + 1, size=n_base)
    raw_dates = start_date + pd.to_timedelta(day_offsets, unit="D")
    order_dates = _format_dirty_dates(raw_dates, rng)

    chosen_regions = rng.choice(REGIONS, size=n_base, p=[0.24, 0.20, 0.20, 0.22, 0.14])
    payment_methods = rng.choice(
        PAYMENT_METHODS,
        size=n_base,
        p=[0.30, 0.20, 0.22, 0.10, 0.10, 0.08],
    )

    quantities = rng.choice(
        [1, 2, 3, 4, 5, 6, 8, 10],
        size=n_base,
        p=[0.35, 0.25, 0.15, 0.10, 0.06, 0.04, 0.03, 0.02],
    ).astype(int)

    discounts = rng.choice(
        DISCOUNT_TIERS,
        size=n_base,
        p=[0.35, 0.15, 0.20, 0.12, 0.10, 0.05, 0.03],
    ).astype(float)

    # Inject negative quantities (~2.5% of base rows)
    n_neg_qty = max(1, round(n_base * 0.025))
    neg_indices = rng.choice(n_base, size=n_neg_qty, replace=False)
    quantities[neg_indices] = -rng.integers(1, 6, size=n_neg_qty)

    # Inject extreme quantity outliers (~1.2% of base rows, disjoint from negative)
    remaining_qty_idx = np.setdiff1d(np.arange(n_base), neg_indices)
    n_qty_outliers = max(1, round(n_base * 0.012))
    qty_outlier_idx = rng.choice(remaining_qty_idx, size=n_qty_outliers, replace=False)
    quantities[qty_outlier_idx] = rng.choice(
        [150, 250, 500, 850, 1200],
        size=n_qty_outliers,
    )

    # Inject extreme unit_price outliers (~1.5% of base rows)
    n_price_outliers = max(1, round(n_base * 0.015))
    price_outlier_idx = rng.choice(n_base, size=n_price_outliers, replace=False)
    unit_prices[price_outlier_idx] = np.round(
        rng.uniform(12000.0, 99999.0, size=n_price_outliers),
        2,
    )

    # Inject ~8% missing values in customer_id, unit_price, and discount_pct
    for target_arr in (customer_ids, unit_prices, discounts):
        n_missing = round(n_base * missing_rate)
        miss_idx = rng.choice(n_base, size=n_missing, replace=False)
        target_arr[miss_idx] = np.nan

    base_df = pd.DataFrame(
        {
            "transaction_id": transaction_ids,
            "order_date": order_dates,
            "customer_id": customer_ids,
            "category": _corrupt_text_format(chosen_categories, rng, defect_rate=0.30),
            "sub_category": sub_categories,
            "region": _corrupt_text_format(chosen_regions, rng, defect_rate=0.30),
            "payment_method": payment_methods,
            "quantity": quantities,
            "unit_price": unit_prices,
            "discount_pct": discounts,
        }
    )

    # Inject exact duplicate rows (~6% of total_rows) and shuffle
    dup_indices = rng.choice(n_base, size=n_duplicates, replace=False)
    dup_df = base_df.iloc[dup_indices]
    combined_df = pd.concat([base_df, dup_df], ignore_index=True)
    shuffled_df = combined_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return shuffled_df


def save_raw_dataset(
    output_path: Path,
    total_rows: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate the raw retail sales dataset and write it to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dirty_retail_data(total_rows=total_rows, seed=seed)
    df.to_csv(output_path, index=False)
    return df


def main() -> None:
    """Entry point for generating ``data/raw/raw_retail_sales.csv``."""
    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "raw" / "raw_retail_sales.csv"
    df = save_raw_dataset(output_path)

    dup_count = int(df.duplicated(keep="first").sum())
    print(f"Saved {len(df)} rows to {output_path}")
    print(f"Exact duplicate rows: {dup_count} ({dup_count / len(df):.2%})")
    for col in ("customer_id", "unit_price", "discount_pct"):
        miss_count = int(df[col].isna().sum())
        print(f"Missing {col}: {miss_count} ({miss_count / len(df):.2%})")
    print(f"Negative quantities: {int((df['quantity'] < 0).sum())}")
    print(f"Extreme quantity outliers (>100): {int((df['quantity'] > 100).sum())}")
    print(f"Extreme unit_price outliers (>5000): {int((df['unit_price'] > 5000).sum())}")


if __name__ == "__main__":
    main()
