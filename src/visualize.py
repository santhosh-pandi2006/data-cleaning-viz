"""Generate publication-quality visualizations and an executive dashboard.

Reads ``data/processed/cleaned_retail_sales.csv`` (and
``data/raw/raw_retail_sales.csv`` for the before/after outlier comparison, plus
``reports/cleaning_log.json`` for pipeline summary metadata) and exports four
standalone 300-DPI PNG figures alongside ``executive_dashboard.png`` in
``reports/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


# Okabe-Ito colorblind-safe palette accents
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
SLATE = "#4A5568"
LIGHT_GRID = "#E2E8F0"


def configure_style() -> None:
    """Apply clean, publication-ready Matplotlib and Seaborn styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "text.parse_math": False,
            "axes.edgecolor": "#CBD5E0",
            "axes.linewidth": 0.9,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "grid.color": LIGHT_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _format_currency_k(value: float, _pos: float | None = None) -> str:
    """Format dollar amounts compactly for axis ticks."""
    if abs(value) >= 1000:
        return f"${value / 1000:,.0f}k"
    return f"${value:,.0f}"


def _draw_monthly_revenue_trend(
    ax: plt.Axes,
    df: pd.DataFrame,
    compact: bool = False,
) -> None:
    """Draw monthly net revenue trend with data labels and peak callout."""
    monthly = (
        df.groupby("order_month", as_index=False)["net_revenue"]
        .sum()
        .sort_values("order_month")
        .reset_index(drop=True)
    )
    monthly["month_label"] = pd.to_datetime(
        monthly["order_month"] + "-01"
    ).dt.strftime("%b '%y")

    peak_idx = int(monthly["net_revenue"].idxmax())
    peak_row = monthly.iloc[peak_idx]
    mean_rev = float(monthly["net_revenue"].mean())
    pct_above_avg = (peak_row["net_revenue"] - mean_rev) / mean_rev * 100.0

    x_positions = list(range(len(monthly)))
    ax.plot(
        x_positions,
        monthly["net_revenue"],
        color=BLUE,
        linewidth=2.2 if compact else 2.5,
        marker="o",
        markersize=5.0 if compact else 6.5,
        markerfacecolor="white",
        markeredgewidth=1.8 if compact else 2.0,
        zorder=3,
        label="Monthly Net Revenue",
    )
    ax.fill_between(
        x_positions,
        monthly["net_revenue"],
        alpha=0.10,
        color=BLUE,
        zorder=2,
    )
    ax.axhline(
        mean_rev,
        color=SLATE,
        linestyle=":",
        linewidth=1.4,
        zorder=2,
        label=f"Monthly Avg (${mean_rev:,.0f})",
    )
    ax.scatter(
        [peak_idx],
        [peak_row["net_revenue"]],
        color=VERMILION,
        s=85 if compact else 115,
        zorder=5,
        edgecolor="white",
        linewidth=1.6,
    )

    y_vals = monthly["net_revenue"].to_numpy()
    y_span = float(y_vals.max() - y_vals.min())
    label_size = 6.3 if compact else 8.0
    prev_label_above: bool | None = None

    for idx, val in enumerate(y_vals):
        if idx == peak_idx:
            prev_label_above = True
            continue
        prev_val = y_vals[idx - 1] if idx > 0 else val
        next_val = y_vals[idx + 1] if idx < len(y_vals) - 1 else val
        is_local_trough = val <= prev_val and val <= next_val
        if idx == len(y_vals) - 1 and val > mean_rev:
            is_local_trough = False

        place_above = not is_local_trough
        # Avoid horizontal collision when two adjacent points sit at nearly the same height
        if (
            compact
            and idx > 0
            and prev_label_above is not None
            and place_above == prev_label_above
            and abs(val - prev_val) < y_span * 0.08
        ):
            place_above = not prev_label_above

        # Keep label clear of the peak marker right next to it
        x_offset = -8 if (compact and idx == peak_idx - 1) else 0
        va = "bottom" if place_above else "top"
        y_offset = (7 if compact else 9) if place_above else (-8 if compact else -10)
        prev_label_above = place_above

        ax.annotate(
            f"${val / 1000:.1f}k",
            xy=(idx, val),
            xytext=(x_offset, y_offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=label_size,
            color="#2D3748",
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.10",
                facecolor="white",
                edgecolor="none",
                alpha=0.82,
            ),
            zorder=4,
        )

    peak_text_x = peak_idx + (2.7 if compact else 2.1) if peak_idx < len(monthly) - 5 else peak_idx - 2.8
    peak_text_y = float(peak_row["net_revenue"]) + y_span * (0.24 if compact else 0.20)
    ax.annotate(
        f"Peak: {peak_row['month_label']}\n"
        f"${peak_row['net_revenue']:,.0f} (+{pct_above_avg:.0f}% vs. avg)",
        xy=(peak_idx, peak_row["net_revenue"]),
        xytext=(peak_text_x, peak_text_y),
        ha="center",
        va="center",
        fontsize=8.0 if compact else 9.5,
        fontweight="bold",
        color=VERMILION,
        bbox=dict(
            boxstyle="round,pad=0.35" if compact else "round,pad=0.45",
            facecolor="#FFF5F0",
            edgecolor=VERMILION,
            linewidth=1.2,
        ),
        arrowprops=dict(
            arrowstyle="->",
            color=VERMILION,
            lw=1.4,
            connectionstyle="arc3,rad=0.15",
        ),
        zorder=6,
    )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(
        monthly["month_label"],
        rotation=45 if compact else 40,
        ha="right",
        fontsize=7.8 if compact else 9.5,
    )
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(_format_currency_k))
    ax.set_ylim(y_vals.min() * 0.78, y_vals.max() + y_span * (0.42 if compact else 0.36))
    ax.set_xlim(-0.7, len(monthly) - 0.3)

    ax.set_xlabel("Order Month", labelpad=6 if compact else 10, fontsize=9.5 if compact else 11)
    ax.set_ylabel("Net Revenue (USD)", labelpad=6 if compact else 10, fontsize=9.5 if compact else 11)
    ax.set_title(
        f"Monthly Net Revenue Peaked in {peak_row['month_label']} at "
        f"${peak_row['net_revenue']:,.0f} (+{pct_above_avg:.0f}% vs. Avg)",
        fontsize=11.0 if compact else 13.5,
        pad=10 if compact else 16,
        loc="left",
    )
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.0 if compact else 9.5,
    )
    sns.despine(ax=ax, top=True, right=True)


def _draw_category_performance(
    ax_rev: plt.Axes,
    ax_aov: plt.Axes,
    df: pd.DataFrame,
    compact: bool = False,
) -> tuple[pd.Series, float]:
    """Draw paired horizontal bar charts for total revenue and AOV by category."""
    cat_summary = (
        df.groupby("category", as_index=False)
        .agg(
            total_revenue=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )

    top_cat = cat_summary.iloc[0]
    total_share = top_cat["total_revenue"] / cat_summary["total_revenue"].sum() * 100.0

    plot_df = cat_summary.iloc[::-1].reset_index(drop=True)
    y_pos = list(range(len(plot_df)))
    bar_label_fs = 8.0 if compact else 9.5

    # Total Net Revenue panel
    bars_rev = ax_rev.barh(
        y_pos,
        plot_df["total_revenue"],
        color=BLUE,
        height=0.60,
        edgecolor="none",
    )
    ax_rev.set_yticks(y_pos)
    ax_rev.set_yticklabels(
        plot_df["category"],
        fontweight="bold",
        fontsize=8.5 if compact else 9.5,
    )
    ax_rev.xaxis.set_major_formatter(mticker.FuncFormatter(_format_currency_k))
    ax_rev.set_xlim(0, plot_df["total_revenue"].max() * (1.30 if compact else 1.24))
    ax_rev.set_xlabel(
        "Total Net Revenue (USD)",
        labelpad=6 if compact else 8,
        fontsize=9.2 if compact else 11,
    )
    ax_rev.set_title(
        "Category Total Net Revenue",
        fontsize=10.5 if compact else 11.5,
        pad=8 if compact else 10,
        loc="left",
    )
    ax_rev.grid(axis="y", visible=False)
    ax_rev.tick_params(axis="x", labelsize=8.2 if compact else 9.5)

    for bar in bars_rev:
        width = bar.get_width()
        label_txt = f"${width / 1000:.1f}k" if compact else f"${width:,.0f}"
        ax_rev.text(
            width + plot_df["total_revenue"].max() * 0.025,
            bar.get_y() + bar.get_height() / 2,
            label_txt,
            va="center",
            ha="left",
            fontsize=bar_label_fs,
            fontweight="bold",
            color="#1A202C",
        )

    # Average Order Value panel
    bars_aov = ax_aov.barh(
        y_pos,
        plot_df["avg_order_value"],
        color=TEAL,
        height=0.60,
        edgecolor="none",
    )
    ax_aov.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_aov.set_xlim(0, plot_df["avg_order_value"].max() * (1.28 if compact else 1.22))
    ax_aov.set_xlabel(
        "Average Order Value (USD)",
        labelpad=6 if compact else 8,
        fontsize=9.2 if compact else 11,
    )
    ax_aov.set_title(
        "Category Avg Order Value (AOV)",
        fontsize=10.5 if compact else 11.5,
        pad=8 if compact else 10,
        loc="left",
    )
    ax_aov.grid(axis="y", visible=False)
    ax_aov.tick_params(axis="x", labelsize=8.2 if compact else 9.5)
    if compact:
        ax_aov.tick_params(axis="y", labelleft=False)

    for bar in bars_aov:
        width = bar.get_width()
        ax_aov.text(
            width + plot_df["avg_order_value"].max() * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"${width:,.2f}" if not compact else f"${width:,.0f}",
            va="center",
            ha="left",
            fontsize=bar_label_fs,
            fontweight="bold",
            color="#1A202C",
        )

    for ax in (ax_rev, ax_aov):
        sns.despine(ax=ax, top=True, right=True)

    return top_cat, total_share


def _draw_price_outlier_comparison(
    ax_log: plt.Axes,
    ax_zoom: plt.Axes,
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    compact: bool = False,
) -> tuple[float, float, float]:
    """Draw side-by-side raw vs cleaned unit_price boxplots (log + linear zoom)."""
    raw_prices = raw_df["unit_price"].dropna().astype(float)
    clean_prices = clean_df["unit_price"].dropna().astype(float)

    raw_label = "Raw\n(Before)" if compact else "Before Cleaning\n(Raw Data)"
    clean_label = "Cleaned\n(1.5x IQR)" if compact else "After Cleaning\n(1.5x IQR Capped)"

    plot_df = pd.DataFrame(
        {
            "unit_price": pd.concat([raw_prices, clean_prices], ignore_index=True),
            "stage": [raw_label] * len(raw_prices) + [clean_label] * len(clean_prices),
        }
    )
    palette = {raw_label: VERMILION, clean_label: BLUE}

    raw_max = float(raw_prices.max())
    clean_max = float(clean_prices.max())
    raw_median = float(raw_prices.median())
    clean_median = float(clean_prices.median())

    raw_q1 = float(raw_prices.quantile(0.25))
    raw_q3 = float(raw_prices.quantile(0.75))
    raw_whisker_hi = raw_q3 + 1.5 * (raw_q3 - raw_q1)
    raw_outliers = raw_prices[raw_prices > raw_whisker_hi].to_numpy()
    rng = np.random.default_rng(42)
    jitter_log = rng.uniform(-0.09, 0.09, size=len(raw_outliers))

    # Panel 1: Log scale showing extreme raw outliers vs capped distribution
    sns.boxplot(
        data=plot_df,
        x="stage",
        y="unit_price",
        hue="stage",
        palette=palette,
        width=0.45,
        legend=False,
        showfliers=False,
        boxprops=dict(alpha=0.88),
        medianprops=dict(color="white", linewidth=2.0),
        ax=ax_log,
    )
    ax_log.scatter(
        jitter_log,
        raw_outliers,
        color=VERMILION,
        alpha=0.68,
        s=18 if compact else 28,
        edgecolor="white",
        linewidth=0.4,
        zorder=4,
        label=f"Raw Outliers (n={len(raw_outliers)})",
    )
    ax_log.set_yscale("log")
    ax_log.set_ylim(5, raw_max * 2.4)
    ax_log.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_log.set_xlabel("")
    ax_log.set_ylabel(
        "Unit Price (Log Scale)" if compact else "Unit Price (USD, Log Scale)",
        labelpad=6 if compact else 8,
        fontsize=9.2 if compact else 11,
    )
    ax_log.set_title(
        "Outlier Mitigation (Log)" if compact else "Full Range: Extreme Outliers Mitigated",
        fontsize=10.5 if compact else 11.5,
        pad=8 if compact else 10,
    )
    ax_log.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=7.5 if compact else 9.0,
    )
    ax_log.tick_params(axis="both", labelsize=8.2 if compact else 9.5)

    ax_log.annotate(
        f"Raw Max:\n${raw_max:,.0f}" if compact else f"Raw Max: ${raw_max:,.2f}",
        xy=(float(jitter_log[int(np.argmax(raw_outliers))]), raw_max),
        xytext=(0.56 if compact else 0.52, raw_max * (0.42 if compact else 0.52)),
        fontsize=7.5 if compact else 9.0,
        fontweight="bold",
        color=VERMILION,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F0", edgecolor=VERMILION),
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.2),
    )
    ax_log.annotate(
        f"Cap: ${clean_max:,.0f}" if compact else f"Capped Max: ${clean_max:,.2f}",
        xy=(1, clean_max),
        xytext=(1.0, clean_max * (4.2 if compact else 3.8)),
        fontsize=7.5 if compact else 9.0,
        fontweight="bold",
        color=BLUE,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EBF8FF", edgecolor=BLUE),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
    )

    # Panel 2: Linear zoom showing core box stability & Winsorization cap
    sns.boxplot(
        data=plot_df,
        x="stage",
        y="unit_price",
        hue="stage",
        palette=palette,
        width=0.45,
        legend=False,
        showfliers=False,
        boxprops=dict(alpha=0.88),
        medianprops=dict(color="white", linewidth=2.0),
        ax=ax_zoom,
    )
    zoom_limit = clean_max * 1.24
    zoom_outliers = raw_outliers[raw_outliers <= zoom_limit]
    jitter_zoom = rng.uniform(-0.08, 0.08, size=len(zoom_outliers))
    ax_zoom.scatter(
        jitter_zoom,
        zoom_outliers,
        color=VERMILION,
        alpha=0.65,
        s=16 if compact else 24,
        edgecolor="white",
        linewidth=0.4,
        zorder=4,
    )
    ax_zoom.set_ylim(0, zoom_limit)
    ax_zoom.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_zoom.axhline(
        clean_max,
        color=BLUE,
        linestyle="--",
        linewidth=1.3,
        label=f"Upper Cap (${clean_max:,.2f})",
    )
    ax_zoom.set_xlabel("")
    ax_zoom.set_ylabel(
        "Unit Price ($0–$500)" if compact else "Unit Price (USD, Linear Zoom)",
        labelpad=6 if compact else 8,
        fontsize=9.2 if compact else 11,
    )
    ax_zoom.set_title(
        "Core Boxplot ($0–$500)" if compact else "Core Distribution ($0–$500 Zoom)",
        fontsize=10.5 if compact else 11.5,
        pad=8 if compact else 10,
    )
    ax_zoom.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=7.5 if compact else 9.0,
    )
    ax_zoom.tick_params(axis="both", labelsize=8.2 if compact else 9.5)

    median_fs = 7.3 if compact else 8.5
    ax_zoom.text(
        0,
        raw_median + 12,
        f"Median\n${raw_median:.2f}",
        ha="center",
        va="bottom",
        fontsize=median_fs,
        fontweight="bold",
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"),
    )
    ax_zoom.text(
        1,
        clean_median + 12,
        f"Median\n${clean_median:.2f}",
        ha="center",
        va="bottom",
        fontsize=median_fs,
        fontweight="bold",
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="none"),
    )

    for ax in (ax_log, ax_zoom):
        sns.despine(ax=ax, top=True, right=True)

    return raw_max, clean_max, clean_median


def _draw_region_category_heatmap(
    ax: plt.Axes,
    df: pd.DataFrame,
    compact: bool = False,
) -> None:
    """Draw an annotated net_revenue heatmap across region and category."""
    pivot = df.pivot_table(
        index="region",
        columns="category",
        values="net_revenue",
        aggfunc="sum",
        fill_value=0.0,
    )

    row_order = pivot.sum(axis=1).sort_values(ascending=False).index
    col_order = pivot.sum(axis=0).sort_values(ascending=False).index
    pivot = pivot.loc[row_order, col_order]

    top_region, top_cat = pivot.stack().idxmax()
    top_cell_val = float(pivot.loc[top_region, top_cat])

    wrapped_cols = [
        col.replace(" & ", " &\n") if len(col) > 12 else col
        for col in pivot.columns
    ]

    sns.heatmap(
        pivot,
        annot=True,
        fmt=",.0f",
        cmap="YlGnBu",
        linewidths=1.0,
        linecolor="white",
        cbar_kws={
            "label": "Net Revenue (USD)",
            "format": mticker.FuncFormatter(_format_currency_k),
        },
        annot_kws={"fontsize": 8.2 if compact else 10.0, "fontweight": "bold"},
        ax=ax,
    )

    for text_obj in ax.texts:
        text_obj.set_text(f"${text_obj.get_text()}")

    ax.set_xticklabels(
        wrapped_cols,
        rotation=0,
        ha="center",
        fontweight="bold",
        fontsize=7.8 if compact else 9.5,
    )
    ax.set_yticklabels(
        pivot.index,
        rotation=0,
        fontweight="bold",
        fontsize=8.5 if compact else 9.5,
    )
    ax.set_xlabel("Product Category", labelpad=8 if compact else 12, fontsize=9.5 if compact else 11)
    ax.set_ylabel("Sales Region", labelpad=8 if compact else 10, fontsize=9.5 if compact else 11)
    ax.set_title(
        f"{top_region} Region & {top_cat} Drive Peak Cell Revenue (${top_cell_val:,.0f})",
        fontsize=11.0 if compact else 13.5,
        pad=10 if compact else 16,
        loc="left",
    )


def plot_monthly_revenue_trend(df: pd.DataFrame, output_path: Path) -> None:
    """Save standalone monthly net revenue trend chart at 300 DPI."""
    fig, ax = plt.subplots(figsize=(14.5, 6.5))
    _draw_monthly_revenue_trend(ax, df, compact=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_category_performance(df: pd.DataFrame, output_path: Path) -> None:
    """Save standalone category performance horizontal bar chart at 300 DPI."""
    fig, (ax_rev, ax_aov) = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        sharey=True,
        layout="constrained",
    )
    top_cat, total_share = _draw_category_performance(ax_rev, ax_aov, df, compact=False)
    fig.suptitle(
        f"{top_cat['category']} Leads Total Revenue (${top_cat['total_revenue']:,.0f}, "
        f"{total_share:.1f}% Share) and Highest AOV (${top_cat['avg_order_value']:,.2f})",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_price_outlier_comparison(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save standalone raw vs cleaned unit_price boxplot comparison at 300 DPI."""
    fig, (ax_log, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(13.5, 6.2),
        layout="constrained",
    )
    raw_max, clean_max, clean_median = _draw_price_outlier_comparison(
        ax_log,
        ax_zoom,
        raw_df,
        clean_df,
        compact=False,
    )
    fig.suptitle(
        f"1.5x IQR Winsorization Capped Unit Price Max From ${raw_max:,.0f} to "
        f"${clean_max:,.2f} While Preserving Core Median (~${clean_median:.0f})",
        fontsize=13.0,
        fontweight="bold",
        x=0.02,
        ha="left",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_region_category_heatmap(df: pd.DataFrame, output_path: Path) -> None:
    """Save standalone region x category net_revenue heatmap at 300 DPI."""
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    _draw_region_category_heatmap(ax, df, compact=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _format_cleaning_footer(cleaning_log: dict[str, Any] | None) -> str:
    """Build a concise pipeline footer note from ``cleaning_log.json``."""
    if not cleaning_log:
        return (
            "Data Cleaning Pipeline: Removed exact/ID duplicates, normalized text casing "
            "& whitespace, parsed mixed dates, dropped quantity <= 0, imputed missing "
            "unit_price (sub-category median) & discount_pct (0%), and capped outliers (1.5x IQR)."
        )

    removed = cleaning_log["rows_removed"]
    imputed = cleaning_log["nulls_imputed"]
    capped = cleaning_log["outliers_capped"]
    return (
        f"Pipeline Summary ({cleaning_log['initial_rows']:,} raw -> {cleaning_log['final_rows']:,} "
        f"cleaned rows): Removed {removed['exact_duplicates']} duplicates, "
        f"{removed['unparseable_order_dates']} invalid dates & {removed['non_positive_quantity']} "
        f"non-positive qty | Imputed {imputed['total_nulls_imputed']} nulls "
        f"(customer_id='Guest', sub-category median unit_price, 0% discount) | "
        f"Winsorized {capped['total_outliers_capped']} upper outliers via 1.5x IQR."
    )


def build_executive_dashboard(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    output_path: Path,
    cleaning_log: dict[str, Any] | None = None,
) -> None:
    """Assemble and save a 16x11 inch, 300-DPI 2x2 executive dashboard."""
    total_records = len(clean_df)
    total_revenue = float(clean_df["net_revenue"].sum())
    avg_order_value = float(clean_df["net_revenue"].mean())
    date_min = clean_df["order_date"].min()
    date_max = clean_df["order_date"].max()

    fig = plt.figure(figsize=(16, 11), constrained_layout=True)
    fig.get_layout_engine().set(
        rect=(0.015, 0.045, 0.97, 0.845),
        w_pad=0.14,
        h_pad=0.14,
        wspace=0.06,
        hspace=0.08,
    )

    outer_gs = fig.add_gridspec(2, 2)

    # Quadrant 1 (Top-Left): Monthly Revenue Trend
    ax_trend = fig.add_subplot(outer_gs[0, 0])
    _draw_monthly_revenue_trend(ax_trend, clean_df, compact=True)

    # Quadrant 2 (Top-Right): Category Performance (Revenue & AOV)
    cat_gs = outer_gs[0, 1].subgridspec(1, 2, wspace=0.12)
    ax_cat_rev = fig.add_subplot(cat_gs[0, 0])
    ax_cat_aov = fig.add_subplot(cat_gs[0, 1], sharey=ax_cat_rev)
    _draw_category_performance(ax_cat_rev, ax_cat_aov, clean_df, compact=True)

    # Quadrant 3 (Bottom-Left): Price Outlier Mitigation (Raw vs Cleaned)
    box_gs = outer_gs[1, 0].subgridspec(1, 2, wspace=0.28)
    ax_box_log = fig.add_subplot(box_gs[0, 0])
    ax_box_zoom = fig.add_subplot(box_gs[0, 1])
    _draw_price_outlier_comparison(
        ax_box_log,
        ax_box_zoom,
        raw_df,
        clean_df,
        compact=True,
    )

    # Quadrant 4 (Bottom-Right): Region x Category Revenue Heatmap
    ax_heat = fig.add_subplot(outer_gs[1, 1])
    _draw_region_category_heatmap(ax_heat, clean_df, compact=True)

    # Header: Main title & KPI subtitle
    fig.text(
        0.015,
        0.968,
        "E-Commerce Retail Sales — Executive Performance & Data Quality Dashboard",
        fontsize=17.5,
        fontweight="bold",
        color="#1A202C",
        ha="left",
        va="top",
    )
    fig.text(
        0.015,
        0.933,
        f"Cleaned Records: {total_records:,} orders ({date_min} to {date_max})   |   "
        f"Total Net Revenue: ${total_revenue:,.2f}   |   "
        f"Overall AOV: ${avg_order_value:,.2f}",
        fontsize=11.5,
        fontweight="bold",
        color=BLUE,
        ha="left",
        va="top",
    )

    # Footer: Cleaning pipeline summary
    fig.text(
        0.015,
        0.016,
        _format_cleaning_footer(cleaning_log),
        fontsize=9.0,
        color=SLATE,
        ha="left",
        va="bottom",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="#F7FAFC",
            edgecolor="#E2E8F0",
            linewidth=0.8,
        ),
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def generate_all_charts(
    raw_path: Path,
    clean_path: Path,
    figures_dir: Path,
    log_path: Path | None = None,
) -> list[Path]:
    """Generate the four standalone 300-DPI figures and the executive dashboard."""
    configure_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)

    cleaning_log: dict[str, Any] | None = None
    if log_path is not None and log_path.exists():
        with log_path.open("r", encoding="utf-8") as fh:
            cleaning_log = json.load(fh)

    outputs = [
        figures_dir / "01_monthly_revenue_trend.png",
        figures_dir / "02_category_performance.png",
        figures_dir / "03_price_outlier_comparison.png",
        figures_dir / "04_region_category_heatmap.png",
        figures_dir / "executive_dashboard.png",
    ]

    plot_monthly_revenue_trend(clean_df, outputs[0])
    plot_category_performance(clean_df, outputs[1])
    plot_price_outlier_comparison(raw_df, clean_df, outputs[2])
    plot_region_category_heatmap(clean_df, outputs[3])
    build_executive_dashboard(raw_df, clean_df, outputs[4], cleaning_log=cleaning_log)

    return outputs


def main() -> None:
    """Entry point for generating all retail sales visualizations and dashboard."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "raw_retail_sales.csv"
    clean_path = project_root / "data" / "processed" / "cleaned_retail_sales.csv"
    log_path = project_root / "reports" / "cleaning_log.json"
    figures_dir = project_root / "reports" / "figures"

    outputs = generate_all_charts(raw_path, clean_path, figures_dir, log_path=log_path)
    for path in outputs:
        print(f"Saved chart: {path}")


if __name__ == "__main__":
    main()
