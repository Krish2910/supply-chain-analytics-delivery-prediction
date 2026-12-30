"""Data loading, filtering, and dynamic insight generation for the Control Tower dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
AGG_DIR = BASE_DIR / "data" / "processed" / "agg"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"


def load_all_aggregates() -> Dict[str, pd.DataFrame]:
    return {
        "cube": pd.read_csv(AGG_DIR / "cube_monthly.csv"),
        "status": pd.read_csv(AGG_DIR / "cube_status.csv"),
        "geo_countries": pd.read_csv(AGG_DIR / "geo_countries.csv"),
        "geo_stores": pd.read_csv(AGG_DIR / "geo_store_origins.csv"),
        "categories": pd.read_csv(AGG_DIR / "product_categories.csv"),
        "discounts": pd.read_csv(AGG_DIR / "discount_impact.csv"),
        "quantities": pd.read_csv(AGG_DIR / "quantity_distribution.csv"),
        "durations": pd.read_csv(AGG_DIR / "shipping_durations.csv"),
        "cat_region": pd.read_csv(AGG_DIR / "category_region_risk.csv"),
    }


def load_json_reports() -> Dict[str, dict]:
    out = {}
    for key, path in [
        ("cleaning", PROCESSED_DIR / "cleaning_report.json"),
        ("sql", PROCESSED_DIR / "sql_results.json"),
        ("metrics", METRICS_PATH),
    ]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                out[key] = json.load(f)
        else:
            out[key] = {}
    return out


def compute_kpis(df_cube: pd.DataFrame) -> Dict[str, float]:
    """Compute exact weighted KPIs from a filtered slice of cube_monthly."""
    if df_cube.empty:
        return {
            "order_items": 0,
            "unique_orders": 0,
            "late_count": 0,
            "late_pct": 0.0,
            "non_late_pct": 0.0,
            "avg_scheduled_days": 0.0,
            "avg_actual_days": 0.0,
            "total_sales": 0.0,
            "total_profit": 0.0,
            "profit_margin_pct": 0.0,
            "avg_discount_pct": 0.0,
        }
    items = float(df_cube["order_items"].sum())
    unique_orders_approx = float(df_cube["unique_orders"].sum())
    late = float(df_cube["late_count"].sum())
    sales = float(df_cube["total_sales"].sum())
    profit = float(df_cube["total_profit"].sum())
    sched = float(df_cube["sum_scheduled_days"].sum()) / items if items else 0.0
    actual = float(df_cube["sum_actual_days"].sum()) / items if items else 0.0
    disc = float(df_cube["sum_discount_rate"].sum()) / items if items else 0.0

    return {
        "order_items": int(items),
        "unique_orders": int(unique_orders_approx),
        "late_count": int(late),
        "late_pct": (100.0 * late / items) if items else 0.0,
        "non_late_pct": (100.0 * (items - late) / items) if items else 0.0,
        "avg_scheduled_days": sched,
        "avg_actual_days": actual,
        "total_sales": sales,
        "total_profit": profit,
        "profit_margin_pct": (100.0 * profit / sales) if sales else 0.0,
        "avg_discount_pct": disc * 100.0,
    }


def generate_dynamic_recommendations(data: Dict[str, pd.DataFrame], reports: Dict[str, dict]) -> list[dict]:
    """Derive observations and business recommendations dynamically from actual data."""
    cube = data["cube"]
    cats = data["categories"]
    discs = data["discounts"]

    recs = []

    # 1. Shipping Mode SLA gap
    mode_df = (
        cube.groupby("Shipping Mode", observed=True)
        .agg(
            items=("order_items", "sum"),
            late=("late_count", "sum"),
            sched=("sum_scheduled_days", "sum"),
            actual=("sum_actual_days", "sum"),
        )
        .reset_index()
    )
    mode_df["late_pct"] = 100.0 * mode_df["late"] / mode_df["items"]
    mode_df["gap_days"] = (mode_df["actual"] - mode_df["sched"]) / mode_df["items"]
    worst_mode = mode_df.sort_values("late_pct", ascending=False).iloc[0]
    best_mode = mode_df.sort_values("late_pct", ascending=True).iloc[0]

    recs.append({
        "priority": "HIGH",
        "color": "#FF6B6B",
        "domain": "Shipping Mode & SLA Design",
        "observation": (
            f"{worst_mode['Shipping Mode']} carries a {worst_mode['late_pct']:.1f}% late delivery rate "
            f"across {int(worst_mode['items']):,} order items (avg delay gap: +{worst_mode['gap_days']:.2f} days). "
            f"In contrast, {best_mode['Shipping Mode']} records {best_mode['late_pct']:.1f}% late deliveries "
            f"across {int(best_mode['items']):,} order items."
        ),
        "recommendation": (
            f"Recalibrate promised SLAs and warehouse cut-off times for {worst_mode['Shipping Mode']} "
            f"(and Second Class expedited orders). Either extend promised transit windows by ~1 business day "
            f"or dedicate priority pick/pack lanes to prevent chronic SLA breaches."
        ),
    })

    # 2. Highest-risk regions
    reg_df = (
        cube.groupby("Order Region", observed=True)
        .agg(items=("order_items", "sum"), late=("late_count", "sum"), sales=("total_sales", "sum"))
        .reset_index()
    )
    reg_df = reg_df[reg_df["items"] >= 1000]
    reg_df["late_pct"] = 100.0 * reg_df["late"] / reg_df["items"]
    top_regs = reg_df.sort_values("late_pct", ascending=False).head(3)
    reg_summary = ", ".join([f"{r['Order Region']} ({r['late_pct']:.1f}%)" for _, r in top_regs.iterrows()])

    recs.append({
        "priority": "HIGH",
        "color": "#FF9F43",
        "domain": "Regional Fulfillment Monitoring",
        "observation": (
            f"Among regions with ≥1,000 order items, the highest late delivery rates occur in: {reg_summary}. "
            f"Combined, these three regions represent {int(top_regs['items'].sum()):,} order items "
            f"and ${top_regs['sales'].sum():,.0f} in sales."
        ),
        "recommendation": (
            "Establish carrier scorecards and weekly SLA reviews for these top-risk corridors. "
            "Pre-stage high-velocity SKUs closer to regional hubs and flag orders bound for high-delay regions "
            "at order confirmation."
        ),
    })

    # 3. Discount & profitability erosion
    high_disc = discs[discs["discount_band"].isin(["16-20%", "21-25%"])]
    low_disc = discs[discs["discount_band"].isin(["0%", "1-5%"])]
    hd_loss = 100.0 * high_disc["loss_rate"].mean() if not high_disc.empty else 0.0
    ld_loss = 100.0 * low_disc["loss_rate"].mean() if not low_disc.empty else 0.0
    hd_margin = 100.0 * (high_disc["total_profit"].sum() / high_disc["total_sales"].sum()) if high_disc["total_sales"].sum() > 0 else 0.0
    ld_margin = 100.0 * (low_disc["total_profit"].sum() / low_disc["total_sales"].sum()) if low_disc["total_sales"].sum() > 0 else 0.0

    recs.append({
        "priority": "MEDIUM",
        "color": "#5599FF",
        "domain": "Discount Governance & Margin Protection",
        "observation": (
            f"Orders with 16–25% discounts average a {hd_margin:.1f}% profit margin ({hd_loss:.1f}% loss-making items), "
            f"compared with a {ld_margin:.1f}% profit margin ({ld_loss:.1f}% loss-making items) in the 0–5% discount bands."
        ),
        "recommendation": (
            "Introduce margin-floor approvals on discounts above 15%, especially when paired with expedited shipping modes "
            "that already carry elevated SLA risk and operational cost."
        ),
    })

    # 4. Product categories: high revenue & high delay / low margin
    top_vol_cats = cats[cats["order_items"] >= 1000].sort_values("late_rate", ascending=False).head(3)
    cat_summary = ", ".join([f"{r['Category Name']} ({r['late_rate']*100:.1f}%)" for _, r in top_vol_cats.iterrows()])
    top_rev_cat = cats.sort_values("total_sales", ascending=False).iloc[0]

    recs.append({
        "priority": "MEDIUM",
        "color": "#20C9B0",
        "domain": "Inventory & Category Prioritization",
        "observation": (
            f"Highest revenue category is {top_rev_cat['Category Name']} (${top_rev_cat['total_sales']:,.0f}, "
            f"{top_rev_cat['late_rate']*100:.1f}% late). High-volume categories (≥1,000 items) with the highest delay rates "
            f"include: {cat_summary}."
        ),
        "recommendation": (
            "Maintain safety-stock buffers for top-revenue and high-delay categories, and prioritize automated "
            "pick-list generation for orders combining these categories with 1–2 day shipping windows."
        ),
    })

    # 5. ML operational triage
    metrics = reports.get("metrics", {})
    best_name = metrics.get("best_model", "")
    best_m = metrics.get("models", {}).get(best_name, {})
    if best_m:
        recs.append({
            "priority": "ACTION",
            "color": "#20C9B0",
            "domain": "Proactive Delay Risk Triage",
            "observation": (
                f"Using only order-placement features (zero post-delivery leakage), {best_name} achieves "
                f"ROC-AUC = {best_m.get('roc_auc', 0):.3f} and Recall = {best_m.get('recall', 0)*100:.1f}% "
                f"at the default 0.50 threshold on strictly future held-out orders."
            ),
            "recommendation": (
                "Deploy risk scoring at checkout to automatically assign orders to Low (<40%), Medium (40–65%), "
                "and High (≥65%) risk queues. Lowering the alert threshold to 0.40 increases recall for catching "
                "potential late orders when operational capacity allows proactive intervention."
            ),
        })

    return recs
