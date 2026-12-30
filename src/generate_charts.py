"""Generate publication-grade dark-themed analytical visuals in screenshots/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
AGG_DIR = BASE_DIR / "data" / "processed" / "agg"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
OUT_DIR = BASE_DIR / "screenshots"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BG = "#101827"
CARD = "#1E293B"
TEAL = "#20C9B0"
ORANGE = "#FF9F43"
CORAL = "#FF6B6B"
BLUE = "#5599FF"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
GRID = "#253349"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.6,
    "font.family": "DejaVu Sans",
})


def make_overview_chart() -> None:
    cube = pd.read_csv(AGG_DIR / "cube_monthly.csv")
    status = pd.read_csv(AGG_DIR / "cube_status.csv")

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))
    fig.suptitle("Supply Chain Control Tower — Operations Overview", fontsize=16, fontweight="bold", y=0.98)

    # 1. Late vs Non-Late Donut
    late = cube["late_count"].sum()
    total = cube["order_items"].sum()
    ax = axes[0, 0]
    ax.pie(
        [late, total - late],
        labels=["Late Delivery Risk", "No Late Risk"],
        autopct="%1.1f%%",
        startangle=90,
        colors=[CORAL, TEAL],
        wedgeprops=dict(width=0.42, edgecolor=BG, linewidth=2),
        textprops=dict(color=TEXT, fontsize=10),
    )
    ax.set_title("Late vs. Non-Late Distribution (180,519 Items)", fontsize=12, pad=10)

    # 2. Shipping Mode Late Rate
    ax = axes[0, 1]
    mdf = cube.groupby("Shipping Mode").agg(items=("order_items", "sum"), late=("late_count", "sum")).reset_index()
    mdf["rate"] = 100 * mdf["late"] / mdf["items"]
    mdf = mdf.sort_values("rate")
    colors = [TEAL if r < 42 else BLUE if r < 55 else ORANGE if r < 85 else CORAL for r in mdf["rate"]]
    bars = ax.barh(mdf["Shipping Mode"], mdf["rate"], color=colors)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Late Delivery Rate (%)")
    ax.set_title("Late Delivery Rate by Shipping Mode", fontsize=12, pad=10)
    ax.grid(axis="x")
    for b, r, n in zip(bars, mdf["rate"], mdf["items"]):
        ax.text(r + 1.5, b.get_y() + b.get_height() / 2, f"{r:.1f}% ({n:,})", va="center", fontsize=9, color=TEXT)

    # 3. Monthly Order-Item Volume
    ax = axes[1, 0]
    mo = cube.groupby("order_year_month").agg(items=("order_items", "sum"), late=("late_count", "sum")).reset_index().sort_values("order_year_month")
    ax.bar(range(len(mo)), mo["items"], color=BLUE, alpha=0.85, label="Order Items")
    ax.set_xticks(range(0, len(mo), 6))
    ax.set_xticklabels(mo["order_year_month"].iloc[::6], rotation=20, fontsize=8)
    ax.set_ylabel("Order-Item Records")
    ax.set_title("Monthly Order-Item Volume Trend", fontsize=12, pad=10)
    ax.grid(axis="y")

    # 4. Delivery Status Breakdown
    ax = axes[1, 1]
    sdf = status.groupby("Delivery Status")["order_items"].sum().sort_values(ascending=False)
    scol = [CORAL if s == "Late delivery" else TEAL if s == "Advance shipping" else BLUE if s == "Shipping on time" else ORANGE for s in sdf.index]
    bars = ax.bar(sdf.index, sdf.values / 1000, color=scol)
    ax.set_ylabel("Order Items (Thousands)")
    ax.set_title("Historical Delivery Status Distribution", fontsize=12, pad=10)
    ax.tick_params(axis="x", labelsize=8.5, rotation=10)
    ax.grid(axis="y")
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}K", ha="center", fontsize=9, color=TEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "operations_overview.png", dpi=150, facecolor=BG)
    plt.close(fig)


def make_geo_and_product_chart() -> None:
    cats = pd.read_csv(AGG_DIR / "product_categories.csv")
    discs = pd.read_csv(AGG_DIR / "discount_impact.csv")
    cube = pd.read_csv(AGG_DIR / "cube_monthly.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.suptitle("Regional Risk, Product Revenue & Discount Impact", fontsize=15, fontweight="bold", y=0.98)

    # 1. Top 12 Risk Regions
    ax = axes[0]
    rdf = cube.groupby("Order Region").agg(items=("order_items", "sum"), late=("late_count", "sum")).reset_index()
    rdf["rate"] = 100 * rdf["late"] / rdf["items"]
    rdf = rdf.sort_values("rate", ascending=True).tail(12)
    ax.barh(rdf["Order Region"], rdf["rate"], color=[CORAL if v >= 55.5 else ORANGE if v >= 54.0 else TEAL for v in rdf["rate"]])
    ax.set_xlim(45, 62)
    ax.set_xlabel("Late Rate (%)")
    ax.set_title("Top 12 Regions by Delay Rate", fontsize=11.5)
    ax.grid(axis="x")

    # 2. Top 10 Categories by Revenue
    ax = axes[1]
    topc = cats.sort_values("total_sales", ascending=True).tail(10)
    ax.barh(topc["Category Name"], topc["total_sales"] / 1e6, color=BLUE)
    ax.set_xlabel("Total Sales ($M)")
    ax.set_title("Top 10 Categories by Revenue", fontsize=11.5)
    ax.grid(axis="x")

    # 3. Discount Impact on Avg Profit
    ax = axes[2]
    order = ["0%", "1-5%", "6-10%", "11-15%", "16-20%", "21-25%"]
    dp = discs.set_index("discount_band").reindex([o for o in order if o in discs["discount_band"].values]).reset_index()
    ax.bar(dp["discount_band"], dp["avg_profit"], color=TEAL, label="Avg Profit / Item ($)")
    ax.tick_params(axis="x", labelsize=8.5, rotation=15)
    ax.set_ylabel("Avg Profit / Item ($)")
    ax.set_xlabel("Discount Band")
    ax.set_title("Discount Band vs. Profit & Loss Rate", fontsize=11.5)
    ax.grid(axis="y")
    ax2 = ax.twinx()
    ax2.plot(dp["discount_band"], dp["loss_rate"] * 100, color=CORAL, marker="o", linewidth=2.2, label="Loss-Making %")
    ax2.set_ylabel("Loss-Making Items (%)", color=CORAL)
    ax2.tick_params(axis="y", colors=CORAL)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "regions_products_discounts.png", dpi=150, facecolor=BG)
    plt.close(fig)


def make_ml_evaluation_chart() -> None:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    fig.suptitle("Leakage-Free ML Evaluation (Held-Out Future Orders: Jul 2017 – Jan 2018)", fontsize=14.5, fontweight="bold", y=0.98)

    # 1. ROC Curves
    ax = axes[0]
    for (name, md), clr in zip(m["models"].items(), [BLUE, TEAL, ORANGE]):
        rc = md["roc_curve"]
        ax.plot(rc["fpr"], rc["tpr"], color=clr, lw=2.2, label=f"{name[:16]} (AUC={md['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves", fontsize=12)
    ax.legend(fontsize=8, facecolor=CARD, edgecolor=GRID)
    ax.grid(True)

    # 2. Confusion Matrix
    ax = axes[1]
    best = m["best_model"]
    cm = m["models"][best]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    from matplotlib.colors import LinearSegmentedColormap
    dark_cmap = LinearSegmentedColormap.from_list("tower_cm", ["#162032", "#1E3A5F", "#20C9B0"])
    sns.heatmap(
        mat, annot=True, fmt=",", cmap=dark_cmap, cbar=False, ax=ax,
        xticklabels=["Pred: Non-Late", "Pred: Late"],
        yticklabels=["Actual: Non-Late", "Actual: Late"],
        linewidths=2, linecolor=BG,
        annot_kws={"size": 13, "weight": "bold", "color": TEXT},
    )
    ax.set_title(f"Confusion Matrix ({best})", fontsize=12)

    # 3. Feature Importances
    ax = axes[2]
    imp = pd.DataFrame(m["models"][best]["feature_importance_grouped"]).head(10).sort_values("importance", ascending=True)
    ax.barh(imp["feature"], imp["importance"] * 100, color=TEAL)
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title(f"Top 10 Features ({best})", fontsize=12)
    ax.grid(axis="x")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUT_DIR / "ml_model_evaluation.png", dpi=150, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    make_overview_chart()
    make_geo_and_product_chart()
    make_ml_evaluation_chart()
    print(f"Generated visual charts in {OUT_DIR}")
