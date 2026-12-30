"""Supply Chain Analytics & Late Delivery Prediction — Logistics Control Tower.

A modern dark-themed operations monitoring dashboard built with Streamlit & Plotly.
Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from dashboard_data import (
    compute_kpis,
    generate_dynamic_recommendations,
    load_all_aggregates,
    load_json_reports,
)
from feature_engineering import DEFAULT_SCHEDULED_DAYS
from prediction import load_model_bundle, predict_single_order

# ---------------------------------------------------------------------------
# Design Tokens — Logistics Control Tower Palette
# ---------------------------------------------------------------------------
BG_MAIN = "#101827"
BG_CARD = "#1E293B"
BG_CARD_ALT = "#162032"
BORDER = "#2B3B52"
TEAL = "#20C9B0"
ORANGE = "#FF9F43"
CORAL = "#FF6B6B"
BLUE = "#5599FF"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"

STATUS_COLORS = {
    "Late delivery": CORAL,
    "Advance shipping": TEAL,
    "Shipping on time": BLUE,
    "Shipping canceled": ORANGE,
}

MODE_COLORS = {
    "First Class": CORAL,
    "Second Class": ORANGE,
    "Same Day": BLUE,
    "Standard Class": TEAL,
}

st.set_page_config(
    page_title="Supply Chain Control Tower",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — Clean, minimal logistics operations platform styling
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0B1120;
            border-right: 1px solid {BORDER};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1420px;
        }}
        .tower-brand {{
            padding: 0.4rem 0 1.0rem 0;
            border-bottom: 1px solid {BORDER};
            margin-bottom: 1.0rem;
        }}
        .tower-brand-title {{
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: {TEXT};
            margin: 0;
        }}
        .tower-brand-sub {{
            font-size: 0.72rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {TEAL};
            margin-top: 2px;
        }}
        .page-header {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1px solid {BORDER};
            padding-bottom: 0.75rem;
            margin-bottom: 1.25rem;
        }}
        .page-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {TEXT};
            margin: 0;
            letter-spacing: -0.01em;
        }}
        .page-subtitle {{
            font-size: 0.88rem;
            color: {MUTED};
            margin-top: 0.2rem;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.9rem;
            margin-bottom: 1.1rem;
        }}
        @media (max-width: 1000px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        .kpi-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-left: 3px solid {TEAL};
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            transition: border-color 0.15s ease, transform 0.15s ease;
        }}
        .kpi-card:hover {{
            border-color: {TEAL};
            transform: translateY(-1px);
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {MUTED};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.52rem;
            font-weight: 700;
            color: {TEXT};
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-note {{
            font-size: 0.74rem;
            color: {MUTED};
            margin-top: 0.28rem;
        }}
        .panel-box {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 1rem;
        }}
        .section-heading {{
            font-size: 1.02rem;
            font-weight: 600;
            color: {TEXT};
            margin: 0.2rem 0 0.75rem 0;
            letter-spacing: 0.01em;
        }}
        .pill {{
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }}
        .rec-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
        }}
        .rec-obs {{
            color: {MUTED};
            font-size: 0.89rem;
            line-height: 1.5;
            margin: 0.45rem 0;
        }}
        .rec-act {{
            color: {TEXT};
            font-size: 0.90rem;
            line-height: 1.5;
            background-color: {BG_CARD_ALT};
            border-left: 3px solid {TEAL};
            padding: 0.55rem 0.8rem;
            border-radius: 6px;
            margin-top: 0.4rem;
        }}
        .risk-banner {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
        }}
        div[data-testid="stMetric"] {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.8rem 1rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Plotly Dark Theme Helper
# ---------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT), x=0.01, xanchor="left") if title else None,
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_CARD,
        font=dict(color=TEXT, family="Inter, Segoe UI, sans-serif", size=12),
        height=height,
        margin=dict(l=42, r=24, t=46 if title else 22, b=38),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=MUTED, size=11),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        xaxis=dict(gridcolor="#253349", linecolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor="#253349", linecolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#0B1120", bordercolor=BORDER, font_color=TEXT),
    )
    return fig


def kpi_card(label: str, value: str, note: str, accent: str = TEAL) -> str:
    return (
        f'<div class="kpi-card" style="border-left-color: {accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f'</div>'
    )


def page_header(title: str, subtitle: str, tag: str = "") -> None:
    badge = (
        f'<span class="pill" style="background:{BG_CARD};color:{TEAL};border:1px solid {BORDER};">{tag}</span>'
        if tag
        else ""
    )
    st.markdown(
        f'<div class="page-header">'
        f'<div><h1 class="page-title">{title}</h1><div class="page-subtitle">{subtitle}</div></div>'
        f'{badge}'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data():
    return load_all_aggregates()


@st.cache_data(show_spinner=False)
def get_reports():
    return load_json_reports()


@st.cache_resource(show_spinner=False)
def get_model_bundle():
    return load_model_bundle()


data = get_data()
reports = get_reports()
cube_all = data["cube"]
status_all = data["status"]
cleaning_report = reports.get("cleaning", {})
metrics_report = reports.get("metrics", {})

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    "Operations Overview",
    "Delivery Performance",
    "Geographic Analysis",
    "Product & Shipping Analysis",
    "Delay Risk Prediction",
    "Business Recommendations",
    "About the Project",
]

with st.sidebar:
    st.markdown(
        """
        <div class="tower-brand">
            <div class="tower-brand-title">◆ LOGISTICS TOWER</div>
            <div class="tower-brand-sub">Supply Chain Analytics &amp; ML</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", NAV_ITEMS, label_visibility="collapsed")

    st.markdown("---")
    st.caption(
        f"**Dataset:** DataCo Smart Supply Chain\n\n"
        f"**Order Items:** {cleaning_report.get('clean_rows', 180519):,}\n\n"
        f"**Unique Orders:** {cleaning_report.get('unique_orders', 65752):,}\n\n"
        f"**Period:** Jan 2015 – Jan 2018"
    )
    if metrics_report.get("best_model"):
        best_n = metrics_report["best_model"]
        best_auc = metrics_report["models"][best_n]["roc_auc"]
        st.caption(f"**Active Model:** {best_n}\n\n**Test ROC-AUC:** `{best_auc:.4f}`")


# ---------------------------------------------------------------------------
# Reusable Filter Strip (used on Delivery Performance)
# ---------------------------------------------------------------------------
def apply_filters(df_cube: pd.DataFrame, df_status: pd.DataFrame, key_prefix: str = "flt"):
    months = sorted(df_cube["order_year_month"].unique().tolist())
    markets = sorted(df_cube["Market"].unique().tolist())
    regions = sorted(df_cube["Order Region"].unique().tolist())
    modes = sorted(df_cube["Shipping Mode"].unique().tolist())
    segments = sorted(df_cube["Customer Segment"].unique().tolist())
    categories = sorted(df_cube["Category Name"].unique().tolist())

    with st.expander("Filter Controls (Date Range, Market, Region, Shipping Mode, Segment, Category)", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            date_range = st.select_slider(
                "Order Month Range",
                options=months,
                value=(months[0], months[-1]),
                key=f"{key_prefix}_date",
            )
            sel_markets = st.multiselect("Market", markets, default=[], placeholder="All markets", key=f"{key_prefix}_mkt")
        with c2:
            avail_regions = (
                sorted(df_cube[df_cube["Market"].isin(sel_markets)]["Order Region"].unique().tolist())
                if sel_markets
                else regions
            )
            sel_regions = st.multiselect("Order Region", avail_regions, default=[], placeholder="All regions", key=f"{key_prefix}_reg")
            sel_modes = st.multiselect("Shipping Mode", modes, default=[], placeholder="All modes", key=f"{key_prefix}_mode")
        with c3:
            sel_segments = st.multiselect("Customer Segment", segments, default=[], placeholder="All segments", key=f"{key_prefix}_seg")
            sel_cats = st.multiselect("Product Category", categories, default=[], placeholder="All categories", key=f"{key_prefix}_cat")

    m_cube = (df_cube["order_year_month"] >= date_range[0]) & (df_cube["order_year_month"] <= date_range[1])
    m_stat = (df_status["order_year_month"] >= date_range[0]) & (df_status["order_year_month"] <= date_range[1])
    if sel_markets:
        m_cube &= df_cube["Market"].isin(sel_markets)
        m_stat &= df_status["Market"].isin(sel_markets)
    if sel_regions:
        m_cube &= df_cube["Order Region"].isin(sel_regions)
        m_stat &= df_status["Order Region"].isin(sel_regions)
    if sel_modes:
        m_cube &= df_cube["Shipping Mode"].isin(sel_modes)
        m_stat &= df_status["Shipping Mode"].isin(sel_modes)
    if sel_segments:
        m_cube &= df_cube["Customer Segment"].isin(sel_segments)
        m_stat &= df_status["Customer Segment"].isin(sel_segments)
    if sel_cats:
        m_cube &= df_cube["Category Name"].isin(sel_cats)

    return df_cube[m_cube].copy(), df_status[m_stat].copy(), bool(sel_cats)


# ===========================================================================
# PAGE 1: OPERATIONS OVERVIEW
# ===========================================================================
if page == "Operations Overview":
    page_header(
        "Operations Overview",
        "Global fulfillment telemetry across 180,519 order-item records and 65,752 unique customer orders.",
        "CONTROL TOWER",
    )

    k = compute_kpis(cube_all)
    # Exact unique order count from SQL/cleaning report (multi-item orders exist across categories)
    exact_unique_orders = cleaning_report.get("unique_orders", 65752)

    row1 = (
        '<div class="kpi-grid">'
        + kpi_card("Order-Item Records", f"{k['order_items']:,}", "Row-level line items (Order Item Id)", BLUE)
        + kpi_card("Unique Orders", f"{exact_unique_orders:,}", f"Avg {k['order_items']/exact_unique_orders:.2f} items per order", TEAL)
        + kpi_card("Late Delivery Rate", f"{k['late_pct']:.2f}%", f"{k['late_count']:,} late order-item records", CORAL)
        + kpi_card("On-Time / Non-Late", f"{k['non_late_pct']:.2f}%", f"{k['order_items']-k['late_count']:,} non-late records", TEAL)
        + "</div>"
    )
    row2 = (
        '<div class="kpi-grid">'
        + kpi_card("Avg Scheduled Days", f"{k['avg_scheduled_days']:.2f} d", "Promised transit window at checkout", BLUE)
        + kpi_card("Avg Actual Days", f"{k['avg_actual_days']:.2f} d", "Historical only — excluded from ML", ORANGE)
        + kpi_card("Total Sales", f"${k['total_sales']/1e6:.2f}M", f"${k['total_sales']:,.0f} gross sales value", BLUE)
        + kpi_card("Total Profit", f"${k['total_profit']/1e6:.2f}M", f"{k['profit_margin_pct']:.2f}% net profit margin", TEAL)
        + "</div>"
    )
    st.markdown(row1 + row2, unsafe_allow_html=True)

    # Row A: Donut + Shipping Mode performance
    c1, c2 = st.columns([1.0, 1.35])
    with c1:
        donut_df = pd.DataFrame({
            "Outcome": ["Late Delivery Risk (1)", "No Late Risk (0)"],
            "Items": [k["late_count"], k["order_items"] - k["late_count"]],
        })
        fig = px.pie(
            donut_df,
            names="Outcome",
            values="Items",
            hole=0.62,
            color="Outcome",
            color_discrete_map={"Late Delivery Risk (1)": CORAL, "No Late Risk (0)": TEAL},
        )
        fig.update_traces(textposition="outside", textinfo="percent+label", marker=dict(line=dict(color=BG_MAIN, width=2)))
        fig.add_annotation(
            text=f"<b>{k['late_pct']:.1f}%</b><br><span style='font-size:11px;color:{MUTED}'>Late Risk</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(size=18, color=TEXT),
        )
        style_fig(fig, height=340, title="Late vs. Non-Late Delivery Distribution")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        mode_df = (
            cube_all.groupby("Shipping Mode", observed=True)
            .agg(
                order_items=("order_items", "sum"),
                late_count=("late_count", "sum"),
                sum_sched=("sum_scheduled_days", "sum"),
                sum_act=("sum_actual_days", "sum"),
            )
            .reset_index()
        )
        mode_df["late_pct"] = 100.0 * mode_df["late_count"] / mode_df["order_items"]
        mode_df = mode_df.sort_values("late_pct", ascending=True)
        fig = go.Figure(
            go.Bar(
                y=mode_df["Shipping Mode"],
                x=mode_df["late_pct"],
                orientation="h",
                marker_color=[MODE_COLORS.get(m, BLUE) for m in mode_df["Shipping Mode"]],
                text=[f"{v:.1f}%  ({n:,} items)" for v, n in zip(mode_df["late_pct"], mode_df["order_items"])],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Late Rate: %{x:.2f}%<extra></extra>",
            )
        )
        fig.update_xaxes(range=[0, 118], title="Late Delivery Rate (%)")
        style_fig(fig, height=340, title="Late Delivery Rate by Shipping Mode")
        st.plotly_chart(fig, use_container_width=True)

    # Row B: Monthly Order Trends + Sales & Profit Trends
    monthly = (
        cube_all.groupby("order_year_month", observed=True)
        .agg(
            order_items=("order_items", "sum"),
            late_count=("late_count", "sum"),
            total_sales=("total_sales", "sum"),
            total_profit=("total_profit", "sum"),
        )
        .reset_index()
        .sort_values("order_year_month")
    )
    monthly["late_pct"] = 100.0 * monthly["late_count"] / monthly["order_items"]

    c3, c4 = st.columns(2)
    with c3:
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=monthly["order_year_month"],
                y=monthly["order_items"],
                name="Order Items",
                marker_color=BLUE,
                opacity=0.82,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["order_year_month"],
                y=monthly["late_pct"],
                name="Late Rate (%)",
                yaxis="y2",
                line=dict(color=CORAL, width=2.4),
                mode="lines+markers",
                marker=dict(size=4),
            )
        )
        style_fig(fig, height=345, title="Monthly Order-Item Volume & Late Rate")
        fig.update_layout(
            yaxis=dict(title="Order Items", gridcolor="#253349", tickfont=dict(color=MUTED)),
            yaxis2=dict(
                title="Late Rate (%)",
                overlaying="y",
                side="right",
                range=[0, 100],
                showgrid=False,
                tickfont=dict(color=CORAL),
            ),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly["order_year_month"],
                y=monthly["total_sales"] / 1000.0,
                name="Sales ($K)",
                line=dict(color=TEAL, width=2.4),
                fill="tozeroy",
                fillcolor="rgba(32, 201, 176, 0.10)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["order_year_month"],
                y=monthly["total_profit"] / 1000.0,
                name="Profit ($K)",
                line=dict(color=ORANGE, width=2.2),
            )
        )
        fig.update_yaxes(title="USD (Thousands)")
        style_fig(fig, height=345, title="Monthly Sales & Profit Trends")
        st.plotly_chart(fig, use_container_width=True)

    # Row C: Delivery Status Distribution + Note on granularity
    status_sum = (
        status_all.groupby("Delivery Status", observed=True)["order_items"]
        .sum()
        .reset_index()
        .sort_values("order_items", ascending=False)
    )
    status_sum["share"] = 100.0 * status_sum["order_items"] / status_sum["order_items"].sum()
    fig = go.Figure(
        go.Bar(
            x=status_sum["Delivery Status"],
            y=status_sum["order_items"],
            marker_color=[STATUS_COLORS.get(s, BLUE) for s in status_sum["Delivery Status"]],
            text=[f"{n:,} ({p:.1f}%)" for n, p in zip(status_sum["order_items"], status_sum["share"])],
            textposition="outside",
        )
    )
    fig.update_yaxes(title="Order-Item Records", range=[0, status_sum["order_items"].max() * 1.18])
    style_fig(fig, height=310, title="Historical Delivery Status Distribution")
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "**Granularity & Leakage Note:** Each row represents one order line item (`Order Item Id`), not a unique order. "
        "The dataset spans 180,519 line items grouped into 65,752 unique orders (`Order Id`). "
        "Actual shipping days and Delivery Status are displayed strictly for historical analysis and excluded from ML prediction."
    )


# ===========================================================================
# PAGE 2: DELIVERY PERFORMANCE
# ===========================================================================
elif page == "Delivery Performance":
    page_header(
        "Delivery Performance Analysis",
        "Interactive drill-down across shipping modes, segments, markets, regions, and SLA variance.",
        "DIAGNOSTICS",
    )

    f_cube, f_status, cat_filtered = apply_filters(cube_all, status_all, key_prefix="dp")
    if f_cube.empty:
        st.warning("No records match the current filter selection. Please widen your filters.")
        st.stop()

    k = compute_kpis(f_cube)
    delay_gap = k["avg_actual_days"] - k["avg_scheduled_days"]

    st.markdown(
        '<div class="kpi-grid">'
        + kpi_card("Filtered Order Items", f"{k['order_items']:,}", "Matching current selections", BLUE)
        + kpi_card("Late Delivery Rate", f"{k['late_pct']:.2f}%", f"{k['late_count']:,} late items", CORAL)
        + kpi_card("Scheduled vs. Actual", f"{k['avg_scheduled_days']:.2f}d / {k['avg_actual_days']:.2f}d", f"Avg variance: {delay_gap:+.2f} days", ORANGE)
        + kpi_card("Filtered Sales", f"${k['total_sales']/1e6:.2f}M", f"Margin: {k['profit_margin_pct']:.1f}%", TEAL)
        + "</div>",
        unsafe_allow_html=True,
    )

    # Shipping mode & segment
    c1, c2 = st.columns(2)
    with c1:
        m_df = (
            f_cube.groupby("Shipping Mode", observed=True)
            .agg(items=("order_items", "sum"), late=("late_count", "sum"), sched=("sum_scheduled_days", "sum"), act=("sum_actual_days", "sum"))
            .reset_index()
        )
        m_df["late_pct"] = 100.0 * m_df["late"] / m_df["items"]
        m_df["avg_sched"] = m_df["sched"] / m_df["items"]
        m_df["avg_act"] = m_df["act"] / m_df["items"]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Avg Scheduled Days", x=m_df["Shipping Mode"], y=m_df["avg_sched"], marker_color=BLUE))
        fig.add_trace(go.Bar(name="Avg Actual Days", x=m_df["Shipping Mode"], y=m_df["avg_act"], marker_color=ORANGE))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Days")
        style_fig(fig, height=340, title="Scheduled vs. Actual Days by Shipping Mode")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        seg_df = (
            f_cube.groupby("Customer Segment", observed=True)
            .agg(items=("order_items", "sum"), late=("late_count", "sum"))
            .reset_index()
        )
        seg_df["late_pct"] = 100.0 * seg_df["late"] / seg_df["items"]
        seg_df = seg_df.sort_values("late_pct", ascending=False)
        fig = go.Figure(
            go.Bar(
                x=seg_df["Customer Segment"],
                y=seg_df["late_pct"],
                marker_color=[CORAL, ORANGE, TEAL][: len(seg_df)],
                text=[f"{p:.2f}% ({n:,})" for p, n in zip(seg_df["late_pct"], seg_df["items"])],
                textposition="outside",
            )
        )
        fig.update_yaxes(range=[0, max(75, seg_df["late_pct"].max() * 1.2)], title="Late Delivery Rate (%)")
        style_fig(fig, height=340, title="Late Delivery Risk by Customer Segment")
        st.plotly_chart(fig, use_container_width=True)

    # Market & Order Region
    c3, c4 = st.columns([1.0, 1.4])
    with c3:
        mkt_df = (
            f_cube.groupby("Market", observed=True)
            .agg(items=("order_items", "sum"), late=("late_count", "sum"))
            .reset_index()
        )
        mkt_df["late_pct"] = 100.0 * mkt_df["late"] / mkt_df["items"]
        mkt_df = mkt_df.sort_values("late_pct", ascending=True)
        fig = go.Figure(
            go.Bar(
                y=mkt_df["Market"],
                x=mkt_df["late_pct"],
                orientation="h",
                marker_color=BLUE,
                text=[f"{p:.2f}%" for p in mkt_df["late_pct"]],
                textposition="outside",
            )
        )
        fig.update_xaxes(range=[0, 75], title="Late Delivery Rate (%)")
        style_fig(fig, height=360, title="Late Delivery Risk by Market")
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        reg_df = (
            f_cube.groupby("Order Region", observed=True)
            .agg(items=("order_items", "sum"), late=("late_count", "sum"))
            .reset_index()
        )
        reg_df["late_pct"] = 100.0 * reg_df["late"] / reg_df["items"]
        reg_df = reg_df.sort_values("late_pct", ascending=True).tail(15)
        fig = go.Figure(
            go.Bar(
                y=reg_df["Order Region"],
                x=reg_df["late_pct"],
                orientation="h",
                marker_color=[CORAL if v >= 55.5 else ORANGE if v >= 54.0 else TEAL for v in reg_df["late_pct"]],
                text=[f"{v:.1f}%" for v in reg_df["late_pct"]],
                textposition="outside",
            )
        )
        fig.update_xaxes(range=[0, 72], title="Late Delivery Rate (%)")
        style_fig(fig, height=360, title="Late Delivery Risk by Order Region (Top 15)")
        st.plotly_chart(fig, use_container_width=True)

    # Duration distribution + Status breakdown
    c5, c6 = st.columns(2)
    with c5:
        dur = data["durations"]
        act_d = dur.groupby("Days for shipping (real)", observed=True)["order_items"].sum().reset_index()
        sch_d = dur.groupby("Days for shipment (scheduled)", observed=True)["order_items"].sum().reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=sch_d["Days for shipment (scheduled)"], y=sch_d["order_items"], name="Scheduled Days (Full Dataset)", marker_color=BLUE, opacity=0.78))
        fig.add_trace(go.Bar(x=act_d["Days for shipping (real)"], y=act_d["order_items"], name="Actual Days (Full Dataset)", marker_color=ORANGE, opacity=0.78))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Days", dtick=1)
        fig.update_yaxes(title="Order-Item Records")
        style_fig(fig, height=330, title="Scheduled vs. Actual Shipping Duration Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        if cat_filtered:
            st.info("Delivery Status breakdown excludes Product Category filtering to keep dashboard aggregates compact.")
        st_df = (
            f_status.groupby("Delivery Status", observed=True)["order_items"]
            .sum()
            .reset_index()
            .sort_values("order_items", ascending=False)
        )
        fig = px.pie(
            st_df,
            names="Delivery Status",
            values="order_items",
            hole=0.55,
            color="Delivery Status",
            color_discrete_map=STATUS_COLORS,
        )
        fig.update_traces(marker=dict(line=dict(color=BG_MAIN, width=2)))
        style_fig(fig, height=330, title="Delivery Status Share (Filtered)")
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 3: GEOGRAPHIC ANALYSIS
# ===========================================================================
elif page == "Geographic Analysis":
    page_header(
        "Geographic Analysis",
        "Global order destinations by country/region and verified store origin coordinate clusters.",
        "GLOBAL NETWORK",
    )

    geo_c = data["geo_countries"]
    geo_s = data["geo_stores"]

    # Country choropleth
    country_rollup = (
        geo_c.groupby("Order Country EN", observed=True)
        .agg(
            order_items=("order_items", "sum"),
            unique_orders=("unique_orders", "sum"),
            late_count=("late_count", "sum"),
            total_sales=("total_sales", "sum"),
            total_profit=("total_profit", "sum"),
        )
        .reset_index()
    )
    country_rollup["late_pct"] = 100.0 * country_rollup["late_count"] / country_rollup["order_items"]

    metric_choice = st.radio(
        "Choropleth Map Metric",
        ["Order Items", "Late Delivery Rate (%)", "Total Sales ($)"],
        horizontal=True,
    )
    if metric_choice == "Order Items":
        z_col, cscale, ctitle = "order_items", [[0, "#1E293B"], [0.3, BLUE], [1.0, TEAL]], "Order Items"
    elif metric_choice == "Late Delivery Rate (%)":
        z_col, cscale, ctitle = "late_pct", [[0, TEAL], [0.55, ORANGE], [1.0, CORAL]], "Late %"
    else:
        z_col, cscale, ctitle = "total_sales", [[0, "#1E293B"], [0.4, BLUE], [1.0, ORANGE]], "Sales ($)"

    fig_map = px.choropleth(
        country_rollup,
        locations="Order Country EN",
        locationmode="country names",
        color=z_col,
        hover_name="Order Country EN",
        hover_data={"order_items": ":,", "unique_orders": ":,", "late_pct": ":.1f", "total_sales": ":,.0f"},
        color_continuous_scale=cscale,
        labels={z_col: ctitle, "order_items": "Order Items", "unique_orders": "Unique Orders", "late_pct": "Late %", "total_sales": "Sales ($)"},
    )
    fig_map.update_geos(
        showframe=False,
        showcoastlines=True,
        coastlinecolor="#334155",
        bgcolor=BG_CARD,
        landcolor="#162032",
        oceancolor="#0F172A",
        showocean=True,
        projection_type="natural earth",
    )
    style_fig(fig_map, height=440, title=f"Global Order Destinations — {metric_choice} (164 Countries)")
    fig_map.update_layout(margin=dict(l=8, r=8, t=44, b=8))
    st.plotly_chart(fig_map, use_container_width=True)

    # Regional Sales & Risk + Top Countries
    reg_geo = (
        geo_c.groupby("Order Region", observed=True)
        .agg(order_items=("order_items", "sum"), late_count=("late_count", "sum"), total_sales=("total_sales", "sum"))
        .reset_index()
    )
    reg_geo["late_pct"] = 100.0 * reg_geo["late_count"] / reg_geo["order_items"]

    c1, c2 = st.columns(2)
    with c1:
        top_sales_reg = reg_geo.sort_values("total_sales", ascending=True).tail(12)
        fig = go.Figure(
            go.Bar(
                y=top_sales_reg["Order Region"],
                x=top_sales_reg["total_sales"] / 1e6,
                orientation="h",
                marker_color=TEAL,
                text=[f"${v/1e6:.2f}M" for v in top_sales_reg["total_sales"]],
                textposition="outside",
            )
        )
        fig.update_xaxes(title="Total Sales ($M)", range=[0, top_sales_reg["total_sales"].max() / 1e6 * 1.2])
        style_fig(fig, height=380, title="Top 12 Regions by Sales Volume")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.scatter(
            reg_geo,
            x="order_items",
            y="late_pct",
            size="total_sales",
            color="late_pct",
            hover_name="Order Region",
            color_continuous_scale=[[0, TEAL], [0.5, ORANGE], [1.0, CORAL]],
            labels={"order_items": "Order-Item Volume", "late_pct": "Late Delivery Rate (%)"},
        )
        style_fig(fig, height=380, title="Region Volume vs. Late Delivery Risk (Bubble = Sales)")
        st.plotly_chart(fig, use_container_width=True)

    # Store origin scatter_geo using actual Latitude/Longitude from dataset
    c3, c4 = st.columns([1.35, 1.0])
    with c3:
        fig_pts = px.scatter_geo(
            geo_s,
            lat="lat_r",
            lon="lon_r",
            size="order_items",
            color="late_rate",
            hover_name="Customer City",
            hover_data={"Customer State": True, "Customer Country": True, "order_items": ":,", "lat_r": False, "lon_r": False},
            color_continuous_scale=[[0, TEAL], [0.5, ORANGE], [1.0, CORAL]],
            size_max=22,
            scope="north america",
            labels={"late_rate": "Late Rate"},
        )
        fig_pts.update_geos(
            bgcolor=BG_CARD,
            landcolor="#162032",
            oceancolor="#0F172A",
            showocean=True,
            showcountries=True,
            countrycolor="#334155",
            showsubunits=True,
            subunitcolor="#253349",
        )
        style_fig(fig_pts, height=360, title="Verified Store/Customer Origin Clusters (Dataset Lat/Lon)")
        fig_pts.update_layout(margin=dict(l=8, r=8, t=44, b=8))
        st.plotly_chart(fig_pts, use_container_width=True)
        st.caption(
            "Note: Per DataCo documentation, `Latitude` and `Longitude` represent store/purchase origin locations "
            "(primarily US & Puerto Rico), not order destination cities. Destination analysis above uses `Order Country`."
        )

    with c4:
        top_c = country_rollup.sort_values("order_items", ascending=False).head(12)[
            ["Order Country EN", "order_items", "total_sales", "late_pct"]
        ].copy()
        top_c.columns = ["Country", "Order Items", "Sales ($)", "Late %"]
        top_c["Sales ($)"] = top_c["Sales ($)"].map(lambda x: f"${x:,.0f}")
        top_c["Late %"] = top_c["Late %"].map(lambda x: f"{x:.1f}%")
        st.markdown('<div class="section-heading">Top 12 Destination Countries</div>', unsafe_allow_html=True)
        st.dataframe(top_c, use_container_width=True, hide_index=True, height=345)


# ===========================================================================
# PAGE 4: PRODUCT & SHIPPING ANALYSIS
# ===========================================================================
elif page == "Product & Shipping Analysis":
    page_header(
        "Product & Shipping Analysis",
        "Revenue drivers, category profitability, discount margin erosion, and category-region risk hotspots.",
        "MERCHANDISING & FREIGHT",
    )

    cats = data["categories"]
    discs = data["discounts"]
    qtys = data["quantities"]
    cat_reg = data["cat_region"]

    c1, c2 = st.columns(2)
    with c1:
        top_rev = cats.sort_values("total_sales", ascending=True).tail(12)
        fig = go.Figure(
            go.Bar(
                y=top_rev["Category Name"],
                x=top_rev["total_sales"] / 1e6,
                orientation="h",
                marker_color=BLUE,
                text=[f"${v/1e6:.2f}M" for v in top_rev["total_sales"]],
                textposition="outside",
            )
        )
        fig.update_xaxes(title="Sales ($M)", range=[0, top_rev["total_sales"].max() / 1e6 * 1.22])
        style_fig(fig, height=385, title="Top 12 Product Categories by Revenue")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        top_prof = cats.sort_values("total_profit", ascending=True).tail(12)
        fig = go.Figure(
            go.Bar(
                y=top_prof["Category Name"],
                x=top_prof["total_profit"] / 1e3,
                orientation="h",
                marker_color=TEAL,
                text=[f"${v/1e3:.0f}K ({m:.1f}%)" for v, m in zip(top_prof["total_profit"], top_prof["profit_margin_pct"])],
                textposition="outside",
            )
        )
        fig.update_xaxes(title="Total Profit ($K)", range=[0, top_prof["total_profit"].max() / 1e3 * 1.28])
        style_fig(fig, height=385, title="Top 12 Most Profitable Categories (with Margin %)")
        st.plotly_chart(fig, use_container_width=True)

    # Discount impact + Order Quantity Distribution
    c3, c4 = st.columns(2)
    with c3:
        band_order = ["0%", "1-5%", "6-10%", "11-15%", "16-20%", "21-25%"]
        d_plot = discs.set_index("discount_band").reindex([b for b in band_order if b in discs["discount_band"].values]).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d_plot["discount_band"], y=d_plot["avg_profit"], name="Avg Profit / Item ($)", marker_color=TEAL))
        fig.add_trace(go.Scatter(x=d_plot["discount_band"], y=d_plot["loss_rate"] * 100.0, name="Loss-Making Items (%)", yaxis="y2", line=dict(color=CORAL, width=2.4), mode="lines+markers"))
        style_fig(fig, height=340, title="Discount Band Impact on Profit & Loss Rate")
        fig.update_layout(
            yaxis=dict(title="Avg Profit / Item ($)", gridcolor="#253349", tickfont=dict(color=MUTED)),
            yaxis2=dict(title="Loss-Making (%)", overlaying="y", side="right", showgrid=False, tickfont=dict(color=CORAL)),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = go.Figure(
            go.Bar(
                x=qtys["Order Item Quantity"].astype(str),
                y=qtys["order_items"],
                marker_color=ORANGE,
                text=[f"{n:,} ({r*100:.1f}% late)" for n, r in zip(qtys["order_items"], qtys["late_rate"])],
                textposition="outside",
            )
        )
        fig.update_xaxes(title="Quantity per Line Item")
        fig.update_yaxes(title="Order-Item Records", range=[0, qtys["order_items"].max() * 1.18])
        style_fig(fig, height=340, title="Order Item Quantity Distribution")
        st.plotly_chart(fig, use_container_width=True)

    # Category x Region risk heatmap (top 10 categories x top 12 regions)
    top10_cats = cats.sort_values("order_items", ascending=False).head(10)["Category Name"].tolist()
    top12_regs = (
        cat_reg.groupby("Order Region", observed=True)["order_items"].sum().sort_values(ascending=False).head(12).index.tolist()
    )
    hm = cat_reg[cat_reg["Category Name"].isin(top10_cats) & cat_reg["Order Region"].isin(top12_regs)]
    piv = hm.pivot(index="Category Name", columns="Order Region", values="late_rate") * 100.0
    fig_hm = go.Figure(
        go.Heatmap(
            z=piv.values,
            x=piv.columns.tolist(),
            y=piv.index.tolist(),
            colorscale=[[0, TEAL], [0.5, ORANGE], [1.0, CORAL]],
            zmin=48,
            zmax=62,
            colorbar=dict(title="Late %"),
            hovertemplate="Category: %{y}<br>Region: %{x}<br>Late Rate: %{z:.1f}%<extra></extra>",
        )
    )
    style_fig(fig_hm, height=390, title="Late Delivery Risk Heatmap — Top 10 Categories × Top 12 Regions")
    fig_hm.update_xaxes(tickangle=-30)
    st.plotly_chart(fig_hm, use_container_width=True)


# ===========================================================================
# PAGE 5: DELAY RISK PREDICTION (Interactive ML + Model Evaluation)
# ===========================================================================
elif page == "Delay Risk Prediction":
    page_header(
        "Delay Risk Prediction",
        "Real-time late delivery risk scoring at order placement — strictly zero post-delivery data leakage.",
        "ML ENGINE",
    )

    bundle = get_model_bundle()
    opts = metrics_report.get("form_options", {})

    tab_pred, tab_eval = st.tabs(["Interactive Risk Scorer", "Model Evaluation & Leakage Audit"])

    with tab_pred:
        st.markdown(
            "Enter order details **as known at checkout**. The model predicts the probability that this order-item "
            "will miss its scheduled delivery window."
        )
        col_form, col_out = st.columns([1.2, 1.0], gap="large")

        with col_form:
            with st.container(border=True):
                st.markdown("##### Order & Shipping Details")
                f1, f2 = st.columns(2)
                with f1:
                    ship_mode = st.selectbox("Shipping Mode", opts.get("shipping_modes", ["Standard Class", "First Class", "Second Class", "Same Day"]))
                    default_days = DEFAULT_SCHEDULED_DAYS.get(ship_mode, 4)
                    sched_days = st.number_input("Scheduled Shipping Days", min_value=0, max_value=7, value=int(default_days), help="Standard SLA windows: Same Day=0, First Class=1, Second Class=2, Standard Class=4.")
                    market = st.selectbox("Market", opts.get("markets", ["LATAM", "Europe", "Pacific Asia", "USCA", "Africa"]))
                    avail_regs = opts.get("market_to_regions", {}).get(market, opts.get("regions", ["Western Europe"]))
                    region = st.selectbox("Order Region", avail_regs)
                    payment_type = st.selectbox("Payment Type", opts.get("payment_types", ["DEBIT", "TRANSFER", "PAYMENT", "CASH"]))
                with f2:
                    segment = st.selectbox("Customer Segment", opts.get("segments", ["Consumer", "Corporate", "Home Office"]))
                    category = st.selectbox("Product Category", opts.get("categories", ["Cleats"]))
                    quantity = st.slider("Order Item Quantity", min_value=1, max_value=5, value=1)
                    price = st.number_input("Product Price ($)", min_value=5.0, max_value=2500.0, value=120.0, step=5.0)
                    discount_rate = st.slider("Discount Rate (%)", min_value=0, max_value=25, value=10) / 100.0

                d1, d2, d3 = st.columns(3)
                with d1:
                    order_month = st.selectbox("Order Month", list(range(1, 13)), index=9)
                with d2:
                    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                    order_dow_name = st.selectbox("Day of Week", day_names, index=2)
                    order_dow = day_names.index(order_dow_name)
                with d3:
                    order_hour = st.slider("Order Hour (0–23)", min_value=0, max_value=23, value=14)

                run_pred = st.button("Predict Late Delivery Risk", type="primary", use_container_width=True)

        # Always compute result so the right panel looks live and polished on first load
        order_payload = {
            "Shipping Mode": ship_mode,
            "Days for shipment (scheduled)": int(sched_days),
            "Market": market,
            "Order Region": region,
            "Customer Segment": segment,
            "Category Name": category,
            "Type": payment_type,
            "Order Item Quantity": int(quantity),
            "Product Price": float(price),
            "Order Item Discount Rate": float(discount_rate),
            "Sales": float(price * quantity),
            "Order Item Discount": float(price * quantity * discount_rate),
            "items_in_order": 1,
            "order_month": int(order_month),
            "order_quarter": int((order_month - 1) // 3 + 1),
            "order_day_of_week": int(order_dow),
            "order_hour": int(order_hour),
            "is_weekend_order": int(order_dow >= 5),
        }
        result = predict_single_order(order_payload, bundle)

        with col_out:
            rc = result["risk_color"]
            st.markdown(
                f"""
                <div class="risk-banner" style="border-left: 5px solid {rc};">
                    <div class="kpi-label">Predicted Risk Classification</div>
                    <div style="display:flex;align-items:baseline;justify-content:space-between;margin:0.35rem 0;">
                        <span style="font-size:1.7rem;font-weight:700;color:{rc};">{result['risk_level']}</span>
                        <span style="font-size:1.9rem;font-weight:700;color:{TEXT};">{result['probability_pct']:.1f}%</span>
                    </div>
                    <div style="font-size:0.84rem;color:{MUTED};margin-bottom:0.65rem;">
                        Model: <b style="color:{TEXT};">{result['model_name']}</b> &nbsp;|&nbsp;
                        Binary Flag (≥50%): <b style="color:{rc};">{'LATE RISK' if result['prediction']==1 else 'ON-TIME LIKELY'}</b>
                    </div>
                    <div class="rec-act" style="border-left-color:{rc};">
                        <b>Suggested Operational Action:</b><br>{result['recommended_action']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Gauge chart
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=result["probability_pct"],
                    number={"suffix": "%", "font": {"color": TEXT, "size": 34}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": MUTED},
                        "bar": {"color": rc, "thickness": 0.3},
                        "bgcolor": BG_CARD_ALT,
                        "bordercolor": BORDER,
                        "steps": [
                            {"range": [0, 40], "color": "rgba(32, 201, 176, 0.20)"},
                            {"range": [40, 65], "color": "rgba(255, 159, 67, 0.22)"},
                            {"range": [65, 100], "color": "rgba(255, 107, 107, 0.24)"},
                        ],
                    },
                )
            )
            style_fig(fig_g, height=225, title="Late Delivery Probability Gauge")
            fig_g.update_layout(margin=dict(l=24, r=24, t=42, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

            st.markdown("##### Key Contributing Factors for This Order")
            for label, status_txt, clr in result["drivers"]:
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                    f'background:{BG_CARD};border:1px solid {BORDER};border-radius:8px;padding:0.48rem 0.78rem;margin-bottom:0.38rem;">'
                    f'<span style="font-size:0.84rem;color:{TEXT};">{label}</span>'
                    f'<span class="pill" style="color:{clr};background:{BG_CARD_ALT};border:1px solid {clr};">{status_txt}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    with tab_eval:
        st.markdown(
            f"**Validation Strategy:** {metrics_report.get('split_strategy', '')}  \n"
            f"**Train Set:** {metrics_report.get('train_rows', 0):,} rows ({metrics_report.get('train_unique_orders', 0):,} unique orders) | "
            f"**Test Set:** {metrics_report.get('test_rows', 0):,} rows ({metrics_report.get('test_unique_orders', 0):,} unique orders) | "
            f"**Order ID Overlap:** `{metrics_report.get('order_id_overlap', 0)}`"
        )

        # Model comparison table
        comp_rows = []
        for mname, md in metrics_report.get("models", {}).items():
            comp_rows.append({
                "Model": mname,
                "Accuracy": f"{md['accuracy']:.4f}",
                "Precision": f"{md['precision']:.4f}",
                "Recall": f"{md['recall']:.4f}",
                "F1-Score": f"{md['f1_score']:.4f}",
                "ROC-AUC": f"{md['roc_auc']:.4f}",
                "Selected": "BEST" if mname == metrics_report.get("best_model") else "",
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        cv = metrics_report.get("cv_logistic_5fold", {})
        if cv:
            st.caption(
                f"5-Fold Stratified Cross-Validation (Training Set, Logistic Regression): "
                f"ROC-AUC = **{cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}** | "
                f"Accuracy = **{cv['accuracy_mean']:.4f}** | Recall = **{cv['recall_mean']:.4f}**"
            )

        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            palette_cycle = [BLUE, TEAL, ORANGE]
            for idx, (mname, md) in enumerate(metrics_report.get("models", {}).items()):
                rc_pts = md.get("roc_curve", {})
                fig_roc.add_trace(
                    go.Scatter(
                        x=rc_pts.get("fpr", []),
                        y=rc_pts.get("tpr", []),
                        mode="lines",
                        name=f"{mname} (AUC={md['roc_auc']:.3f})",
                        line=dict(color=palette_cycle[idx % len(palette_cycle)], width=2.4),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Baseline", line=dict(color=MUTED, dash="dash", width=1.4))
            )
            fig_roc.update_xaxes(title="False Positive Rate")
            fig_roc.update_yaxes(title="True Positive Rate (Recall)")
            style_fig(fig_roc, height=345, title="ROC Curves — Held-Out Future Test Set")
            st.plotly_chart(fig_roc, use_container_width=True)

        with c2:
            best_n = metrics_report.get("best_model")
            cm = metrics_report["models"][best_n]["confusion_matrix"]
            z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig_cm = go.Figure(
                go.Heatmap(
                    z=z,
                    x=["Pred: Non-Late (0)", "Pred: Late (1)"],
                    y=["Actual: Non-Late (0)", "Actual: Late (1)"],
                    text=[[f"TN<br>{cm['tn']:,}", f"FP<br>{cm['fp']:,}"], [f"FN<br>{cm['fn']:,}", f"TP<br>{cm['tp']:,}"]],
                    texttemplate="%{text}",
                    textfont=dict(size=14, color=TEXT),
                    colorscale=[[0, "#162032"], [0.5, BLUE], [1.0, TEAL]],
                    showscale=False,
                )
            )
            style_fig(fig_cm, height=345, title=f"Confusion Matrix — {best_n} (Threshold 0.50)")
            st.plotly_chart(fig_cm, use_container_width=True)

        # Feature importance + Threshold tuning
        c3, c4 = st.columns(2)
        with c3:
            imp_df = pd.DataFrame(metrics_report["models"][best_n]["feature_importance_grouped"]).head(10).sort_values("importance", ascending=True)
            fig_imp = go.Figure(
                go.Bar(
                    y=imp_df["feature"],
                    x=imp_df["importance"] * 100.0,
                    orientation="h",
                    marker_color=TEAL,
                    text=[f"{v*100:.1f}%" for v in imp_df["importance"]],
                    textposition="outside",
                )
            )
            fig_imp.update_xaxes(title="Relative Importance (%)", range=[0, imp_df["importance"].max() * 100 * 1.24])
            style_fig(fig_imp, height=340, title=f"Top 10 Global Feature Importances ({best_n})")
            st.plotly_chart(fig_imp, use_container_width=True)

        with c4:
            thr_df = pd.DataFrame(metrics_report.get("threshold_tradeoff_best_model", []))
            if not thr_df.empty:
                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["recall"], name="Recall", line=dict(color=CORAL, width=2.4), mode="lines+markers"))
                fig_t.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["precision"], name="Precision", line=dict(color=TEAL, width=2.4), mode="lines+markers"))
                fig_t.add_trace(go.Scatter(x=thr_df["threshold"], y=thr_df["f1_score"], name="F1-Score", line=dict(color=BLUE, width=2.0), mode="lines+markers"))
                fig_t.update_xaxes(title="Classification Threshold")
                fig_t.update_yaxes(title="Score", range=[0, 1.02])
                style_fig(fig_t, height=340, title="Recall vs. Precision Trade-off by Threshold")
                st.plotly_chart(fig_t, use_container_width=True)

        st.markdown("##### Target-Leakage Audit (Excluded Columns)")
        audit = metrics_report.get("leakage_audit_excluded", {})
        audit_df = pd.DataFrame([{"Excluded Column": k, "Reason for Exclusion": v} for k, v in audit.items()])
        st.dataframe(audit_df, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 6: BUSINESS RECOMMENDATIONS
# ===========================================================================
elif page == "Business Recommendations":
    page_header(
        "Business Recommendations",
        "Data-driven operational actions generated directly from the live DataCo dataset metrics.",
        "ACTION PLAN",
    )

    recs = generate_dynamic_recommendations(data, reports)
    for r in recs:
        c = r["color"]
        st.markdown(
            f"""
            <div class="rec-card" style="border-left: 4px solid {c};">
                <div style="display:flex;align-items:center;gap:0.65rem;">
                    <span class="pill" style="color:{c};background:{BG_CARD_ALT};border:1px solid {c};">{r['priority']}</span>
                    <span style="font-size:1.05rem;font-weight:600;color:{TEXT};">{r['domain']}</span>
                </div>
                <div class="rec-obs"><b style="color:{TEXT};">Observation:</b> {r['observation']}</div>
                <div class="rec-act" style="border-left-color:{c};">
                    <b>Recommended Action:</b> {r['recommendation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View SQL Analysis Snapshot (Shipping Modes & Top Risk Regions)"):
        sql_res = reports.get("sql", {})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**SQL: Shipping Mode Performance**")
            if "shipping_mode_performance" in sql_res:
                st.dataframe(pd.DataFrame(sql_res["shipping_mode_performance"]), use_container_width=True, hide_index=True)
        with c2:
            st.markdown("**SQL: Top 10 Highest-Risk Regions**")
            if "top_risk_regions" in sql_res:
                st.dataframe(pd.DataFrame(sql_res["top_risk_regions"]), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 7: ABOUT THE PROJECT
# ===========================================================================
else:
    page_header(
        "About the Project",
        "Methodology, architecture, data privacy decisions, and limitations.",
        "DOCUMENTATION",
    )

    c1, c2 = st.columns([1.25, 1.0])
    with c1:
        st.markdown(
            f"""
            <div class="panel-box">
                <div class="section-heading">Project Overview</div>
                <p style="color:{MUTED};font-size:0.92rem;line-height:1.6;">
                <b style="color:{TEXT};">Supply Chain Analytics &amp; Late Delivery Prediction</b> is an end-to-end
                portfolio project built on the <b>DataCo Smart Supply Chain for Big Data Analysis</b> dataset
                (180,519 order-item records across 65,752 unique orders from January 2015 to January 2018).
                It combines exploratory SQL analysis, an interactive dark-themed logistics control tower,
                and a leakage-free machine learning model predicting late delivery risk at order placement.
                </p>
                <div class="section-heading" style="margin-top:1.0rem;">Technology Stack</div>
                <p style="color:{MUTED};font-size:0.9rem;line-height:1.65;">
                Python • Pandas • NumPy • SciPy • SQLite / ANSI SQL • Plotly • Streamlit • Joblib • Matplotlib • Seaborn
                </p>
                <div class="section-heading" style="margin-top:1.0rem;">Privacy &amp; Data Hygiene</div>
                <ul style="color:{MUTED};font-size:0.89rem;line-height:1.6;">
                    <li>Removed all customer PII (<code>Customer Email</code>, <code>Fname</code>, <code>Lname</code>, <code>Password</code>, <code>Street</code>).</li>
                    <li>Dropped 100% missing (<code>Product Description</code>), >86% missing (<code>Order Zipcode</code>), and constant (<code>Product Status</code>) columns.</li>
                    <li>Removed 6 exact duplicate metric/ID columns verified programmatically.</li>
                    <li>Translated 164 Spanish <code>Order Country</code> values to English for accurate world mapping.</li>
                    <li>Excluded raw 95 MB CSVs from GitHub; dashboard ships with compact anonymized aggregates.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="panel-box">
                <div class="section-heading">Dataset Summary</div>
                <table style="width:100%;font-size:0.88rem;border-collapse:collapse;">
                    <tr><td style="color:{MUTED};padding:5px 0;">Raw Shape</td><td style="text-align:right;color:{TEXT};font-weight:600;">{cleaning_report.get('raw_rows',180519):,} × {cleaning_report.get('raw_columns',53)}</td></tr>
                    <tr><td style="color:{MUTED};padding:5px 0;">Unique Orders</td><td style="text-align:right;color:{TEXT};font-weight:600;">{cleaning_report.get('unique_orders',65752):,}</td></tr>
                    <tr><td style="color:{MUTED};padding:5px 0;">Countries / Regions</td><td style="text-align:right;color:{TEXT};font-weight:600;">{cleaning_report.get('country_count',164)} / {cleaning_report.get('region_count',23)}</td></tr>
                    <tr><td style="color:{MUTED};padding:5px 0;">Product Categories</td><td style="text-align:right;color:{TEXT};font-weight:600;">{cleaning_report.get('category_count',50)}</td></tr>
                    <tr><td style="color:{MUTED};padding:5px 0;">Raw Duplicate Rows</td><td style="text-align:right;color:{TEAL};font-weight:600;">{cleaning_report.get('duplicate_rows_raw',0)}</td></tr>
                    <tr><td style="color:{MUTED};padding:5px 0;">Best ML Model</td><td style="text-align:right;color:{TEAL};font-weight:600;">{metrics_report.get('best_model','N/A')}</td></tr>
                </table>
                <div class="section-heading" style="margin-top:1.1rem;">Known Limitations</div>
                <ul style="color:{MUTED};font-size:0.87rem;line-height:1.58;">
                    <li>Dataset <code>Latitude</code>/<code>Longitude</code> reflect store origins (US &amp; Puerto Rico), not delivery destination coordinates.</li>
                    <li>No external carrier ID, weather, traffic, or customs-delay features are present, placing a realistic ceiling on order-placement ROC-AUC (~0.78).</li>
                    <li>Historical records end in January 2018; retrain with recent carrier SLA logs before production use.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
