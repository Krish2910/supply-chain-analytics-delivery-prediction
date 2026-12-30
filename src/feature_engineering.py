"""Feature engineering and strict target-leakage audit for late delivery prediction.

Prediction point: ORDER PLACEMENT (checkout completion).
Every feature below is guaranteed to be known before warehouse dispatch or delivery.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "Late_delivery_risk"

# Explicitly documented excluded columns (for auditability & transparency)
LEAKAGE_COLUMNS_AUDIT = {
    "Days for shipping (real)": "Post-delivery outcome; directly reveals actual transit time.",
    "Delivery Status": "Directly encodes the target (Late delivery == 98,977 == target==1).",
    "shipping_date": "Only known after dispatch; subtracting order_date reveals real days.",
    "delay_days_actual": "Derived from real shipping days minus scheduled days.",
    "Order Status": "Lifecycle status updated post-placement (CANCELED + SUSPECTED_FRAUD == 7,754 == Shipping canceled).",
    "Benefit per order": "Realized order profit; may incorporate post-order refunds/adjustments.",
    "Order Item Profit Ratio": "Derived from realized profit.",
    "is_profitable": "Derived from realized profit.",
    "Order Id": "Identifier — excluded to prevent memorization and ensure generalization.",
    "Order Item Id": "Row-level primary key.",
    "Customer Id": "Customer identifier — excluded to avoid entity memorization.",
    "Product Card Id": "High-cardinality product SKU ID; Category Name captures product type cleanly.",
}

CATEGORICAL_FEATURES = [
    "Shipping Mode",
    "Market",
    "Order Region",
    "Customer Segment",
    "Category Name",
    "Type",
]

NUMERIC_FEATURES = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Product Price",
    "Order Item Discount Rate",
    "Sales",
    "Order Item Discount",
    "items_in_order",
    "order_month",
    "order_quarter",
    "order_day_of_week",
    "order_hour",
    "is_weekend_order",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "hour_sin",
    "hour_cos",
    "unit_discount_value",
    "is_expedited",
]

DEFAULT_SCHEDULED_DAYS = {
    "Same Day": 0,
    "First Class": 1,
    "Second Class": 2,
    "Standard Class": 4,
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create order-placement features without touching any post-delivery columns."""
    out = df.copy()

    # Ensure required date parts exist
    if "order_date" in out.columns:
        dt = pd.to_datetime(out["order_date"], errors="coerce")
        if "order_month" not in out.columns:
            out["order_month"] = dt.dt.month
        if "order_quarter" not in out.columns:
            out["order_quarter"] = dt.dt.quarter
        if "order_day_of_week" not in out.columns:
            out["order_day_of_week"] = dt.dt.dayofweek
        if "order_hour" not in out.columns:
            out["order_hour"] = dt.dt.hour
        if "is_weekend_order" not in out.columns:
            out["is_weekend_order"] = (dt.dt.dayofweek >= 5).astype(int)

    # Derived financial features known at checkout
    if "Sales" not in out.columns:
        out["Sales"] = out["Product Price"] * out["Order Item Quantity"]
    if "Order Item Discount" not in out.columns:
        out["Order Item Discount"] = out["Sales"] * out["Order Item Discount Rate"]
    if "items_in_order" not in out.columns:
        out["items_in_order"] = 1

    out["unit_discount_value"] = out["Product Price"] * out["Order Item Discount Rate"]
    out["is_expedited"] = out["Shipping Mode"].isin(["Same Day", "First Class", "Second Class"]).astype(int)

    # Cyclical calendar encodings
    out["month_sin"] = np.sin(2 * np.pi * out["order_month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["order_month"] / 12.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["order_day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["order_day_of_week"] / 7.0)
    out["hour_sin"] = np.sin(2 * np.pi * out["order_hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["order_hour"] / 24.0)

    # Guarantee zero leakage columns remain in the returned feature matrix
    cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    return out[cols].copy()


def verify_no_leakage(feature_columns: list[str]) -> None:
    """Raise ValueError if any known leakage column appears in the feature matrix."""
    bad = [c for c in feature_columns if c in LEAKAGE_COLUMNS_AUDIT or c == TARGET_COL]
    if bad:
        raise ValueError(f"Target leakage detected! Forbidden columns present: {bad}")
