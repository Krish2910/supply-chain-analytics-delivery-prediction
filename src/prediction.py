"""Prediction and business risk interpretation helpers for the Streamlit app."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_engineering import DEFAULT_SCHEDULED_DAYS, engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "delivery_risk_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"


def load_model_bundle() -> dict:
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def classify_risk_level(prob: float) -> Tuple[str, str, str]:
    """Return (level_label, hex_color, recommended_action)."""
    if prob < 0.40:
        return (
            "Low Risk",
            "#20C9B0",
            "Standard fulfillment workflow. Maintain automated carrier tracking and confirm dispatch SLA.",
        )
    elif prob < 0.65:
        return (
            "Medium Risk",
            "#FF9F43",
            "Flag for fulfillment monitoring. Pre-stage inventory early and verify regional carrier capacity.",
        )
    else:
        return (
            "High Risk",
            "#FF6B6B",
            "Priority intervention: expedite warehouse pick/pack, consider upgrading carrier or setting proactive customer ETA alerts.",
        )


def predict_single_order(order_inputs: Dict, bundle: dict) -> Dict:
    """Predict late delivery risk probability for a single order-item scenario."""
    row = dict(order_inputs)
    if "Days for shipment (scheduled)" not in row or row["Days for shipment (scheduled)"] is None:
        row["Days for shipment (scheduled)"] = DEFAULT_SCHEDULED_DAYS.get(row["Shipping Mode"], 4)

    df_one = pd.DataFrame([row])
    X_raw = engineer_features(df_one)
    prep = bundle["preprocessor"]
    X_enc = prep.transform(X_raw, scale_numeric=bundle.get("scale_numeric", False))

    model = bundle["model"]
    prob = float(model.predict_proba(X_enc)[0])
    level, color, action = classify_risk_level(prob)

    # Identify key risk drivers for this specific order
    drivers = []
    mode = row.get("Shipping Mode", "")
    sched = row.get("Days for shipment (scheduled)", 4)
    if mode == "First Class":
        drivers.append(("Shipping Mode: First Class (1-day SLA)", "Very High Risk", "#FF6B6B"))
    elif mode == "Second Class":
        drivers.append(("Shipping Mode: Second Class (2-day SLA)", "Elevated Risk", "#FF9F43"))
    elif mode == "Same Day":
        drivers.append(("Shipping Mode: Same Day (0-day SLA)", "Moderate Risk", "#FF9F43"))
    else:
        drivers.append(("Shipping Mode: Standard Class (4-day SLA)", "Lower Risk", "#20C9B0"))

    if row.get("Type") == "TRANSFER":
        drivers.append(("Payment Type: TRANSFER", "Historically Lower Risk", "#20C9B0"))
    else:
        drivers.append((f"Payment Type: {row.get('Type', 'DEBIT')}", "Standard Risk Profile", "#5599FF"))

    region = row.get("Order Region", "")
    high_risk_regions = {"Central Africa", "South Asia", "East Africa", "Western Europe", "South of USA"}
    if region in high_risk_regions:
        drivers.append((f"Order Region: {region}", "Above-Avg Delay Region", "#FF9F43"))
    else:
        drivers.append((f"Order Region: {region}", "Regional Baseline", "#5599FF"))

    if sched <= 1:
        drivers.append((f"Scheduled Window: {sched} day(s)", "Tight SLA Buffer", "#FF6B6B"))
    elif sched == 2:
        drivers.append((f"Scheduled Window: {sched} days", "Narrow SLA Buffer", "#FF9F43"))
    else:
        drivers.append((f"Scheduled Window: {sched} days", "Adequate SLA Buffer", "#20C9B0"))

    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100.0, 1),
        "prediction": int(prob >= 0.50),
        "risk_level": level,
        "risk_color": color,
        "recommended_action": action,
        "drivers": drivers,
        "model_name": bundle["model_name"],
        "top_global_features": bundle.get("feature_importance_grouped", [])[:8],
    }
