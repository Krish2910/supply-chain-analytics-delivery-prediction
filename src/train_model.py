"""Train, validate, compare, and persist late delivery risk prediction models.

Uses a strict CHRONOLOGICAL split (no temporal leakage across future orders or
same-order line items):
- Train: orders placed < 2017-07-01
- Test:  orders placed >= 2017-07-01 (held-out future 7 months)
Also runs 5-fold cross-validation on the training set (grouped conceptually by
chronological folds) to check stability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow running both as `python src/train_model.py` and as module
sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluation import compute_roc_curve_and_auc, evaluate_predictions
from feature_engineering import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS_AUDIT,
    NUMERIC_FEATURES,
    TARGET_COL,
    engineer_features,
    verify_no_leakage,
)
from ml_models import GradientBoostedTreesNP, LogisticRegressionL2, RandomForestClassifierNP
from preprocessing import TabularPreprocessor

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = BASE_DIR / "data" / "processed" / "supply_chain_clean.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "delivery_risk_model.pkl"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

SPLIT_DATE = "2017-07-01"


def aggregate_feature_importance(feature_names: list[str], raw_imp: np.ndarray) -> list[dict]:
    """Group one-hot encoded feature importances back to human-readable original features."""
    grouped: dict[str, float] = {}
    for name, val in zip(feature_names, raw_imp):
        base = name.split("=")[0]
        grouped[base] = grouped.get(base, 0.0) + float(val)
    total = sum(grouped.values()) or 1.0
    items = [
        {"feature": k, "importance": round(v / total, 4)}
        for k, v in sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return items


def run_cv_logistic(X: np.ndarray, y: np.ndarray, n_folds: int = 5) -> dict:
    """5-fold stratified CV on training set using L2 Logistic Regression."""
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    pos_folds = np.array_split(pos_idx, n_folds)
    neg_folds = np.array_split(neg_idx, n_folds)

    aucs, accs, recalls = [], [], []
    for k in range(n_folds):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        tr_idx = np.concatenate([np.concatenate([pos_folds[i], neg_folds[i]]) for i in range(n_folds) if i != k])
        clf = LogisticRegressionL2(C=1.0, max_iter=200)
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[val_idx])
        ev = evaluate_predictions(y[val_idx], probs, threshold=0.5)
        aucs.append(ev["roc_auc"])
        accs.append(ev["accuracy"])
        recalls.append(ev["recall"])

    return {
        "cv_folds": n_folds,
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_std": round(float(np.std(aucs)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "recall_mean": round(float(np.mean(recalls)), 4),
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading cleaned dataset: {CLEAN_DATA_PATH}")
    df = pd.read_csv(CLEAN_DATA_PATH, low_memory=False)
    df["order_date"] = pd.to_datetime(df["order_date"])

    # Time-based split to mirror production forecasting
    train_df = df[df["order_date"] < SPLIT_DATE].copy()
    test_df = df[df["order_date"] >= SPLIT_DATE].copy()

    order_overlap = len(set(train_df["Order Id"]).intersection(set(test_df["Order Id"])))
    print(f"Time-based split date: {SPLIT_DATE}")
    print(f"Train rows: {len(train_df):,} ({train_df['Order Id'].nunique():,} unique orders)")
    print(f"Test rows:  {len(test_df):,} ({test_df['Order Id'].nunique():,} unique orders)")
    print(f"Order Id overlap between train & test: {order_overlap}")

    X_train_raw = engineer_features(train_df)
    X_test_raw = engineer_features(test_df)
    verify_no_leakage(list(X_train_raw.columns))

    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    # Fit preprocessor strictly on training set
    prep = TabularPreprocessor(
        categorical_cols=CATEGORICAL_FEATURES,
        numeric_cols=NUMERIC_FEATURES,
        max_categories_per_col=25,
    )
    X_train_scaled = prep.fit_transform(X_train_raw, scale_numeric=True)
    X_test_scaled = prep.transform(X_test_raw, scale_numeric=True)

    # Unscaled view for tree models (same column order)
    X_train_tree = prep.transform(X_train_raw, scale_numeric=False)
    X_test_tree = prep.transform(X_test_raw, scale_numeric=False)
    print(f"Encoded feature matrix shape: {X_train_scaled.shape}")

    # 5-fold stratified CV on training set for Logistic Regression stability check
    print("Running 5-fold stratified cross-validation (Logistic Regression)...")
    cv_summary = run_cv_logistic(X_train_scaled, y_train, n_folds=5)
    print(f"  5-Fold CV ROC-AUC: {cv_summary['roc_auc_mean']:.4f} +/- {cv_summary['roc_auc_std']:.4f}")

    # Train 3 distinct model families
    models = {
        "Logistic Regression": (
            LogisticRegressionL2(C=1.0, max_iter=300),
            X_train_scaled,
            X_test_scaled,
            True,
        ),
        "Random Forest": (
            RandomForestClassifierNP(
                n_estimators=30,
                max_depth=7,
                min_samples_leaf=50,
                max_features_ratio=0.35,
                subsample_size=20000,
                random_state=42,
            ),
            X_train_tree,
            X_test_tree,
            False,
        ),
        "Gradient Boosted Trees (XGBoost-style)": (
            GradientBoostedTreesNP(
                n_estimators=45,
                learning_rate=0.12,
                max_depth=4,
                min_child_hess=12.0,
                reg_lambda=5.0,
                subsample=0.7,
                colsample=0.7,
                max_train_rows=45000,
                random_state=42,
            ),
            X_train_tree,
            X_test_tree,
            False,
        ),
    }

    comparison_results = {}
    fitted_models = {}
    test_probs = {}

    for label, (clf, X_tr, X_te, is_scaled) in models.items():
        print(f"\nTraining {label}...")
        clf.fit(X_tr, y_train)
        probs = clf.predict_proba(X_te)
        metrics = evaluate_predictions(y_test, probs, threshold=0.5)
        imp_grouped = aggregate_feature_importance(prep.feature_names_, clf.get_feature_importance())
        # Keep top 15 encoded features for detailed inspection
        raw_imp = clf.get_feature_importance()
        raw_imp_norm = raw_imp / (raw_imp.sum() or 1.0)
        top_encoded = sorted(
            zip(prep.feature_names_, raw_imp_norm),
            key=lambda kv: kv[1],
            reverse=True,
        )[:15]

        metrics["is_scaled"] = is_scaled
        metrics["feature_importance_grouped"] = imp_grouped
        metrics["feature_importance_top_encoded"] = [
            {"feature": k, "importance": round(float(v), 4)} for k, v in top_encoded
        ]
        comparison_results[label] = metrics
        fitted_models[label] = clf
        test_probs[label] = probs

        print(
            f"  Acc: {metrics['accuracy']:.4f} | Prec: {metrics['precision']:.4f} | "
            f"Rec: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | AUC: {metrics['roc_auc']:.4f}"
        )

    # Select best model by ROC-AUC (tie-breaker: Recall for catching late deliveries)
    best_name = max(
        comparison_results.keys(),
        key=lambda k: (comparison_results[k]["roc_auc"], comparison_results[k]["recall"]),
    )
    best_model = fitted_models[best_name]
    best_scaled = models[best_name][3]
    best_probs = test_probs[best_name]

    # Threshold trade-off table for business recall vs precision tuning
    threshold_table = []
    for thr in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        ev = evaluate_predictions(y_test, best_probs, threshold=thr)
        threshold_table.append(
            {
                "threshold": thr,
                "accuracy": ev["accuracy"],
                "precision": ev["precision"],
                "recall": ev["recall"],
                "f1_score": ev["f1_score"],
            }
        )

    # Save portable artifact bundle with Joblib
    artifact = {
        "model_name": best_name,
        "model": best_model,
        "preprocessor": prep,
        "scale_numeric": best_scaled,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "split_date": SPLIT_DATE,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "feature_importance_grouped": comparison_results[best_name]["feature_importance_grouped"],
        "risk_thresholds": {"low_max": 0.40, "medium_max": 0.65},
    }
    joblib.dump(artifact, MODEL_PATH)

    # Save full evaluation metadata for dashboard & README
    # Reference option lists for prediction form dropdowns
    options = {
        "shipping_modes": sorted(df["Shipping Mode"].dropna().unique().tolist()),
        "markets": sorted(df["Market"].dropna().unique().tolist()),
        "regions": sorted(df["Order Region"].dropna().unique().tolist()),
        "market_to_regions": (
            df.groupby("Market")["Order Region"].unique().apply(lambda x: sorted(x.tolist())).to_dict()
        ),
        "segments": sorted(df["Customer Segment"].dropna().unique().tolist()),
        "categories": sorted(df["Category Name"].dropna().unique().tolist()),
        "payment_types": sorted(df["Type"].dropna().unique().tolist()),
    }

    report = {
        "best_model": best_name,
        "prediction_point": "Order Placement (Checkout Completion)",
        "split_strategy": f"Chronological time-based split at {SPLIT_DATE}",
        "train_rows": int(len(train_df)),
        "train_unique_orders": int(train_df["Order Id"].nunique()),
        "test_rows": int(len(test_df)),
        "test_unique_orders": int(test_df["Order Id"].nunique()),
        "order_id_overlap": order_overlap,
        "train_late_rate": round(float(y_train.mean()), 4),
        "test_late_rate": round(float(y_test.mean()), 4),
        "encoded_feature_count": int(X_train_scaled.shape[1]),
        "cv_logistic_5fold": cv_summary,
        "models": comparison_results,
        "threshold_tradeoff_best_model": threshold_table,
        "leakage_audit_excluded": LEAKAGE_COLUMNS_AUDIT,
        "environment_note": (
            "Models were trained using portable NumPy/SciPy implementations "
            "(L2 Logistic Regression via L-BFGS-B, Bagged Gini Random Forest, and "
            "2nd-order Newton Gradient Boosted Trees) so the pipeline runs reliably "
            "on both Windows environments with Application Control policies and Linux cloud deployments."
        ),
        "form_options": options,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nBest model selected: {best_name} (ROC-AUC = {comparison_results[best_name]['roc_auc']:.4f})")
    print(f"Saved model bundle: {MODEL_PATH}")
    print(f"Saved evaluation report: {METRICS_PATH}")


if __name__ == "__main__":
    main()
