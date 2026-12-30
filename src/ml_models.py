"""Portable NumPy/SciPy implementations of core ML classifiers.

These models use exact textbook mathematical objectives:
1. LogisticRegressionL2: L2-regularized binary cross-entropy minimized via L-BFGS-B.
2. RandomForestClassifierNP: Bagged CART decision trees with Gini impurity and random feature subsets.
3. GradientBoostedTreesNP: XGBoost-style second-order log-loss boosting with L2 leaf regularization
   (g_i = p_i - y_i, h_i = p_i * (1 - p_i), leaf weight w* = -sum(g) / (sum(h) + reg_lambda)).

Written purely on NumPy + SciPy so training and inference work seamlessly on both
restricted Windows environments and Linux (Streamlit Community Cloud).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# 1. L2-Regularized Logistic Regression (L-BFGS-B)
# ---------------------------------------------------------------------------
@dataclass
class LogisticRegressionL2:
    C: float = 1.0
    max_iter: int = 300
    weights_: Optional[np.ndarray] = None
    bias_: float = 0.0
    name: str = "Logistic Regression"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionL2":
        n_samples, n_features = X.shape
        y = y.astype(np.float64)
        reg = 1.0 / (self.C * n_samples)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = params[-1]
            logits = X @ w + b
            p = _sigmoid(logits)
            eps = 1e-12
            loss = -np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
            loss += 0.5 * reg * float(np.dot(w, w))
            diff = (p - y) / n_samples
            grad_w = X.T @ diff + reg * w
            grad_b = float(np.sum(diff))
            return float(loss), np.append(grad_w, grad_b)

        x0 = np.zeros(n_features + 1, dtype=np.float64)
        res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.weights_ = res.x[:-1]
        self.bias_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.weights_ + self.bias_)

    def get_feature_importance(self) -> np.ndarray:
        return np.abs(self.weights_)


# ---------------------------------------------------------------------------
# Helper: Fast Histogram-Based CART Tree (for Random Forest & GBDT)
# ---------------------------------------------------------------------------
def _compute_thresholds(X: np.ndarray, n_bins: int = 16) -> List[np.ndarray]:
    """Compute candidate split thresholds per feature using quantiles."""
    thresholds = []
    for j in range(X.shape[1]):
        col = X[:, j]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            thresholds.append(np.array([], dtype=np.float64))
        elif len(uniq) <= n_bins:
            thresholds.append(0.5 * (uniq[:-1] + uniq[1:]))
        else:
            qs = np.linspace(0.05, 0.95, n_bins)
            t = np.unique(np.quantile(col, qs))
            thresholds.append(t)
    return thresholds


@dataclass
class _TreeNode:
    is_leaf: bool
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


def _predict_tree(node: _TreeNode, X: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0], dtype=np.float64)
    idx = np.arange(X.shape[0])

    def _walk(nd: _TreeNode, indices: np.ndarray) -> None:
        if len(indices) == 0:
            return
        if nd.is_leaf:
            out[indices] = nd.value
            return
        mask = X[indices, nd.feature] <= nd.threshold
        _walk(nd.left, indices[mask])
        _walk(nd.right, indices[~mask])

    _walk(node, idx)
    return out


# ---------------------------------------------------------------------------
# 2. Random Forest Classifier (Bagged CART with Gini Impurity)
# ---------------------------------------------------------------------------
@dataclass
class RandomForestClassifierNP:
    n_estimators: int = 35
    max_depth: int = 7
    min_samples_leaf: int = 40
    max_features_ratio: float = 0.35
    subsample_size: int = 25000
    random_state: int = 42
    trees_: List[_TreeNode] = field(default_factory=list)
    feature_importances_: Optional[np.ndarray] = None
    name: str = "Random Forest"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifierNP":
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        y = y.astype(np.float64)
        max_feat = max(4, int(n_features * self.max_features_ratio))
        thresholds = _compute_thresholds(X, n_bins=12)
        importances = np.zeros(n_features, dtype=np.float64)
        self.trees_ = []

        sample_n = min(self.subsample_size, n_samples)

        def build(idx: np.ndarray, depth: int) -> _TreeNode:
            n = len(idx)
            pos = float(y[idx].sum())
            p = pos / n
            if depth >= self.max_depth or n < 2 * self.min_samples_leaf or p <= 1e-4 or p >= 1.0 - 1e-4:
                return _TreeNode(is_leaf=True, value=p)

            parent_gini = 2.0 * p * (1.0 - p)
            best_gain = 1e-7
            best_feat = -1
            best_thr = 0.0
            feat_subset = rng.choice(n_features, size=min(max_feat, n_features), replace=False)

            for f in feat_subset:
                ts = thresholds[f]
                if len(ts) == 0:
                    continue
                col = X[idx, f]
                for thr in ts:
                    left_mask = col <= thr
                    nl = int(left_mask.sum())
                    nr = n - nl
                    if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                        continue
                    pl = float(y[idx[left_mask]].sum()) / nl
                    pr = (pos - pl * nl) / nr
                    gini = (nl * 2.0 * pl * (1.0 - pl) + nr * 2.0 * pr * (1.0 - pr)) / n
                    gain = parent_gini - gini
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = int(f)
                        best_thr = float(thr)

            if best_feat == -1:
                return _TreeNode(is_leaf=True, value=p)

            importances[best_feat] += best_gain * n
            left_mask = X[idx, best_feat] <= best_thr
            left_node = build(idx[left_mask], depth + 1)
            right_node = build(idx[~left_mask], depth + 1)
            return _TreeNode(
                is_leaf=False,
                value=p,
                feature=best_feat,
                threshold=best_thr,
                left=left_node,
                right=right_node,
            )

        for _ in range(self.n_estimators):
            boot_idx = rng.integers(0, n_samples, size=sample_n)
            self.trees_.append(build(boot_idx, 0))

        total_imp = importances.sum()
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(X.shape[0], dtype=np.float64)
        for tree in self.trees_:
            preds += _predict_tree(tree, X)
        return preds / len(self.trees_)

    def get_feature_importance(self) -> np.ndarray:
        return self.feature_importances_


# ---------------------------------------------------------------------------
# 3. Gradient Boosted Trees (XGBoost-style 2nd-order Newton objective)
# ---------------------------------------------------------------------------
@dataclass
class GradientBoostedTreesNP:
    n_estimators: int = 45
    learning_rate: float = 0.12
    max_depth: int = 4
    min_child_hess: float = 10.0
    reg_lambda: float = 5.0
    subsample: float = 0.7
    colsample: float = 0.7
    max_train_rows: int = 45000
    random_state: int = 42
    base_score_: float = 0.0
    trees_: List[_TreeNode] = field(default_factory=list)
    feature_importances_: Optional[np.ndarray] = None
    name: str = "Gradient Boosted Trees (XGBoost-style)"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedTreesNP":
        rng = np.random.default_rng(self.random_state)
        y = y.astype(np.float64)
        n_samples, n_features = X.shape

        # Optional subsampling if dataset exceeds max_train_rows for fast training
        if n_samples > self.max_train_rows:
            keep = rng.choice(n_samples, size=self.max_train_rows, replace=False)
            X_fit = X[keep]
            y_fit = y[keep]
            n_samples = len(y_fit)
        else:
            X_fit = X
            y_fit = y

        p0 = float(np.clip(y_fit.mean(), 1e-4, 1.0 - 1e-4))
        self.base_score_ = float(np.log(p0 / (1.0 - p0)))
        raw_preds = np.full(n_samples, self.base_score_, dtype=np.float64)
        thresholds = _compute_thresholds(X_fit, n_bins=12)
        importances = np.zeros(n_features, dtype=np.float64)
        self.trees_ = []

        sub_n = max(1000, int(n_samples * self.subsample))
        col_n = max(4, int(n_features * self.colsample))

        def build(idx: np.ndarray, g: np.ndarray, h: np.ndarray, feat_subset: np.ndarray, depth: int) -> _TreeNode:
            G = float(g[idx].sum())
            H = float(h[idx].sum())
            leaf_val = -G / (H + self.reg_lambda)
            if depth >= self.max_depth or H < 2.0 * self.min_child_hess:
                return _TreeNode(is_leaf=True, value=leaf_val)

            parent_score = (G * G) / (H + self.reg_lambda)
            best_gain = 1e-4
            best_feat = -1
            best_thr = 0.0

            for f in feat_subset:
                ts = thresholds[f]
                if len(ts) == 0:
                    continue
                col = X_fit[idx, f]
                for thr in ts:
                    left_mask = col <= thr
                    HL = float(h[idx[left_mask]].sum())
                    HR = H - HL
                    if HL < self.min_child_hess or HR < self.min_child_hess:
                        continue
                    GL = float(g[idx[left_mask]].sum())
                    GR = G - GL
                    gain = (GL * GL) / (HL + self.reg_lambda) + (GR * GR) / (HR + self.reg_lambda) - parent_score
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = int(f)
                        best_thr = float(thr)

            if best_feat == -1:
                return _TreeNode(is_leaf=True, value=leaf_val)

            importances[best_feat] += best_gain
            left_mask = X_fit[idx, best_feat] <= best_thr
            left_node = build(idx[left_mask], g, h, feat_subset, depth + 1)
            right_node = build(idx[~left_mask], g, h, feat_subset, depth + 1)
            return _TreeNode(
                is_leaf=False,
                value=leaf_val,
                feature=best_feat,
                threshold=best_thr,
                left=left_node,
                right=right_node,
            )

        for _ in range(self.n_estimators):
            probs = _sigmoid(raw_preds)
            g = probs - y_fit
            h = np.maximum(probs * (1.0 - probs), 1e-4)
            row_idx = rng.choice(n_samples, size=sub_n, replace=False)
            feat_subset = rng.choice(n_features, size=col_n, replace=False)
            tree = build(row_idx, g, h, feat_subset, 0)
            self.trees_.append(tree)
            raw_preds += self.learning_rate * _predict_tree(tree, X_fit)

        total_imp = importances.sum()
        self.feature_importances_ = importances / total_imp if total_imp > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = np.full(X.shape[0], self.base_score_, dtype=np.float64)
        for tree in self.trees_:
            raw += self.learning_rate * _predict_tree(tree, X)
        return _sigmoid(raw)

    def get_feature_importance(self) -> np.ndarray:
        return self.feature_importances_
