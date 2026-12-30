"""Lightweight, portable feature preprocessor (NumPy/Pandas only).

Avoids binary DLL/version mismatches between training and deployment environments
while performing exact fit-on-train-only median imputation, z-score scaling, and
one-hot encoding for categorical features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class TabularPreprocessor:
    categorical_cols: List[str]
    numeric_cols: List[str]
    max_categories_per_col: int = 25
    num_medians_: Dict[str, float] = field(default_factory=dict)
    num_means_: Dict[str, float] = field(default_factory=dict)
    num_stds_: Dict[str, float] = field(default_factory=dict)
    categories_: Dict[str, List[str]] = field(default_factory=dict)
    feature_names_: List[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        self.num_medians_.clear()
        self.num_means_.clear()
        self.num_stds_.clear()
        self.categories_.clear()
        self.feature_names_ = []

        for col in self.numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            s = s.fillna(med)
            mean = float(s.mean())
            std = float(s.std())
            if not np.isfinite(std) or std < 1e-8:
                std = 1.0
            self.num_medians_[col] = med
            self.num_means_[col] = mean
            self.num_stds_[col] = std
            self.feature_names_.append(col)

        for col in self.categorical_cols:
            vals = df[col].fillna("Unknown").astype(str)
            top = vals.value_counts().head(self.max_categories_per_col).index.tolist()
            self.categories_[col] = sorted(top)
            for cat in self.categories_[col]:
                self.feature_names_.append(f"{col}={cat}")
            # Explicit bucket for rare / unseen categories
            self.feature_names_.append(f"{col}=__OTHER__")

        return self

    def transform(self, df: pd.DataFrame, scale_numeric: bool = True) -> np.ndarray:
        blocks = []
        for col in self.numeric_cols:
            arr = pd.to_numeric(df[col], errors="coerce").fillna(self.num_medians_[col]).to_numpy(dtype=np.float64)
            if scale_numeric:
                arr = (arr - self.num_means_[col]) / self.num_stds_[col]
            blocks.append(arr.reshape(-1, 1))

        for col in self.categorical_cols:
            vals = df[col].fillna("Unknown").astype(str).to_numpy()
            cats = self.categories_[col]
            cat_to_idx = {c: i for i, c in enumerate(cats)}
            mat = np.zeros((len(vals), len(cats) + 1), dtype=np.float64)
            for row_i, v in enumerate(vals):
                idx = cat_to_idx.get(v, len(cats))
                mat[row_i, idx] = 1.0
            blocks.append(mat)

        return np.hstack(blocks)

    def fit_transform(self, df: pd.DataFrame, scale_numeric: bool = True) -> np.ndarray:
        return self.fit(df).transform(df, scale_numeric=scale_numeric)
