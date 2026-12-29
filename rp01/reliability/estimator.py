"""Offline branch-specific reliability estimator (r_j in [0, 1]).

Safety & anti-overfit locks:
  - Whitelist feature prefixes: ('qc_', 'stab_')
  - Hard block forbidden probability tokens even inside whitelisted names
  - Ridge-only when n_fit < 40 (e.g., LES-AV n=22)
  - Excludes fit_reliability==False and NaN targets, logging exclusion counts
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALLOWED_PREFIXES = ("qc_", "stab_")
FORBIDDEN_TOKENS = ("prob", "logit", "softmax", "sigmoid", "entropy", "confidence")
GLOBAL_QC_COLS = ["qc_global_blur", "qc_mean_brightness", "qc_contrast_std", "qc_fov_ratio"]


def validate_feature_columns(cols: list[str]) -> None:
    for c in cols:
        low = c.lower()
        for tok in FORBIDDEN_TOKENS:
            if tok in low:
                raise ValueError(f"Forbidden probability/confidence token {tok!r} in feature column {c!r}.")
        if not c.startswith(ALLOWED_PREFIXES):
            raise ValueError(
                f"Feature column {c!r} violates whitelist prefix {ALLOWED_PREFIXES}."
            )


def _spearman_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 3 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    rho = spearmanr(y_true, y_pred).statistic
    return 0.0 if (rho is None or np.isnan(rho)) else float(rho)


class ReliabilityEstimator:
    def __init__(
        self,
        qc_blur_reject: float = 20.0,
        qc_fov_min: float = 0.20,
        r_min: float = 0.10,
        min_samples_gbr: int = 40,
        ridge_alpha: float = 1.0,
        gbr_n_estimators: int = 50,
        gbr_max_depth: int = 2,
        gbr_learning_rate: float = 0.1,
        random_state: int = 42,
    ):
        self.qc_blur_reject = qc_blur_reject
        self.qc_fov_min = qc_fov_min
        self.r_min = r_min
        self.min_samples_gbr = min_samples_gbr
        self.ridge_alpha = ridge_alpha
        self.gbr_n_estimators = gbr_n_estimators
        self.gbr_max_depth = gbr_max_depth
        self.gbr_learning_rate = gbr_learning_rate
        self.random_state = random_state
        self.models: dict[str, Any] = {}
        self.feature_cols: dict[str, list[str]] = {}
        self.summaries: dict[str, dict[str, Any]] = {}

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "primary_dice",
        branch_col: str = "branch",
        feature_cols: list[str] | None = None,
        cv_splits: int = 5,
    ) -> dict[str, dict[str, Any]]:
        if feature_cols is None:
            feature_cols = [c for c in df.columns if c.startswith(ALLOWED_PREFIXES)]
        validate_feature_columns(feature_cols)

        self.summaries = {}
        for branch in sorted(df[branch_col].unique()):
            sub = df[df[branch_col] == branch].copy()
            n_total = len(sub)
            fit_flag = sub["fit_reliability"].astype(bool) if "fit_reliability" in sub.columns else pd.Series(True, index=sub.index)
            valid_mask = fit_flag & sub[target_col].notna()
            excluded = sub[~valid_mask]
            n_empty_gt = int(excluded["is_empty_gt"].astype(bool).sum()) if "is_empty_gt" in excluded.columns else 0

            train_df = sub[valid_mask]
            n_fit = len(train_df)
            n_excluded = n_total - n_fit
            if n_fit < 3:
                self.summaries[branch] = {
                    "n_total": n_total,
                    "n_fit": n_fit,
                    "n_excluded": n_excluded,
                    "n_empty_gt_excluded": n_empty_gt,
                    "selected_model": "constant_fallback",
                    "oof_spearman": 0.0,
                    "oof_mae": np.nan,
                    "global_qc_oof_spearman": 0.0,
                    "global_qc_oof_mae": np.nan,
                }
                self.models[branch] = float(train_df[target_col].mean()) if n_fit > 0 else 0.5
                self.feature_cols[branch] = list(feature_cols)
                continue

            X = train_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float64)
            y = train_df[target_col].to_numpy(dtype=np.float64)
            k = max(2, min(cv_splits, n_fit))
            kf = KFold(n_splits=k, shuffle=True, random_state=self.random_state)

            def _oof(builder):
                preds = np.zeros(n_fit, dtype=np.float64)
                for tr, va in kf.split(X):
                    m = builder()
                    m.fit(X[tr], y[tr])
                    preds[va] = np.clip(m.predict(X[va]), 0.0, 1.0)
                mae = float(np.mean(np.abs(y - preds)))
                rho = _spearman_safe(y, preds)
                return preds, rho, mae

            ridge_builder = lambda: make_pipeline(StandardScaler(), Ridge(alpha=self.ridge_alpha))
            _, ridge_rho, ridge_mae = _oof(ridge_builder)

            # Global-QC baseline ablation
            gcols = [c for c in GLOBAL_QC_COLS if c in train_df.columns]
            if gcols:
                Xg = train_df[gcols].fillna(0.0).to_numpy(dtype=np.float64)
                g_preds = np.zeros(n_fit, dtype=np.float64)
                for tr, va in kf.split(Xg):
                    gm = ridge_builder()
                    gm.fit(Xg[tr], y[tr])
                    g_preds[va] = np.clip(gm.predict(Xg[va]), 0.0, 1.0)
                g_mae = float(np.mean(np.abs(y - g_preds)))
                g_rho = _spearman_safe(y, g_preds)
            else:
                g_mae, g_rho = np.nan, 0.0

            # Constraint 3: force Ridge-only when n_fit < min_samples_gbr (e.g., LES-AV n=22)
            if n_fit < self.min_samples_gbr:
                selected_name = "ridge"
                selected_rho, selected_mae = ridge_rho, ridge_mae
                final_model = ridge_builder().fit(X, y)
            else:
                gbr_builder = lambda: GradientBoostingRegressor(
                    n_estimators=self.gbr_n_estimators,
                    max_depth=self.gbr_max_depth,
                    learning_rate=self.gbr_learning_rate,
                    random_state=self.random_state,
                )
                _, gbr_rho, gbr_mae = _oof(gbr_builder)
                if (gbr_rho > ridge_rho) or (np.isclose(gbr_rho, ridge_rho) and gbr_mae < ridge_mae):
                    selected_name = "gbr"
                    selected_rho, selected_mae = gbr_rho, gbr_mae
                    final_model = gbr_builder().fit(X, y)
                else:
                    selected_name = "ridge"
                    selected_rho, selected_mae = ridge_rho, ridge_mae
                    final_model = ridge_builder().fit(X, y)

            self.models[branch] = final_model
            self.feature_cols[branch] = list(feature_cols)
            self.summaries[branch] = {
                "n_total": n_total,
                "n_fit": n_fit,
                "n_excluded": n_excluded,
                "n_empty_gt_excluded": n_empty_gt,
                "selected_model": selected_name,
                "oof_spearman": selected_rho,
                "oof_mae": selected_mae,
                "global_qc_oof_spearman": g_rho,
                "global_qc_oof_mae": g_mae,
            }

        return self.summaries

    def predict(self, df: pd.DataFrame, branch: str) -> tuple[np.ndarray, np.ndarray]:
        if branch not in self.models:
            raise KeyError(f"Branch {branch!r} has not been fitted.")
        cols = self.feature_cols[branch]
        validate_feature_columns(cols)
        model = self.models[branch]
        if isinstance(model, (int, float)):
            r = np.full(len(df), float(np.clip(model, 0.0, 1.0)), dtype=np.float64)
        else:
            X = df[cols].fillna(0.0).to_numpy(dtype=np.float64)
            r = np.clip(model.predict(X), 0.0, 1.0)

        fov_bad = (df["qc_fov_ratio"].to_numpy(dtype=np.float64) < self.qc_fov_min) if "qc_fov_ratio" in df.columns else np.zeros(len(df), dtype=bool)
        blur_bad = (df["qc_global_blur"].to_numpy(dtype=np.float64) < self.qc_blur_reject) if "qc_global_blur" in df.columns else np.zeros(len(df), dtype=bool)
        missing = fov_bad | blur_bad | (r < self.r_min)
        return r, missing.astype(bool)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out)

    @classmethod
    def load(cls, path: str | Path) -> "ReliabilityEstimator":
        return joblib.load(Path(path))
