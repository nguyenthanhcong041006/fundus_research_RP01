"""Tabular and cached-feature baseline models with strict train-only scaling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from rp01.data.splits import PatientSplitBundle


def aggregate_eye_features(arr: np.ndarray) -> np.ndarray:
    """Aggregate bilateral eye features (N, 2, D) via mean_and_max -> (N, 2*D)."""
    return np.concatenate([arr.mean(axis=1), arr.max(axis=1)], axis=1).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class ConstantBaseline:
    def __init__(self):
        self.logit_: float = 0.0

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray) -> "ConstantBaseline":
        p = float(np.clip(np.mean(y_tr), 1e-6, 1.0 - 1e-6))
        self.logit_ = float(np.log(p / (1.0 - p)))
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.logit_, dtype=np.float64)


class _ScaledLogRegBaseline:
    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.pipe: Pipeline | None = None

    def fit(self, X_tr: np.ndarray, y_tr: np.ndarray) -> "_ScaledLogRegBaseline":
        self.pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.random_state),
        )
        self.pipe.fit(X_tr, y_tr)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        assert self.pipe is not None
        return np.asarray(self.pipe.decision_function(X), dtype=np.float64)


class AgeSexBaseline(_ScaledLogRegBaseline):
    pass


class BiomarkerTabularBaseline(_ScaledLogRegBaseline):
    pass


class RETFoundLinearProbe(_ScaledLogRegBaseline):
    pass


def evaluate_baselines_cv(
    cache_dir: str | Path,
    split_bundle: PatientSplitBundle,
    C_age_sex: float = 1.0,
    seed: int = 42,
) -> pd.DataFrame:
    cdir = Path(cache_dir)
    arrays = np.load(cdir / "patient_features.npz")
    meta = pd.read_csv(cdir / "patient_metadata.csv")
    pid_to_idx = {str(pid): i for i, pid in enumerate(meta["patient_id"].astype(str))}

    y_all = meta["label"].to_numpy(dtype=int)
    X_age_sex = meta[["true_age", "gender"]].to_numpy(dtype=np.float32)
    X_bio = np.concatenate(
        [aggregate_eye_features(arrays["z_les"]), aggregate_eye_features(arrays["z_ves"])],
        axis=1,
    )
    X_img = aggregate_eye_features(arrays["z_img"])

    builders = {
        "constant": (lambda: ConstantBaseline(), X_age_sex),
        "age_sex": (lambda: AgeSexBaseline(C=C_age_sex, random_state=seed), X_age_sex),
        "biomarkers": (lambda: BiomarkerTabularBaseline(C=0.5, random_state=seed), X_bio),
        "retfound_linear": (lambda: RETFoundLinearProbe(C=0.1, random_state=seed), X_img),
    }

    rows: list[dict] = []
    for name, (factory, X_all) in builders.items():
        aurocs, briers, nlls = [], [], []
        for _, (tr_ids, va_ids) in sorted(split_bundle.cv_folds.items()):
            tr_idx = [pid_to_idx[p] for p in tr_ids]
            va_idx = [pid_to_idx[p] for p in va_ids]
            model = factory().fit(X_all[tr_idx], y_all[tr_idx])
            logits = model.predict_logits(X_all[va_idx])
            probs = _sigmoid(logits)
            yv = y_all[va_idx]
            auroc = float(roc_auc_score(yv, probs)) if len(np.unique(yv)) > 1 else 0.5
            aurocs.append(auroc)
            briers.append(float(brier_score_loss(yv, probs)))
            nlls.append(float(log_loss(yv, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1])))
        rows.append(
            {
                "model": name,
                "val_auroc_mean": float(np.mean(aurocs)),
                "val_auroc_std": float(np.std(aurocs)),
                "val_brier_mean": float(np.mean(briers)),
                "val_nll_mean": float(np.mean(nlls)),
                "clinical_note": "no_other_clinical_vars_in_release",
            }
        )
    return pd.DataFrame(rows)
