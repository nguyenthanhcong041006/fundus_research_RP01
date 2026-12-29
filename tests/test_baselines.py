"""Tests for tabular and cached-feature baselines (Task B4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rp01.data.cimt_dataset import CIMTPatientRecord
from rp01.data.splits import build_stratified_80_20_splits
from rp01.models.baselines import AgeSexBaseline, ConstantBaseline, evaluate_baselines_cv


def _make_synthetic_cache(cache_dir: Path, n: int = 80, seed: int = 7):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    shift = (y * 2 - 1).astype(np.float32)

    z_img = rng.normal(0, 1, size=(n, 2, 1024)).astype(np.float32)
    z_img[:, :, :4] += shift[:, None, None] * 1.5
    z_les = rng.normal(0, 1, size=(n, 2, 24)).astype(np.float32)
    z_les[:, :, :2] += shift[:, None, None] * 1.5
    z_ves = rng.normal(0, 1, size=(n, 2, 16)).astype(np.float32)
    z_ves[:, :, :2] += shift[:, None, None] * 1.5
    r_b = np.full((n, 2, 3), 0.8, dtype=np.float32)
    m_b = np.zeros((n, 2, 3), dtype=bool)
    qc = np.full((n, 2, 4), 100.0, dtype=np.float32)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_dir / "patient_features.npz",
        z_img=z_img,
        z_les=z_les,
        z_ves=z_ves,
        r_branches=r_b,
        m_branches=m_b,
        qc_global=qc,
    )
    pids = [f"P{i:03d}" for i in range(n)]
    true_age = 55.0 + shift * 8.0 + rng.normal(0, 3.0, size=n)
    gender = rng.integers(0, 2, size=n)
    df = pd.DataFrame(
        {
            "patient_id": pids,
            "label": y,
            "thickness": np.where(y == 1, 1.1, 0.7),
            "true_age": true_age,
            "age_norm": (true_age - true_age.min()) / (true_age.max() - true_age.min() + 1e-6),
            "gender": gender,
            "group": 1,
        }
    )
    df.to_csv(cache_dir / "patient_metadata.csv", index=False)
    records = [
        CIMTPatientRecord(
            pids[i], int(y[i]), float(df.loc[i, "thickness"]), float(true_age[i]),
            float(df.loc[i, "age_norm"]), int(gender[i]), 1, Path("l.png"), Path("r.png"),
        )
        for i in range(n)
    ]
    return records, df, z_img


def test_scaler_fit_strictly_on_train_only():
    rng = np.random.default_rng(42)
    X_tr = rng.normal(0, 1, size=(40, 2))
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_te = rng.normal(0, 1, size=(10, 2))
    X_val_a = rng.normal(0, 1, size=(10, 2))
    X_val_b = X_val_a + 1e5

    m1 = AgeSexBaseline(C=1.0).fit(X_tr, y_tr)
    _ = m1.predict_logits(X_val_a)
    preds_1 = m1.predict_logits(X_te)

    m2 = AgeSexBaseline(C=1.0).fit(X_tr, y_tr)
    _ = m2.predict_logits(X_val_b)
    preds_2 = m2.predict_logits(X_te)

    assert np.array_equal(preds_1, preds_2)


def test_constant_baseline_matches_train_log_odds():
    y_tr = np.array([1, 1, 1, 0])
    m = ConstantBaseline().fit(np.zeros((4, 2)), y_tr)
    logits = m.predict_logits(np.zeros((5, 2)))
    expected = np.log(0.75 / 0.25)
    assert np.allclose(logits, expected, atol=1e-6)


def test_evaluate_baselines_cv_separable_synthetic(tmp_path: Path):
    records, _, _ = _make_synthetic_cache(tmp_path / "cache", n=80)
    bundle = build_stratified_80_20_splits(records, test_ratio=0.20, n_folds=3, seed=42)
    summary = evaluate_baselines_cv(tmp_path / "cache", bundle, C_age_sex=1.0, seed=42)
    expected_models = {"constant", "age_sex", "biomarkers", "retfound_linear"}
    assert expected_models.issubset(set(summary["model"].unique()))
    assert np.isfinite(summary["val_auroc_mean"]).all()
    assert float(summary.loc[summary["model"] == "biomarkers", "val_auroc_mean"].iloc[0]) > 0.80
    assert float(summary.loc[summary["model"] == "retfound_linear", "val_auroc_mean"].iloc[0]) > 0.80
