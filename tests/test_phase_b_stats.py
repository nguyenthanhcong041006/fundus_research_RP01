"""Tests for Val-only Temperature Scaling, 2,000x paired patient-level bootstrap, and Holm correction (Task B8)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from rp01.evaluation.bootstrap_stats import holm_bonferroni, paired_bootstrap_metric
from rp01.evaluation.calibration import TemperatureScaler, compute_calibration_metrics


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def test_temperature_scaler_reduces_overconfident_nll_and_brier():
    rng = np.random.default_rng(123)
    n = 600
    true_logits = rng.normal(0.0, 1.2, size=n)
    y = rng.binomial(1, _sigmoid(true_logits))
    overconf_logits = true_logits * 2.5

    probs_before = _sigmoid(overconf_logits)
    nll_before = log_loss(y, probs_before)
    brier_before = brier_score_loss(y, probs_before)

    scaler = TemperatureScaler()
    T = scaler.fit(overconf_logits, y)
    probs_after = scaler.transform(overconf_logits)
    nll_after = log_loss(y, probs_after)
    brier_after = brier_score_loss(y, probs_after)

    assert T > 1.5
    assert nll_after < nll_before
    assert brier_after < brier_before


def test_calibration_metrics_keys_and_bounds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    probs = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, size=200), 1e-4, 1 - 1e-4)
    m = compute_calibration_metrics(y, probs, n_bins=10)
    assert 0.0 <= m["brier"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0
    assert np.isfinite(m["cal_intercept"])
    assert np.isfinite(m["cal_slope"])
    assert len(m["reliability_bins"]) == 10


def test_paired_bootstrap_determinism_and_ci():
    rng = np.random.default_rng(7)
    n = 200
    y = rng.integers(0, 2, size=n)
    scores_a = y + rng.normal(0, 0.4, size=n)
    scores_b = y + rng.normal(0, 1.0, size=n)
    pids = [f"P{i:03d}" for i in range(n)]

    r1 = paired_bootstrap_metric(y, scores_a, scores_b, pids, roc_auc_score, n_boot=500, ci=0.95, seed=42)
    r2 = paired_bootstrap_metric(y, scores_a, scores_b, pids, roc_auc_score, n_boot=500, ci=0.95, seed=42)
    assert r1 == r2
    assert r1["diff"] > 0.0
    assert r1["ci_low"] < r1["diff"] < r1["ci_high"]
    assert 0.0 <= r1["p_value"] <= 1.0


def test_holm_bonferroni_exact_values():
    adj = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04})
    assert adj["a"] == pytest.approx(0.03, abs=1e-9)
    assert adj["b"] == pytest.approx(0.04, abs=1e-9)
    assert adj["c"] == pytest.approx(0.04, abs=1e-9)
