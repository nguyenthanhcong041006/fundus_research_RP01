"""Val-only Temperature Scaling and calibration diagnostics (Brier, ECE, slope/intercept)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class TemperatureScaler:
    """Single-parameter Temperature Scaling fit strictly on Validation logits."""

    def __init__(self):
        self.temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        logits = np.asarray(val_logits, dtype=np.float64)
        labels = np.asarray(val_labels, dtype=np.float64)
        if len(logits) == 0 or len(np.unique(labels)) < 2:
            self.temperature = 1.0
            return self.temperature

        def _nll(log_t_arr: np.ndarray) -> float:
            t = float(np.exp(log_t_arr[0]))
            probs = np.clip(_sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
            return float(log_loss(labels, probs, labels=[0, 1]))

        res = minimize(_nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-4.0, 4.0)])
        self.temperature = float(np.exp(res.x[0]))
        return self.temperature

    def transform(self, logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        return _sigmoid(arr / self.temperature)


def compute_calibration_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y, p))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict] = []
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mean_p = float(p[mask].mean())
            mean_y = float(y[mask].mean())
            ece += (cnt / n) * abs(mean_y - mean_p)
        else:
            mean_p = float(0.5 * (lo + hi))
            mean_y = np.nan
        bins.append({"bin_low": lo, "bin_high": hi, "count": cnt, "mean_pred": mean_p, "mean_obs": mean_y})

    if len(np.unique(y)) > 1:
        logits_p = np.log(p / (1.0 - p)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logits_p, y)
        cal_slope = float(lr.coef_[0, 0])
        cal_intercept = float(lr.intercept_[0])
    else:
        cal_slope = float("nan")
        cal_intercept = float("nan")

    return {
        "brier": brier,
        "ece": float(ece),
        "cal_intercept": cal_intercept,
        "cal_slope": cal_slope,
        "reliability_bins": bins,
    }
