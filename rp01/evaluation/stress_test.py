"""Synthetic corruption stress-tests, real low-QC subgroup, and Risk-Coverage curves."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score

from rp01.train_phase_b import apply_scalers

BRANCH_ORDER = ("global_image", "lesion", "vessel_av")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5


def run_synthetic_stress_test(
    model: torch.nn.Module,
    scalers: dict[str, tuple[np.ndarray, np.ndarray]],
    cache_arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    test_idx: list[int],
    branch_drops: Sequence[str] = ("lesion", "vessel_av", "global_image"),
    noise_scales: Sequence[float] = (0.0, 0.5, 1.0),
    device: str = "cpu",
    demo_dim: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    dev = torch.device(device)
    rng = np.random.default_rng(seed)
    model.eval()
    rows: list[dict] = []

    base_tensors = apply_scalers(cache_arrays, meta_df, test_idx, scalers, dev)
    bf0, r0, m0, q0, d0, y0 = base_tensors
    y_np = y0.cpu().numpy().astype(int)

    def _eval(bf, r, m, q, condition: str, detail: str) -> None:
        with torch.no_grad():
            out = model(bf, r, m, q, demographics=d0 if demo_dim > 0 else None)
            probs = _sigmoid(out.logits.cpu().numpy().astype(np.float64))
            rej = out.patient_rejected.cpu().numpy().astype(bool)
        keep = ~rej
        rows.append(
            {
                "stress_type": "synthetic",
                "condition": condition,
                "detail": detail,
                "n_total": int(len(y_np)),
                "n_rejected": int(rej.sum()),
                "rejection_rate": float(rej.mean()),
                "auroc": _safe_auc(y_np[keep], probs[keep]) if keep.sum() > 1 else 0.5,
                "brier": float(brier_score_loss(y_np[keep], probs[keep])) if keep.sum() > 0 else float("nan"),
            }
        )

    _eval(bf0, r0, m0, q0, "clean", "none")

    for bname in branch_drops:
        if bname not in BRANCH_ORDER:
            continue
        bidx = BRANCH_ORDER.index(bname)
        m_drop = m0.clone()
        m_drop[:, :, bidx] = True
        _eval(bf0, r0, m_drop, q0, "branch_drop", bname)

    for sigma in noise_scales:
        if sigma <= 0.0:
            continue
        bf_n = {k: v + torch.from_numpy(rng.normal(0.0, sigma, size=v.shape).astype(np.float32)).to(dev) for k, v in bf0.items()}
        r_n = (r0 - 0.3 * sigma).clamp(0.0, 1.0)
        _eval(bf_n, r_n, m0, q0, "feature_noise", f"sigma={sigma}")

    return pd.DataFrame(rows)


def evaluate_real_low_quality_subgroup(
    y_true: np.ndarray,
    probs: np.ndarray,
    qc_global_blur: np.ndarray,
    blur_quantile: float = 0.20,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    blur = np.asarray(qc_global_blur, dtype=np.float64)
    if blur.ndim == 2:
        blur = blur.min(axis=1)
    thresh = float(np.quantile(blur, blur_quantile))
    low_mask = blur <= thresh
    high_mask = ~low_mask
    return {
        "stress_type": "real_low_qc",
        "condition": f"bottom_{int(round(blur_quantile * 100))}pct_blur",
        "blur_threshold": thresh,
        "n_low_qc": int(low_mask.sum()),
        "low_qc_auroc": _safe_auc(y[low_mask], p[low_mask]) if low_mask.sum() > 1 else 0.5,
        "low_qc_brier": float(brier_score_loss(y[low_mask], p[low_mask])) if low_mask.sum() > 0 else float("nan"),
        "n_high_qc": int(high_mask.sum()),
        "high_qc_auroc": _safe_auc(y[high_mask], p[high_mask]) if high_mask.sum() > 1 else 0.5,
        "high_qc_brier": float(brier_score_loss(y[high_mask], p[high_mask])) if high_mask.sum() > 0 else float("nan"),
    }


def compute_risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    reliability_score: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> tuple[pd.DataFrame, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probs, dtype=np.float64)
    rel = np.asarray(reliability_score, dtype=np.float64)
    order = np.argsort(-rel)
    y_ord = y[order]
    p_ord = p[order]
    err_ord = ((p_ord >= 0.5).astype(int) != y_ord).astype(np.float64)
    n = max(1, len(y))

    rows: list[dict] = []
    cov_vals, risk_vals = [], []
    for cov in sorted(coverages, reverse=True):
        k = max(1, int(round(cov * n)))
        risk = float(err_ord[:k].mean())
        auc = _safe_auc(y_ord[:k], p_ord[:k]) if k > 1 else 0.5
        rows.append(
            {
                "coverage": float(cov),
                "rejection_rate": float(1.0 - cov),
                "n_retained": k,
                "error_rate": risk,
                "auroc": auc,
            }
        )
        cov_vals.append(float(cov))
        risk_vals.append(risk)

    # Sort ascending by coverage for trapezoidal AURC integration.
    asc = np.argsort(cov_vals)
    c_arr = np.asarray(cov_vals)[asc]
    r_arr = np.asarray(risk_vals)[asc]
    aurc = float(np.trapezoid(r_arr, c_arr) / max(1e-6, c_arr[-1] - c_arr[0])) if len(c_arr) > 1 else float(r_arr[0])
    return pd.DataFrame(rows), aurc
