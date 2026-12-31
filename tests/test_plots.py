"""Tests for headless matplotlib plotting suite (300 DPI PNGs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rp01.evaluation.calibration import compute_calibration_metrics
from rp01.evaluation.plots import (
    plot_ablation_comparison,
    plot_bootstrap_delta_auroc_forest,
    plot_calibration_reliability_diagram,
    plot_decision_curve_analysis,
    plot_gating_weights_distribution,
    plot_learning_curves,
    plot_phase_a_reliability,
    plot_phase_a_rj_vs_global_qc,
    plot_roc_and_pr_curves,
    plot_stress_test_and_risk_coverage,
    plot_subgroup_sensitivity,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _assert_valid_png(path: Path) -> None:
    assert path.is_file()
    data = path.read_bytes()
    assert len(data) > 1000
    assert data[:8] == PNG_MAGIC


def test_all_seven_plots_produce_valid_pngs(tmp_path: Path):
    rng = np.random.default_rng(42)

    # 1. Phase A reliability scatter
    rel_df = pd.DataFrame(
        {
            "branch": ["vessel"] * 10 + ["av"] * 10 + ["od_oc"] * 10 + ["lesion"] * 10,
            "pred_r_j": rng.uniform(0.2, 0.9, size=40),
            "primary_dice": rng.uniform(0.2, 0.95, size=40),
            "fit_reliability": [True] * 36 + [False] * 4,
        }
    )
    summaries = {
        b: {"oof_spearman": 0.65, "oof_mae": 0.08} for b in ("vessel", "av", "od_oc", "lesion")
    }
    _assert_valid_png(plot_phase_a_reliability(rel_df, summaries, tmp_path / "p1.png"))

    # 2. Learning curves (including 1-epoch edge case)
    hist_df = pd.DataFrame(
        [
            {"model": "m", "seed": s, "fold": f, "epoch": e, "train_loss": 0.7 - 0.1 * e, "val_loss": 0.75 - 0.08 * e, "val_auroc": 0.6 + 0.07 * e, "lr": 1e-3}
            for s in (1, 2) for f in (0, 1) for e in (1, 2, 3)
        ]
    )
    _assert_valid_png(plot_learning_curves(hist_df, tmp_path / "p2.png", model_name="m"))
    _assert_valid_png(plot_learning_curves(hist_df[hist_df["epoch"] == 1], tmp_path / "p2_single.png", model_name="m"))

    # 3. Ablation comparison (includes duplicate model name to confirm best-per-model dedup)
    dev_df = pd.DataFrame(
        {
            "model": ["constant", "age_sex", "concat", "concat", "branch_reliability_gating"],
            "val_auroc_mean": [0.50, 0.72, 0.75, 0.78, 0.84],
            "val_auroc_std": [0.00, 0.02, 0.04, 0.03, 0.02],
        }
    )
    _assert_valid_png(plot_ablation_comparison(dev_df, tmp_path / "p3.png"))

    # 4. ROC & PR curves (including single-class safety check)
    y = rng.integers(0, 2, size=80)
    p_best = np.clip(0.2 + 0.6 * y + rng.normal(0, 0.15, size=80), 1e-4, 1 - 1e-4)
    p_as = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.18, size=80), 1e-4, 1 - 1e-4)
    p_const = np.full(80, 0.5)
    _assert_valid_png(
        plot_roc_and_pr_curves(y, {"AdaptiveFusion": p_best, "Age-Sex": p_as, "Constant": p_const}, tmp_path / "p4.png")
    )
    _assert_valid_png(plot_roc_and_pr_curves(np.ones(10, dtype=int), {"OnlyPos": np.full(10, 0.7)}, tmp_path / "p4_single.png"))

    # 5. Calibration reliability diagram
    cal_b = compute_calibration_metrics(y, p_as, n_bins=10)
    cal_a = compute_calibration_metrics(y, p_best, n_bins=10)
    _assert_valid_png(
        plot_calibration_reliability_diagram(y, p_as, p_best, 1.45, cal_b, cal_a, tmp_path / "p5.png")
    )

    # 6. Stress-test & Risk-Coverage
    stress_df = pd.DataFrame(
        [
            {"stress_type": "synthetic", "condition": "clean", "detail": "none", "auroc": 0.85, "brier": 0.15, "rejection_rate": 0.0},
            {"stress_type": "synthetic", "condition": "branch_drop", "detail": "lesion", "auroc": 0.82, "brier": 0.17, "rejection_rate": 0.0},
            {"stress_type": "synthetic", "condition": "feature_noise", "detail": "sigma=1.0", "auroc": 0.76, "brier": 0.21, "rejection_rate": 0.0},
        ]
    )
    real_low_qc = {"n_low_qc": 16, "low_qc_auroc": 0.79, "n_high_qc": 64, "high_qc_auroc": 0.87}
    rc_df = pd.DataFrame(
        {
            "coverage": [1.0, 0.9, 0.8, 0.7, 0.6, 0.5],
            "rejection_rate": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            "error_rate": [0.22, 0.19, 0.17, 0.14, 0.12, 0.10],
            "auroc": [0.85, 0.87, 0.88, 0.90, 0.91, 0.92],
        }
    )
    _assert_valid_png(plot_stress_test_and_risk_coverage(stress_df, real_low_qc, rc_df, 0.156, tmp_path / "p6.png"))

    # 7. Gating weights distribution
    weights = rng.dirichlet([2.0, 2.0, 2.0], size=(40, 2))
    blur = rng.uniform(10.0, 200.0, size=(40, 2))
    _assert_valid_png(
        plot_gating_weights_distribution(weights, blur, ("global_image", "lesion", "vessel_av"), tmp_path / "p7.png")
    )

    # 8. Phase A r_j vs Global-QC Spearman bar chart
    summaries_q = {
        b: {"oof_spearman": 0.65, "global_qc_oof_spearman": 0.31, "oof_mae": 0.08}
        for b in ("vessel", "av", "od_oc", "lesion")
    }
    _assert_valid_png(plot_phase_a_rj_vs_global_qc(summaries_q, tmp_path / "p8.png"))

    # 9. Paired bootstrap ΔAUROC forest plot
    comps = {
        "vs_constant": {"diff": 0.34, "ci_low": 0.28, "ci_high": 0.40, "p_holm": 0.001},
        "vs_age_sex": {"diff": 0.08, "ci_low": 0.03, "ci_high": 0.13, "p_holm": 0.004},
        "vs_concat": {"diff": 0.04, "ci_low": 0.01, "ci_high": 0.07, "p_holm": 0.021},
        "vs_global_qc_gating": {"diff": 0.03, "ci_low": -0.01, "ci_high": 0.06, "p_holm": 0.095},
    }
    _assert_valid_png(plot_bootstrap_delta_auroc_forest(comps, tmp_path / "p9.png"))

    # 10. TRIPOD+AI subgroup sensitivity chart
    sub_df = pd.DataFrame(
        [
            {"subgroup": "Female", "n": 180, "auroc_rp01": 0.84, "auroc_age_sex": 0.75},
            {"subgroup": "Male", "n": 220, "auroc_rp01": 0.86, "auroc_age_sex": 0.78},
            {"subgroup": "Age < 60", "n": 190, "auroc_rp01": 0.83, "auroc_age_sex": 0.74},
            {"subgroup": "Age >= 60", "n": 210, "auroc_rp01": 0.85, "auroc_age_sex": 0.76},
            {"subgroup": "Low-QC (20%)", "n": 80, "auroc_rp01": 0.79, "auroc_age_sex": 0.72},
            {"subgroup": "High-QC (80%)", "n": 320, "auroc_rp01": 0.87, "auroc_age_sex": 0.78},
        ]
    )
    _assert_valid_png(plot_subgroup_sensitivity(sub_df, tmp_path / "p10.png"))

    # 11. Clinical Decision Curve Analysis (DCA)
    _assert_valid_png(
        plot_decision_curve_analysis(y, {"RP01 Adaptive Fusion": p_best, "Age–Sex": p_as}, tmp_path / "p11.png")
    )
