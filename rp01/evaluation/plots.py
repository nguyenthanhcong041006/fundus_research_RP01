"""Headless publication/Colab plotting suite for RP01 Phase A & Phase B (300 DPI PNG)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def _save(fig: plt.Figure, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_phase_a_reliability(
    rel_df: pd.DataFrame,
    summaries: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    branches = [b for b in ("vessel", "av", "od_oc", "lesion") if b in rel_df["branch"].unique()]
    if not branches:
        branches = list(rel_df["branch"].unique())
    n = max(1, len(branches))
    ncols = 2 if n > 1 else 1
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4.5 * nrows), squeeze=False)
    for idx, b in enumerate(branches):
        ax = axes[idx // ncols][idx % ncols]
        sub = rel_df[rel_df["branch"] == b].dropna(subset=["pred_r_j", "primary_dice"])
        fit_mask = sub["fit_reliability"].astype(bool) if "fit_reliability" in sub.columns else np.ones(len(sub), dtype=bool)
        if (~fit_mask).any():
            ax.scatter(sub.loc[~fit_mask, "pred_r_j"], sub.loc[~fit_mask, "primary_dice"], c="#94a3b8", alpha=0.6, s=24, label="Excluded")
        if fit_mask.any():
            ax.scatter(sub.loc[fit_mask, "pred_r_j"], sub.loc[fit_mask, "primary_dice"], c="#2563eb", alpha=0.75, s=28, label="Fit r_j")
        ax.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1.0)
        s = summaries.get(b, {})
        rho = s.get("oof_spearman", float("nan"))
        mae = s.get("oof_mae", float("nan"))
        mae_txt = f"{mae:.3f}" if np.isfinite(mae) else "N/A"
        ax.set_title(f"{b} (OOF ρ={rho:.3f}, MAE={mae_txt})")
        ax.set_xlabel("Predicted reliability r_j")
        ax.set_ylabel("Observed primary Dice")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)
    for idx in range(len(branches), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    fig.suptitle("Phase A: Predicted Reliability r_j vs Observed Expert Dice", y=1.02, fontsize=12)
    return _save(fig, out_path)


def plot_learning_curves(
    history_df: pd.DataFrame,
    out_path: str | Path,
    model_name: str | None = None,
) -> Path:
    df = history_df.copy()
    if model_name is not None and "model" in df.columns:
        sub = df[df["model"] == model_name]
        if not sub.empty:
            df = sub
    agg = df.groupby("epoch", as_index=False).agg(
        tr_mean=("train_loss", "mean"),
        tr_std=("train_loss", "std"),
        va_mean=("val_loss", "mean"),
        va_std=("val_loss", "std"),
        auc_mean=("val_auroc", "mean"),
        auc_std=("val_auroc", "std"),
    )
    for col in ("tr_std", "va_std", "auc_std"):
        agg[col] = agg[col].fillna(0.0)
    ep = agg["epoch"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(ep, agg["tr_mean"], label="Train Loss", color="#2563eb", marker="o", markersize=3)
    ax1.fill_between(ep, agg["tr_mean"] - agg["tr_std"], agg["tr_mean"] + agg["tr_std"], color="#2563eb", alpha=0.15)
    ax1.plot(ep, agg["va_mean"], label="Val Loss", color="#dc2626", marker="o", markersize=3)
    ax1.fill_between(ep, agg["va_mean"] - agg["va_std"], agg["va_mean"] + agg["va_std"], color="#dc2626", alpha=0.15)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.set_title("Train & Validation Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(ep, agg["auc_mean"], label="Val AUROC", color="#059669", marker="o", markersize=3)
    ax2.fill_between(ep, agg["auc_mean"] - agg["auc_std"], agg["auc_mean"] + agg["auc_std"], color="#059669", alpha=0.15)
    best_idx = int(np.argmax(agg["auc_mean"].to_numpy()))
    best_ep = float(ep[best_idx])
    best_auc = float(agg["auc_mean"].iloc[best_idx])
    ax2.axvline(best_ep, linestyle="--", color="#475569", linewidth=1.0, label=f"Best ep {int(best_ep)} ({best_auc:.3f})")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("AUROC")
    ax2.set_title("Validation AUROC")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(alpha=0.25)
    ax2.legend()

    title = f"Learning Curves — {model_name}" if model_name else "Learning Curves"
    fig.suptitle(title, y=1.02, fontsize=12)
    return _save(fig, out_path)


def plot_ablation_comparison(dev_summary_df: pd.DataFrame, out_path: str | Path) -> Path:
    df = (
        dev_summary_df.sort_values("val_auroc_mean", ascending=False)
        .drop_duplicates(subset=["model"], keep="first")
        .sort_values("val_auroc_mean", ascending=True)
        .copy()
    )
    labels = df["model"].astype(str).tolist()
    means = df["val_auroc_mean"].to_numpy(dtype=np.float64)
    stds = df["val_auroc_std"].fillna(0.0).to_numpy(dtype=np.float64)
    colors = ["#2563eb" if "branch_reliability" in m else "#64748b" for m in labels]

    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.52 * len(labels) + 1.5)))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, means, xerr=stds, color=colors, alpha=0.88, capsize=3)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(min(1.02, m + s + 0.01), i, f"{m:.3f} ± {s:.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Dev CV Val AUROC (mean ± std)")
    ax.set_title("Phase B Baselines & Fusion Ablation Comparison")
    ax.grid(axis="x", alpha=0.25)
    return _save(fig, out_path)


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: str | Path,
) -> Path:
    y = np.asarray(y_true, dtype=int)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    has_both = len(np.unique(y)) > 1
    for name, probs in model_probs.items():
        p = np.asarray(probs, dtype=np.float64)
        if has_both:
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            ax1.plot(fpr, tpr, label=f"{name} (AUROC={auc:.3f})")
            prec, rec, _ = precision_recall_curve(y, p)
            ap = average_precision_score(y, p)
            ax2.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
        else:
            ax1.plot([0, 1], [0, 1], label=f"{name} (single class)")
            ax2.plot([0, 1], [1, 1], label=f"{name} (single class)")
    ax1.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.0)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("ROC Curves (Locked Test)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Precision–Recall Curves (Locked Test)")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=8)
    return _save(fig, out_path)


def plot_calibration_reliability_diagram(
    y_true: np.ndarray,
    probs_before: np.ndarray,
    probs_after: np.ndarray,
    temperature: float,
    cal_before: dict[str, Any],
    cal_after: dict[str, Any],
    out_path: str | Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="#64748b", linewidth=1.0, label="Perfect calibration")

    for label, cal, color in (
        (f"Uncalibrated (Brier={cal_before['brier']:.3f}, ECE={cal_before['ece']:.3f})", cal_before, "#dc2626"),
        (f"Temp-Scaled T={temperature:.2f} (Brier={cal_after['brier']:.3f}, ECE={cal_after['ece']:.3f})", cal_after, "#2563eb"),
    ):
        bins = [b for b in cal["reliability_bins"] if b["count"] > 0 and np.isfinite(b["mean_obs"])]
        if bins:
            ax.plot(
                [b["mean_pred"] for b in bins],
                [b["mean_obs"] for b in bins],
                marker="o",
                color=color,
                label=label,
            )

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(f"Calibration Reliability Diagram (Slope={cal_after['cal_slope']:.2f})")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    return _save(fig, out_path)


def plot_stress_test_and_risk_coverage(
    stress_df: pd.DataFrame,
    real_low_qc: dict[str, Any],
    rc_df: pd.DataFrame,
    aurc: float | None,
    out_path: str | Path,
) -> Path:
    has_multi_model = ("model" in stress_df.columns) and (stress_df["model"].nunique() > 1)
    if has_multi_model:
        labels = [
            f"[syn|{r['model']}] {r['condition']}:{r['detail']}"
            for r in stress_df.to_dict(orient="records")
        ]
        colors = [
            "#2563eb" if "branch_reliability_gating" in str(r["model"]) else "#64748b"
            for r in stress_df.to_dict(orient="records")
        ]
    else:
        labels = [f"[syn] {r['condition']}:{r['detail']}" for r in stress_df.to_dict(orient="records")]
        colors = ["#3b82f6"] * len(labels)
    vals = [float(r["auroc"]) for r in stress_df.to_dict(orient="records")]
    labels.extend([f"[real] low_qc (n={real_low_qc['n_low_qc']})", f"[real] high_qc (n={real_low_qc['n_high_qc']})"])
    vals.extend([float(real_low_qc["low_qc_auroc"]), float(real_low_qc["high_qc_auroc"])])
    colors.extend(["#dc2626", "#059669"])

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(12.6, max(4.6, 0.34 * len(labels) + 1.5)) if has_multi_model else (12.0, 4.6),
    )

    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, vals, color=colors, alpha=0.88)
    for i, v in enumerate(vals):
        ax1.text(min(1.02, v + 0.01), i, f"{v:.3f}", va="center", fontsize=8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlim(0.0, 1.12)
    ax1.set_xlabel("AUROC")
    ax1.set_title("Synthetic Stress-Test vs Real Low-QC Subgroup")
    ax1.grid(axis="x", alpha=0.25)

    ax2.plot(rc_df["coverage"], rc_df["error_rate"], marker="o", color="#2563eb", label="Error rate")
    ax2.set_xlabel("Coverage (retained fraction)")
    ax2.set_ylabel("Error rate (Risk)")
    aurc_txt = f"{aurc:.4f}" if aurc is not None and np.isfinite(aurc) else "N/A"
    ax2.set_title(f"Risk–Coverage Curve (AURC={aurc_txt})")
    ax2.set_xlim(min(rc_df["coverage"]) - 0.03, 1.03)
    ax2.set_ylim(-0.02, max(0.3, float(rc_df["error_rate"].max()) + 0.08))
    ax2.grid(alpha=0.25)
    ax2.legend()
    return _save(fig, out_path)


def plot_gating_weights_distribution(
    weights: np.ndarray,
    blur: np.ndarray,
    branch_names: tuple[str, ...],
    out_path: str | Path,
    blur_quantile: float = 0.20,
    model_name: str | None = None,
) -> Path:
    w_flat = np.asarray(weights, dtype=np.float64).reshape(-1, len(branch_names))
    b_flat = np.asarray(blur, dtype=np.float64).reshape(-1)
    thresh = float(np.quantile(b_flat, blur_quantile))
    low_m = b_flat <= thresh
    high_m = ~low_m

    mean_low = w_flat[low_m].mean(axis=0) if low_m.any() else np.zeros(len(branch_names))
    mean_high = w_flat[high_m].mean(axis=0) if high_m.any() else np.zeros(len(branch_names))

    x = np.arange(len(branch_names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - width / 2, mean_high, width, label=f"High-QC (n={int(high_m.sum())} eyes)", color="#059669", alpha=0.88)
    ax.bar(x + width / 2, mean_low, width, label=f"Low-QC bottom {int(round(blur_quantile * 100))}% (n={int(low_m.sum())} eyes)", color="#dc2626", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(branch_names)
    ax.set_ylabel("Mean gating weight w_j")
    ax.set_ylim(0.0, 1.0)
    title = (
        f"Adaptive Fusion Gating Weights ({model_name}): High-QC vs Low-QC Eyes"
        if model_name
        else "Adaptive Fusion Gating Weights: High-QC vs Low-QC Eyes"
    )
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    return _save(fig, out_path)


def plot_phase_a_rj_vs_global_qc(
    summaries: dict[str, dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Compare branch-specific r_j OOF Spearman rho vs Global-QC baseline."""
    branches = [b for b in ("vessel", "av", "od_oc", "lesion") if b in summaries]
    if not branches:
        branches = list(summaries.keys())
    rj_vals = [float(summaries[b].get("oof_spearman", 0.0)) for b in branches]
    gq_vals = [float(summaries[b].get("global_qc_oof_spearman", 0.0)) for b in branches]

    x = np.arange(len(branches))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b1 = ax.bar(x - width / 2, gq_vals, width, label="Global-QC baseline (OOF ρ)", color="#94a3b8", alpha=0.9)
    b2 = ax.bar(x + width / 2, rj_vals, width, label="Branch-specific r_j (OOF ρ)", color="#2563eb", alpha=0.9)
    for bars in (b1, b2):
        for bar in bars:
            h = float(bar.get_height())
            ax.text(bar.get_x() + bar.get_width() / 2, h + (0.02 if h >= 0 else -0.05), f"{h:.3f}", ha="center", fontsize=8)
    ax.axhline(0.0, color="#475569", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(branches)
    ax.set_ylabel("OOF Spearman ρ (higher is better)")
    lo = min(-0.1, min(rj_vals + gq_vals, default=0.0) - 0.12)
    hi = max(1.0, max(rj_vals + gq_vals, default=0.5) + 0.14)
    ax.set_ylim(lo, hi)
    ax.set_title("Phase A Proof: Branch-Specific Reliability r_j vs Global-QC Baseline")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    return _save(fig, out_path)


def plot_bootstrap_delta_auroc_forest(
    comparisons: dict[str, dict[str, float]],
    out_path: str | Path,
) -> Path:
    """Forest plot of paired patient-level bootstrap ΔAUROC with 95% CI and p_Holm."""
    names = list(comparisons.keys())
    diffs = [float(comparisons[k]["diff"]) for k in names]
    ci_lo = [float(comparisons[k]["ci_low"]) for k in names]
    ci_hi = [float(comparisons[k]["ci_high"]) for k in names]
    p_vals = [float(comparisons[k].get("p_holm", comparisons[k].get("p_value", 1.0))) for k in names]

    fig, ax = plt.subplots(figsize=(8.8, max(3.2, 0.65 * len(names) + 1.5)))
    y_pos = np.arange(len(names))
    xerr_lo = [max(0.0, d - lo) for d, lo in zip(diffs, ci_lo)]
    xerr_hi = [max(0.0, hi - d) for d, hi in zip(diffs, ci_hi)]
    colors = ["#059669" if lo > 0.0 else "#2563eb" for lo in ci_lo]

    ax.axvline(0.0, linestyle="--", color="#dc2626", linewidth=1.1, label="Null (ΔAUROC = 0)")
    for i, (d, lo, hi, p, col) in enumerate(zip(diffs, ci_lo, ci_hi, p_vals, colors)):
        ax.errorbar(d, i, xerr=[[xerr_lo[i]], [xerr_hi[i]]], fmt="o", color=col, capsize=4, markersize=6)
        ax.text(
            hi + 0.008, i,
            f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}], p_Holm={p:.3f}",
            va="center", fontsize=8,
        )
    min_x = min([-0.05] + ci_lo) - 0.03
    max_x = max([0.10] + ci_hi) + 0.24
    ax.set_xlim(min_x, max_x)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Bootstrap ΔAUROC (RP01 Best − Comparator, 95% CI)")
    ax.set_title("Statistical Superiority Forest Plot (Holm–Bonferroni Adjusted)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, out_path)


def plot_subgroup_sensitivity(
    subgroup_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """TRIPOD+AI subgroup fairness/sensitivity AUROC: RP01 vs Age-Sex."""
    df = subgroup_df.copy()
    labels = [f"{r['subgroup']} (n={int(r['n'])})" for r in df.to_dict(orient="records")]
    rp_vals = df["auroc_rp01"].to_numpy(dtype=np.float64)
    as_vals = df["auroc_age_sex"].to_numpy(dtype=np.float64)

    y_pos = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.6, max(3.8, 0.55 * len(labels) + 1.5)))
    ax.barh(y_pos - h / 2, rp_vals, h, label="RP01 Best Model", color="#2563eb", alpha=0.9)
    ax.barh(y_pos + h / 2, as_vals, h, label="Age–Sex Baseline", color="#94a3b8", alpha=0.9)
    for i, (rv, av) in enumerate(zip(rp_vals, as_vals)):
        ax.text(min(1.02, rv + 0.01), i - h / 2, f"{rv:.3f}", va="center", fontsize=8)
        ax.text(min(1.02, av + 0.01), i + h / 2, f"{av:.3f}", va="center", fontsize=8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.12)
    ax.set_xlabel("Locked Test AUROC")
    ax.set_title("TRIPOD+AI Subgroup Sensitivity Analysis (Sex, Age, Image Quality)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, out_path)


def plot_decision_curve_analysis(
    y_true: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: str | Path,
    thresholds: np.ndarray | None = None,
) -> Path:
    """Clinical Decision Curve Analysis (Net Benefit vs threshold probability)."""
    y = np.asarray(y_true, dtype=int)
    n = max(1, len(y))
    prev = float(y.mean())
    pts = thresholds if thresholds is not None else np.linspace(0.05, 0.90, 86)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    treat_all = prev - (1.0 - prev) * (pts / (1.0 - pts))
    ax.plot(pts, np.zeros_like(pts), "--", color="#64748b", linewidth=1.0, label="Treat None")
    ax.plot(pts, treat_all, ":", color="#94a3b8", linewidth=1.3, label="Treat All")

    for name, probs in model_probs.items():
        p = np.asarray(probs, dtype=np.float64)
        nb = []
        for pt in pts:
            pred = (p >= pt).astype(int)
            tp = float(((pred == 1) & (y == 1)).sum())
            fp = float(((pred == 1) & (y == 0)).sum())
            nb.append((tp / n) - (fp / n) * (pt / (1.0 - pt)))
        ax.plot(pts, nb, linewidth=1.8, label=name)

    ax.set_ylim(-0.08, max(0.2, prev + 0.08))
    ax.set_xlim(float(pts.min()), float(pts.max()))
    ax.set_xlabel("Threshold probability p_t")
    ax.set_ylabel("Net Benefit")
    ax.set_title("Clinical Decision Curve Analysis (Locked Test)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, out_path)
