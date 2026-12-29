"""End-to-end CLI runner for RP01 Phase A (Offline Expert Validation & Reliability Calibration).

Usage:
  python -m rp01.run_phase_a --config configs/phase_a.yaml --output-dir outputs/phase_a --device auto --amp bf16
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from rp01.config import PhaseAConfig
from rp01.data.phase_a_datasets import (
    PhaseASample,
    load_idrid_samples,
    load_les_av_samples,
    load_maples_dr_samples,
    load_reta_samples,
)
from rp01.evaluation.eval_experts import evaluate_branch_on_samples
from rp01.evaluation.plots import plot_phase_a_reliability, plot_phase_a_rj_vs_global_qc
from rp01.experts.wrappers import load_expert
from rp01.reliability.estimator import ReliabilityEstimator
from rp01.reliability.qc import compute_region_qc
from rp01.reliability.stability import compute_transform_stability
from rp01.utils.image import downsample_max_side

CKPT_REL = {
    "vessel": Path("vessels/best_vessel_model.pth"),
    "av": Path("artery_vein/best_av_model.pth"),
    "od_oc": Path("optic_disc_cup/best_od_oc_model.pth"),
    "lesion": Path("lesions/best_patch_lesion_model.pth"),
}


def _resolve_device(arg: str) -> str:
    if arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return arg


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def _eval_view(rgb: np.ndarray, fov: np.ndarray, simulate_cimt_res: int | None) -> tuple[np.ndarray, np.ndarray]:
    if simulate_cimt_res is not None and max(rgb.shape[:2]) > simulate_cimt_res:
        deg_rgb = downsample_max_side(rgb, max_side=simulate_cimt_res)
        deg_fov = cv2.resize(fov.astype(np.uint8), (deg_rgb.shape[1], deg_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        return deg_rgb, deg_fov
    return rgb, fov


def _build_report(
    cfg: PhaseAConfig,
    metrics_by_branch: dict[str, pd.DataFrame],
    summaries: dict[str, dict[str, Any]],
    rel_df: pd.DataFrame,
    device: str,
    amp: str,
    simulate_cimt_res: int | None,
) -> str:
    lines = [
        "# RP01 Phase A Report — Offline Expert Validation & Reliability Calibration",
        "",
        f"- **Timestamp:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Device / AMP:** `{device}` / `{amp}`",
        f"- **QC normalized size:** `{cfg.qc_size}x{cfg.qc_size}` (uses `pred_od_mask` only, never GT `od_mask`)",
        f"- **simulate_cimt_res:** `{simulate_cimt_res}`" if simulate_cimt_res is not None else "- **simulate_cimt_res:** `None` (native resolution)",
        f"- **Perturbations:** `{list(cfg.perturbations)}`",
        "",
        "## 1. Expert Validation Metrics by Branch × Cohort",
        "",
    ]

    for branch, df in metrics_by_branch.items():
        lines.append(f"### Branch: `{branch}`")
        if branch == "vessel":
            rows = []
            for ds, sub in df.groupby("dataset"):
                rows.append([ds, len(sub), f"{sub['dice'].mean():.4f}", f"{sub['iou'].mean():.4f}", f"{sub['sensitivity'].mean():.4f}", f"{sub['specificity'].mean():.4f}"])
            lines.append(_md_table(["Dataset", "n", "Dice", "IoU", "Sens", "Spec"], rows))
        elif branch == "av":
            rows = []
            for ds, sub in df.groupby("dataset"):
                rows.append([ds, len(sub), f"{sub['artery_dice'].mean():.4f}", f"{sub['vein_dice'].mean():.4f}", f"{sub['mean_av_dice'].mean():.4f}", f"{sub['vessel_dice'].mean():.4f}", f"{sub['av_accuracy'].mean():.4f}"])
            lines.append(_md_table(["Dataset", "n", "Artery Dice (pure)", "Vein Dice (pure)", "Mean A/V Dice", "Vessel Dice", "A/V Acc"], rows))
        elif branch == "od_oc":
            rows = []
            for ds, sub in df.groupby("dataset"):
                n_both = int(sub["cup_dice"].notna().sum())
                n_od_only = int(sub["cup_dice"].isna().sum())
                rows.append([
                    ds, len(sub), n_both, n_od_only,
                    f"{sub['od_dice'].mean():.4f}",
                    f"{sub['cup_dice'].mean():.4f}" if n_both else "N/A (OD-only)",
                    f"{sub['primary_dice'].mean():.4f}" if n_both else "excluded from r_j fit",
                ])
            lines.append(_md_table(["Dataset", "n", "n (OD+OC)", "n (OD-only)", "OD Dice", "Cup Dice", "Mean OD/OC (r_j fit)"], rows))
        elif branch == "lesion":
            rows = []
            for ds, sub in df.groupby("dataset"):
                n_empty = int(sub["is_empty_gt"].sum())
                rows.append([
                    ds, len(sub), n_empty,
                    f"{sub['ma_dice'].mean():.4f}" if sub["ma_dice"].notna().any() else "N/A",
                    f"{sub['he_dice'].mean():.4f}" if sub["he_dice"].notna().any() else "N/A",
                    f"{sub['ex_dice'].mean():.4f}" if sub["ex_dice"].notna().any() else "N/A",
                    f"{sub['se_dice'].mean():.4f}" if sub["se_dice"].notna().any() else "N/A",
                    f"{sub['primary_dice'].mean():.4f}" if sub["primary_dice"].notna().any() else "N/A",
                    f"{sub['empty_ch_fp_px'].mean():.1f}",
                ])
            lines.append(_md_table(["Dataset", "n", "n_empty_gt (excluded)", "MA Dice", "HE Dice", "EX Dice", "SE Dice", "Primary Dice (present)", "Empty-ch FP px"], rows))
        lines.append("")

    lines.append("## 2. Reliability Estimator Summary (`r_j` vs Global-QC Baseline)\n")
    srows = []
    for branch, s in summaries.items():
        sub_r = rel_df[rel_df["branch"] == branch]
        rej_rate = float(sub_r["missing_flag"].mean() * 100.0) if "missing_flag" in sub_r.columns and len(sub_r) else 0.0
        srows.append([
            branch, s["n_total"], s["n_fit"], s["n_excluded"], s["n_empty_gt_excluded"],
            s["selected_model"], f"{s['oof_spearman']:.4f}", f"{s['oof_mae']:.4f}" if not np.isnan(s["oof_mae"]) else "N/A",
            f"{s['global_qc_oof_spearman']:.4f}", f"{s['global_qc_oof_mae']:.4f}" if not np.isnan(s["global_qc_oof_mae"]) else "N/A",
            f"{rej_rate:.1f}%",
        ])
    lines.append(_md_table(
        ["Branch", "n_total", "n_fit", "n_excl", "n_empty_gt_excl", "Model", "OOF ρ", "OOF MAE", "Global-QC ρ", "Global-QC MAE", "Reject %"],
        srows,
    ))
    lines.extend([
        "",
        "## 3. Diagnostic Plots",
        "",
        "![Phase A Reliability Scatter](figures/phase_a_reliability_scatter.png)",
        "![Branch Reliability vs Global QC](figures/phase_a_rj_vs_global_qc.png)",
    ])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RP01 Phase A offline expert validation & reliability calibration")
    parser.add_argument("--config", type=str, default="configs/phase_a.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--amp", type=str, default=None, choices=["none", "bf16"])
    parser.add_argument("--branches", nargs="+", default=None, choices=["vessel", "av", "od_oc", "lesion"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--simulate-cimt-res", type=int, default=None)
    parser.add_argument("--lesion-stride", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = PhaseAConfig.from_yaml(args.config)
    out_dir = Path(args.output_dir) if args.output_dir else cfg.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device if args.device is not None else cfg.device)
    amp = args.amp if args.amp is not None else cfg.amp
    branches = list(args.branches) if args.branches is not None else list(cfg.branches)
    simulate_cimt_res = args.simulate_cimt_res if args.simulate_cimt_res is not None else cfg.simulate_cimt_res
    use_amp = amp == "bf16" and device == "cuda"
    lesion_stride = args.lesion_stride if args.lesion_stride is not None else cfg.lesion_stride

    data_root = cfg.data_root
    ckpt_root = cfg.checkpoints_dir

    # Load needed cohorts once (strictly leakage-free)
    need_maples = any(b in branches for b in ("vessel", "od_oc", "lesion"))
    need_lesav = any(b in branches for b in ("vessel", "av"))
    need_reta = "vessel" in branches
    need_idrid_od = "od_oc" in branches
    need_idrid_les = "lesion" in branches

    maples = (
        load_maples_dr_samples(
            data_root / "MAPLES-DR_dataset" / "AdditionalData",
            data_root / "MESSIDOR",
            split="all",
            limit=args.limit,
        )
        if need_maples else []
    )
    lesav = load_les_av_samples(data_root / "LES-AV", limit=args.limit) if need_lesav else []
    reta = load_reta_samples(data_root / "RETA", limit=args.limit) if need_reta else []
    idrid_od = load_idrid_samples(data_root / "idrid", split="all", task="od", limit=args.limit) if need_idrid_od else []
    idrid_les = load_idrid_samples(data_root / "idrid", split="test", task="lesion", limit=args.limit) if need_idrid_les else []

    cohorts_for_branch: dict[str, list[PhaseASample]] = {
        "vessel": reta + maples + lesav,
        "av": lesav,
        "od_oc": maples + idrid_od,
        "lesion": maples + idrid_les,
    }

    # Constraint 2: always obtain pred_od_mask from od_oc expert (never GT) for qc_od_blur
    od_oc_expert = load_expert(
        "od_oc",
        ckpt_root / CKPT_REL["od_oc"],
        device=device,
        use_amp=use_amp,
        image_size=cfg.expert_image_size,
        threshold=cfg.od_oc_threshold,
    )
    qc_cache: dict[tuple[str, str], dict[str, float]] = {}

    def _get_qc(sample: PhaseASample) -> dict[str, float]:
        key = (sample.dataset, sample.image_id)
        if key not in qc_cache:
            assert sample.rgb is not None and sample.fov_mask is not None
            eval_rgb, eval_fov = _eval_view(sample.rgb, sample.fov_mask, simulate_cimt_res)
            pred_od = od_oc_expert.predict(eval_rgb, fov_mask=eval_fov).pred_mask[0]
            qc_cache[key] = compute_region_qc(eval_rgb, eval_fov, od_mask=pred_od, qc_size=cfg.qc_size)
        return qc_cache[key]

    metrics_by_branch: dict[str, pd.DataFrame] = {}
    rel_rows: list[dict[str, Any]] = []

    for branch in branches:
        samples = cohorts_for_branch[branch]
        if not samples:
            continue
        if branch == "od_oc":
            expert = od_oc_expert
        elif branch == "vessel":
            expert = load_expert("vessel", ckpt_root / CKPT_REL[branch], device=device, use_amp=use_amp, image_size=cfg.expert_image_size, threshold=cfg.vessel_threshold)
        elif branch == "av":
            expert = load_expert("av", ckpt_root / CKPT_REL[branch], device=device, use_amp=use_amp, image_size=cfg.expert_image_size)
        else:
            expert = load_expert(
                "lesion",
                ckpt_root / CKPT_REL[branch],
                device=device,
                use_amp=use_amp,
                base_size=cfg.lesion_base_size,
                patch_size=cfg.lesion_patch_size,
                stride=lesion_stride,
                batch_size=cfg.lesion_batch_size,
                threshold=cfg.lesion_thresholds,
            )

        print(f"[phase_a] Starting branch={branch} ({len(samples)} images) on {device}/{amp}", flush=True)
        df_m = evaluate_branch_on_samples(branch, expert, samples, simulate_cimt_res=simulate_cimt_res)
        df_m.to_csv(out_dir / f"metrics_{branch}.csv", index=False)
        metrics_by_branch[branch] = df_m

        for idx, s in tqdm(enumerate(samples), total=len(samples), desc=f"Phase A [{branch}]", unit="img"):
            assert s.rgb is not None and s.fov_mask is not None
            eval_rgb, eval_fov = _eval_view(s.rgb, s.fov_mask, simulate_cimt_res)
            qc = _get_qc(s)
            stab = compute_transform_stability(branch, expert, eval_rgb, eval_fov, perturbations=cfg.perturbations)
            m_row = df_m.iloc[idx]
            rel_rows.append({
                "branch": branch,
                "dataset": s.dataset,
                "split": s.split,
                "image_id": s.image_id,
                "primary_dice": m_row["primary_dice"],
                "fit_reliability": bool(m_row["fit_reliability"]),
                "is_empty_gt": bool(m_row["is_empty_gt"]),
                **qc,
                **stab,
            })
        print(f"[phase_a] Finished branch={branch} ({len(samples)} images)", flush=True)

    rel_df = pd.DataFrame(rel_rows)
    est = ReliabilityEstimator(
        qc_blur_reject=cfg.qc_blur_reject,
        qc_fov_min=cfg.qc_fov_min,
        r_min=cfg.r_min,
        min_samples_gbr=cfg.reliability_min_samples_gbr,
        ridge_alpha=cfg.reliability_ridge_alpha,
        gbr_n_estimators=cfg.reliability_gbr_n_estimators,
        gbr_max_depth=cfg.reliability_gbr_max_depth,
        gbr_learning_rate=cfg.reliability_gbr_learning_rate,
        random_state=cfg.seed,
    )
    summaries = est.fit(rel_df, cv_splits=cfg.reliability_cv_splits)

    # Record predicted r_j & missing_flag for inspection (never saved as input features)
    r_vals = np.full(len(rel_df), np.nan, dtype=np.float64)
    m_vals = np.zeros(len(rel_df), dtype=bool)
    for b in summaries:
        mask = (rel_df["branch"] == b).to_numpy()
        rb, mb = est.predict(rel_df.loc[mask], branch=b)
        r_vals[mask] = rb
        m_vals[mask] = mb
    rel_df["pred_r_j"] = r_vals
    rel_df["missing_flag"] = m_vals

    rel_df.to_csv(out_dir / "reliability_features.csv", index=False)
    est.save(out_dir / "reliability_calibrator.joblib")
    plot_phase_a_reliability(rel_df, summaries, out_dir / "figures" / "phase_a_reliability_scatter.png")
    plot_phase_a_rj_vs_global_qc(summaries, out_dir / "figures" / "phase_a_rj_vs_global_qc.png")

    report = _build_report(cfg, metrics_by_branch, summaries, rel_df, device, amp, simulate_cimt_res)
    (out_dir / "PHASE_A_REPORT.md").write_text(report, encoding="utf-8")
    print(f"[phase_a] Report and figures written to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
