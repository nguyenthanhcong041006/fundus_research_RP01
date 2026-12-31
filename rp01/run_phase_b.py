"""RP01 Phase B CLI runner with strict one-shot locked Test guard.

Usage:
  python -m rp01.run_phase_b --config configs/phase_b.yaml --stage {splits,extract,dev,test,all}
    [--retfound-ckpt PATH] [--mock-retfound] [--mock-experts] [--limit N]
    [--unlock-test] [--force-rerun-test]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import load_cimt_records
from rp01.data.splits import (
    PatientSplitBundle,
    build_official_group_splits,
    build_stratified_80_20_splits,
    load_splits,
    save_splits,
)
from rp01.evaluation.bootstrap_stats import holm_bonferroni, paired_bootstrap_metric
from rp01.evaluation.calibration import TemperatureScaler, compute_calibration_metrics
from rp01.evaluation.plots import (
    plot_bootstrap_delta_auroc_forest,
    plot_calibration_reliability_diagram,
    plot_decision_curve_analysis,
    plot_gating_weights_distribution,
    plot_roc_and_pr_curves,
    plot_stress_test_and_risk_coverage,
    plot_subgroup_sensitivity,
)
from rp01.evaluation.stress_test import (
    compute_risk_coverage_curve,
    evaluate_real_low_quality_subgroup,
    run_synthetic_stress_test,
)
from rp01.experts.wrappers import load_expert
from rp01.features.extract_cimt import extract_cimt_feature_cache
from rp01.features.retfound import RETFoundEncoder
from rp01.models.adaptive_fusion import AdaptiveFusionNet
from rp01.models.baselines import AgeSexBaseline, ConstantBaseline
from rp01.reliability.estimator import ReliabilityEstimator
from rp01.train_phase_b import DEFAULT_DEV_GRID, apply_scalers, load_feature_cache, run_dev_experiments


def _resolve_device(req: str) -> str:
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return req


def _build_mock_experts_and_calibrator():
    class _MockExpert:
        def __init__(self, branch: str):
            self.branch = branch

        def predict(self, rgb: np.ndarray, fov_mask: np.ndarray | None = None):
            h, w = rgb.shape[:2]
            if self.branch == "lesion":
                m = np.zeros((4, h, w), dtype=np.uint8)
            elif self.branch == "od_oc":
                m = np.zeros((2, h, w), dtype=np.uint8)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
            return SimpleNamespace(pred_mask=m)

    class _MockCalibrator:
        def predict(self, df: pd.DataFrame, branch: str):
            return np.full(len(df), 0.75, dtype=np.float64), np.zeros(len(df), dtype=bool)

    return {b: _MockExpert(b) for b in ("vessel", "av", "od_oc", "lesion")}, _MockCalibrator()


def _predict_checkpoint_ensemble(
    ckpt_paths: list[str],
    cache_arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    indices: list[int],
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, AdaptiveFusionNet, dict]:
    dev = torch.device(device)
    logits_all: list[np.ndarray] = []
    rejs_all: list[np.ndarray] = []
    weights_all: list[np.ndarray] = []
    last_model = None
    last_scalers = None
    for cp in ckpt_paths:
        blob = torch.load(cp, map_location="cpu", weights_only=False)
        model = AdaptiveFusionNet(
            dims=blob["dims"],
            proj_dim=blob["proj_dim"],
            gating_hidden_dim=blob["gating_hidden_dim"],
            dropout=blob["dropout"],
            mode=blob["mode"],
            eye_aggregation=blob["eye_aggregation"],
            demo_dim=blob["demo_dim"],
            active_branches=blob["active_branches"],
        ).to(dev)
        model.load_state_dict(blob["model_state_dict"], strict=True)
        model.eval()
        bf, rb, mb, qc, dm, _ = apply_scalers(cache_arrays, meta_df, indices, blob["scalers"], dev)
        with torch.no_grad():
            out = model(bf, rb, mb, qc, demographics=dm if blob["demo_dim"] > 0 else None)
        logits_all.append(out.logits.cpu().numpy().astype(np.float64))
        rejs_all.append(out.patient_rejected.cpu().numpy().astype(bool))
        weights_all.append(out.weights.cpu().numpy().astype(np.float64))
        last_model = model
        last_scalers = blob["scalers"]
    assert last_model is not None and last_scalers is not None
    return (
        np.mean(logits_all, axis=0),
        np.any(rejs_all, axis=0),
        np.mean(weights_all, axis=0),
        last_model,
        last_scalers,
    )


def _run_splits_stage(cfg: PhaseBConfig) -> tuple[PatientSplitBundle, PatientSplitBundle]:
    records = load_cimt_records(cfg, verify_images=True)
    splits_dir = cfg.data.output_dir / "splits"
    b_strat = build_stratified_80_20_splits(
        records,
        test_ratio=cfg.splits.test_ratio,
        n_folds=cfg.splits.n_folds,
        seed=cfg.splits.split_seed,
    )
    b_off = build_official_group_splits(
        records,
        train_group=cfg.splits.official_train_group,
        val_group=cfg.splits.official_val_group,
        test_group=cfg.splits.official_test_group,
    )
    save_splits(b_strat, splits_dir)
    save_splits(b_off, splits_dir)
    print(f"[splits] Locked stratified_80_20 & official_group_123 in {splits_dir}", flush=True)
    return b_strat, b_off


def _run_extract_stage(cfg: PhaseBConfig, args: argparse.Namespace) -> None:
    records = load_cimt_records(cfg, verify_images=True)
    dev = _resolve_device(cfg.hardware.device)
    use_amp = (dev == "cuda") and (cfg.hardware.amp == "bf16")
    retfound = RETFoundEncoder(
        ckpt_path=args.retfound_ckpt,
        device=dev,
        use_amp=use_amp,
        mock=args.mock_retfound,
    )
    if args.mock_experts:
        experts, calibrator = _build_mock_experts_and_calibrator()
    else:
        cal_path = Path(args.phase_a_calibrator) if args.phase_a_calibrator else cfg.data.phase_a_calibrator
        calibrator = ReliabilityEstimator.load(cal_path)
        lesion_bs = args.lesion_batch_size if args.lesion_batch_size is not None else (16 if dev == "cuda" else 4)
        print(f"[extract] Using calibrator={cal_path} | device={dev} | lesion_batch_size={lesion_bs}", flush=True)
        ck = Path("checkpoints")
        experts = {
            "vessel": load_expert("vessel", ck / "vessels/best_vessel_model.pth", device=dev, use_amp=use_amp),
            "av": load_expert("av", ck / "artery_vein/best_av_model.pth", device=dev, use_amp=use_amp),
            "od_oc": load_expert("od_oc", ck / "optic_disc_cup/best_od_oc_model.pth", device=dev, use_amp=use_amp),
            "lesion": load_expert(
                "lesion", ck / "lesions/best_patch_lesion_model.pth", device=dev, use_amp=use_amp, batch_size=lesion_bs
            ),
        }
    extract_cimt_feature_cache(
        cfg=cfg,
        records=records,
        calibrator=calibrator,
        experts=experts,
        retfound=retfound,
        out_dir=cfg.data.cache_dir,
        limit=args.limit,
        resume=True,
    )


def _run_dev_stage(cfg: PhaseBConfig) -> dict:
    split_path = cfg.data.output_dir / "splits" / "stratified_80_20.json"
    bundle = load_splits(split_path)
    dev = _resolve_device(cfg.hardware.device)
    grid = DEFAULT_DEV_GRID if cfg.training.fusion_head.epochs >= 10 else None
    print(f"[dev] Running Phase B Dev CV on {dev} (grid_size={len(grid) if grid else 1})...", flush=True)
    res = run_dev_experiments(
        cfg=cfg,
        cache_dir=cfg.data.cache_dir,
        split_bundle=bundle,
        output_dir=cfg.data.output_dir,
        config_grid=grid,
        device=dev,
    )
    print(
        f"[dev] Locked best model={res['best_model']} (mean Val AUROC={res['best_val_auroc']:.4f})",
        flush=True,
    )
    return res


def _eval_split_test(
    cfg: PhaseBConfig,
    lock: dict,
    bundle: PatientSplitBundle,
    arrays: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    device: str,
) -> tuple[dict, pd.DataFrame | None, pd.DataFrame | None, float | None]:
    pid_to_idx = {str(p): i for i, p in enumerate(meta_df["patient_id"].astype(str))}
    tr_ids = bundle.train_ids
    te_ids = bundle.test_ids
    tr_idx = [pid_to_idx[p] for p in tr_ids]
    te_idx = [pid_to_idx[p] for p in te_ids]

    y_tr = meta_df.iloc[tr_idx]["label"].to_numpy(dtype=int)
    y_te = meta_df.iloc[te_idx]["label"].to_numpy(dtype=int)
    X_as_tr = meta_df.iloc[tr_idx][["true_age", "gender"]].to_numpy(dtype=np.float32)
    X_as_te = meta_df.iloc[te_idx][["true_age", "gender"]].to_numpy(dtype=np.float32)

    age_sex_model = AgeSexBaseline(C=cfg.baselines.tabular_age_sex.C, random_state=cfg.splits.split_seed).fit(X_as_tr, y_tr)
    age_sex_logits_te = age_sex_model.predict_logits(X_as_te)
    const_model = ConstantBaseline().fit(X_as_tr, y_tr)
    const_logits_te = const_model.predict_logits(X_as_te)

    # Fit TemperatureScaler strictly on Val/OOF logits (never Test!).
    oof_path = cfg.data.output_dir / "oof_predictions.csv"
    t_scaler = TemperatureScaler()
    if bundle.mode == "stratified_80_20" and oof_path.is_file():
        oof_df = pd.read_csv(oof_path)
        sub = oof_df[
            (oof_df["model"] == lock["best_model"])
            & (oof_df["hp_idx"] == lock["best_hp_idx"])
            & (~oof_df["rejected"].astype(bool))
        ]
        if len(sub) > 0:
            t_scaler.fit(sub["logit"].to_numpy(dtype=np.float64), sub["label"].to_numpy(dtype=int))
    elif bundle.val_ids:
        va_idx = [pid_to_idx[p] for p in bundle.val_ids]
        va_logits, va_rej, _, _, _ = _predict_checkpoint_ensemble(lock["checkpoint_paths"], arrays, meta_df, va_idx, device)
        keep_va = ~va_rej
        t_scaler.fit(va_logits[keep_va], meta_df.iloc[va_idx]["label"].to_numpy(dtype=int)[keep_va])

    te_logits, te_rej, te_weights, last_model, last_scalers = _predict_checkpoint_ensemble(
        lock["checkpoint_paths"], arrays, meta_df, te_idx, device
    )
    te_probs_raw = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -30.0, 30.0)))
    te_probs_cal = t_scaler.transform(te_logits)
    age_sex_probs = 1.0 / (1.0 + np.exp(-np.clip(age_sex_logits_te, -30.0, 30.0)))
    const_probs = 1.0 / (1.0 + np.exp(-np.clip(const_logits_te, -30.0, 30.0)))

    keep = ~te_rej
    yk = y_te[keep]
    pk = te_probs_cal[keep]
    pk_raw = te_probs_raw[keep]
    pids_k = [te_ids[i] for i in range(len(te_ids)) if keep[i]]

    auroc_best = float(roc_auc_score(yk, pk)) if len(np.unique(yk)) > 1 else 0.5
    cal_raw = compute_calibration_metrics(yk, pk_raw, n_bins=cfg.calibration.n_bins_ece)
    cal = compute_calibration_metrics(yk, pk, n_bins=cfg.calibration.n_bins_ece)
    boot_vs_as = paired_bootstrap_metric(
        yk, pk, age_sex_probs[keep], pids_k, roc_auc_score,
        n_boot=cfg.evaluation.bootstrap_n, ci=cfg.evaluation.ci_level, seed=cfg.splits.split_seed,
    )
    boot_vs_const = paired_bootstrap_metric(
        yk, pk, const_probs[keep], pids_k, roc_auc_score,
        n_boot=cfg.evaluation.bootstrap_n, ci=cfg.evaluation.ci_level, seed=cfg.splits.split_seed,
    )
    boot_raw: dict[str, dict[str, float]] = {
        "vs_constant": boot_vs_const,
        "vs_age_sex": boot_vs_as,
    }
    comparator_test_metrics: dict[str, dict[str, float]] = {
        "age_sex": {
            "auroc": float(roc_auc_score(yk, age_sex_probs[keep])) if len(np.unique(yk)) > 1 else 0.5,
            "brier": float(np.mean((age_sex_probs[keep] - yk) ** 2)),
        }
    }
    gating_info: tuple[str, np.ndarray, Any, Any] | None = None
    preferred_gating = (
        "branch_reliability_gating_plus_age_sex"
        if lock["best_demo_dim"] > 0
        else "branch_reliability_gating"
    )
    # Pairwise bootstrap vs saved ablation comparators (concat, equal_weight, global_qc_gating, ...).
    for comp_name, comp_ckpts in lock.get("comparator_checkpoints", {}).items():
        if comp_name == lock["best_model"]:
            continue
        if not comp_ckpts or not all(Path(c).is_file() for c in comp_ckpts):
            continue
        c_logits, _, c_weights, c_model, c_scalers = _predict_checkpoint_ensemble(
            comp_ckpts, arrays, meta_df, te_idx, device
        )
        c_probs = 1.0 / (1.0 + np.exp(-np.clip(c_logits, -30.0, 30.0)))
        comparator_test_metrics[comp_name] = {
            "auroc": float(roc_auc_score(yk, c_probs[keep])) if len(np.unique(yk)) > 1 else 0.5,
            "brier": float(np.mean((c_probs[keep] - yk) ** 2)),
        }
        if lock["best_mode"] != "branch_reliability_gating" and comp_name.startswith("branch_reliability_gating"):
            if gating_info is None or comp_name == preferred_gating:
                gating_info = (comp_name, c_weights, c_model, c_scalers)
        boot_raw[f"vs_{comp_name}"] = paired_bootstrap_metric(
            yk, pk, c_probs[keep], pids_k, roc_auc_score,
            n_boot=cfg.evaluation.bootstrap_n, ci=cfg.evaluation.ci_level, seed=cfg.splits.split_seed,
        )

    holm = holm_bonferroni({k: v["p_value"] for k, v in boot_raw.items()})
    bootstrap_comparisons = {k: {**v, "p_holm": holm[k]} for k, v in boot_raw.items()}

    # Real low-QC subgroup (strictly separated from synthetic stress-test).
    blur_te = arrays["qc_global"][te_idx][:, :, 0]
    blur_k = blur_te[keep]
    real_low_qc = evaluate_real_low_quality_subgroup(yk, pk, blur_k, blur_quantile=0.20)

    # TRIPOD+AI subgroup sensitivity table (Sex, Age, Image Quality).
    def _safe_sub_auc(yy: np.ndarray, pp: np.ndarray) -> float:
        return float(roc_auc_score(yy, pp)) if len(np.unique(yy)) > 1 else 0.5

    te_meta_k = meta_df.iloc[te_idx].iloc[np.where(keep)[0]]
    ages_k = te_meta_k["true_age"].to_numpy(dtype=np.float64)
    genders_k = te_meta_k["gender"].to_numpy(dtype=int)
    age_med = float(np.median(ages_k)) if len(ages_k) else 60.0
    blur_min_k = blur_k.min(axis=1)
    blur_thr = float(np.quantile(blur_min_k, 0.20)) if len(blur_min_k) else 0.0
    sub_masks = [
        ("Female", genders_k == 0),
        ("Male", genders_k == 1),
        (f"Age < {age_med:.0f}", ages_k < age_med),
        (f"Age >= {age_med:.0f}", ages_k >= age_med),
        ("Low-QC (20%)", blur_min_k <= blur_thr),
        ("High-QC (80%)", blur_min_k > blur_thr),
    ]
    subgroup_rows = []
    for sname, smask in sub_masks:
        if int(smask.sum()) == 0:
            continue
        subgroup_rows.append(
            {
                "subgroup": sname,
                "n": int(smask.sum()),
                "auroc_rp01": _safe_sub_auc(yk[smask], pk[smask]),
                "auroc_age_sex": _safe_sub_auc(yk[smask], age_sex_probs[keep][smask]),
                "brier_rp01": float(np.mean((pk[smask] - yk[smask]) ** 2)),
            }
        )
    subgroup_df = pd.DataFrame(subgroup_rows)

    stress_df = None
    rc_df = None
    aurc = None
    if bundle.mode == "stratified_80_20":
        stress_df = run_synthetic_stress_test(
            last_model, last_scalers, arrays, meta_df, te_idx,
            branch_drops=cfg.evaluation.stress_test_branch_drop,
            device=device,
            demo_dim=lock["best_demo_dim"],
            seed=cfg.splits.split_seed,
        )
        stress_df.insert(0, "model", lock["best_model"])
        if gating_info is not None:
            g_name, g_weights, g_model, g_scalers = gating_info
            g_stress = run_synthetic_stress_test(
                g_model, g_scalers, arrays, meta_df, te_idx,
                branch_drops=cfg.evaluation.stress_test_branch_drop,
                device=device,
                demo_dim=g_model.demo_dim,
                seed=cfg.splits.split_seed,
            )
            g_stress.insert(0, "model", g_name)
            stress_df = pd.concat([stress_df, g_stress], ignore_index=True)

        rel_te = arrays["r_branches"][te_idx].mean(axis=(1, 2))[keep]
        rc_df, aurc = compute_risk_coverage_curve(yk, pk, rel_te)
        subgroup_df.to_csv(cfg.data.output_dir / "subgroup_sensitivity.csv", index=False)

        fig_dir = cfg.data.output_dir / "figures"
        plot_roc_and_pr_curves(
            yk,
            {lock["best_model"]: pk, "Age–Sex": age_sex_probs[keep], "Constant": const_probs[keep]},
            fig_dir / "roc_and_pr_curves.png",
        )
        plot_calibration_reliability_diagram(
            yk, pk_raw, pk, t_scaler.temperature, cal_raw, cal,
            fig_dir / "calibration_reliability_diagram.png",
        )
        plot_stress_test_and_risk_coverage(
            stress_df, real_low_qc, rc_df, aurc,
            fig_dir / "stress_test_and_risk_coverage.png",
        )
        if gating_info is not None:
            g_name, g_weights, g_model, _ = gating_info
            plot_gating_weights_distribution(
                g_weights[keep], blur_k, tuple(g_model.branches),
                fig_dir / "gating_weights_distribution.png",
                model_name=g_name,
            )
        else:
            plot_gating_weights_distribution(
                te_weights[keep], blur_k, tuple(last_model.branches),
                fig_dir / "gating_weights_distribution.png",
                model_name=lock["best_model"],
            )
        plot_bootstrap_delta_auroc_forest(
            bootstrap_comparisons,
            fig_dir / "bootstrap_delta_auroc_forest.png",
        )
        if not subgroup_df.empty:
            plot_subgroup_sensitivity(
                subgroup_df,
                fig_dir / "subgroup_sensitivity_analysis.png",
            )
        plot_decision_curve_analysis(
            yk,
            {lock["best_model"]: pk, "Age–Sex": age_sex_probs[keep]},
            fig_dir / "clinical_decision_curve.png",
        )

    metrics = {
        "split_mode": bundle.mode,
        "split_sha256": bundle.sha256,
        "prior_shift_warning": bundle.prior_shift_warning,
        "n_test": int(len(te_ids)),
        "n_rejected": int(te_rej.sum()),
        "rejection_rate": float(te_rej.mean()),
        "temperature_T": float(t_scaler.temperature),
        "auroc": auroc_best,
        "brier": cal["brier"],
        "ece": cal["ece"],
        "cal_intercept": cal["cal_intercept"],
        "cal_slope": cal["cal_slope"],
        "bootstrap_vs_age_sex": bootstrap_comparisons["vs_age_sex"],
        "bootstrap_vs_constant": bootstrap_comparisons["vs_constant"],
        "bootstrap_comparisons": bootstrap_comparisons,
        "comparator_test_metrics": comparator_test_metrics,
        "gating_weights_source": gating_info[0] if gating_info is not None else lock["best_model"],
        "real_low_qc": real_low_qc,
        "aurc": aurc,
    }
    return metrics, stress_df, rc_df, aurc


def _run_test_stage(cfg: PhaseBConfig, args: argparse.Namespace) -> None:
    out_dir = cfg.data.output_dir
    if not args.unlock_test:
        print(
            "REFUSED: --stage test is locked to prevent repeated peeking. "
            "Pass --unlock-test after finalizing Dev selection in best_dev_config.json.",
            file=sys.stderr,
        )
        sys.exit(2)

    lock_path = out_dir / "best_dev_config.json"
    if not lock_path.is_file():
        print(f"REFUSED: locked config not found: {lock_path}", file=sys.stderr)
        sys.exit(2)

    receipt_path = out_dir / "test_evaluation_receipt.json"
    if receipt_path.is_file() and not args.force_rerun_test:
        print(
            f"REFUSED: test evaluation receipt already exists at {receipt_path}. "
            "Pass --force-rerun-test only for explicit reproducibility audits.",
            file=sys.stderr,
        )
        sys.exit(2)

    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    arrays, meta_df = load_feature_cache(cfg.data.cache_dir)
    dev = _resolve_device(cfg.hardware.device)

    splits_to_eval = [load_splits(out_dir / "splits" / "stratified_80_20.json")]
    off_path = out_dir / "splits" / "official_group_123.json"
    if cfg.splits.report_both_splits and off_path.is_file():
        splits_to_eval.append(load_splits(off_path))

    all_metrics: dict[str, dict] = {}
    stress_df_main = None
    rc_df_main = None
    for bundle in splits_to_eval:
        m, s_df, r_df, _ = _eval_split_test(cfg, lock, bundle, arrays, meta_df, dev)
        all_metrics[bundle.mode] = m
        if s_df is not None:
            stress_df_main = s_df
        if r_df is not None:
            rc_df_main = r_df

    (out_dir / "test_metrics.json").write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    if stress_df_main is not None:
        stress_df_main.to_csv(out_dir / "stress_test.csv", index=False)
    if rc_df_main is not None:
        rc_df_main.to_csv(out_dir / "risk_coverage.csv", index=False)

    receipt = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "best_dev_sha256": lock["sha256"],
        "best_model": lock["best_model"],
        "splits_evaluated": list(all_metrics.keys()),
        "metrics_sha256": hashlib.sha256(
            json.dumps(all_metrics, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    _write_report(out_dir / "PHASE_B_REPORT.md", lock, all_metrics, stress_df_main, rc_df_main)
    print(f"[test] Locked Test evaluation complete. Report & figures written to {out_dir}", flush=True)


def _write_report(
    path: Path,
    lock: dict,
    all_metrics: dict[str, dict],
    stress_df: pd.DataFrame | None,
    rc_df: pd.DataFrame | None,
) -> None:
    lines = [
        "# RP01 Phase B Final Evaluation Report",
        "",
        f"- **Locked Best Dev Model:** `{lock['best_model']}` (`mode={lock['best_mode']}`, `demo_dim={lock['best_demo_dim']}`)",
        f"- **Best Dev Mean Val AUROC:** `{lock['best_val_auroc']:.4f}`",
        f"- **Config Lock SHA-256:** `{lock['sha256']}`",
        "",
        "## 1. Dual-Split Locked Test Results",
        "",
        "| Split | N Test | Reject Rate | T (Val) | AUROC | Brier | ECE | ΔAUROC vs Age–Sex (95% CI, p_Holm) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for mode, m in all_metrics.items():
        b = m["bootstrap_vs_age_sex"]
        lines.append(
            f"| `{mode}` | {m['n_test']} | {m['rejection_rate']:.2%} | {m['temperature_T']:.3f} "
            f"| {m['auroc']:.4f} | {m['brier']:.4f} | {m['ece']:.4f} "
            f"| {b['diff']:+.4f} [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}], p={b['p_holm']:.4f} |"
        )
    lines.append("")
    for mode, m in all_metrics.items():
        if m.get("prior_shift_warning"):
            lines.append(f"> **Note (`{mode}`):** {m['prior_shift_warning']}")
    lines.append("")

    if "stratified_80_20" in all_metrics:
        m_main = all_metrics["stratified_80_20"]
        comp_rows = [
            (lock["best_model"], m_main["auroc"], m_main["brier"]),
            *[
                (cname, cvals["auroc"], cvals["brier"])
                for cname, cvals in m_main.get("comparator_test_metrics", {}).items()
            ],
        ]
        comp_rows.sort(key=lambda x: x[1], reverse=True)
        lines.extend(
            [
                "### Locked Test Comparator Summary (Primary Split)",
                "",
                "| Model | Test AUROC | Test Brier |",
                "| :--- | ---: | ---: |",
            ]
        )
        for cname, cauc, cbrier in comp_rows:
            lines.append(f"| `{cname}` | {cauc:.4f} | {cbrier:.4f} |")
        lines.append("")

    lines.append("## 2. Real Low-Quality Subgroup (`real_low_qc`) vs Synthetic Stress-Test (`synthetic`)")
    lines.append("")
    if "stratified_80_20" in all_metrics:
        rq = all_metrics["stratified_80_20"]["real_low_qc"]
        g_src = all_metrics["stratified_80_20"].get("gating_weights_source", lock["best_model"])
        lines.append(
            f"- **Real Low-QC (`stress_type=real_low_qc`, bottom 20% blur):** "
            f"n={rq['n_low_qc']}, AUROC={rq['low_qc_auroc']:.4f}, Brier={rq['low_qc_brier']:.4f} "
            f"(vs High-QC n={rq['n_high_qc']}, AUROC={rq['high_qc_auroc']:.4f})."
        )
        lines.append(f"- **Gating weights figure (`gating_weights_distribution.png`) source:** `{g_src}`.")
    lines.append("")
    if stress_df is not None and not stress_df.empty:
        lines.append("| Model | Stress Type | Condition | Detail | AUROC | Brier | Reject Rate |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
        for r in stress_df.to_dict(orient="records"):
            lines.append(
                f"| `{r.get('model', lock['best_model'])}` | `{r['stress_type']}` | `{r['condition']}` | `{r['detail']}` "
                f"| {r['auroc']:.4f} | {r['brier']:.4f} | {r['rejection_rate']:.2%} |"
            )
    lines.append("")

    if rc_df is not None and not rc_df.empty:
        lines.append("## 3. Risk–Coverage (Error–Retention) Curve")
        lines.append("")
        aurc = all_metrics.get("stratified_80_20", {}).get("aurc")
        if aurc is not None:
            lines.append(f"- **AURC:** `{aurc:.4f}`")
        lines.append("")
        lines.append("| Coverage | Rejection Rate | N Retained | Error Rate | AUROC |")
        lines.append("| ---: | ---: | ---: | ---: | ---: |")
        for r in rc_df.to_dict(orient="records"):
            lines.append(
                f"| {r['coverage']:.2f} | {r['rejection_rate']:.2f} | {r['n_retained']} "
                f"| {r['error_rate']:.4f} | {r['auroc']:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. TRIPOD+AI Checklist Summary",
            "",
            "- [x] Patient-level splitting (`patient_id`) with zero bilateral or CV fold leakage.",
            "- [x] Feature scaling and class-balance `pos_weight` fit strictly on Train folds.",
            "- [x] Temperature Scaling fit strictly on Validation/OOF logits (never Test).",
            "- [x] Dual-split reporting (`stratified_80_20` primary + `official_group_123` secondary with prior-shift disclosure).",
            "- [x] One-shot locked Test evaluation enforced via `--unlock-test` + `test_evaluation_receipt.json`.",
            "- [x] Synthetic branch corruption strictly separated from real low-QC subgroup analysis.",
            "- [x] No unverified clinical variables fabricated (`China-Fundus-CIMT` includes only age & gender).",
            "",
            "## 5. Figures",
            "",
            "![Learning Curves](figures/learning_curves.png)",
            "![Ablation Comparison](figures/ablation_comparison.png)",
            "![Bootstrap ΔAUROC Forest Plot](figures/bootstrap_delta_auroc_forest.png)",
            "![ROC & PR Curves](figures/roc_and_pr_curves.png)",
            "![Calibration Reliability Diagram](figures/calibration_reliability_diagram.png)",
            "![Clinical Decision Curve Analysis](figures/clinical_decision_curve.png)",
            "![Stress-Test & Risk-Coverage](figures/stress_test_and_risk_coverage.png)",
            "![Gating Weights Distribution](figures/gating_weights_distribution.png)",
            "![Subgroup Sensitivity Analysis](figures/subgroup_sensitivity_analysis.png)",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RP01 Phase B CLI runner")
    parser.add_argument("--config", type=str, default="configs/phase_b.yaml")
    parser.add_argument("--stage", choices=("splits", "extract", "dev", "test", "all"), required=True)
    parser.add_argument("--retfound-ckpt", type=str, default="checkpoints/retfound/RETFound_mae_natureCFP.pth")
    parser.add_argument("--phase-a-calibrator", type=str, default=None)
    parser.add_argument("--lesion-batch-size", type=int, default=None)
    parser.add_argument("--mock-retfound", action="store_true")
    parser.add_argument("--mock-experts", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--force-rerun-test", action="store_true")
    args = parser.parse_args(argv)

    cfg = PhaseBConfig.from_yaml(args.config)
    if args.stage in ("splits", "all"):
        _run_splits_stage(cfg)
    if args.stage in ("extract", "all"):
        _run_extract_stage(cfg, args)
    if args.stage in ("dev", "all"):
        _run_dev_stage(cfg)
    if args.stage in ("test", "all"):
        _run_test_stage(cfg, args)


if __name__ == "__main__":
    main()
