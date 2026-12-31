"""Tests for multi-seed Dev CV trainer, budget guard, and locked best_dev_config.json (Task B7)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import CIMTPatientRecord
from rp01.data.splits import build_stratified_80_20_splits
from rp01.train_phase_b import load_feature_cache, run_dev_experiments, train_fusion_fold


def _make_synthetic_cohort(cache_dir: Path, n: int = 40, seed: int = 11):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    shift = (y * 2 - 1).astype(np.float32)

    z_img = rng.normal(0, 1, size=(n, 2, 1024)).astype(np.float32)
    z_img[:, :, :4] += shift[:, None, None] * 1.2
    z_les = rng.normal(0, 1, size=(n, 2, 24)).astype(np.float32)
    z_les[:, :, :2] += shift[:, None, None] * 1.2
    z_ves = rng.normal(0, 1, size=(n, 2, 16)).astype(np.float32)
    z_ves[:, :, :2] += shift[:, None, None] * 1.2
    r_b = rng.uniform(0.3, 0.95, size=(n, 2, 3)).astype(np.float32)
    m_b = np.zeros((n, 2, 3), dtype=bool)
    qc = rng.uniform(50.0, 200.0, size=(n, 2, 4)).astype(np.float32)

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
    true_age = 55.0 + shift * 6.0 + rng.normal(0, 4.0, size=n)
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
    bundle = build_stratified_80_20_splits(records, test_ratio=0.20, n_folds=2, seed=42)
    return bundle


def test_budget_guard_rejects_over_20_configs(tmp_path: Path):
    bundle = _make_synthetic_cohort(tmp_path / "cache", n=40)
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    with pytest.raises(ValueError, match="max_configs_per_family"):
        run_dev_experiments(
            cfg,
            cache_dir=tmp_path / "cache",
            split_bundle=bundle,
            output_dir=tmp_path / "out",
            config_grid=[{}] * 21,
            seeds=(42,),
            epochs_override=1,
        )


def test_run_dev_experiments_synthetic_smoke(tmp_path: Path):
    bundle = _make_synthetic_cohort(tmp_path / "cache", n=40)
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    out_dir = tmp_path / "out"
    res = run_dev_experiments(
        cfg,
        cache_dir=tmp_path / "cache",
        split_bundle=bundle,
        output_dir=out_dir,
        seeds=(42, 123),
        epochs_override=3,
    )
    assert (out_dir / "dev_cv_summary.csv").is_file()
    assert (out_dir / "oof_predictions.csv").is_file()
    assert (out_dir / "training_history.csv").is_file()
    assert (out_dir / "figures" / "learning_curves.png").is_file()
    assert (out_dir / "figures" / "ablation_comparison.png").is_file()
    hist_df = pd.read_csv(out_dir / "training_history.csv")
    assert {"epoch", "train_loss", "val_loss", "val_auroc", "lr"}.issubset(hist_df.columns)
    assert len(hist_df) > 0
    lock_path = out_dir / "best_dev_config.json"
    assert lock_path.is_file()
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    assert len(lock["sha256"]) == 64
    assert lock["split_sha256"] == bundle.sha256
    assert np.isfinite(res["best_val_auroc"])


def test_demo_skip_warm_start_natural_prevalence_trains_cleanly(tmp_path: Path):
    bundle = _make_synthetic_cohort(tmp_path / "cache", n=60, seed=7)
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    assert cfg.training.fusion_head.pos_weight_auto is False

    arrays, meta_df = load_feature_cache(tmp_path / "cache")
    pid_to_idx = {str(pid): i for i, pid in enumerate(meta_df["patient_id"].astype(str))}
    tr_ids, va_ids = bundle.cv_folds[0]
    tr_idx = [pid_to_idx[p] for p in tr_ids]
    va_idx = [pid_to_idx[p] for p in va_ids]

    ckpt_path = tmp_path / "ckpt.pth"
    res = train_fusion_fold(
        cfg=cfg,
        cache_arrays=arrays,
        meta_df=meta_df,
        train_idx=tr_idx,
        val_idx=va_idx,
        mode="branch_reliability_gating",
        seed=42,
        demo_dim=2,
        epochs_override=5,
        out_ckpt=ckpt_path,
        log_every=0,
    )
    assert np.isfinite(res["best_val_auroc"])
    assert np.isfinite(res["best_val_brier"])
    assert np.isfinite(res["best_val_nll"])

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    assert torch.count_nonzero(state["demo_skip.weight"]).item() > 0
    assert torch.count_nonzero(state["head.4.weight"]).item() > 0
