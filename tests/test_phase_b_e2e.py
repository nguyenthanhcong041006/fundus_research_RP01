"""End-to-end tests for Phase B stress-tests, Risk-Coverage, and locked Test CLI guard (Task B9)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from rp01.config import PhaseBConfig


def _write_synthetic_project(root: Path, n_patients: int = 60) -> Path:
    img_dir = root / "dataset" / "CMIT" / "Fundus_CIMT_2903 Dataset"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    meta = {}
    for i in range(n_patients):
        pid = f"P{i:04d}"
        group = 1 if i < 36 else (2 if i < 48 else 3)
        # Match realistic China-Fundus-CIMT prior shift: ~75% positive in group 1, 50% in groups 2 & 3.
        y = int(i % 4 != 0) if group == 1 else int(i % 2 == 0)
        shade = 150 if y == 1 else 90
        for side in ("L", "R"):
            fname = f"{pid}_{side}.png"
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.circle(img, (32, 32), 26, (shade, 80, 60), -1)
            if i % 5 == 0:
                img = cv2.GaussianBlur(img, (0, 0), 3.0)
            cv2.imwrite(str(img_dir / fname), img)
        meta[pid] = {
            "gender": int(i % 3 == 0),
            "thickness": 1.1 if y == 1 else 0.7,
            "label": y,
            "group": group,
            "True_age": int(50 + y * 10 + rng.integers(-5, 6)),
            "age": float(0.5 + 0.1 * y),
            "left_eye": f"{pid}_L.png",
            "right_eye": f"{pid}_R.png",
        }
    meta_path = root / "dataset" / "CMIT" / "data_info.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    cfg_path = root / "phase_b_test.yaml"
    cfg = yaml.safe_load(Path("configs/phase_b.yaml").read_text(encoding="utf-8"))
    cfg["data"]["cmit_root"] = str(root / "dataset" / "CMIT")
    cfg["data"]["metadata_json"] = str(meta_path)
    cfg["data"]["images_dir"] = str(img_dir)
    cfg["data"]["image_size"] = 64
    cfg["data"]["cache_dir"] = str(root / "outputs" / "cache")
    cfg["data"]["output_dir"] = str(root / "outputs" / "phase_b")
    cfg["splits"]["n_folds"] = 2
    cfg["experiment"]["seeds"] = [42]
    cfg["training"]["fusion_head"]["epochs"] = 2
    cfg["evaluation"]["bootstrap_n"] = 100
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def _run_cli(cfg_path: Path, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "rp01.run_phase_b", "--config", str(cfg_path), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


def test_test_stage_blocked_without_unlock_flag(tmp_path: Path):
    cfg_path = _write_synthetic_project(tmp_path, n_patients=40)
    r = _run_cli(cfg_path, "--stage", "test")
    assert r.returncode != 0
    assert "--unlock-test" in (r.stderr + r.stdout)


def test_phase_b_e2e_synthetic_pipeline_and_receipt_lock(tmp_path: Path):
    cfg_path = _write_synthetic_project(tmp_path, n_patients=60)
    assert _run_cli(cfg_path, "--stage", "splits").returncode == 0
    assert _run_cli(cfg_path, "--stage", "extract", "--mock-retfound", "--mock-experts").returncode == 0
    assert _run_cli(cfg_path, "--stage", "dev").returncode == 0

    # First unlocked test run succeeds
    res_test = _run_cli(cfg_path, "--stage", "test", "--unlock-test")
    assert res_test.returncode == 0, res_test.stderr + res_test.stdout

    out_dir = tmp_path / "outputs" / "phase_b"
    assert (out_dir / "test_evaluation_receipt.json").is_file()
    assert (out_dir / "test_metrics.json").is_file()
    assert (out_dir / "stress_test.csv").is_file()
    assert (out_dir / "risk_coverage.csv").is_file()
    assert (out_dir / "subgroup_sensitivity.csv").is_file()
    test_metrics = json.loads((out_dir / "test_metrics.json").read_text(encoding="utf-8"))
    assert "comparator_test_metrics" in test_metrics["stratified_80_20"]
    assert "age_sex" in test_metrics["stratified_80_20"]["comparator_test_metrics"]
    assert "gating_weights_source" in test_metrics["stratified_80_20"]
    assert "model" in (out_dir / "stress_test.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    report = (out_dir / "PHASE_B_REPORT.md").read_text(encoding="utf-8")
    assert "stratified_80_20" in report
    assert "official_group_123" in report
    assert "prior shift" in report.lower()
    assert "synthetic" in report.lower()
    assert "real_low_qc" in report.lower()
    assert "TRIPOD+AI" in report
    for png in (
        "learning_curves.png",
        "ablation_comparison.png",
        "roc_and_pr_curves.png",
        "calibration_reliability_diagram.png",
        "stress_test_and_risk_coverage.png",
        "gating_weights_distribution.png",
        "bootstrap_delta_auroc_forest.png",
        "subgroup_sensitivity_analysis.png",
        "clinical_decision_curve.png",
    ):
        assert (out_dir / "figures" / png).is_file(), f"Missing figure: {png}"
        assert f"figures/{png}" in report

    # Second test run without --force-rerun-test is blocked
    res_dup = _run_cli(cfg_path, "--stage", "test", "--unlock-test")
    assert res_dup.returncode != 0
    assert "receipt" in (res_dup.stderr + res_dup.stdout).lower()
