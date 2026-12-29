from pathlib import Path

import numpy as np
import pandas as pd

from rp01.reliability.estimator import FORBIDDEN_TOKENS
from rp01.run_phase_a import main as run_phase_a_main


def test_phase_a_e2e_smoke_and_simulate_cimt(tmp_path: Path):
    out_dir = tmp_path / "phase_a_out"
    rc = run_phase_a_main([
        "--config", "configs/phase_a.yaml",
        "--output-dir", str(out_dir),
        "--device", "cpu",
        "--amp", "none",
        "--branches", "vessel", "av", "od_oc",
        "--limit", "1",
    ])
    assert rc == 0

    for b in ("vessel", "av", "od_oc"):
        mp = out_dir / f"metrics_{b}.csv"
        assert mp.is_file() and mp.stat().st_size > 0

    rel_csv = out_dir / "reliability_features.csv"
    cal_path = out_dir / "reliability_calibrator.joblib"
    report_path = out_dir / "PHASE_A_REPORT.md"
    assert rel_csv.is_file() and rel_csv.stat().st_size > 0
    assert cal_path.is_file() and cal_path.stat().st_size > 0
    assert report_path.is_file() and report_path.stat().st_size > 0
    assert (out_dir / "figures" / "phase_a_reliability_scatter.png").is_file()
    assert "figures/phase_a_reliability_scatter.png" in report_path.read_text(encoding="utf-8")
    assert (out_dir / "figures" / "phase_a_rj_vs_global_qc.png").is_file()
    assert "figures/phase_a_rj_vs_global_qc.png" in report_path.read_text(encoding="utf-8")

    df_rel = pd.read_csv(rel_csv)
    assert not df_rel["qc_od_blur"].isna().any()
    for col in df_rel.columns:
        assert not any(tok in col.lower() for tok in FORBIDDEN_TOKENS), f"Forbidden col leaked: {col}"

    # Verify --simulate-cimt-res flag runs cleanly and logs in report
    out_sim = tmp_path / "phase_a_sim"
    rc2 = run_phase_a_main([
        "--config", "configs/phase_a.yaml",
        "--output-dir", str(out_sim),
        "--device", "cpu",
        "--branches", "vessel",
        "--limit", "1",
        "--simulate-cimt-res", "512",
    ])
    assert rc2 == 0
    rep_sim = (out_sim / "PHASE_A_REPORT.md").read_text(encoding="utf-8")
    assert "512" in rep_sim
