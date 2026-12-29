"""Tests for PhaseBConfig and China-Fundus-CIMT bilateral loader (Task B1)."""

from __future__ import annotations

import torch

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import CIMTBilateralImageDataset, load_cimt_records


def test_phase_b_config_loads_all_sections():
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    assert cfg.data.image_size == 512
    assert cfg.splits.n_folds == 5
    assert cfg.splits.test_ratio == 0.20
    assert cfg.splits.report_both_splits is True
    assert cfg.experiment.seeds == (42, 123, 2025)
    assert cfg.experiment.max_configs_per_family == 20
    assert cfg.hardware.amp == "bf16"
    assert cfg.training.fusion_head.epochs == 50
    assert cfg.training.backbone_finetune.enabled is False
    assert cfg.fusion.proj_dim == 128
    assert cfg.fusion.ablation_modes == (
        "concat",
        "equal_weight",
        "global_qc_gating",
        "branch_reliability_gating",
    )
    assert cfg.baselines.retfound.input_size == 224
    assert cfg.baselines.bma_net.epochs == 40
    assert cfg.calibration.fit_split == "val_only"
    assert cfg.evaluation.bootstrap_n == 2000


def test_load_cimt_records_real_dataset():
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    records = load_cimt_records(cfg, verify_images=True)
    assert len(records) == 2903
    assert len({r.patient_id for r in records}) == 2903
    for r in records:
        assert r.left_eye_path.is_file()
        assert r.right_eye_path.is_file()
        assert r.label == int(r.thickness >= 0.9)


def test_bilateral_dataset_item_shapes():
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    records = load_cimt_records(cfg, verify_images=False)[:2]
    ds = CIMTBilateralImageDataset(records, image_size=cfg.data.image_size)
    left, right, label, patient_id = ds[0]
    assert left.shape == (3, 512, 512)
    assert right.shape == (3, 512, 512)
    assert left.dtype == torch.float32
    assert right.dtype == torch.float32
    assert 0.0 <= float(left.min()) <= float(left.max()) <= 1.0
    assert 0.0 <= float(right.min()) <= float(right.max()) <= 1.0
    assert isinstance(label, int) and label in (0, 1)
    assert isinstance(patient_id, str)
