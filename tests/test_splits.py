"""Tests for immutable patient-level dual-split generator (Task B2)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import load_cimt_records
from rp01.data.splits import (
    build_official_group_splits,
    build_stratified_80_20_splits,
    load_splits,
    save_splits,
    verify_zero_leakage,
)


def _real_records():
    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    return load_cimt_records(cfg, verify_images=False)


def test_stratified_80_20_counts_prevalence_and_determinism():
    records = _real_records()
    b1 = build_stratified_80_20_splits(records, test_ratio=0.20, n_folds=5, seed=42)
    b2 = build_stratified_80_20_splits(records, test_ratio=0.20, n_folds=5, seed=42)
    assert b1.sha256 == b2.sha256
    assert len(b1.test_ids) == 581
    assert len(b1.train_ids) == 2322
    assert len(b1.cv_folds) == 5
    verify_zero_leakage(b1)

    label_map = {r.patient_id: r.label for r in records}
    overall_prev = sum(label_map.values()) / len(label_map)
    test_prev = sum(label_map[p] for p in b1.test_ids) / len(b1.test_ids)
    dev_prev = sum(label_map[p] for p in b1.train_ids) / len(b1.train_ids)
    assert abs(test_prev - overall_prev) <= 0.01
    assert abs(dev_prev - overall_prev) <= 0.01


def test_official_group_123_counts_and_prior_shift_note():
    records = _real_records()
    b = build_official_group_splits(records)
    assert len(b.train_ids) == 2603
    assert len(b.val_ids) == 200
    assert len(b.test_ids) == 100
    verify_zero_leakage(b)
    assert b.prior_shift_warning is not None
    assert "prior shift" in b.prior_shift_warning.lower()


def test_verify_zero_leakage_raises_on_overlap():
    records = _real_records()
    b = build_official_group_splits(records)
    b.val_ids.append(b.train_ids[0])
    with pytest.raises(ValueError, match="overlap"):
        verify_zero_leakage(b)


def test_save_and_load_splits_validates_sha256(tmp_path: Path):
    records = _real_records()
    b = build_stratified_80_20_splits(records, test_ratio=0.20, n_folds=5, seed=42)
    path = save_splits(b, tmp_path)
    loaded = load_splits(path)
    assert loaded.sha256 == b.sha256
    assert loaded.test_ids == b.test_ids

    data = json.loads(path.read_text(encoding="utf-8"))
    data["test_ids"][0] = "TAMPERED_ID"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_splits(path)
