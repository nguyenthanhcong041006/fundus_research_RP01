"""Tests for RETFound wrapper, biomarkers, global QC reliability, and cache extraction (Task B3)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import CIMTPatientRecord
from rp01.features.biomarkers import (
    compute_global_image_reliability,
    extract_lesion_od_biomarkers,
    extract_vessel_av_biomarkers,
)
from rp01.features.extract_cimt import extract_cimt_feature_cache
from rp01.features.retfound import RETFoundEncoder
from rp01.reliability.qc import compute_region_qc


def test_biomarker_shapes_and_empty_mask_safety():
    h, w = 128, 128
    fov = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fov, (64, 64), 56, 1, -1)

    empty_lesion = np.zeros((4, h, w), dtype=np.uint8)
    empty_od_oc = np.zeros((2, h, w), dtype=np.uint8)
    empty_vessel = np.zeros((h, w), dtype=np.uint8)
    empty_av = np.zeros((h, w), dtype=np.uint8)

    z_les_empty = extract_lesion_od_biomarkers(empty_lesion, empty_od_oc, fov)
    z_ves_empty = extract_vessel_av_biomarkers(empty_vessel, empty_av, empty_od_oc[0], fov)
    assert z_les_empty.shape == (24,) and z_les_empty.dtype == np.float32
    assert z_ves_empty.shape == (16,) and z_ves_empty.dtype == np.float32
    assert np.isfinite(z_les_empty).all()
    assert np.isfinite(z_ves_empty).all()
    assert z_les_empty[-1] == 0.0  # od_detected
    assert z_les_empty[-2] == 0.0  # vcdr

    lesion = np.zeros((4, h, w), dtype=np.uint8)
    cv2.circle(lesion[0], (40, 50), 3, 1, -1)
    cv2.circle(lesion[2], (90, 70), 6, 1, -1)
    od_oc = np.zeros((2, h, w), dtype=np.uint8)
    cv2.circle(od_oc[0], (32, 64), 12, 1, -1)
    cv2.circle(od_oc[1], (32, 64), 6, 1, -1)
    vessel = np.zeros((h, w), dtype=np.uint8)
    cv2.line(vessel, (32, 64), (100, 40), 1, 3)
    cv2.line(vessel, (32, 64), (100, 88), 1, 4)
    av = np.zeros((h, w), dtype=np.uint8)
    cv2.line(av, (32, 64), (100, 40), 1, 3)
    cv2.line(av, (32, 64), (100, 88), 2, 4)

    z_les = extract_lesion_od_biomarkers(lesion, od_oc, fov)
    z_ves = extract_vessel_av_biomarkers(vessel, av, od_oc[0], fov)
    assert np.isfinite(z_les).all() and z_les[-1] == 1.0 and 0.3 <= z_les[-2] <= 0.7
    assert np.isfinite(z_ves).all() and z_ves[0] > 0.0


def test_lesion_od_biomarkers_when_od_present_and_cup_empty():
    h, w = 128, 128
    fov = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fov, (64, 64), 56, 1, -1)
    lesion = np.zeros((4, h, w), dtype=np.uint8)
    od_oc = np.zeros((2, h, w), dtype=np.uint8)
    cv2.circle(od_oc[0], (32, 64), 12, 1, -1)  # OD detected, OC empty -> compute_vcdr returns None

    z_les = extract_lesion_od_biomarkers(lesion, od_oc, fov)
    assert z_les.shape == (24,) and z_les.dtype == np.float32
    assert np.isfinite(z_les).all()
    assert z_les[-1] == 1.0  # od_detected
    assert z_les[-2] == 0.0  # safe fallback for vcdr=None


def test_global_image_reliability_monotonic_with_blur():
    rng = np.random.default_rng(0)
    base = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(base, (128, 128), 110, (140, 90, 50), -1)
    for _ in range(40):
        p1 = tuple(int(v) for v in rng.integers(50, 206, size=2))
        p2 = tuple(int(v) for v in rng.integers(50, 206, size=2))
        cv2.line(base, p1, p2, (200, 30, 20), 2)
    fov = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(fov, (128, 128), 110, 1, -1)

    scores = []
    for sigma in (0.0, 2.0, 5.0, 10.0):
        img = base if sigma == 0.0 else cv2.GaussianBlur(base, (0, 0), sigma)
        qc = compute_region_qc(img, fov, od_mask=None, qc_size=256)
        r, _ = compute_global_image_reliability(qc)
        assert 0.0 <= r <= 1.0
        scores.append(r)
    assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))
    assert scores[0] > scores[-1]


def test_retfound_fails_fast_when_weights_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        RETFoundEncoder(ckpt_path=tmp_path / "missing.pth", mock=False)

    enc = RETFoundEncoder(ckpt_path=None, mock=True)
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    feat = enc.encode(rgb)
    assert feat.shape == (1024,)
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()


def test_extract_cimt_cache_and_resume(tmp_path: Path):
    img_path = tmp_path / "eye.png"
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    cv2.circle(img, (32, 32), 26, (160, 100, 60), -1)
    cv2.imwrite(str(img_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    records = [
        CIMTPatientRecord("P01", 0, 0.7, 50.0, 0.5, 0, 1, img_path, img_path),
        CIMTPatientRecord("P02", 1, 1.1, 65.0, 0.7, 1, 1, img_path, img_path),
    ]
    call_count = {"n": 0}

    class _FakeExpert:
        def __init__(self, branch: str):
            self.branch = branch

        def predict(self, rgb: np.ndarray, fov_mask: np.ndarray | None = None):
            call_count["n"] += 1
            h, w = rgb.shape[:2]
            if self.branch == "lesion":
                m = np.zeros((4, h, w), dtype=np.uint8)
            elif self.branch == "od_oc":
                m = np.zeros((2, h, w), dtype=np.uint8)
                cv2.circle(m[0], (w // 3, h // 2), 6, 1, -1)
                cv2.circle(m[1], (w // 3, h // 2), 3, 1, -1)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
                cv2.line(m, (10, 10), (50, 50), 1, 2)
            return SimpleNamespace(pred_mask=m)

    class _FakeCalibrator:
        def predict(self, df: pd.DataFrame, branch: str):
            vals = {"vessel": (0.85, False), "av": (0.45, False), "lesion": (0.72, False), "od_oc": (0.90, False)}
            r, m = vals[branch]
            return np.array([r] * len(df)), np.array([m] * len(df), dtype=bool)

    cfg = PhaseBConfig.from_yaml("configs/phase_b.yaml")
    experts = {b: _FakeExpert(b) for b in ("vessel", "av", "od_oc", "lesion")}
    retfound = RETFoundEncoder(ckpt_path=None, mock=True)
    cache_dir = tmp_path / "cache"

    extract_cimt_feature_cache(cfg, records, _FakeCalibrator(), experts, retfound, cache_dir, resume=True)
    first_calls = call_count["n"]
    assert first_calls > 0
    assert (cache_dir / "patient_features.npz").is_file()
    assert (cache_dir / "patient_metadata.csv").is_file()

    data = np.load(cache_dir / "patient_features.npz")
    assert data["z_img"].shape == (2, 2, 1024)
    assert data["z_les"].shape == (2, 2, 24)
    assert data["z_ves"].shape == (2, 2, 16)
    assert data["r_branches"].shape == (2, 2, 3)
    assert data["m_branches"].shape == (2, 2, 3)
    assert data["qc_global"].shape == (2, 2, 4)
    assert np.allclose(data["r_branches"][:, :, 1], 0.72)  # lesion
    assert np.allclose(data["r_branches"][:, :, 2], 0.45)  # min(0.85, 0.45)

    # Re-run with resume=True: must skip all already-cached patients
    extract_cimt_feature_cache(cfg, records, _FakeCalibrator(), experts, retfound, cache_dir, resume=True)
    assert call_count["n"] == first_calls
