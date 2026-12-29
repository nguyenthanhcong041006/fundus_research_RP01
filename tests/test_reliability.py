import cv2
import numpy as np
import pandas as pd
import pytest

from rp01.experts.wrappers import ExpertOutput
from rp01.reliability.estimator import ReliabilityEstimator
from rp01.reliability.qc import compute_region_qc
from rp01.reliability.stability import compute_transform_stability


class EquivariantAVExpert:
    branch = "av"

    def __init__(self, mask: np.ndarray | None = None):
        self.mask = mask

    def predict(self, rgb, fov_mask=None):
        h, w = rgb.shape[:2]
        if self.mask is not None:
            pred = self.mask.copy()
        else:
            # Derived deterministically from bright red/blue pixels -> perfectly equivariant to hflip & gamma
            pred = np.zeros((h, w), dtype=np.uint8)
            pred[rgb[:, :, 0] > rgb[:, :, 2] + 30] = 1
            pred[rgb[:, :, 2] > rgb[:, :, 0] + 30] = 2
        if fov_mask is not None:
            pred = pred * (fov_mask > 0).astype(np.uint8)
        # Deliberately pass junk prob_map to prove stability never reads prob_map
        return ExpertOutput(prob_map=np.full((3, h, w), np.nan, dtype=np.float32), pred_mask=pred, pad_meta={})


class NoisyExpert:
    branch = "vessel"

    def __init__(self):
        self.calls = 0

    def predict(self, rgb, fov_mask=None):
        self.calls += 1
        h, w = rgb.shape[:2]
        pred = np.zeros((h, w), dtype=np.uint8)
        if self.calls % 2 == 1:
            pred[:, : w // 2] = 1
        else:
            pred[: h // 2, :] = 1
        return ExpertOutput(prob_map=pred.astype(np.float32), pred_mask=pred, pad_meta={})


def test_region_qc_512_scale_normalization_and_od_fallback():
    def _render_retina(size: int) -> tuple[np.ndarray, np.ndarray]:
        s = size / 512.0
        img = np.zeros((size, size, 3), dtype=np.uint8)
        cv2.circle(img, (size // 2, size // 2), int(220 * s), (140, 90, 50), -1)
        for x in range(100, 420, 40):
            cv2.line(img, (int(x * s), int(120 * s)), (int((x + 20) * s), int(390 * s)), (80, 40, 20), max(1, int(6 * s)))
        # Proportional optical PSF smoothing (band-limited camera optics)
        img = cv2.GaussianBlur(img, (0, 0), 2.0 * s)
        fov = (cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > 10).astype(np.uint8)
        return img, fov

    sharp_512, fov_small = _render_retina(512)
    sharp_1024, fov_1024 = _render_retina(1024)

    qc_512 = compute_region_qc(sharp_512, fov_small, od_mask=None, qc_size=512)
    qc_1024 = compute_region_qc(sharp_1024, fov_1024, od_mask=None, qc_size=512)

    assert all(k.startswith("qc_") for k in qc_512)
    assert qc_512["qc_od_detected"] == 0.0
    assert qc_512["qc_od_blur"] == qc_512["qc_center_blur"]
    assert not any(np.isnan(v) for v in qc_512.values())
    assert abs(qc_1024["qc_mean_brightness"] - qc_512["qc_mean_brightness"]) < 2.0
    assert abs(qc_1024["qc_fov_ratio"] - qc_512["qc_fov_ratio"]) < 0.02
    assert abs(qc_1024["qc_global_blur"] - qc_512["qc_global_blur"]) / qc_512["qc_global_blur"] < 0.15

    # Blur & darken sensitivity
    blurred = cv2.GaussianBlur(sharp_512, (15, 15), 5.0)
    dark = (sharp_512 * 0.2).astype(np.uint8)
    assert compute_region_qc(blurred, fov_small)["qc_global_blur"] < qc_512["qc_global_blur"]
    assert compute_region_qc(dark, fov_small)["qc_mean_brightness"] < qc_512["qc_mean_brightness"]


def test_stability_av_excludes_bg_and_empty_returns_one():
    rgb = np.full((64, 64, 3), 80, dtype=np.uint8)
    rgb[10:30, 10:25] = [180, 60, 40]  # artery stripe
    rgb[35:55, 40:55] = [40, 60, 180]  # vein stripe
    fov = np.ones((64, 64), dtype=np.uint8)

    # Equivariant AV expert -> exact 1.0 even with NaN prob_map
    st = compute_transform_stability("av", EquivariantAVExpert(), rgb, fov)
    assert all(k.startswith("stab_") for k in st)
    assert np.isclose(st["stab_mean_dice"], 1.0)
    assert 0.0 < st["stab_pred_pos_ratio"] < 0.5

    # Empty-empty masks -> 1.0 instead of NaN, pred_pos_ratio == 0.0
    st_empty = compute_transform_stability("av", EquivariantAVExpert(np.zeros((64, 64), dtype=np.uint8)), rgb, fov)
    assert np.isclose(st_empty["stab_mean_dice"], 1.0)
    assert st_empty["stab_pred_pos_ratio"] == 0.0

    # Noisy expert -> drops < 0.7
    st_noisy = compute_transform_stability("vessel", NoisyExpert(), rgb, fov)
    assert st_noisy["stab_hflip_dice"] < 0.7


def test_estimator_whitelist_and_forbidden_tokens():
    est = ReliabilityEstimator()
    base = pd.DataFrame({
        "branch": ["vessel"] * 10,
        "fit_reliability": [True] * 10,
        "is_empty_gt": [False] * 10,
        "primary_dice": np.linspace(0.5, 0.9, 10),
        "qc_global_blur": np.linspace(10, 100, 10),
        "qc_mean_brightness": np.full(10, 100.0),
        "qc_contrast_std": np.full(10, 30.0),
        "qc_fov_ratio": np.full(10, 0.7),
        "stab_mean_dice": np.linspace(0.6, 0.95, 10),
    })

    # Forbidden token even with qc_ prefix
    bad_prob = base.copy()
    bad_prob["qc_mean_prob"] = 0.5
    with pytest.raises(ValueError, match="forbidden|prob"):
        est.fit(bad_prob, feature_cols=["qc_global_blur", "qc_mean_prob"])

    # Non-whitelisted prefix
    bad_col = base.copy()
    bad_col["age_years"] = 50
    with pytest.raises(ValueError, match="whitelist|prefix"):
        est.fit(bad_col, feature_cols=["qc_global_blur", "age_years"])


def test_estimator_ridge_only_when_n_lt_40_and_excludes_non_fit(tmp_path):
    rng = np.random.default_rng(42)
    n = 25  # < 40 -> MUST force Ridge only
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "branch": ["av"] * n + ["av"] * 3,
        "fit_reliability": [True] * n + [False] * 3,
        "is_empty_gt": [False] * n + [True] * 3,
        "primary_dice": np.append(np.clip(0.6 + 0.1 * x, 0.0, 1.0), [np.nan] * 3),
        "qc_global_blur": np.append(100 + 20 * x, [5.0, 5.0, 5.0]),
        "qc_mean_brightness": np.full(n + 3, 100.0),
        "qc_contrast_std": np.full(n + 3, 30.0),
        "qc_fov_ratio": np.append(np.full(n, 0.7), [0.1, 0.7, 0.7]),
        "stab_mean_dice": np.append(np.clip(0.75 + 0.08 * x, 0.0, 1.0), [0.2, 0.2, 0.2]),
    })

    est = ReliabilityEstimator(qc_blur_reject=20.0, qc_fov_min=0.20, r_min=0.10)
    summary = est.fit(df, cv_splits=5)
    assert summary["av"]["selected_model"] == "ridge"
    assert summary["av"]["n_fit"] == n
    assert summary["av"]["n_excluded"] == 3
    assert summary["av"]["n_empty_gt_excluded"] == 3

    out_file = tmp_path / "cal.joblib"
    est.save(out_file)
    loaded = ReliabilityEstimator.load(out_file)
    r, missing = loaded.predict(df, branch="av")
    assert r.shape == (n + 3,)
    assert np.all((r >= 0.0) & (r <= 1.0))
    assert bool(missing[n]) is True  # low fov + low blur must trigger missing flag
