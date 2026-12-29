import numpy as np
import pytest

from rp01.config import PhaseAConfig
from rp01.utils.image import (
    ben_graham_equalize,
    detect_fov_mask,
    downsample_max_side,
    letterbox_mask,
    letterbox_rgb,
    unpad_mask,
)


def test_config_loads_defaults():
    cfg = PhaseAConfig.from_yaml("configs/phase_a.yaml")
    assert cfg.expert_image_size == 512
    assert cfg.lesion_base_size == 2048
    assert cfg.lesion_batch_size == 4
    assert cfg.lesion_thresholds == (0.60, 0.65, 0.55, 0.55)
    assert cfg.qc_size == 512
    assert cfg.device == "auto"
    assert cfg.amp == "bf16"
    assert cfg.branches == ("vessel", "av", "od_oc", "lesion")
    assert cfg.simulate_cimt_res is None
    assert cfg.reliability_cv_splits == 5
    assert cfg.reliability_min_samples_gbr == 40
    assert cfg.reliability_ridge_alpha == 1.0
    assert cfg.reliability_gbr_n_estimators == 50
    assert cfg.reliability_gbr_max_depth == 2
    assert cfg.reliability_gbr_learning_rate == 0.1


def test_phase_b_config_schema():
    from pathlib import Path
    import yaml

    raw = yaml.safe_load(Path("configs/phase_b.yaml").read_text(encoding="utf-8"))
    for key in ("data", "splits", "experiment", "hardware", "training", "fusion", "baselines", "calibration", "evaluation"):
        assert key in raw, f"Missing top-level section {key!r}"
    assert raw["experiment"]["seeds"] == [42, 123, 2025]
    assert raw["evaluation"]["bootstrap_n"] == 2000
    assert raw["training"]["backbone_finetune"]["enabled"] is False
    assert raw["splits"]["official_group_split"] == {"train": 1, "val": 2, "test": 3}


@pytest.mark.parametrize("shape", [(100, 200), (101, 199), (1444, 1620)])
def test_letterbox_unpad_preserves_shape_and_labels_2d(shape):
    h, w = shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 5 : (3 * h) // 5, w // 4 : (3 * w) // 4] = 2

    lb_img, meta = letterbox_rgb(img, target_size=512)
    lb_mask = letterbox_mask(mask, target_size=512, pad_meta=meta)
    restored = unpad_mask(lb_mask, meta)

    assert lb_img.shape == (512, 512, 3)
    assert lb_mask.shape == (512, 512)
    assert set(np.unique(lb_mask)).issubset({0, 2})
    assert restored.shape == (h, w)
    assert set(np.unique(restored)).issubset({0, 2})
    # Exact match at center of rectangle (border may shift by <=1px due to resize rounding)
    assert restored[h // 2, w // 2] == 2
    assert restored[0, 0] == 0


def test_letterbox_unpad_3d_chw():
    mask = np.zeros((4, 101, 199), dtype=np.uint8)
    mask[1, 30:70, 50:150] = 1
    mask[3, 10:40, 10:60] = 1
    _, meta = letterbox_rgb(np.zeros((101, 199, 3), dtype=np.uint8), target_size=256)
    lb = letterbox_mask(mask, target_size=256, pad_meta=meta)
    restored = unpad_mask(lb, meta)
    assert lb.shape == (4, 256, 256)
    assert restored.shape == (4, 101, 199)
    assert set(np.unique(restored)).issubset({0, 1})
    assert restored[1, 50, 100] == 1
    assert restored[3, 25, 35] == 1


def test_ben_graham_zeros_outside_fov():
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    fov = np.zeros((64, 64), dtype=np.uint8)
    fov[16:48, 16:48] = 1
    out = ben_graham_equalize(img, sigma=5.0, fov_mask=fov)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.all(out[fov == 0] == 0)


def test_detect_fov_mask():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[10:54, 10:54] = 80
    fov = detect_fov_mask(img, threshold=10)
    assert fov.shape == (64, 64)
    assert fov[32, 32] == 1 and fov[0, 0] == 0


def test_downsample_max_side():
    big = np.zeros((1444, 1620, 3), dtype=np.uint8)
    out = downsample_max_side(big, max_side=512)
    assert max(out.shape[:2]) == 512
    assert abs((out.shape[1] / out.shape[0]) - (1620 / 1444)) < 0.01
    small = np.zeros((400, 300, 3), dtype=np.uint8)
    assert downsample_max_side(small, max_side=512).shape == (400, 300, 3)
