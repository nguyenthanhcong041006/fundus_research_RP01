import numpy as np
import pytest

from rp01.data.phase_a_datasets import PhaseASample
from rp01.evaluation.eval_experts import evaluate_branch_on_samples
from rp01.evaluation.metrics import compute_av_metrics, compute_binary_metrics, compute_vcdr
from rp01.experts.wrappers import ExpertOutput


class DummyExpert:
    def __init__(self, branch: str, pred_mask: np.ndarray):
        self.branch = branch
        self._pred = pred_mask

    def predict(self, rgb, fov_mask=None):
        return ExpertOutput(prob_map=self._pred.astype(np.float32), pred_mask=self._pred.copy(), pad_meta={})


def test_binary_metrics_exact_values():
    gt = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.uint8)
    pred = np.array([[1, 0, 1, 0], [1, 0, 0, 0]], dtype=np.uint8)
    m = compute_binary_metrics(pred, gt)
    assert m["gt_present"] is True
    assert m["gt_positive_px"] == 3
    assert m["pred_positive_px"] == 3
    assert np.isclose(m["dice"], 2 * 2 / (3 + 3))
    assert np.isclose(m["iou"], 2 / 4)
    assert np.isclose(m["sensitivity"], 2 / 3)
    assert np.isclose(m["specificity"], 4 / 5)
    assert np.isclose(m["precision"], 2 / 3)


def test_binary_metrics_empty_gt_sets_nan_and_tracks_fp():
    gt = np.zeros((4, 4), dtype=np.uint8)
    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, 0] = 1
    m = compute_binary_metrics(pred, gt)
    assert m["gt_present"] is False
    assert np.isnan(m["dice"])
    assert np.isnan(m["iou"])
    assert np.isnan(m["sensitivity"])
    assert np.isnan(m["precision"])
    assert m["pred_positive_px"] == 1
    assert np.isclose(m["specificity"], 15 / 16)


def test_av_metrics_excludes_crossing_and_uncertain_pixels():
    gt_a = np.zeros((4, 4), dtype=np.uint8)
    gt_v = np.zeros((4, 4), dtype=np.uint8)
    gt_a[0, :2] = 1
    gt_v[1, :2] = 1
    # crossing pixel at (2, 0) in both artery and vein; uncertain at (3, 0) in vessel only
    gt_a[2, 0] = 1
    gt_v[2, 0] = 1
    gt_ves = (gt_a | gt_v).astype(np.uint8)
    gt_ves[3, 0] = 1
    ignore = np.zeros((4, 4), dtype=np.uint8)
    ignore[2, 0] = 1
    ignore[3, 0] = 1
    valid = np.ones((4, 4), dtype=np.uint8)

    pred = np.zeros((4, 4), dtype=np.uint8)
    pred[0, :2] = 1  # perfect pure artery
    pred[1, :2] = 2  # perfect pure vein
    # intentionally predict 0 at crossing (2,0) & uncertain (3,0) -> excluded from pure A/V Dice
    m = compute_av_metrics(pred, gt_a, gt_v, gt_ves, valid, ignore)
    assert np.isclose(m["artery_dice"], 1.0)
    assert np.isclose(m["vein_dice"], 1.0)
    assert np.isclose(m["mean_av_dice"], 1.0)
    assert m["artery_dice_raw"] < 1.0
    assert m["vessel_dice"] < 1.0


def test_vcdr_handles_none_and_valid():
    assert compute_vcdr(None, None) is None
    od = np.zeros((20, 20), dtype=np.uint8)
    oc = np.zeros((20, 20), dtype=np.uint8)
    od[2:12, 5:15] = 1  # height 10
    oc[4:9, 7:12] = 1   # height 5
    assert np.isclose(compute_vcdr(od, oc), 0.5)


def test_evaluator_blocks_lesion_on_reta_and_handles_missing_cup_and_empty_gt():
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    fov = np.ones((8, 8), dtype=np.uint8)

    # Leakage guard on RETA
    reta_sample = PhaseASample("RETA", "train", "IDRiD_01", rgb, fov, {"vessel": np.ones((8, 8), dtype=np.uint8)})
    with pytest.raises(ValueError, match="leakage|RETA"):
        evaluate_branch_on_samples("lesion", DummyExpert("lesion", np.zeros((4, 8, 8), dtype=np.uint8)), [reta_sample])

    # OD-only (missing OpticCup) -> fit_reliability=False, primary_dice=NaN
    od_mask = np.zeros((8, 8), dtype=np.uint8)
    od_mask[2:6, 2:6] = 1
    idrid_od = PhaseASample("IDRiD", "test", "IDRiD_55", rgb, fov, {"optic_disc": od_mask, "optic_cup": None})
    df_od = evaluate_branch_on_samples("od_oc", DummyExpert("od_oc", np.stack([od_mask, np.zeros((8, 8), dtype=np.uint8)])), [idrid_od])
    assert bool(df_od.loc[0, "fit_reliability"]) is False
    assert np.isnan(df_od.loc[0, "cup_dice"])
    assert np.isnan(df_od.loc[0, "primary_dice"])
    assert np.isclose(df_od.loc[0, "od_dice"], 1.0)

    # Lesion empty GT -> is_empty_gt=True, fit_reliability=False, primary_dice=NaN
    empty = np.zeros((8, 8), dtype=np.uint8)
    healthy = PhaseASample("MAPLES-DR", "train", "H1", rgb, fov, {"ma": empty, "he": empty, "ex": empty, "se": empty})
    df_les = evaluate_branch_on_samples("lesion", DummyExpert("lesion", np.zeros((4, 8, 8), dtype=np.uint8)), [healthy])
    assert bool(df_les.loc[0, "is_empty_gt"]) is True
    assert bool(df_les.loc[0, "fit_reliability"]) is False
    assert np.isnan(df_les.loc[0, "primary_dice"])
