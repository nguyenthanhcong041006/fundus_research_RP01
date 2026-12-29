"""Leakage-guarded offline expert evaluator for RP01 Phase A."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd

from rp01.data.phase_a_datasets import PhaseASample
from rp01.evaluation.metrics import compute_av_metrics, compute_binary_metrics, compute_vcdr
from rp01.utils.image import downsample_max_side

LESION_KEYS = ("ma", "he", "ex", "se")


def _predict_maybe_downsampled(
    expert: Any,
    sample: PhaseASample,
    simulate_cimt_res: int | None = None,
) -> np.ndarray:
    rgb = sample.rgb
    fov = sample.fov_mask
    assert rgb is not None and fov is not None
    orig_h, orig_w = rgb.shape[:2]

    if simulate_cimt_res is not None and max(orig_h, orig_w) > simulate_cimt_res:
        deg_rgb = downsample_max_side(rgb, max_side=simulate_cimt_res)
        deg_fov = cv2.resize(fov.astype(np.uint8), (deg_rgb.shape[1], deg_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        pred_small = expert.predict(deg_rgb, fov_mask=deg_fov).pred_mask
        if pred_small.ndim == 2:
            return cv2.resize(pred_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        return np.stack(
            [cv2.resize(pred_small[c], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) for c in range(pred_small.shape[0])],
            axis=0,
        )
    return expert.predict(rgb, fov_mask=fov).pred_mask


def evaluate_branch_on_samples(
    branch: str,
    expert: Any,
    samples: list[PhaseASample],
    simulate_cimt_res: int | None = None,
) -> pd.DataFrame:
    if branch == "lesion":
        for s in samples:
            if s.dataset == "RETA" or (s.dataset == "IDRiD" and s.split == "train"):
                raise ValueError(
                    f"Data leakage blocked: refusing to evaluate lesion expert on {s.dataset}/{s.split}/{s.image_id}."
                )

    rows: list[dict[str, Any]] = []
    for s in samples:
        assert s.rgb is not None and s.fov_mask is not None
        pred = _predict_maybe_downsampled(expert, s, simulate_cimt_res=simulate_cimt_res)
        row: dict[str, Any] = {
            "branch": branch,
            "dataset": s.dataset,
            "split": s.split,
            "image_id": s.image_id,
            "simulate_cimt_res": simulate_cimt_res if simulate_cimt_res is not None else -1,
        }

        if branch == "vessel":
            m = compute_binary_metrics(pred, s.gt_masks["vessel"], valid_mask=s.fov_mask)
            row.update(m)
            row["primary_dice"] = m["dice"]
            row["fit_reliability"] = bool(not np.isnan(m["dice"]))
            row["is_empty_gt"] = bool(not m["gt_present"])

        elif branch == "av":
            m = compute_av_metrics(
                pred_3class=pred,
                gt_artery=s.gt_masks["artery"],
                gt_vein=s.gt_masks["vein"],
                gt_vessel=s.gt_masks["vessel"],
                valid_mask=s.fov_mask,
                ignore_av_mask=s.ignore_masks.get("av"),
            )
            row.update(m)
            row["primary_dice"] = m["mean_av_dice"]
            row["fit_reliability"] = bool(not np.isnan(m["mean_av_dice"]))
            row["is_empty_gt"] = bool(np.isnan(m["mean_av_dice"]))

        elif branch == "od_oc":
            gt_od = s.gt_masks.get("optic_disc")
            gt_oc = s.gt_masks.get("optic_cup")
            m_od = compute_binary_metrics(pred[0], gt_od, valid_mask=s.fov_mask) if gt_od is not None else {"dice": np.nan, "iou": np.nan}
            row["od_dice"] = m_od["dice"]
            row["od_iou"] = m_od["iou"]
            row["pred_vcdr"] = compute_vcdr(pred[0], pred[1])
            row["gt_vcdr"] = compute_vcdr(gt_od, gt_oc)
            if gt_oc is not None:
                m_oc = compute_binary_metrics(pred[1], gt_oc, valid_mask=s.fov_mask)
                row["cup_dice"] = m_oc["dice"]
                row["cup_iou"] = m_oc["iou"]
                both_ok = not np.isnan(m_od["dice"]) and not np.isnan(m_oc["dice"])
                row["primary_dice"] = float(0.5 * (m_od["dice"] + m_oc["dice"])) if both_ok else np.nan
                row["fit_reliability"] = bool(both_ok)
                row["is_empty_gt"] = False
            else:
                row["cup_dice"] = np.nan
                row["cup_iou"] = np.nan
                # Constraint 3: never mix OD-only targets into mean(OD, OC) reliability fit
                row["primary_dice"] = np.nan
                row["fit_reliability"] = False
                row["is_empty_gt"] = False

        elif branch == "lesion":
            unc = s.ignore_masks.get("lesion_uncertain")
            valid_ign = (s.fov_mask > 0) & (~(unc > 0)) if unc is not None else (s.fov_mask > 0)
            present_dices = []
            present_dices_ign = []
            total_fp_empty = 0
            for c, key in enumerate(LESION_KEYS):
                gt_c = s.gt_masks[key]
                m = compute_binary_metrics(pred[c], gt_c, valid_mask=s.fov_mask)
                row[f"{key}_dice"] = m["dice"]
                row[f"{key}_iou"] = m["iou"]
                row[f"{key}_gt_present"] = m["gt_present"]
                row[f"{key}_pred_pos_px"] = m["pred_positive_px"]
                if m["gt_present"]:
                    present_dices.append(m["dice"])
                else:
                    total_fp_empty += m["pred_positive_px"]
                if unc is not None:
                    mi = compute_binary_metrics(pred[c], gt_c, valid_mask=valid_ign)
                    row[f"{key}_dice_ign_unc"] = mi["dice"]
                    if mi["gt_present"]:
                        present_dices_ign.append(mi["dice"])

            row["empty_ch_fp_px"] = total_fp_empty
            row["n_gt_channels_present"] = len(present_dices)
            if present_dices:
                row["primary_dice"] = float(np.nanmean(present_dices))
                row["is_empty_gt"] = False
                row["fit_reliability"] = True
            else:
                row["primary_dice"] = np.nan
                row["is_empty_gt"] = True
                row["fit_reliability"] = False
            row["primary_dice_ign_unc"] = float(np.nanmean(present_dices_ign)) if present_dices_ign else np.nan
        else:
            raise ValueError(f"Unknown branch: {branch!r}")

        rows.append(row)

    return pd.DataFrame(rows)
