"""Exact segmentation metrics for Phase A expert validation."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_binary_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    p = pred > 0
    g = gt > 0
    if valid_mask is not None:
        v = valid_mask > 0
        p = p[v]
        g = g[v]
    else:
        p = p.ravel()
        g = g.ravel()

    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    tn = int(np.sum(~p & ~g))

    gt_pos = tp + fn
    pred_pos = tp + fp
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    if gt_pos == 0:
        return {
            "dice": np.nan,
            "iou": np.nan,
            "sensitivity": np.nan,
            "specificity": float(spec),
            "precision": np.nan,
            "gt_positive_px": 0,
            "pred_positive_px": pred_pos,
            "gt_present": False,
        }

    dice = (2.0 * tp) / (2.0 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    sens = tp / gt_pos
    prec = tp / pred_pos if pred_pos > 0 else 0.0
    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "gt_positive_px": gt_pos,
        "pred_positive_px": pred_pos,
        "gt_present": True,
    }


def compute_av_metrics(
    pred_3class: np.ndarray,
    gt_artery: np.ndarray,
    gt_vein: np.ndarray,
    gt_vessel: np.ndarray,
    valid_mask: np.ndarray,
    ignore_av_mask: np.ndarray | None = None,
) -> dict[str, float]:
    valid = valid_mask > 0
    ignore = (ignore_av_mask > 0) if ignore_av_mask is not None else np.zeros_like(valid, dtype=bool)
    pure_valid = valid & (~ignore)

    m_art = compute_binary_metrics(pred_3class == 1, gt_artery, valid_mask=pure_valid)
    m_vein = compute_binary_metrics(pred_3class == 2, gt_vein, valid_mask=pure_valid)
    m_art_raw = compute_binary_metrics(pred_3class == 1, gt_artery, valid_mask=valid)
    m_vein_raw = compute_binary_metrics(pred_3class == 2, gt_vein, valid_mask=valid)
    m_ves = compute_binary_metrics(pred_3class > 0, gt_vessel, valid_mask=valid)

    av_vals = [m_art["dice"], m_vein["dice"]]
    mean_av = float(np.nanmean(av_vals)) if not np.all(np.isnan(av_vals)) else np.nan

    # A/V classification accuracy over pure labeled vessel pixels
    gt_lbl = np.zeros_like(pred_3class, dtype=np.uint8)
    gt_lbl[(gt_artery > 0) & pure_valid] = 1
    gt_lbl[(gt_vein > 0) & pure_valid] = 2
    eval_px = gt_lbl > 0
    av_acc = float(np.mean(pred_3class[eval_px] == gt_lbl[eval_px])) if np.any(eval_px) else np.nan

    return {
        "artery_dice": m_art["dice"],
        "vein_dice": m_vein["dice"],
        "mean_av_dice": mean_av,
        "av_accuracy": av_acc,
        "vessel_dice": m_ves["dice"],
        "vessel_iou": m_ves["iou"],
        "artery_dice_raw": m_art_raw["dice"],
        "vein_dice_raw": m_vein_raw["dice"],
    }


def compute_vcdr(od_mask: np.ndarray | None, oc_mask: np.ndarray | None) -> float | None:
    if od_mask is None or oc_mask is None:
        return None
    od_ys = np.where(od_mask > 0)[0]
    oc_ys = np.where(oc_mask > 0)[0]
    if len(od_ys) == 0 or len(oc_ys) == 0:
        return None
    od_h = float(od_ys.max() - od_ys.min() + 1)
    oc_h = float(oc_ys.max() - oc_ys.min() + 1)
    return oc_h / od_h if od_h > 0 else None
