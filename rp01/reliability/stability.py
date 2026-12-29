"""Unsupervised transformation-stability scoring for expert masks.

Strictly uses discrete pred_mask outputs (never prob_map / class confidence).
For 'av', computes macro-Dice over classes 1 (artery) and 2 (vein) only.
Empty-empty pairs return 1.0 (not NaN) and always log stab_pred_pos_ratio.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _dice_pair(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    pa = (a > 0) & valid
    pb = (b > 0) & valid
    sa = int(pa.sum())
    sb = int(pb.sum())
    if sa == 0 and sb == 0:
        return 1.0
    if sa == 0 or sb == 0:
        return 0.0
    return float((2.0 * int((pa & pb).sum())) / (sa + sb))


def _agreement(branch: str, m1: np.ndarray, m2: np.ndarray, fov: np.ndarray) -> float:
    valid = fov > 0
    if branch == "av":
        # Constraint 4: exclude background class 0
        return float(0.5 * (_dice_pair(m1 == 1, m2 == 1, valid) + _dice_pair(m1 == 2, m2 == 2, valid)))
    if m1.ndim == 2:
        return _dice_pair(m1, m2, valid)
    return float(np.mean([_dice_pair(m1[c], m2[c], valid) for c in range(m1.shape[0])]))


def _gamma_adjust(rgb: np.ndarray, fov: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.array([min(255, max(0, int(round(((i / 255.0) ** gamma) * 255.0)))) for i in range(256)], dtype=np.uint8)
    out = lut[rgb]
    out[fov == 0] = 0
    return out


def compute_transform_stability(
    branch: str,
    expert: Any,
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    perturbations: tuple[str, ...] = ("hflip", "gamma_up", "gamma_down"),
    base_pred_mask: np.ndarray | None = None,
) -> dict[str, float]:
    fov = (fov_mask > 0).astype(np.uint8)
    fov_px = max(1, int(fov.sum()))
    base = base_pred_mask if base_pred_mask is not None else expert.predict(rgb, fov_mask=fov).pred_mask

    if base.ndim == 2:
        pos_ratio = float(np.sum((base > 0) & (fov > 0)) / fov_px)
    else:
        pos_ratio = float(np.mean([np.sum((base[c] > 0) & (fov > 0)) / fov_px for c in range(base.shape[0])]))

    scores: dict[str, float] = {}
    for pert in perturbations:
        if pert == "hflip":
            rgb_p = np.ascontiguousarray(rgb[:, ::-1, :])
            fov_p = np.ascontiguousarray(fov[:, ::-1])
            pred_p = expert.predict(rgb_p, fov_mask=fov_p).pred_mask
            pred_back = pred_p[:, ::-1] if pred_p.ndim == 2 else pred_p[:, :, ::-1]
        elif pert == "gamma_up":
            rgb_p = _gamma_adjust(rgb, fov, gamma=0.85)
            pred_back = expert.predict(rgb_p, fov_mask=fov).pred_mask
        elif pert == "gamma_down":
            rgb_p = _gamma_adjust(rgb, fov, gamma=1.15)
            pred_back = expert.predict(rgb_p, fov_mask=fov).pred_mask
        else:
            raise ValueError(f"Unknown perturbation: {pert!r}")

        scores[f"stab_{pert}_dice"] = _agreement(branch, base, pred_back, fov)

    scores["stab_mean_dice"] = float(np.mean(list(scores.values()))) if scores else 1.0
    scores["stab_pred_pos_ratio"] = pos_ratio
    return scores
