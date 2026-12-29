"""512px-normalized region-aware image quality assessment (QC).

Always letterboxes input to qc_size x qc_size (default 512x512) before computing
blur/contrast/exposure metrics so Phase A scales match China-Fundus-CIMT (512px).
Uses predicted OD mask (never GT) with deterministic center-blur fallback.
"""

from __future__ import annotations

import cv2
import numpy as np

from rp01.utils.image import letterbox_mask, letterbox_rgb


def _laplacian_var(gray: np.ndarray, mask: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    vals = lap[mask > 0]
    return float(np.var(vals)) if vals.size > 16 else 0.0


def compute_region_qc(
    rgb: np.ndarray,
    fov_mask: np.ndarray,
    od_mask: np.ndarray | None = None,
    qc_size: int = 512,
) -> dict[str, float]:
    # Constraint 1: always normalize to 512x512 letterbox before computing QC (INTER_AREA avoids aliasing when downscaling)
    interp = cv2.INTER_AREA if max(rgb.shape[:2]) > qc_size else cv2.INTER_LINEAR
    rgb_512, pad_meta = letterbox_rgb(rgb, target_size=qc_size, interpolation=interp)
    fov_512 = (letterbox_mask((fov_mask > 0).astype(np.uint8), target_size=qc_size, pad_meta=pad_meta) > 0).astype(np.uint8)
    gray = cv2.cvtColor(rgb_512, cv2.COLOR_RGB2GRAY)
    green = rgb_512[:, :, 1]

    total_px = float(qc_size * qc_size)
    fov_px = int(fov_512.sum())
    if fov_px == 0:
        return {
            "qc_global_blur": 0.0,
            "qc_center_blur": 0.0,
            "qc_periph_blur": 0.0,
            "qc_od_blur": 0.0,
            "qc_od_detected": 0.0,
            "qc_mean_brightness": 0.0,
            "qc_contrast_std": 0.0,
            "qc_green_contrast_std": 0.0,
            "qc_underexposed_ratio": 1.0,
            "qc_overexposed_ratio": 0.0,
            "qc_fov_ratio": 0.0,
        }

    ys, xs = np.where(fov_512 > 0)
    cy, cx = float(ys.mean()), float(xs.mean())
    r_max = max(1.0, float(np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2).max()))
    yy, xx = np.ogrid[:qc_size, :qc_size]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    center_mask = (fov_512 > 0) & (dist <= 0.55 * r_max)
    periph_mask = (fov_512 > 0) & (dist > 0.55 * r_max)

    global_blur = _laplacian_var(gray, fov_512)
    center_blur = _laplacian_var(gray, center_mask) if center_mask.sum() > 16 else global_blur
    periph_blur = _laplacian_var(gray, periph_mask) if periph_mask.sum() > 16 else global_blur

    # Constraint 2: deterministic fallback when predicted OD mask is absent/empty
    od_detected = 0.0
    od_blur = center_blur
    if od_mask is not None:
        od_512 = (letterbox_mask((od_mask > 0).astype(np.uint8), target_size=qc_size, pad_meta=pad_meta) > 0) & (fov_512 > 0)
        if int(od_512.sum()) > 16:
            od_blur = _laplacian_var(gray, od_512)
            od_detected = 1.0

    roi_vals = gray[fov_512 > 0]
    green_vals = green[fov_512 > 0]

    return {
        "qc_global_blur": global_blur,
        "qc_center_blur": center_blur,
        "qc_periph_blur": periph_blur,
        "qc_od_blur": od_blur,
        "qc_od_detected": od_detected,
        "qc_mean_brightness": float(np.mean(roi_vals)),
        "qc_contrast_std": float(np.std(roi_vals)),
        "qc_green_contrast_std": float(np.std(green_vals)),
        "qc_underexposed_ratio": float(np.mean(roi_vals < 10)),
        "qc_overexposed_ratio": float(np.mean(roi_vals > 245)),
        "qc_fov_ratio": float(fov_px / total_px),
    }
