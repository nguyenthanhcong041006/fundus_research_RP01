"""Pure OpenCV/NumPy retinal biomarkers and global QC reliability composite.

Avoids scikit-image dependency and strictly uses predicted masks (never GT)
and probability-free qc_* features.
"""

from __future__ import annotations

import cv2
import numpy as np

from rp01.evaluation.metrics import compute_vcdr


def _fov_anchor_and_radius(fov: np.ndarray, od_mask: np.ndarray | None) -> tuple[float, float, float, float]:
    ys, xs = np.where(fov > 0)
    if ys.size == 0:
        h, w = fov.shape
        return float(w / 2.0), float(h / 2.0), max(1.0, float(min(h, w) / 2.0)), 0.0
    cy_fov, cx_fov = float(ys.mean()), float(xs.mean())
    r_fov = max(1.0, float(np.sqrt((ys - cy_fov) ** 2 + (xs - cx_fov) ** 2).max()))
    if od_mask is not None:
        od_bin = ((od_mask > 0) & (fov > 0)).astype(np.uint8)
        if int(od_bin.sum()) > 8:
            oys, oxs = np.where(od_bin > 0)
            return float(oxs.mean()), float(oys.mean()), r_fov, 1.0
    return cx_fov, cy_fov, r_fov, 0.0


def extract_lesion_od_biomarkers(
    lesion_mask: np.ndarray,
    od_oc_mask: np.ndarray,
    fov_mask: np.ndarray,
) -> np.ndarray:
    """Return 24-dim float32 vector: 4x4 lesion stats + 4 quadrant ratios + 4 OD/OC stats."""
    fov = (fov_mask > 0).astype(np.uint8)
    fov_px = float(max(1, int(fov.sum())))
    od = (od_oc_mask[0] > 0).astype(np.uint8) * fov
    oc = (od_oc_mask[1] > 0).astype(np.uint8) * fov
    ax, ay, r_fov, od_detected = _fov_anchor_and_radius(fov, od)

    feats: list[float] = []
    total_lesion = np.zeros_like(fov, dtype=np.uint8)
    for c in range(4):
        ch = (lesion_mask[c] > 0).astype(np.uint8) * fov
        total_lesion |= ch
        area_ratio = float(ch.sum() / fov_px)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ch, connectivity=8)
        count = max(0, num_labels - 1)
        if count > 0:
            max_cc_ratio = float(stats[1:, cv2.CC_STAT_AREA].max() / fov_px)
            lys, lxs = np.where(ch > 0)
            mean_dist = float(np.sqrt((lxs - ax) ** 2 + (lys - ay) ** 2).mean() / r_fov)
        else:
            max_cc_ratio = 0.0
            mean_dist = 0.0
        feats.extend([area_ratio, float(np.log1p(count)), max_cc_ratio, mean_dist])

    # 4 quadrants relative to anchor (OD center or FOV center fallback)
    h, w = fov.shape
    yy, xx = np.ogrid[:h, :w]
    quads = [
        (yy < ay) & (xx < ax),
        (yy < ay) & (xx >= ax),
        (yy >= ay) & (xx < ax),
        (yy >= ay) & (xx >= ax),
    ]
    for q in quads:
        qf = q & (fov > 0)
        q_px = float(max(1, int(qf.sum())))
        feats.append(float((total_lesion[qf] > 0).sum() / q_px))

    od_area_ratio = float(od.sum() / fov_px)
    oc_area_ratio = float(oc.sum() / fov_px)
    vcdr = compute_vcdr(od, oc) if od_detected > 0.0 else None
    vcdr_val = float(vcdr) if (vcdr is not None and np.isfinite(vcdr)) else 0.0
    feats.extend([od_area_ratio, oc_area_ratio, vcdr_val, od_detected])

    out = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_vessel_av_biomarkers(
    vessel_mask: np.ndarray,
    av_mask: np.ndarray,
    od_mask: np.ndarray,
    fov_mask: np.ndarray,
) -> np.ndarray:
    """Return 16-dim float32 vector: vessel morphology + A/V ratios + peripapillary rings."""
    fov = (fov_mask > 0).astype(np.uint8)
    fov_px = float(max(1, int(fov.sum())))
    ves = (vessel_mask > 0).astype(np.uint8) * fov
    art = (av_mask == 1).astype(np.uint8) * fov
    vein = (av_mask == 2).astype(np.uint8) * fov
    ax, ay, r_fov, od_detected = _fov_anchor_and_radius(fov, od_mask)

    ves_density = float(ves.sum() / fov_px)
    dist_map = cv2.distanceTransform(ves, cv2.DIST_L2, 3)
    ves_d = dist_map[ves > 0] * 2.0
    if ves_d.size > 0:
        w_mean = float(np.mean(ves_d))
        w_p90 = float(np.percentile(ves_d, 90))
        w_std = float(np.std(ves_d))
    else:
        w_mean = w_p90 = w_std = 0.0

    ves_f = ves.astype(np.float32)
    gx = cv2.Sobel(ves_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(ves_f, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    edge_density = float((gmag[fov > 0] > 0.1).mean()) if int(fov.sum()) > 0 else 0.0
    orient_entropy = float(np.std(np.arctan2(gy[gmag > 0.1], gx[gmag > 0.1]))) if np.any(gmag > 0.1) else 0.0

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ves, connectivity=8)
    cc_count = max(0, num_labels - 1)
    max_cc_ratio = float(stats[1:, cv2.CC_STAT_AREA].max() / fov_px) if cc_count > 0 else 0.0

    art_ratio = float(art.sum() / fov_px)
    vein_ratio = float(vein.sum() / fov_px)
    avr_area = float(art_ratio / (vein_ratio + 1e-6)) if (art_ratio + vein_ratio) > 0.0 else 0.0
    art_w = float((cv2.distanceTransform(art, cv2.DIST_L2, 3)[art > 0] * 2.0).mean()) if art.sum() > 0 else 0.0
    vein_w = float((cv2.distanceTransform(vein, cv2.DIST_L2, 3)[vein > 0] * 2.0).mean()) if vein.sum() > 0 else 0.0
    avr_width = float(art_w / (vein_w + 1e-6)) if vein_w > 0.0 else 0.0

    h, w = fov.shape
    yy, xx = np.ogrid[:h, :w]
    dist_norm = np.sqrt((yy - ay) ** 2 + (xx - ax) ** 2) / r_fov
    ring_inner = (fov > 0) & (dist_norm <= 0.35)
    ring_outer = (fov > 0) & (dist_norm > 0.35) & (dist_norm <= 0.70)
    inner_ves = float(ves[ring_inner].mean()) if ring_inner.sum() > 0 else 0.0
    outer_ves = float(ves[ring_outer].mean()) if ring_outer.sum() > 0 else 0.0

    feats = [
        ves_density,
        w_mean,
        w_p90,
        w_std,
        edge_density,
        orient_entropy,
        float(np.log1p(cc_count)),
        max_cc_ratio,
        art_ratio,
        vein_ratio,
        avr_area,
        art_w,
        vein_w,
        avr_width,
        inner_ves,
        outer_ves,
    ]
    out = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_global_image_reliability(
    qc_dict: dict[str, float],
    qc_blur_reject: float = 20.0,
    qc_fov_min: float = 0.20,
    r_min: float = 0.10,
) -> tuple[float, bool]:
    """Probability-free monotonic reliability composite in [0, 1] strictly from qc_*."""
    blur = float(qc_dict.get("qc_global_blur", 0.0))
    contrast = float(qc_dict.get("qc_contrast_std", 0.0))
    fov_ratio = float(qc_dict.get("qc_fov_ratio", 0.0))
    under = float(qc_dict.get("qc_underexposed_ratio", 1.0))
    over = float(qc_dict.get("qc_overexposed_ratio", 0.0))

    # Saturating monotonic transforms keeping r_img strictly in [0, 1].
    s_blur = float(np.clip(blur / (blur + 100.0), 0.0, 1.0)) if blur > 0.0 else 0.0
    s_contrast = float(np.clip(contrast / (contrast + 30.0), 0.0, 1.0)) if contrast > 0.0 else 0.0
    s_fov = float(np.clip(fov_ratio / 0.70, 0.0, 1.0))
    s_exp = float(np.clip(1.0 - (under + over), 0.0, 1.0))

    # Gate contrast/FOV/exposure by blur quality so black-border bleed under heavy defocus never boosts r_img.
    r_img = float(np.clip(s_blur * (0.55 + 0.20 * s_contrast + 0.125 * s_fov + 0.125 * s_exp), 0.0, 1.0))
    missing = (fov_ratio < qc_fov_min) or (blur < qc_blur_reject) or (r_img < r_min)
    return r_img, bool(missing)
