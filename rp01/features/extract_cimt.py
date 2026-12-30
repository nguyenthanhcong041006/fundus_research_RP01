"""Resumable offline multi-branch feature and reliability extractor for China-Fundus-CIMT."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from rp01.config import PhaseBConfig
from rp01.data.cimt_dataset import CIMTPatientRecord, load_rgb_image
from rp01.features.biomarkers import (
    compute_global_image_reliability,
    extract_lesion_od_biomarkers,
    extract_vessel_av_biomarkers,
)
from rp01.features.retfound import RETFoundEncoder
from rp01.reliability.qc import compute_region_qc
from rp01.reliability.stability import compute_transform_stability
from rp01.utils.image import detect_fov_mask


def _save_cache(
    cache_dir: Path,
    meta_rows: list[dict[str, Any]],
    z_img: list[np.ndarray],
    z_les: list[np.ndarray],
    z_ves: list[np.ndarray],
    r_branches: list[np.ndarray],
    m_branches: list[np.ndarray],
    qc_global: list[np.ndarray],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_dir / "patient_features.npz",
        z_img=np.stack(z_img, axis=0).astype(np.float32),
        z_les=np.stack(z_les, axis=0).astype(np.float32),
        z_ves=np.stack(z_ves, axis=0).astype(np.float32),
        r_branches=np.stack(r_branches, axis=0).astype(np.float32),
        m_branches=np.stack(m_branches, axis=0).astype(bool),
        qc_global=np.stack(qc_global, axis=0).astype(np.float32),
    )
    pd.DataFrame(meta_rows).to_csv(cache_dir / "patient_metadata.csv", index=False)


def _extract_single_eye(
    rgb: np.ndarray,
    experts: dict[str, Any],
    calibrator: Any,
    retfound: RETFoundEncoder,
    qc_size: int = 512,
    qc_blur_reject: float = 20.0,
    qc_fov_min: float = 0.20,
    r_min: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fov = detect_fov_mask(rgb, threshold=10)
    od_oc_mask = experts["od_oc"].predict(rgb, fov_mask=fov).pred_mask
    vessel_mask = experts["vessel"].predict(rgb, fov_mask=fov).pred_mask
    av_mask = experts["av"].predict(rgb, fov_mask=fov).pred_mask
    lesion_mask = experts["lesion"].predict(rgb, fov_mask=fov).pred_mask

    # Strictly pass predicted OD mask (never GT) into compute_region_qc.
    pred_od_mask = od_oc_mask[0] if od_oc_mask.ndim == 3 else od_oc_mask
    qc = compute_region_qc(rgb, fov, od_mask=pred_od_mask, qc_size=qc_size)

    def _predict_branch_rel(branch: str, base_mask: np.ndarray) -> tuple[float, bool]:
        stab = compute_transform_stability(branch, experts[branch], rgb, fov, base_pred_mask=base_mask)
        row_df = pd.DataFrame([{**qc, **stab}])
        r_arr, m_arr = calibrator.predict(row_df, branch)
        return float(np.clip(r_arr[0], 0.0, 1.0)), bool(m_arr[0])

    r_img, m_img = compute_global_image_reliability(qc, qc_blur_reject=qc_blur_reject, qc_fov_min=qc_fov_min, r_min=r_min)
    r_les, m_les = _predict_branch_rel("lesion", lesion_mask)
    r_vessel, m_vessel = _predict_branch_rel("vessel", vessel_mask)
    r_av, m_av = _predict_branch_rel("av", av_mask)

    # Conservative vessel_av combination: requires both vessel & A/V reliable.
    r_ves = float(min(r_vessel, r_av))
    m_ves = bool(m_vessel or m_av)

    z_img = retfound.encode(rgb)
    z_les = extract_lesion_od_biomarkers(lesion_mask, od_oc_mask, fov)
    z_ves = extract_vessel_av_biomarkers(vessel_mask, av_mask, pred_od_mask, fov)
    r_vec = np.array([r_img, r_les, r_ves], dtype=np.float32)
    m_vec = np.array([m_img, m_les, m_ves], dtype=bool)
    qc_vec = np.array(
        [
            qc["qc_global_blur"],
            qc["qc_mean_brightness"],
            qc["qc_contrast_std"],
            qc["qc_fov_ratio"],
        ],
        dtype=np.float32,
    )
    return z_img, z_les, z_ves, r_vec, m_vec, qc_vec


def extract_cimt_feature_cache(
    cfg: PhaseBConfig,
    records: list[CIMTPatientRecord],
    calibrator: Any,
    experts: dict[str, Any],
    retfound: RETFoundEncoder,
    out_dir: str | Path,
    limit: int | None = None,
    resume: bool = True,
    save_every: int = 25,
    qc_blur_reject: float = 20.0,
    qc_fov_min: float = 0.20,
    r_min: float = 0.10,
    show_progress: bool = True,
) -> Path:
    cache_dir = Path(out_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_records = records[:limit] if limit is not None else records

    npz_path = cache_dir / "patient_features.npz"
    csv_path = cache_dir / "patient_metadata.csv"

    meta_rows: list[dict[str, Any]] = []
    z_img_l: list[np.ndarray] = []
    z_les_l: list[np.ndarray] = []
    z_ves_l: list[np.ndarray] = []
    r_b_l: list[np.ndarray] = []
    m_b_l: list[np.ndarray] = []
    qc_l: list[np.ndarray] = []
    done_ids: set[str] = set()

    if resume and npz_path.is_file() and csv_path.is_file():
        existing_df = pd.read_csv(csv_path)
        existing_npz = np.load(npz_path)
        meta_rows = existing_df.to_dict(orient="records")
        done_ids = {str(r["patient_id"]) for r in meta_rows}
        z_img_l = list(existing_npz["z_img"])
        z_les_l = list(existing_npz["z_les"])
        z_ves_l = list(existing_npz["z_ves"])
        r_b_l = list(existing_npz["r_branches"])
        m_b_l = list(existing_npz["m_branches"])
        qc_l = list(existing_npz["qc_global"])

    processed_new = 0
    t0 = time.time()
    iterator = tqdm(target_records, desc="Phase B Extract", unit="patient", disable=not show_progress)
    for rec in iterator:
        if rec.patient_id in done_ids:
            continue
        rgb_l = load_rgb_image(rec.left_eye_path)
        rgb_r = load_rgb_image(rec.right_eye_path)
        el = _extract_single_eye(
            rgb_l, experts, calibrator, retfound,
            qc_size=cfg.data.image_size, qc_blur_reject=qc_blur_reject, qc_fov_min=qc_fov_min, r_min=r_min,
        )
        er = _extract_single_eye(
            rgb_r, experts, calibrator, retfound,
            qc_size=cfg.data.image_size, qc_blur_reject=qc_blur_reject, qc_fov_min=qc_fov_min, r_min=r_min,
        )
        z_img_l.append(np.stack([el[0], er[0]], axis=0))
        z_les_l.append(np.stack([el[1], er[1]], axis=0))
        z_ves_l.append(np.stack([el[2], er[2]], axis=0))
        r_b_l.append(np.stack([el[3], er[3]], axis=0))
        m_b_l.append(np.stack([el[4], er[4]], axis=0))
        qc_l.append(np.stack([el[5], er[5]], axis=0))
        meta_rows.append(
            {
                "patient_id": rec.patient_id,
                "label": int(rec.label),
                "thickness": float(rec.thickness),
                "true_age": float(rec.true_age),
                "age_norm": float(rec.age_norm),
                "gender": int(rec.gender),
                "group": int(rec.group),
            }
        )
        done_ids.add(rec.patient_id)
        processed_new += 1
        if save_every > 0 and processed_new % save_every == 0:
            _save_cache(cache_dir, meta_rows, z_img_l, z_les_l, z_ves_l, r_b_l, m_b_l, qc_l)
            elapsed = max(1e-6, time.time() - t0)
            print(
                f"[extract] {len(done_ids)}/{len(target_records)} patients cached "
                f"({elapsed:.1f}s, {processed_new / elapsed:.2f} pat/s)",
                flush=True,
            )

    if meta_rows and (processed_new > 0 or not npz_path.is_file()):
        _save_cache(cache_dir, meta_rows, z_img_l, z_les_l, z_ves_l, r_b_l, m_b_l, qc_l)
    if show_progress and processed_new > 0:
        elapsed = max(1e-6, time.time() - t0)
        print(
            f"[extract] DONE {len(done_ids)}/{len(target_records)} patients cached "
            f"({elapsed:.1f}s, {processed_new / elapsed:.2f} pat/s)",
            flush=True,
        )
    return cache_dir
