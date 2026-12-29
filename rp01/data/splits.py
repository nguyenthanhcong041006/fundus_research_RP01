"""Immutable patient-level dual-split generator with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from rp01.data.cimt_dataset import CIMTPatientRecord


@dataclass
class PatientSplitBundle:
    mode: str
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    cv_folds: dict[int, tuple[list[str], list[str]]]
    prior_shift_warning: str | None = None
    sha256: str = ""


def _compute_bundle_sha256(
    mode: str,
    train_ids: list[str],
    val_ids: list[str],
    test_ids: list[str],
    cv_folds: dict[int, tuple[list[str], list[str]]],
    prior_shift_warning: str | None,
) -> str:
    payload = {
        "mode": mode,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "cv_folds": {str(k): [v[0], v[1]] for k, v in sorted(cv_folds.items())},
        "prior_shift_warning": prior_shift_warning,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_zero_leakage(bundle: PatientSplitBundle) -> None:
    tr = set(bundle.train_ids)
    va = set(bundle.val_ids)
    te = set(bundle.test_ids)
    if len(tr) != len(bundle.train_ids) or len(va) != len(bundle.val_ids) or len(te) != len(bundle.test_ids):
        raise ValueError("Duplicate patient_id detected within a split partition.")
    if tr & te:
        raise ValueError(f"Patient overlap between train and test: {len(tr & te)}")
    if va & te:
        raise ValueError(f"Patient overlap between val and test: {len(va & te)}")
    if bundle.mode == "official_group_123" and (tr & va):
        raise ValueError(f"Patient overlap between train and val: {len(tr & va)}")

    seen_val_union: set[str] = set()
    for fold_idx, (f_tr, f_va) in bundle.cv_folds.items():
        s_tr, s_va = set(f_tr), set(f_va)
        if s_tr & s_va:
            raise ValueError(f"Patient overlap inside fold {fold_idx}: {len(s_tr & s_va)}")
        if s_tr & te or s_va & te:
            raise ValueError(f"Patient overlap between fold {fold_idx} and test set.")
        if bundle.mode == "stratified_80_20" and (seen_val_union & s_va):
            raise ValueError(f"Patient overlap across CV validation folds at fold {fold_idx}.")
        seen_val_union |= s_va


def build_stratified_80_20_splits(
    records: list[CIMTPatientRecord],
    test_ratio: float = 0.20,
    n_folds: int = 5,
    seed: int = 42,
) -> PatientSplitBundle:
    ordered = sorted(records, key=lambda r: r.patient_id)
    pids = [r.patient_id for r in ordered]
    strat = [f"{r.label}_{r.gender}" for r in ordered]
    # Fallback to label-only stratification if any tiny synthetic cohort has singleton strata.
    if any(strat.count(s) < max(2, n_folds) for s in set(strat)):
        strat = [str(r.label) for r in ordered]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    dev_idx, test_idx = next(splitter.split(pids, strat))
    train_ids = sorted(pids[i] for i in dev_idx)
    test_ids = sorted(pids[i] for i in test_idx)
    dev_strat = [strat[i] for i in sorted(dev_idx)]
    # Ensure stratification key aligns with sorted train_ids.
    strat_map = {pids[i]: strat[i] for i in range(len(pids))}
    dev_strat = [strat_map[pid] for pid in train_ids]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    cv_folds: dict[int, tuple[list[str], list[str]]] = {}
    for k, (f_tr_idx, f_va_idx) in enumerate(skf.split(train_ids, dev_strat)):
        cv_folds[k] = (sorted(train_ids[i] for i in f_tr_idx), sorted(train_ids[i] for i in f_va_idx))

    sha = _compute_bundle_sha256("stratified_80_20", train_ids, [], test_ids, cv_folds, None)
    bundle = PatientSplitBundle(
        mode="stratified_80_20",
        train_ids=train_ids,
        val_ids=[],
        test_ids=test_ids,
        cv_folds=cv_folds,
        prior_shift_warning=None,
        sha256=sha,
    )
    verify_zero_leakage(bundle)
    return bundle


def build_official_group_splits(
    records: list[CIMTPatientRecord],
    train_group: int = 1,
    val_group: int = 2,
    test_group: int = 3,
) -> PatientSplitBundle:
    ordered = sorted(records, key=lambda r: r.patient_id)
    tr_recs = [r for r in ordered if r.group == train_group]
    va_recs = [r for r in ordered if r.group == val_group]
    te_recs = [r for r in ordered if r.group == test_group]

    train_ids = [r.patient_id for r in tr_recs]
    val_ids = [r.patient_id for r in va_recs]
    test_ids = [r.patient_id for r in te_recs]

    tr_prev = (sum(r.label for r in tr_recs) / len(tr_recs)) if tr_recs else 0.0
    va_prev = (sum(r.label for r in va_recs) / len(va_recs)) if va_recs else 0.0
    te_prev = (sum(r.label for r in te_recs) / len(te_recs)) if te_recs else 0.0
    warning: str | None = None
    if abs(tr_prev - te_prev) >= 0.05 or abs(tr_prev - va_prev) >= 0.05:
        warning = (
            f"Prior shift detected in official group split: train={tr_prev:.2%}, "
            f"val={va_prev:.2%}, test={te_prev:.2%}. Brier and calibration intercept "
            f"should be interpreted alongside stratified_80_20 natural prevalence."
        )

    cv_folds = {0: (list(train_ids), list(val_ids))}
    sha = _compute_bundle_sha256("official_group_123", train_ids, val_ids, test_ids, cv_folds, warning)
    bundle = PatientSplitBundle(
        mode="official_group_123",
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        cv_folds=cv_folds,
        prior_shift_warning=warning,
        sha256=sha,
    )
    verify_zero_leakage(bundle)
    return bundle


def save_splits(bundle: PatientSplitBundle, out_dir: str | Path) -> Path:
    verify_zero_leakage(bundle)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{bundle.mode}.json"
    payload = {
        "mode": bundle.mode,
        "train_ids": bundle.train_ids,
        "val_ids": bundle.val_ids,
        "test_ids": bundle.test_ids,
        "cv_folds": {str(k): [v[0], v[1]] for k, v in sorted(bundle.cv_folds.items())},
        "prior_shift_warning": bundle.prior_shift_warning,
        "sha256": bundle.sha256,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_splits(path: str | Path) -> PatientSplitBundle:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cv_folds = {int(k): (list(v[0]), list(v[1])) for k, v in raw["cv_folds"].items()}
    recomputed = _compute_bundle_sha256(
        raw["mode"],
        raw["train_ids"],
        raw["val_ids"],
        raw["test_ids"],
        cv_folds,
        raw.get("prior_shift_warning"),
    )
    if recomputed != raw.get("sha256"):
        raise ValueError(f"Split integrity check failed (sha256 mismatch) for {path}.")
    bundle = PatientSplitBundle(
        mode=raw["mode"],
        train_ids=list(raw["train_ids"]),
        val_ids=list(raw["val_ids"]),
        test_ids=list(raw["test_ids"]),
        cv_folds=cv_folds,
        prior_shift_warning=raw.get("prior_shift_warning"),
        sha256=recomputed,
    )
    verify_zero_leakage(bundle)
    return bundle
