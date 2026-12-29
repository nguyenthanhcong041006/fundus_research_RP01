from pathlib import Path

import numpy as np
import pytest

from rp01.data.phase_a_datasets import (
    load_idrid_samples,
    load_les_av_samples,
    load_maples_dr_samples,
    load_reta_samples,
)

DATASET_ROOT = Path("dataset")
MAPLES_ADD = DATASET_ROOT / "MAPLES-DR_dataset" / "AdditionalData"
MESSIDOR_DIR = DATASET_ROOT / "MESSIDOR"
IDRID_DIR = DATASET_ROOT / "idrid"
RETA_DIR = DATASET_ROOT / "RETA"
LES_AV_DIR = DATASET_ROOT / "LES-AV"


def test_idrid_lesion_train_leakage_guard():
    with pytest.raises(ValueError, match="leakage|IDRiD train"):
        load_idrid_samples(IDRID_DIR, split="train", task="lesion")


def test_maples_dr_rejects_wrong_dir_without_download():
    with pytest.raises(FileNotFoundError, match="dataset_record.yaml"):
        load_maples_dr_samples(DATASET_ROOT / "MAPLES-DR_dataset", MESSIDOR_DIR, split="train", limit=1)


def test_maples_dr_dedup_and_missing_masks_are_none():
    all_samples = load_maples_dr_samples(MAPLES_ADD, MESSIDOR_DIR, split="all", metadata_only=True)
    assert len(all_samples) == 198
    assert len({s.image_id for s in all_samples}) == 198

    # Check specific image missing macula (20051020_55346_0100_PP)
    mac_missing = load_maples_dr_samples(MAPLES_ADD, MESSIDOR_DIR, split=["20051020_55346_0100_PP"])
    assert len(mac_missing) == 1
    assert mac_missing[0].gt_masks["macula"] is None

    # At least one of the 198 deduplicated images must have optic_cup=None (6 total)
    n_cup_missing = sum(s.gt_masks["optic_cup"] is None for s in all_samples)
    assert n_cup_missing == 6


def test_les_av_loads_all_22_and_handles_crossing_uncertain():
    samples = load_les_av_samples(LES_AV_DIR)
    assert len(samples) == 22
    shapes = {s.rgb.shape[:2] for s in samples}
    assert shapes == {(1444, 1620), (1958, 2196)}
    total_ignore = sum(int(s.ignore_masks["av"].sum()) for s in samples)
    assert total_ignore > 0
    for s in samples:
        assert s.fov_mask.dtype == np.uint8
        pure_a = (s.gt_masks["artery"] > 0) & (~(s.ignore_masks["av"] > 0))
        pure_v = (s.gt_masks["vein"] > 0) & (~(s.ignore_masks["av"] > 0))
        assert not np.any(pure_a & pure_v)


def test_reta_loads_54_train_binary_vessels():
    samples = load_reta_samples(RETA_DIR)
    assert len(samples) == 54
    assert samples[0].dataset == "RETA"
    assert samples[0].split == "train"
    assert set(np.unique(samples[0].gt_masks["vessel"])).issubset({0, 1})
