"""Leakage-free dataset loaders for RP01 Phase A.

Cohorts:
  - MAPLES-DR + MESSIDOR (198 deduplicated images; None for missing OpticCup/Macula)
  - IDRiD A. Segmentation (hard guard blocks IDRiD train when task == 'lesion')
  - RETA Train (54 images, binary vessel mask only; test masks are hidden upstream)
  - LES-AV (22 images, pure A/V + ignore mask for crossing (0,255,0) & uncertain (255,255,255))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from rp01.utils.image import detect_fov_mask


@dataclass
class PhaseASample:
    dataset: str
    split: str
    image_id: str
    rgb: np.ndarray | None
    fov_mask: np.ndarray | None
    gt_masks: dict[str, np.ndarray | None] = field(default_factory=dict)
    ignore_masks: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


def _bin(arr: np.ndarray) -> np.ndarray:
    return (arr > 0).astype(np.uint8)


def _load_mask_or_zeros(folder: Path, image_stem: str, shape: tuple[int, int]) -> np.ndarray:
    if not folder.exists():
        return np.zeros(shape, dtype=np.uint8)
    for p in folder.iterdir():
        if p.is_file() and (p.stem == image_stem or p.stem.startswith(f"{image_stem}_")):
            return _bin(np.array(Image.open(p).convert("L")))
    return np.zeros(shape, dtype=np.uint8)


def load_maples_dr_samples(
    additional_data_dir: str | Path,
    messidor_dir: str | Path,
    split: str | list[str] = "all",
    limit: int | None = None,
    metadata_only: bool = False,
) -> list[PhaseASample]:
    add_dir = Path(additional_data_dir)
    if not (add_dir / "dataset_record.yaml").is_file():
        raise FileNotFoundError(
            f"Missing dataset_record.yaml in {add_dir}. "
            "Pass MAPLES-DR_dataset/AdditionalData (refusing silent Figshare download)."
        )
    mes_dir = Path(messidor_dir)
    if not mes_dir.is_dir():
        raise FileNotFoundError(f"MESSIDOR directory not found: {mes_dir}")

    import maples_dr
    from maples_dr.quick_api import GLOBAL_LOADER, load_dataset

    maples_dr.configure(
        maples_dr_path=str(add_dir),
        messidor_path=str(mes_dir),
        resize=False,
        image_format="rgb",
        preprocessing="none",
    )
    ds = load_dataset(split)
    n_total = len(ds) if limit is None else min(len(ds), limit)
    samples: list[PhaseASample] = []
    ann_dir = add_dir / "annotations"

    for idx in range(n_total):
        rec = ds[idx]
        name = rec.name
        has_cup = (ann_dir / "OpticCup" / f"{name}.png").is_file()
        has_macula = (ann_dir / "Macula" / f"{name}.png").is_file()

        if metadata_only:
            samples.append(
                PhaseASample(
                    dataset="MAPLES-DR",
                    split=split if isinstance(split, str) else "custom",
                    image_id=name,
                    rgb=None,
                    fov_mask=None,
                    gt_masks={
                        "optic_cup": np.empty((0, 0), dtype=np.uint8) if has_cup else None,
                        "macula": np.empty((0, 0), dtype=np.uint8) if has_macula else None,
                    },
                    meta={"dr": rec["dr"], "me": rec["me"]},
                )
            )
            continue

        rgb = np.asarray(rec["fundus"], dtype=np.uint8)
        # Use detect_fov_mask directly: maples_dr's rec["mask"] requires optional scikit-image
        fov = detect_fov_mask(rgb, threshold=10)

        bright_unc = _bin(np.asarray(rec["brightUncertains"]))
        red_unc = _bin(np.asarray(rec["redUncertains"]))
        samples.append(
            PhaseASample(
                dataset="MAPLES-DR",
                split=split if isinstance(split, str) else "custom",
                image_id=name,
                rgb=rgb,
                fov_mask=fov,
                gt_masks={
                    "vessel": _bin(np.asarray(rec["vessels"])),
                    "optic_disc": _bin(np.asarray(rec["opticDisc"])),
                    "optic_cup": _bin(np.asarray(rec["opticCup"])) if has_cup else None,
                    "macula": _bin(np.asarray(rec["macula"])) if has_macula else None,
                    "ma": _bin(np.asarray(rec["microaneurysms"])),
                    "he": _bin(np.asarray(rec["hemorrhages"])),
                    "ex": _bin(np.asarray(rec["exudates"])),
                    "se": _bin(np.asarray(rec["cottonWoolSpots"])),
                },
                ignore_masks={
                    "bright_uncertain": bright_unc,
                    "red_uncertain": red_unc,
                    "lesion_uncertain": (bright_unc | red_unc).astype(np.uint8),
                },
                meta={
                    "dr": str(rec["dr"]),
                    "me": str(rec["me"]),
                    "has_optic_cup": has_cup,
                    "has_macula": has_macula,
                },
            )
        )
    return samples


def load_idrid_samples(
    idrid_dir: str | Path,
    split: str = "test",
    task: str = "lesion",
    limit: int | None = None,
) -> list[PhaseASample]:
    if task == "lesion" and split != "test":
        raise ValueError(
            "Refusing to load IDRiD train for lesion evaluation "
            "(data leakage with best_patch_lesion_model.pth)."
        )
    if split not in ("train", "test", "all"):
        raise ValueError(f"Unsupported IDRiD split: {split!r}")

    root = Path(idrid_dir) / "A. Segmentation"
    splits_to_load = ["train", "test"] if split == "all" else [split]
    subdir_map = {"train": "a. Training Set", "test": "b. Testing Set"}
    samples: list[PhaseASample] = []

    for sp in splits_to_load:
        img_dir = root / "1. Original Images" / subdir_map[sp]
        gt_dir = root / "2. All Segmentation Groundtruths" / subdir_map[sp]
        img_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif"})
        for p in img_paths:
            if limit is not None and len(samples) >= limit:
                return samples
            rgb = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
            h, w = rgb.shape[:2]
            fov = detect_fov_mask(rgb, threshold=10)
            gt: dict[str, np.ndarray | None] = {}
            if task == "lesion":
                gt["ma"] = _load_mask_or_zeros(gt_dir / "1. Microaneurysms", p.stem, (h, w))
                gt["he"] = _load_mask_or_zeros(gt_dir / "2. Haemorrhages", p.stem, (h, w))
                gt["ex"] = _load_mask_or_zeros(gt_dir / "3. Hard Exudates", p.stem, (h, w))
                gt["se"] = _load_mask_or_zeros(gt_dir / "4. Soft Exudates", p.stem, (h, w))
            elif task == "od":
                gt["optic_disc"] = _load_mask_or_zeros(gt_dir / "5. Optic Disc", p.stem, (h, w))
                gt["optic_cup"] = None
            else:
                raise ValueError(f"Unsupported IDRiD task: {task!r}")
            samples.append(
                PhaseASample(
                    dataset="IDRiD",
                    split=sp,
                    image_id=p.stem,
                    rgb=rgb,
                    fov_mask=fov,
                    gt_masks=gt,
                )
            )
    return samples


def load_reta_samples(reta_dir: str | Path, limit: int | None = None) -> list[PhaseASample]:
    root = Path(reta_dir) / "images" / "train"
    img_paths = sorted(p for p in (root / "img").iterdir() if p.is_file())
    if limit is not None:
        img_paths = img_paths[:limit]

    samples: list[PhaseASample] = []
    for p in img_paths:
        rgb = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        fov = _load_mask_or_zeros(root / "mask", p.stem, rgb.shape[:2])
        vessel = _load_mask_or_zeros(root / "vessel", p.stem, rgb.shape[:2])
        samples.append(
            PhaseASample(
                dataset="RETA",
                split="train",
                image_id=p.stem,
                rgb=rgb,
                fov_mask=fov,
                gt_masks={"vessel": vessel},
            )
        )
    return samples


def load_les_av_samples(les_av_dir: str | Path, limit: int | None = None) -> list[PhaseASample]:
    root = Path(les_av_dir)
    img_paths = sorted(p for p in (root / "images").iterdir() if p.is_file())
    if limit is not None:
        img_paths = img_paths[:limit]

    meta_by_id: dict[str, dict[str, Any]] = {}
    xlsx = root / "Data.xlsx"
    if xlsx.is_file():
        df = pd.read_excel(xlsx, engine="openpyxl")
        for _, row in df.iterrows():
            meta_by_id[str(int(row["Identifier"]))] = row.to_dict()

    samples: list[PhaseASample] = []
    for p in img_paths:
        stem = p.stem
        rgb = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        # masks/*_mask.gif is palette GIF ('P'); convert to L before thresholding
        fov = _bin(np.array(Image.open(root / "masks" / f"{stem}_mask.gif").convert("L")))
        vessel = _bin(np.array(Image.open(root / "vessel-segmentations" / f"{stem}.png").convert("L")))
        artery = _bin(np.array(Image.open(root / "arteries" / f"{stem}.png").convert("L")))
        vein = _bin(np.array(Image.open(root / "veins" / f"{stem}.png").convert("L")))
        av_rgb = np.array(Image.open(root / "arteries-and-veins" / f"{stem}.png").convert("RGB"))

        crossing = (artery > 0) & (vein > 0)
        uncertain = np.all(av_rgb == np.array([255, 255, 255], dtype=np.uint8), axis=-1)
        ignore_av = (crossing | uncertain).astype(np.uint8)

        samples.append(
            PhaseASample(
                dataset="LES-AV",
                split="external",
                image_id=stem,
                rgb=rgb,
                fov_mask=fov,
                gt_masks={"vessel": vessel, "artery": artery, "vein": vein},
                ignore_masks={"av": ignore_av, "crossing": crossing.astype(np.uint8), "uncertain": uncertain.astype(np.uint8)},
                meta=meta_by_id.get(stem, {}),
            )
        )
    return samples
