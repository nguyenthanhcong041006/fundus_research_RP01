"""China-Fundus-CIMT bilateral patient metadata loader and PyTorch dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from rp01.config import PhaseBConfig
from rp01.utils.image import letterbox_rgb

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class CIMTPatientRecord:
    patient_id: str
    label: int
    thickness: float
    true_age: float
    age_norm: float
    gender: int
    group: int
    left_eye_path: Path
    right_eye_path: Path


def load_cimt_records(cfg: PhaseBConfig, verify_images: bool = True) -> list[CIMTPatientRecord]:
    meta_path = Path(cfg.data.metadata_json)
    images_dir = Path(cfg.data.images_dir)
    if not meta_path.is_file():
        raise FileNotFoundError(f"CIMT metadata JSON not found: {meta_path}")
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    records: list[CIMTPatientRecord] = []
    seen: set[str] = set()
    for pid in sorted(raw.keys()):
        if pid in seen:
            raise ValueError(f"Duplicate patient_id in CIMT metadata: {pid}")
        seen.add(pid)
        entry = raw[pid]
        left_path = images_dir / str(entry["left_eye"])
        right_path = images_dir / str(entry["right_eye"])
        if verify_images:
            if not left_path.is_file():
                raise FileNotFoundError(f"Missing left eye image for {pid}: {left_path}")
            if not right_path.is_file():
                raise FileNotFoundError(f"Missing right eye image for {pid}: {right_path}")
        records.append(
            CIMTPatientRecord(
                patient_id=str(pid),
                label=int(entry["label"]),
                thickness=float(entry["thickness"]),
                true_age=float(entry["True_age"]),
                age_norm=float(entry["age"]),
                gender=int(entry["gender"]),
                group=int(entry["group"]),
                left_eye_path=left_path,
                right_eye_path=right_path,
            )
        )
    return records


def load_rgb_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CIMTBilateralImageDataset(Dataset):
    def __init__(
        self,
        records: list[CIMTPatientRecord],
        image_size: int = 512,
        imagenet_norm: bool = False,
    ):
        self.records = records
        self.image_size = image_size
        self.imagenet_norm = imagenet_norm

    def __len__(self) -> int:
        return len(self.records)

    def _load_tensor(self, path: Path) -> torch.Tensor:
        rgb = load_rgb_image(path)
        if rgb.shape[0] != self.image_size or rgb.shape[1] != self.image_size:
            interp = cv2.INTER_AREA if max(rgb.shape[:2]) > self.image_size else cv2.INTER_LINEAR
            rgb, _ = letterbox_rgb(rgb, target_size=self.image_size, interpolation=interp)
        arr = rgb.astype(np.float32) / 255.0
        if self.imagenet_norm:
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(arr.transpose(2, 0, 1))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
        rec = self.records[idx]
        return (
            self._load_tensor(rec.left_eye_path),
            self._load_tensor(rec.right_eye_path),
            int(rec.label),
            rec.patient_id,
        )
