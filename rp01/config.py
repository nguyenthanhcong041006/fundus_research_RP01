"""Phase A configuration dataclass and YAML loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class PhaseAConfig:
    data_root: Path = Path("dataset")
    checkpoints_dir: Path = Path("checkpoints")
    output_dir: Path = Path("outputs/phase_a")
    seed: int = 42

    expert_image_size: int = 512
    vessel_threshold: float = 0.5
    od_oc_threshold: float = 0.5

    lesion_base_size: int = 2048
    lesion_patch_size: int = 512
    lesion_stride: int = 512
    lesion_thresholds: tuple[float, float, float, float] = (0.60, 0.65, 0.55, 0.55)

    qc_size: int = 512
    qc_blur_reject: float = 20.0
    qc_fov_min: float = 0.20
    r_min: float = 0.10

    perturbations: tuple[str, ...] = ("hflip", "gamma_up", "gamma_down")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PhaseAConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            data_root=Path(raw.get("data_root", "dataset")),
            checkpoints_dir=Path(raw.get("checkpoints_dir", "checkpoints")),
            output_dir=Path(raw.get("output_dir", "outputs/phase_a")),
            seed=int(raw.get("seed", 42)),
            expert_image_size=int(raw.get("expert_image_size", 512)),
            vessel_threshold=float(raw.get("vessel_threshold", 0.5)),
            od_oc_threshold=float(raw.get("od_oc_threshold", 0.5)),
            lesion_base_size=int(raw.get("lesion_base_size", 2048)),
            lesion_patch_size=int(raw.get("lesion_patch_size", 512)),
            lesion_stride=int(raw.get("lesion_stride", 512)),
            lesion_thresholds=tuple(float(x) for x in raw.get("lesion_thresholds", (0.60, 0.65, 0.55, 0.55))),
            qc_size=int(raw.get("qc_size", 512)),
            qc_blur_reject=float(raw.get("qc_blur_reject", 20.0)),
            qc_fov_min=float(raw.get("qc_fov_min", 0.20)),
            r_min=float(raw.get("r_min", 0.10)),
            perturbations=tuple(str(p) for p in raw.get("perturbations", ("hflip", "gamma_up", "gamma_down"))),
        )
