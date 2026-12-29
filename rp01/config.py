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
    device: str = "auto"
    amp: str = "bf16"
    branches: tuple[str, ...] = ("vessel", "av", "od_oc", "lesion")
    simulate_cimt_res: int | None = None

    expert_image_size: int = 512
    vessel_threshold: float = 0.5
    od_oc_threshold: float = 0.5

    lesion_base_size: int = 2048
    lesion_patch_size: int = 512
    lesion_stride: int = 512
    lesion_batch_size: int = 4
    lesion_thresholds: tuple[float, float, float, float] = (0.60, 0.65, 0.55, 0.55)

    qc_size: int = 512
    qc_blur_reject: float = 20.0
    qc_fov_min: float = 0.20
    r_min: float = 0.10

    perturbations: tuple[str, ...] = ("hflip", "gamma_up", "gamma_down")

    reliability_cv_splits: int = 5
    reliability_min_samples_gbr: int = 40
    reliability_ridge_alpha: float = 1.0
    reliability_gbr_n_estimators: int = 50
    reliability_gbr_max_depth: int = 2
    reliability_gbr_learning_rate: float = 0.1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PhaseAConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        sim_res = raw.get("simulate_cimt_res", None)
        return cls(
            data_root=Path(raw.get("data_root", "dataset")),
            checkpoints_dir=Path(raw.get("checkpoints_dir", "checkpoints")),
            output_dir=Path(raw.get("output_dir", "outputs/phase_a")),
            seed=int(raw.get("seed", 42)),
            device=str(raw.get("device", "auto")),
            amp=str(raw.get("amp", "bf16")),
            branches=tuple(str(b) for b in raw.get("branches", ("vessel", "av", "od_oc", "lesion"))),
            simulate_cimt_res=int(sim_res) if sim_res is not None else None,
            expert_image_size=int(raw.get("expert_image_size", 512)),
            vessel_threshold=float(raw.get("vessel_threshold", 0.5)),
            od_oc_threshold=float(raw.get("od_oc_threshold", 0.5)),
            lesion_base_size=int(raw.get("lesion_base_size", 2048)),
            lesion_patch_size=int(raw.get("lesion_patch_size", 512)),
            lesion_stride=int(raw.get("lesion_stride", 512)),
            lesion_batch_size=int(raw.get("lesion_batch_size", 4)),
            lesion_thresholds=tuple(float(x) for x in raw.get("lesion_thresholds", (0.60, 0.65, 0.55, 0.55))),
            qc_size=int(raw.get("qc_size", 512)),
            qc_blur_reject=float(raw.get("qc_blur_reject", 20.0)),
            qc_fov_min=float(raw.get("qc_fov_min", 0.20)),
            r_min=float(raw.get("r_min", 0.10)),
            perturbations=tuple(str(p) for p in raw.get("perturbations", ("hflip", "gamma_up", "gamma_down"))),
            reliability_cv_splits=int(raw.get("reliability_cv_splits", 5)),
            reliability_min_samples_gbr=int(raw.get("reliability_min_samples_gbr", 40)),
            reliability_ridge_alpha=float(raw.get("reliability_ridge_alpha", 1.0)),
            reliability_gbr_n_estimators=int(raw.get("reliability_gbr_n_estimators", 50)),
            reliability_gbr_max_depth=int(raw.get("reliability_gbr_max_depth", 2)),
            reliability_gbr_learning_rate=float(raw.get("reliability_gbr_learning_rate", 0.1)),
        )


@dataclass
class PhaseBDataConfig:
    cmit_root: Path = Path("dataset/CMIT")
    metadata_json: Path = Path("dataset/CMIT/data_info.json")
    images_dir: Path = Path("dataset/CMIT/Fundus_CIMT_2903 Dataset")
    image_size: int = 512
    phase_a_calibrator: Path = Path("outputs/phase_a_native/reliability_calibrator.joblib")
    cache_dir: Path = Path("outputs/phase_b/feature_cache")
    output_dir: Path = Path("outputs/phase_b")


@dataclass
class PhaseBSplitsConfig:
    primary_mode: str = "stratified_patient_holdout"
    test_ratio: float = 0.20
    n_folds: int = 5
    official_train_group: int = 1
    official_val_group: int = 2
    official_test_group: int = 3
    report_both_splits: bool = True
    split_seed: int = 42


@dataclass
class PhaseBExperimentConfig:
    seeds: tuple[int, ...] = (42, 123, 2025)
    max_configs_per_family: int = 20


@dataclass
class PhaseBHardwareConfig:
    device: str = "auto"
    amp: str = "bf16"
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class FusionHeadTrainConfig:
    epochs: int = 50
    batch_size: int = 64
    optimizer: str = "adamw"
    lr: float = 1.0e-3
    weight_decay: float = 0.01
    scheduler: str = "cosine"
    min_lr: float = 1.0e-5
    loss: str = "bce_with_logits"
    pos_weight_auto: bool = True
    early_stopping_metric: str = "val_auroc"
    early_stopping_patience: int = 10
    grad_clip_norm: float = 1.0


@dataclass
class BackboneFinetuneConfig:
    enabled: bool = False
    epochs: int = 20
    batch_size: int = 16
    lr: float = 1.0e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 2
    early_stopping_patience: int = 5


@dataclass
class PhaseBTrainingConfig:
    fusion_head: FusionHeadTrainConfig
    backbone_finetune: BackboneFinetuneConfig


@dataclass
class PhaseBFusionConfig:
    proj_dim: int = 128
    gating_hidden_dim: int = 64
    dropout: float = 0.3
    eye_aggregation: str = "mean_and_max"
    branches: tuple[str, ...] = ("global_image", "lesion", "vessel_av")
    add_demographics_in_incremental: tuple[str, ...] = ("True_age", "gender")
    ablation_modes: tuple[str, ...] = (
        "concat",
        "equal_weight",
        "global_qc_gating",
        "branch_reliability_gating",
    )


@dataclass
class TabularAgeSexConfig:
    model: str = "logistic_regression"
    C: float = 1.0


@dataclass
class RETFoundBaselineConfig:
    backbone: str = "vit_large_patch16"
    input_size: int = 224
    freeze_initially: bool = True


@dataclass
class BMANetBaselineConfig:
    input_size: int = 512
    epochs: int = 40
    batch_size: int = 16
    lr: float = 3.0e-4


@dataclass
class PhaseBBaselinesConfig:
    tabular_age_sex: TabularAgeSexConfig
    retfound: RETFoundBaselineConfig
    bma_net: BMANetBaselineConfig


@dataclass
class PhaseBCalibrationConfig:
    method: str = "temperature_scaling"
    fit_split: str = "val_only"
    n_bins_ece: int = 10


@dataclass
class PhaseBEvaluationConfig:
    bootstrap_n: int = 2000
    bootstrap_unit: str = "patient_id"
    ci_level: float = 0.95
    multiple_testing_correction: str = "holm"
    stress_test_blur_sigmas: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0)
    stress_test_branch_drop: tuple[str, ...] = ("lesion", "vessel_av", "global_image")


@dataclass
class PhaseBConfig:
    data: PhaseBDataConfig
    splits: PhaseBSplitsConfig
    experiment: PhaseBExperimentConfig
    hardware: PhaseBHardwareConfig
    training: PhaseBTrainingConfig
    fusion: PhaseBFusionConfig
    baselines: PhaseBBaselinesConfig
    calibration: PhaseBCalibrationConfig
    evaluation: PhaseBEvaluationConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PhaseBConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        d = raw.get("data", {})
        sp = raw.get("splits", {})
        og = sp.get("official_group_split", {})
        ex = raw.get("experiment", {})
        hw = raw.get("hardware", {})
        tr = raw.get("training", {})
        fh = tr.get("fusion_head", {})
        bf = tr.get("backbone_finetune", {})
        fu = raw.get("fusion", {})
        bl = raw.get("baselines", {})
        tab = bl.get("tabular_age_sex", {})
        rf = bl.get("retfound", {})
        bma = bl.get("bma_net", {})
        cal = raw.get("calibration", {})
        ev = raw.get("evaluation", {})
        return cls(
            data=PhaseBDataConfig(
                cmit_root=Path(d.get("cmit_root", "dataset/CMIT")),
                metadata_json=Path(d.get("metadata_json", "dataset/CMIT/data_info.json")),
                images_dir=Path(d.get("images_dir", "dataset/CMIT/Fundus_CIMT_2903 Dataset")),
                image_size=int(d.get("image_size", 512)),
                phase_a_calibrator=Path(d.get("phase_a_calibrator", "outputs/phase_a_native/reliability_calibrator.joblib")),
                cache_dir=Path(d.get("cache_dir", "outputs/phase_b/feature_cache")),
                output_dir=Path(d.get("output_dir", "outputs/phase_b")),
            ),
            splits=PhaseBSplitsConfig(
                primary_mode=str(sp.get("primary_mode", "stratified_patient_holdout")),
                test_ratio=float(sp.get("test_ratio", 0.20)),
                n_folds=int(sp.get("n_folds", 5)),
                official_train_group=int(og.get("train", 1)),
                official_val_group=int(og.get("val", 2)),
                official_test_group=int(og.get("test", 3)),
                report_both_splits=bool(sp.get("report_both_splits", True)),
                split_seed=int(sp.get("split_seed", 42)),
            ),
            experiment=PhaseBExperimentConfig(
                seeds=tuple(int(s) for s in ex.get("seeds", (42, 123, 2025))),
                max_configs_per_family=int(ex.get("max_configs_per_family", 20)),
            ),
            hardware=PhaseBHardwareConfig(
                device=str(hw.get("device", "auto")),
                amp=str(hw.get("amp", "bf16")),
                num_workers=int(hw.get("num_workers", 4)),
                pin_memory=bool(hw.get("pin_memory", True)),
            ),
            training=PhaseBTrainingConfig(
                fusion_head=FusionHeadTrainConfig(
                    epochs=int(fh.get("epochs", 50)),
                    batch_size=int(fh.get("batch_size", 64)),
                    optimizer=str(fh.get("optimizer", "adamw")),
                    lr=float(fh.get("lr", 1.0e-3)),
                    weight_decay=float(fh.get("weight_decay", 0.01)),
                    scheduler=str(fh.get("scheduler", "cosine")),
                    min_lr=float(fh.get("min_lr", 1.0e-5)),
                    loss=str(fh.get("loss", "bce_with_logits")),
                    pos_weight_auto=bool(fh.get("pos_weight_auto", True)),
                    early_stopping_metric=str(fh.get("early_stopping_metric", "val_auroc")),
                    early_stopping_patience=int(fh.get("early_stopping_patience", 10)),
                    grad_clip_norm=float(fh.get("grad_clip_norm", 1.0)),
                ),
                backbone_finetune=BackboneFinetuneConfig(
                    enabled=bool(bf.get("enabled", False)),
                    epochs=int(bf.get("epochs", 20)),
                    batch_size=int(bf.get("batch_size", 16)),
                    lr=float(bf.get("lr", 1.0e-4)),
                    weight_decay=float(bf.get("weight_decay", 0.05)),
                    warmup_epochs=int(bf.get("warmup_epochs", 2)),
                    early_stopping_patience=int(bf.get("early_stopping_patience", 5)),
                ),
            ),
            fusion=PhaseBFusionConfig(
                proj_dim=int(fu.get("proj_dim", 128)),
                gating_hidden_dim=int(fu.get("gating_hidden_dim", 64)),
                dropout=float(fu.get("dropout", 0.3)),
                eye_aggregation=str(fu.get("eye_aggregation", "mean_and_max")),
                branches=tuple(str(b) for b in fu.get("branches", ("global_image", "lesion", "vessel_av"))),
                add_demographics_in_incremental=tuple(
                    str(c) for c in fu.get("add_demographics_in_incremental", ("True_age", "gender"))
                ),
                ablation_modes=tuple(
                    str(m)
                    for m in fu.get(
                        "ablation_modes",
                        ("concat", "equal_weight", "global_qc_gating", "branch_reliability_gating"),
                    )
                ),
            ),
            baselines=PhaseBBaselinesConfig(
                tabular_age_sex=TabularAgeSexConfig(
                    model=str(tab.get("model", "logistic_regression")),
                    C=float(tab.get("C", 1.0)),
                ),
                retfound=RETFoundBaselineConfig(
                    backbone=str(rf.get("backbone", "vit_large_patch16")),
                    input_size=int(rf.get("input_size", 224)),
                    freeze_initially=bool(rf.get("freeze_initially", True)),
                ),
                bma_net=BMANetBaselineConfig(
                    input_size=int(bma.get("input_size", 512)),
                    epochs=int(bma.get("epochs", 40)),
                    batch_size=int(bma.get("batch_size", 16)),
                    lr=float(bma.get("lr", 3.0e-4)),
                ),
            ),
            calibration=PhaseBCalibrationConfig(
                method=str(cal.get("method", "temperature_scaling")),
                fit_split=str(cal.get("fit_split", "val_only")),
                n_bins_ece=int(cal.get("n_bins_ece", 10)),
            ),
            evaluation=PhaseBEvaluationConfig(
                bootstrap_n=int(ev.get("bootstrap_n", 2000)),
                bootstrap_unit=str(ev.get("bootstrap_unit", "patient_id")),
                ci_level=float(ev.get("ci_level", 0.95)),
                multiple_testing_correction=str(ev.get("multiple_testing_correction", "holm")),
                stress_test_blur_sigmas=tuple(float(x) for x in ev.get("stress_test_blur_sigmas", (0.0, 2.0, 4.0, 6.0))),
                stress_test_branch_drop=tuple(
                    str(x) for x in ev.get("stress_test_branch_drop", ("lesion", "vessel_av", "global_image"))
                ),
            ),
        )
