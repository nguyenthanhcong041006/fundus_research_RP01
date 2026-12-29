# RP01 Phase B (CIMT Classification & Reliability-Guided Adaptive Fusion) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` or `superpowers:subagent-driven-development` (after user approval) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the standalone, zero-leakage, Colab-ready Phase B pipeline inside `rp01/` for patient-level binary CIMT classification (`thickness >= 0.9 mm`, 2,903 patients / 5,806 bilateral `512×512` fundus images in `China-Fundus-CIMT`), implementing Reliability-Guided Adaptive Fusion ($s_j = g_j(z_j, r_j)$, $w_j = \text{softmax}_A(s_j)$, $z = \sum_{j \in A} w_j \phi_j(z_j)$), full baselines, parameter-matched ablations, Val-only Temperature Scaling, 2,000× paired patient-level bootstrap CIs with Holm correction, synthetic/real stress-tests, Risk–Coverage curves, and a hard one-shot locked Test guard.

**Architecture:** Two-stage offline extraction + cached fusion architecture. Stage 1 extracts and caches per-eye embeddings/biomarkers (`z_img` from frozen `RETFound` ViT-Large, `z_les` 24-dim lesion + OD/OC biomarkers, `z_ves` 16-dim vessel + A/V + AVR biomarkers), branch reliabilities (`r_img`, `r_les`, `r_ves`), and missing flags (`m_img`, `m_les`, `m_ves`) from the Phase A `ReliabilityEstimator` once on Colab L4/A100 into resumable `.npz` + `.csv` caches (CSV avoids extra `pyarrow` dependency). Stage 2 trains and evaluates all cached baselines plus Adaptive Fusion and its 4 ablation modes across 3 seeds × 5-fold patient-level CV in minutes (even on CPU), alongside a standalone end-to-end bilateral `BMA-Net` baseline on Colab L4/A100.

**Tech Stack:** Python 3.11, PyTorch (`cpu` local tests / `cuda` `bf16` Colab L4 & A100), `timm`, OpenCV, Pillow, NumPy, Pandas, SciPy, scikit-learn, joblib, PyYAML, `pytest`.

**Spec:** [rp01_pipeline_implementation_plan.md](rp01_pipeline_implementation_plan.md), [configs/phase_b.yaml](configs/phase_b.yaml), [phase1_verification_report.md](phase1_verification_report.md), [CONTEXT.md](CONTEXT.md).

---

## User Review Required

> [!NOTE]
> All 4 design decisions are **APPROVED & VERIFIED**:
> 1. **`RETFound` weights & real forward pass (VERIFIED):** `checkpoints/retfound/RETFound_mae_natureCFP.pth` (`3,769.39 MB`, `294` encoder keys loaded with `strict=True` after stripping `mask_token`/`decoder_*`). Real forward pass on `dataset/CMIT/Fundus_CIMT_2903 Dataset/2491006_L.png` verified: `global_pool="token"` → `(1024,) float32 finite=True norm=33.6459 mean=0.02262 std=1.05119`; `global_pool="avg", fc_norm=False` → `(1024,) float32 finite=True norm=16.3659 mean=0.03216 std=0.51042`. Default `global_pool="token"`; real runs fail fast if missing, unit tests use `--mock-retfound`.
> 2. **Branch reliability mapping ($r_{\text{img}}, r_{\text{les}}, r_{\text{ves}}$) (APPROVED):** `lesion` uses Phase A calibrator with predicted `pred_od_mask` (fallback FOV center); `vessel_av` uses conservative `min(r_vessel, r_av)` and `m_vessel | m_av`; `global_image` uses monotonic probability-free `qc_*` composite in `[0, 1]`.
> 3. **Official `BMA-Net` baseline (APPROVED & VERIFIED):** Ported directly from `MultiMeDIA-Oxford/BMA-Net` (`EfficientNetB4_CBAM` with `CBAM(channels=160, reduction=16, kernel_size=7)` + `Dropout2d` after `blocks[4]`, followed by `blocks[5..6]`, `conv_head`, `bn2`, `AdaptiveAvgPool2d(1)` → `1792`-dim/eye; `Siamese_EfficientNetB4_CBAM` concat `3584 -> Dropout -> Linear(3584, 512) -> ReLU -> Dropout -> Linear(512, 1)` returning `(B,)` logits, keeping `freeze`/`unfreeze`/`freeze_cbam`/`unfreeze_cbam`). Verified `timm 1.0.30` `efficientnet_b4`: `AFTER_BLOCK_4=(1, 160, 24, 24)`, `AFTER_CONV_HEAD=(1, 1792, 12, 12)`, `NUM_BLOCKS=7`.
> 4. **Dual-split reporting & one-shot locked Test guard (APPROVED):** Lock and hash both `stratified_80_20` (primary: 581 Test + 2,322 Dev 5-fold CV, 70.75% prevalence) and `official_group_123` (secondary: 2,603 / 200 / 100 with prior-shift warning); gate `--stage test` behind `--unlock-test` + `best_dev_config.json` + one-shot receipt.

---

## Architecture Decisions & Tradeoffs

| Decision | Chosen Option | Alternative Rejected | Rationale |
| :--- | :--- | :--- | :--- |
| Feature extraction vs joint training | Two-stage offline cache + frozen `RETFound` initially (`training.backbone_finetune.enabled: false`) | End-to-end joint fine-tuning of all 5 backbones simultaneously | Matches `configs/phase_b.yaml`; makes 3 seeds × 5 folds × 4 ablations run in minutes (even on CPU) with zero drift across comparisons; end-to-end fine-tuning stays available as a secondary A100 analysis. |
| Vascular & lesion biomarkers | Pure OpenCV / NumPy morphological descriptors (`24`-dim lesion+OD/OC, `16`-dim vessel+A/V+AVR) | Adding `scikit-image` dependency | Matches Phase A environment & avoids introducing a new dependency not installed in `.venv`. |
| Patient-level aggregation & inference unit | Aggregate L/R eye representations via `mean_and_max`; split, scale, and bootstrap strictly by `patient_id` | Eye-level splitting or eye-level bootstrap | Both eyes belong to the same patient and share the same CIMT label; eye-level splitting would leak patient identity. |
| Split & calibration strategy | Report both `stratified_80_20` (primary) and `official_group_123` (secondary) | Official `group=3` only (`n=100`, 50/50) | Official test has wide 95% CI and shifted prior (73.15% train → 50% val/test), which distorts Brier and calibration intercept/slope unless paired with the natural-prevalence holdout. |

---

## Global Constraints

- **READ-ONLY** on `dataset/`, `checkpoints/`, and `MAPLES-DR/`.
- **100% relative / portable paths** in all tracked files (`configs/`, `rp01/`, `tests/`, docs).
- **Zero patient-level leakage:** Every split, CV fold, feature scaler, and bootstrap draw operates strictly on `patient_id` (both L/R eyes always stay together).
- **Zero probability leakage into $r_j$:** Reliability scores never consume CIMT logits, probabilities, entropy, or confidence; only Phase A `qc_*`/`stab_*` calibrator outputs and deterministic `qc_*` rules are allowed.
- **Verified `China-Fundus-CIMT` facts:** `dataset/CMIT/data_info.json` is a JSON dict keyed by `patient_id` string (`2,903` patients, `5,806` `512×512` RGB PNGs in `dataset/CMIT/Fundus_CIMT_2903 Dataset/`), fields `gender` (`0=Female, 1=Male`), `thickness` (`mm`), `label` (`1` iff `thickness >= 0.9`), `group` (`1=Train, 2=Val, 3=Test`), `True_age`, `age`, `right_eye`, `left_eye`. No other clinical variables exist in this release (explicitly noted in the baseline benchmark table).
- **Experiment discipline (`configs/phase_b.yaml`):** 3 seeds `(42, 123, 2025)`, `max_configs_per_family: 20`, early stopping on `val_auroc` (`patience=10`), `loss: bce_with_logits`, `pos_weight_auto: true`, `grad_clip_norm: 1.0`, Val-only Temperature Scaling (`n_bins_ece: 10`), `bootstrap_n: 2000`, `ci_level: 0.95`, `multiple_testing_correction: holm`, one-shot locked Test evaluation.
- **Local CPU test budget:** Full `python -m pytest tests/ -v` must run offline on CPU `.venv` without GPU, network downloads, or `RETFound` weights.
- **Git safety (`AGENTS.md` Rule 1):** Never run `git commit`, `git push`, `git tag`, or branch mutations without explicit user permission in the current turn.

---

## Review Focus

1. **Patient-level leakage across L/R eyes, CV folds, or feature scalers:** Any shared `patient_id` across train/val/test or folds, or scaler fit outside train fold, invalidates results → pinned in `tests/test_splits.py` (pairwise intersections == `set()` across all partitions and folds) and `tests/test_baselines.py` (scaler `mean_`/`scale_` invariant to perturbing `val_ids`).
2. **All branches missing ($A = \emptyset$) on a degraded eye or both eyes:** Masked softmax over an empty set produces `NaN` in forward/backward → pinned in `tests/test_adaptive_fusion.py`: single all-missing eye is excluded from L/R aggregation (`eye_rejected=True`); both eyes all-missing sets `patient_rejected=True` and outputs finite neutral logit `0.0` with finite zero-`NaN` gradients.
3. **Temperature Scaling leaking Train or Test labels:** Fitting $T$ on Train or Test invalidates calibration claims → pinned in `tests/test_phase_b_stats.py` (`TemperatureScaler` fits $T > 0$ strictly on Val logits, reduces Val NLL without `NaN`) and `tests/test_phase_b_e2e.py`.
4. **Official `group=3` prior shift (`73.15%` Train vs `50%` Val/Test):** Distorts Brier score & calibration intercept if reported without natural-prevalence holdout → pinned in `tests/test_splits.py` and `tests/test_phase_b_e2e.py` (both `stratified_80_20` and `official_group_123` emitted with explicit prior-shift warning).
5. **Repeated Test evaluation or tuning budget overflow (`> 20` configs/family):** Violates pre-registered experimental discipline → pinned in `tests/test_train_phase_b.py` (`ValueError` when `len(config_grid) > max_configs_per_family`) and `tests/test_phase_b_e2e.py` (hard refusal of `--stage test` without `--unlock-test`, locked `best_dev_config.json`, and absence of prior `test_evaluation_receipt.json`).

---

## Dependency Graph

```text
Task B1 (PhaseBConfig + CIMT Loader)
   ├──► Task B2 (Locked Dual Patient Splits)
   │       ├──► Task B5 (Bilateral BMA-Net Baseline) ──────────────────┐
   │       │                                                            │
   └──► Task B3 (RETFound + Biomarkers + Cache) [uses Phase A]          │
           ├──► Task B4 (Tabular & Cached Baselines) ────┐              │
           └──► Task B6 (AdaptiveFusionNet & Ablations) ─┤              │
                                                         ▼              │
                                      Task B7 (Dev CV & Ablation Trainer)
                                                         │              │
Task B8 (Calibration + 2000x Bootstrap + Holm) ──────────┼──► Task B9 (Stress-Test, Risk–Coverage & Locked Test CLI)
                                                         │              ▲
                                                         └──────────────┘
```

*Parallelizable pairs:* `B5` can run in parallel with `B3`/`B4`/`B6`; `B8` has zero dependencies on `B1–B7` and can be built at any point before `B9`.

---

## File Structure

```text
configs/
└── phase_b.yaml                   # Already present; schema consumed by PhaseBConfig
rp01/
├── config.py                      # Modify: add PhaseBConfig nested dataclasses + from_yaml()
├── data/
│   ├── cimt_dataset.py            # Create: CIMTPatientRecord, load_cimt_records(), CIMTBilateralImageDataset
│   └── splits.py                  # Create: PatientSplitBundle, dual split builders, SHA-256 lock, zero-leakage guard
├── features/
│   ├── __init__.py                # Create
│   ├── retfound.py                # Create: RETFoundEncoder (real weights fail-fast + explicit mock mode)
│   ├── biomarkers.py              # Create: lesion+OD/OC (24-dim), vessel+A/V (16-dim), global image reliability r_img
│   └── extract_cimt.py            # Create: resumable bilateral cache extractor (.npz + .csv)
├── models/
│   ├── __init__.py                # Create
│   ├── baselines.py               # Create: Constant, Age-Sex, Biomarker, RETFound linear probe
│   ├── bma_net.py                 # Create: standalone bilateral BMA-Net + AMP trainer
│   └── adaptive_fusion.py         # Create: AdaptiveFusionNet (4 ablation modes + empty-set A guard)
├── train_phase_b.py               # Create: 3-seed x 5-fold Dev trainer, budget guard, best_dev_config.json lock
├── evaluation/
│   ├── calibration.py             # Create: Val-only TemperatureScaler, Brier, ECE, cal slope/intercept
│   ├── bootstrap_stats.py         # Create: 2,000x paired patient-level bootstrap + Holm-Bonferroni
│   └── stress_test.py             # Create: synthetic corruption vs real low-QC subgroup, Risk-Coverage/AURC
└── run_phase_b.py                 # Create: CLI (--stage splits|extract|dev|test|all, --unlock-test guard, PHASE_B_REPORT.md)
tests/
├── test_cimt_dataset.py
├── test_splits.py
├── test_biomarkers.py
├── test_baselines.py
├── test_bma_net.py
├── test_adaptive_fusion.py
├── test_train_phase_b.py
├── test_phase_b_stats.py
└── test_phase_b_e2e.py
```

---

## Proposed Changes (9 TDD Tasks, 4 Checkpoints)

### Checkpoint 1 — Foundation & Locked Splits

#### Task B1: `PhaseBConfig` & `China-Fundus-CIMT` Bilateral Loader
- **Estimated scope:** Small (2 code files + 1 test file)
- **Dependencies:** None
- **Files:**
  - Modify: `rp01/config.py`
  - Create: `rp01/data/cimt_dataset.py`
  - Test: `tests/test_cimt_dataset.py`
- **Interfaces:**
  - Consumes: `configs/phase_b.yaml`, `dataset/CMIT/data_info.json`, `dataset/CMIT/Fundus_CIMT_2903 Dataset/`.
  - Produces:
    - `PhaseBConfig` (nested dataclasses matching every section of `configs/phase_b.yaml`: `data`, `splits`, `experiment`, `hardware`, `training.{fusion_head, backbone_finetune}`, `fusion`, `baselines.{tabular_age_sex, retfound, bma_net}`, `calibration`, `evaluation`) with `PhaseBConfig.from_yaml(path: str | Path) -> PhaseBConfig`.
    - `CIMTPatientRecord` dataclass: `patient_id: str`, `label: int`, `thickness: float`, `true_age: float`, `age_norm: float`, `gender: int`, `group: int`, `left_eye_path: Path`, `right_eye_path: Path`.
    - `load_cimt_records(cfg: PhaseBConfig, verify_images: bool = True) -> list[CIMTPatientRecord]` (sorted deterministically by `patient_id`, validates uniqueness and optional file existence).
    - `CIMTBilateralImageDataset(Dataset)` returning `(left_rgb_tensor, right_rgb_tensor, label, patient_id)` resized/letterboxed to `cfg.data.image_size`.
- **Acceptance criteria:**
  - [ ] `PhaseBConfig.from_yaml("configs/phase_b.yaml")` parses every YAML key without dropping fields or defaulting silently.
  - [ ] `load_cimt_records` loads exactly `2,903` unique patients and verifies all `5,806` PNG paths exist with `label == int(thickness >= 0.9)`.
  - [ ] `CIMTBilateralImageDataset` loads valid `(3, 512, 512)` float32 tensors in `[0, 1]` for both eyes.
- [ ] **Step 1: Write failing tests in `tests/test_cimt_dataset.py`**
  - `test_phase_b_config_loads_all_sections`: asserts `cfg.splits.n_folds == 5`, `cfg.experiment.seeds == (42, 123, 2025)`, `cfg.experiment.max_configs_per_family == 20`, `cfg.training.fusion_head.epochs == 50`, `cfg.fusion.proj_dim == 128`, `cfg.evaluation.bootstrap_n == 2000`.
  - `test_load_cimt_records_real_dataset`: asserts `len(records) == 2903`, `len({r.patient_id for r in records}) == 2903`, all `left_eye_path.is_file()` and `right_eye_path.is_file()`, and `r.label == int(r.thickness >= 0.9)` for every record.
  - `test_bilateral_dataset_item_shapes`: checks index `0` returns `(3, 512, 512)` left/right float32 tensors in `[0.0, 1.0]`, binary `int` label, and `str` `patient_id`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_cimt_dataset.py -v`
  - Expected: `FAIL` (`PhaseBConfig` / `load_cimt_records` not defined).
- [ ] **Step 3: Implement `PhaseBConfig` in `rp01/config.py` and `CIMTPatientRecord`, `load_cimt_records`, `CIMTBilateralImageDataset` in `rp01/data/cimt_dataset.py`**
  - Keep `PhaseAConfig` untouched; load images via OpenCV/PIL RGB conversion + `letterbox_rgb` from `rp01.utils.image`.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_cimt_dataset.py -v`
  - Expected: `PASS` (`3/3`).
- [ ] **Step 5: Update `CONTEXT.md`** (Current State + Session Log; do NOT commit/push without user approval).

---

#### Task B2: Immutable Patient-Level Dual-Split Generator
- **Estimated scope:** Small (1 code file + 1 test file)
- **Dependencies:** Task B1
- **Files:**
  - Create: `rp01/data/splits.py`
  - Test: `tests/test_splits.py`
- **Interfaces:**
  - Consumes: `list[CIMTPatientRecord]` from Task B1.
  - Produces:
    - `PatientSplitBundle` dataclass: `mode: str`, `train_ids: list[str]`, `val_ids: list[str]`, `test_ids: list[str]`, `cv_folds: dict[int, tuple[list[str], list[str]]]`, `prior_shift_warning: str | None`, `sha256: str`.
    - `build_stratified_80_20_splits(records: list[CIMTPatientRecord], test_ratio: float = 0.20, n_folds: int = 5, seed: int = 42) -> PatientSplitBundle`
    - `build_official_group_splits(records: list[CIMTPatientRecord], train_group: int = 1, val_group: int = 2, test_group: int = 3) -> PatientSplitBundle`
    - `verify_zero_leakage(bundle: PatientSplitBundle) -> None` (raises `ValueError` on any overlap across train/val/test or within/across CV folds).
    - `save_splits(bundle: PatientSplitBundle, out_dir: str | Path) -> Path` and `load_splits(path: str | Path) -> PatientSplitBundle` (verifies stored `sha256` on load).
- **Acceptance criteria:**
  - [ ] `stratified_80_20` produces `581` held-out Test + `2,322` Dev (5 stratified folds), prevalence within ±1% of `70.75%`.
  - [ ] `official_group_123` produces `2,603` Train / `200` Val / `100` Test and populates `prior_shift_warning` noting the `73.15% -> 50.0%` shift.
  - [ ] Zero `patient_id` overlap verified across all splits/folds; SHA-256 is deterministic across runs and catches tampering on reload.
- [ ] **Step 1: Write failing tests in `tests/test_splits.py`** *(pins Review Focus #1 & #4)*
  - `test_stratified_80_20_counts_prevalence_and_determinism`: asserts `len(test_ids) == 581`, `len(train_ids) == 2322`, `len(cv_folds) == 5`, pos rate within `±0.01` of dataset prevalence, identical `sha256` on two calls, and zero pairwise overlap.
  - `test_official_group_123_counts_and_prior_shift_note`: asserts `2603 / 200 / 100`, disjoint sets, and `prior_shift_warning is not None`.
  - `test_verify_zero_leakage_raises_on_overlap`: injects a duplicated `patient_id` into `val_ids` and asserts `pytest.raises(ValueError)`.
  - `test_save_and_load_splits_validates_sha256`: round-trips via `tmp_path`, then mutates one ID in JSON and asserts `load_splits` raises `ValueError`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_splits.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/data/splits.py`**
  - Use `sklearn.model_selection.StratifiedShuffleSplit` / `StratifiedKFold` sorted by `patient_id` and canonical JSON SHA-256 hashing.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_splits.py -v`
  - Expected: `PASS` (`4/4`).
- [ ] **Step 5: Update `CONTEXT.md`**.

#### Checkpoint 1 Gate
- [ ] `python -m pytest tests/test_cimt_dataset.py tests/test_splits.py -v` GREEN.
- [ ] Real `dataset/CMIT` counts (`2,903` patients, `5,806` images) and zero patient overlap confirmed across both split modes.

---

### Checkpoint 2 — Offline Feature Extraction & Baselines

#### Task B3: `RETFound` Wrapper, Biomarkers & Resumable Feature Cache
- **Estimated scope:** Medium (4 code files + 1 test file)
- **Dependencies:** Task B1 + Phase A (`rp01.experts.wrappers`, `rp01.reliability.{qc,stability,estimator}`, `rp01.evaluation.metrics.compute_vcdr`, `rp01.utils.image.detect_fov_mask`)
- **Files:**
  - Create: `rp01/features/__init__.py`
  - Create: `rp01/features/retfound.py`
  - Create: `rp01/features/biomarkers.py`
  - Create: `rp01/features/extract_cimt.py`
  - Test: `tests/test_biomarkers.py`
- **Interfaces:**
  - Consumes: `load_expert`, `compute_region_qc`, `compute_transform_stability`, `ReliabilityEstimator.load`, `detect_fov_mask`, `compute_vcdr`, `CIMTPatientRecord`.
  - Produces:
    - `RETFoundEncoder(ckpt_path: str | Path | None, device: str = "cpu", use_amp: bool = False, mock: bool = False)` with `.encode(rgb: np.ndarray) -> np.ndarray` (`(1024,) float32`, fails fast with `FileNotFoundError` when `mock=False` and checkpoint missing). Loading lock: read `ckpt["model"]`, strip `mask_token` and `decoder_*` keys, instantiate `timm.create_model("vit_large_patch16_224", num_classes=0, global_pool="token")` (or `fc_norm=False`), and load with `strict=True` (verified `missing=[]` on `checkpoints/retfound/RETFound_mae_natureCFP.pth`).
    - `extract_lesion_od_biomarkers(lesion_mask: np.ndarray, od_oc_mask: np.ndarray, fov_mask: np.ndarray) -> np.ndarray` (`(24,) float32`: per-lesion-channel `[area_ratio, log1p_count, max_cc_ratio, od_norm_mean_dist] × 4` = 16 + 4-quadrant total lesion ratios + `[od_area_ratio, oc_area_ratio, vcdr, od_detected]` = 24; FOV-center fallback when OD absent; zero `NaN`/`Inf`).
    - `extract_vessel_av_biomarkers(vessel_mask: np.ndarray, av_mask: np.ndarray, od_mask: np.ndarray, fov_mask: np.ndarray) -> np.ndarray` (`(16,) float32`: pure NumPy/OpenCV vessel density, distance-transform width mean/p90/std, Sobel orientation/fractal-proxy/edge density, connected component count, artery/vein area ratios, A/V ratio, peripapillary zone ratios around OD or FOV-center fallback; zero `NaN`/`Inf`).
    - `compute_global_image_reliability(qc_dict: dict[str, float], qc_blur_reject: float = 20.0, qc_fov_min: float = 0.20, r_min: float = 0.10) -> tuple[float, bool]` (probability-free monotonic `qc_*` composite in `[0, 1]` + `missing_flag`).
    - `extract_cimt_feature_cache(cfg, records, calibrator, experts, retfound, out_dir, limit: int | None = None, resume: bool = True) -> Path` writing:
      - `patient_features.npz` with float32/bool arrays shaped `[N, 2, ...]` (`eye 0=L, 1=R`): `z_img (N,2,1024)`, `z_les (N,2,24)`, `z_ves (N,2,16)`, `r_branches (N,2,3)` ordered `[global_image, lesion, vessel_av]`, `m_branches (N,2,3)`, `qc_global (N,2,4)` (`blur, brightness, contrast, fov_ratio`).
      - `patient_metadata.csv` indexed aligned with `.npz` rows (`patient_id, label, thickness, true_age, age_norm, gender, group`).
- **Acceptance criteria:**
  - [ ] Exact feature vector shapes `(1024,)`, `(24,)`, `(16,)` with zero `NaN`/`Inf` on empty or all-black masks.
  - [ ] `r_ves == min(r_vessel, r_av)` and `m_ves == (m_vessel or m_av)`; `r_img` decreases monotonically under increasing Gaussian blur.
  - [ ] `RETFoundEncoder` raises `FileNotFoundError` when `mock=False` and weights path does not exist.
  - [ ] `extract_cimt_feature_cache` resumes cleanly from partial checkpoint cache without duplicating patients.
- [ ] **Step 1: Write failing tests in `tests/test_biomarkers.py`**
  - `test_biomarker_shapes_and_empty_mask_safety`: verifies `(24,)` & `(16,)` finite float32 outputs on both populated synthetic masks and empty masks (`od_detected == 0.0`, `vcdr == 0.0`).
  - `test_global_image_reliability_monotonic_with_blur`: blurs synthetic retina with `sigma=(0, 2, 5, 10)` and asserts `r_img` strictly decreases and stays in `[0, 1]`.
  - `test_retfound_fails_fast_when_weights_missing`: asserts `FileNotFoundError` for missing `.pth` with `mock=False`; asserts `(1024,) float32` output with `mock=True`.
  - `test_extract_cimt_cache_and_resume`: runs with 2 synthetic patients + mocked experts/calibrator + `mock=True`, checks `.npz` keys/shapes, asserts `r_ves == np.minimum(r_vessel, r_av)`, re-runs with `resume=True` and asserts identical output without re-calling experts.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_biomarkers.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/features/{__init__,retfound,biomarkers,extract_cimt}.py`**
  - Use pure OpenCV/NumPy (`cv2.connectedComponentsWithStats`, `cv2.distanceTransform`, `cv2.Sobel`); pass predicted `pred_od_mask` (never GT) into `compute_region_qc`.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_biomarkers.py -v`
  - Expected: `PASS` (`4/4`).
- [ ] **Step 5: Update `CONTEXT.md`**.

---

#### Task B4: Tabular & Cached-Feature Baselines
- **Estimated scope:** Small (2 code files + 1 test file)
- **Dependencies:** Tasks B2, B3
- **Files:**
  - Create: `rp01/models/__init__.py`
  - Create: `rp01/models/baselines.py`
  - Test: `tests/test_baselines.py`
- **Interfaces:**
  - Consumes: `patient_features.npz` + `patient_metadata.csv` schema from Task B3, `PatientSplitBundle` from Task B2.
  - Produces:
    - `ConstantBaseline`, `AgeSexBaseline`, `BiomarkerTabularBaseline`, `RETFoundLinearProbe` — each exposes `.fit(X_tr, y_tr)` and `.predict_logits(X) -> np.ndarray`, with `StandardScaler` strictly fit on `X_tr` inside `sklearn.pipeline.Pipeline`.
    - `evaluate_baselines_cv(cache_dir: str | Path, split_bundle: PatientSplitBundle, C_age_sex: float = 1.0, seed: int = 42) -> pd.DataFrame` (reports mean/std `val_auroc`, `val_brier`, `val_nll` across CV folds; notes `"no_other_clinical_vars_in_release"` explicitly).
- **Acceptance criteria:**
  - [ ] Every scaler is fit exclusively on `train_ids` (verified invariant to `val_ids` perturbation).
  - [ ] Constant baseline predicts exact train-fold log-odds $\log(p / (1 - p))$.
  - [ ] All baselines return finite 1D logits `(N,)` and achieve `AUROC > 0.80` on separable synthetic data.
- [ ] **Step 1: Write failing tests in `tests/test_baselines.py`** *(pins Review Focus #1)*
  - `test_scaler_fit_strictly_on_train_only`: perturbs `val` features by `+1e5` and asserts `AgeSexBaseline` predictions on untouched `test` rows are bitwise identical.
  - `test_constant_baseline_matches_train_log_odds`: asserts predicted logit matches `np.log(p / (1 - p))`.
  - `test_evaluate_baselines_cv_separable_synthetic`: writes tiny cache to `tmp_path`, checks all 4 baseline names appear in DataFrame with finite metrics and `AUROC > 0.80`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_baselines.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/models/__init__.py` and `rp01/models/baselines.py`**
  - Patient-level feature helper aggregates bilateral `(N, 2, D)` arrays using `mean_and_max` concatenation `(N, 2*D)` consistently with `AdaptiveFusionNet`.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_baselines.py -v`
  - Expected: `PASS` (`3/3`).
- [ ] **Step 5: Update `CONTEXT.md`**.

---

#### Task B5: Official `BMA-Net` (`MultiMeDIA-Oxford/BMA-Net`) Bilateral Baseline
- **Estimated scope:** Medium (1 code file + 1 test file)
- **Dependencies:** Tasks B1, B2 *(parallelizable with B3/B4/B6)*
- **Files:**
  - Create: `rp01/models/bma_net.py`
  - Test: `tests/test_bma_net.py`
- **Interfaces:**
  - Consumes: `CIMTBilateralImageDataset` from Task B1, `PhaseBConfig.baselines.bma_net` & `hardware`.
  - Produces:
    - `CBAM(channels=160, reduction=16, kernel_size=7)`, `EfficientNetB4_CBAM(backbone, cbam_dropout_rate=0.2)` (inserts `CBAM(160)` + `Dropout2d` after `blocks[4]`, outputs `1792`-dim features per eye).
    - `BMANet(pretrained=True, cbam_dropout_rate=0.2, classifier_dropout_rate1=0.4, classifier_dropout_rate2=0.3, num_classes=1)` (`Siamese_EfficientNetB4_CBAM`: concat `3584 -> Dropout -> Linear(3584, 512) -> ReLU -> Dropout -> Linear(512, num_classes)`, squeezed to `(B,)` when `num_classes==1`; preserves `freeze`, `unfreeze`, `freeze_cbam`, `unfreeze_cbam`).
    - `train_bma_net_fold(cfg: PhaseBConfig, train_loader, val_loader, seed: int, device: str, out_ckpt: str | Path, pretrained: bool = True, epochs: int | None = None) -> dict`.
- **Acceptance criteria:**
  - [ ] Forward/backward on dummy `(2, 3, 380, 380)` pairs produces finite `(2,)` logits and non-zero finite gradients.
  - [ ] `freeze`, `unfreeze`, `freeze_cbam`, `unfreeze_cbam` toggle `requires_grad` accurately.
  - [ ] 1-epoch smoke train on 4 synthetic bilateral samples completes cleanly on CPU and writes checkpoint.
- [ ] **Step 1: Write failing tests in `tests/test_bma_net.py`**
  - `test_bma_net_cbam_forward_backward_and_freeze_api`: `pretrained=False`, asserts shape `(2,)`, finite gradients, and `freeze`/`unfreeze`/`freeze_cbam`/`unfreeze_cbam` behavior.
  - `test_train_bma_net_fold_smoke`: runs 1 epoch on 4 synthetic samples via `TensorDataset` loader, asserts finite `best_val_auroc` and `ckpt_path.is_file()`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_bma_net.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/models/bma_net.py`**
  - Symmetric cross-eye attention pooling over `[f_L, f_R]` followed by LayerNorm + Dropout + linear head.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_bma_net.py -v`
  - Expected: `PASS` (`2/2`).
- [ ] **Step 5: Update `CONTEXT.md`**.

#### Checkpoint 2 Gate
- [ ] `python -m pytest tests/test_biomarkers.py tests/test_baselines.py tests/test_bma_net.py -v` GREEN.
- [ ] Feature cache schema, `RETFound` fail-fast behavior, train-only scalers, and `BMA-Net` bilateral symmetry verified offline on CPU.

---

### Checkpoint 3 — RP01 Adaptive Fusion & Dev Training Engine

#### Task B6: `AdaptiveFusionNet` & 4 Parameter-Matched Ablation Modes
- **Estimated scope:** Medium (1 code file + 1 test file)
- **Dependencies:** Task B3
- **Files:**
  - Create: `rp01/models/adaptive_fusion.py`
  - Test: `tests/test_adaptive_fusion.py`
- **Interfaces:**
  - Consumes: cached branch dimensions `{"global_image": 1024, "lesion": 24, "vessel_av": 16}`.
  - Produces:
    - `FusionOutput` dataclass: `logits: torch.Tensor (B,)`, `weights: torch.Tensor (B, 2, K)`, `eye_rejected: torch.Tensor (B, 2)`, `patient_rejected: torch.Tensor (B,)`.
    - `AdaptiveFusionNet(dims: dict[str, int], proj_dim: int = 128, gating_hidden_dim: int = 64, dropout: float = 0.3, mode: Literal["concat", "equal_weight", "global_qc_gating", "branch_reliability_gating"] = "branch_reliability_gating", eye_aggregation: str = "mean_and_max", demo_dim: int = 0, active_branches: tuple[str, ...] | None = None)`.
    - `forward(branch_feats: dict[str, torch.Tensor], r_branches: torch.Tensor, m_branches: torch.Tensor, qc_global: torch.Tensor, demographics: torch.Tensor | None = None) -> FusionOutput`.
- **Acceptance criteria:**
  - [ ] Implements exact formula $s_j = g_j(z_j, r_j)$, $w_j = \text{softmax}_A(s_j)$, $z = \sum_{j \in A} w_j \phi_j(z_j)$ over available branches $A = \{j \mid \neg m_j\}$.
  - [ ] Missing branches receive exact weight `0.0`; weights across $A$ sum to `1.0`.
  - [ ] All-missing eye ($A = \emptyset$) is excluded from L/R aggregation (`eye_rejected=True`); both eyes all-missing sets `patient_rejected=True`, outputs finite logit `0.0`, and produces zero `NaN` gradients on `.backward()`.
  - [ ] Parameter count of `global_qc_gating` and `branch_reliability_gating` matches within `< 5%`.
- [ ] **Step 1: Write failing tests in `tests/test_adaptive_fusion.py`** *(pins Review Focus #2)*
  - `test_masked_softmax_weights_zero_for_missing_branch`: masks `lesion` on eye 0, asserts `weights[0, 0, 1] == 0.0` and `weights[0, 0].sum() == pytest.approx(1.0, abs=1e-6)`.
  - `test_all_missing_eye_and_patient_safe_no_nan`: sets all `m_branches=True` for eye 0 of sample 0 (expects `eye_rejected[0, 0] == True`, `patient_rejected[0] == False`, finite logit) and for BOTH eyes of sample 1 (expects `patient_rejected[1] == True`, `logits[1] == 0.0`, finite loss & gradients after `.backward()`).
  - `test_parameter_parity_global_qc_vs_branch_reliability`: asserts relative parameter count difference `< 0.05`.
  - `test_all_four_ablation_modes_and_incremental_demographics`: runs forward/backward across `("concat", "equal_weight", "global_qc_gating", "branch_reliability_gating")` with `demo_dim=2` and branch-drop `active_branches=("global_image", "vessel_av")`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_adaptive_fusion.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/models/adaptive_fusion.py`**
  - Replace masked logits via `torch.where(available, s, torch.full_like(s, -1e9))` and zero out rows where `~available.any(dim=-1)` **before** multiplying `w_j * phi_j` so gradients never hit `0 * inf`. Project `qc_global` to scalar summary matching `r_j` gate width for fair parameter parity.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_adaptive_fusion.py -v`
  - Expected: `PASS` (`4/4`).
- [ ] **Step 5: Update `CONTEXT.md`**.

---

#### Task B7: Multi-Seed 5-Fold Dev Trainer & Ablation Engine
- **Estimated scope:** Medium (1 code file + 1 test file)
- **Dependencies:** Tasks B2, B3, B4, B6
- **Files:**
  - Create: `rp01/train_phase_b.py`
  - Test: `tests/test_train_phase_b.py`
- **Interfaces:**
  - Consumes: `PhaseBConfig`, `patient_features.npz` / `patient_metadata.csv`, `PatientSplitBundle`, `AdaptiveFusionNet`, `evaluate_baselines_cv`.
  - Produces:
    - `train_fusion_fold(cfg, cache_arrays, train_idx, val_idx, mode, seed, device, demo_dim=0, hparams=None, out_ckpt=None) -> dict` (computes `pos_weight = n_neg / n_pos` strictly from `train_idx`, fits any feature/demo `StandardScaler` strictly on `train_idx`, uses `BCEWithLogitsLoss`, AdamW, CosineAnnealingLR, `clip_grad_norm_`, early stopping on `val_auroc`, returns `best_val_auroc`, `val_logits`, `val_labels`, `val_patient_ids`, `ckpt_path`).
    - `run_dev_experiments(cfg, cache_dir, split_bundle, output_dir, config_grid=None, modes=None, seeds=None, include_incremental_demo=True) -> dict` (enforces `len(config_grid) <= cfg.experiment.max_configs_per_family`, saves `dev_cv_summary.csv`, `oof_predictions.csv`, fold checkpoints, and locked `best_dev_config.json` containing SHA-256 of config + split SHA-256).
- **Acceptance criteria:**
  - [ ] Raises `ValueError` immediately if `config_grid` exceeds `max_configs_per_family` (`20`).
  - [ ] Saves `dev_cv_summary.csv` covering all 4 ablation modes + baselines + incremental `(+True_age, gender)` run across all configured seeds/folds.
  - [ ] Produces deterministic `best_dev_config.json` with SHA-256 for fixed seed.
- [ ] **Step 1: Write failing tests in `tests/test_train_phase_b.py`** *(pins Review Focus #5)*
  - `test_budget_guard_rejects_over_20_configs`: passes `config_grid=[{}] * 21` and asserts `pytest.raises(ValueError)`.
  - `test_run_dev_experiments_synthetic_smoke`: builds synthetic 40-patient cache + 2-fold split, runs 2 seeds × 2 folds × 4 modes (3 epochs), verifies `dev_cv_summary.csv`, `oof_predictions.csv`, and `best_dev_config.json` exist with valid `sha256` and finite `val_auroc`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_train_phase_b.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/train_phase_b.py`**
  - Keep scalers per fold inside `train_fusion_fold`; skip rejected all-missing patients when computing `val_auroc` while logging `n_patient_rejected`.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_train_phase_b.py -v`
  - Expected: `PASS` (`2/2`).
- [ ] **Step 5: Update `CONTEXT.md`**.

#### Checkpoint 3 Gate
- [ ] `python -m pytest tests/test_adaptive_fusion.py tests/test_train_phase_b.py -v` GREEN.
- [ ] Empty-set $A = \emptyset$ safety, parameter parity, budget guard (`<= 20`), and locked `best_dev_config.json` verified.

---

### Checkpoint 4 — Calibration, Stats, Stress-Test & Locked Test CLI

#### Task B8: Val-Only Temperature Scaling & 2,000× Paired Patient-Level Bootstrap + Holm
- **Estimated scope:** Medium (2 code files + 1 test file)
- **Dependencies:** None *(parallelizable with B1–B7)*
- **Files:**
  - Create: `rp01/evaluation/calibration.py`
  - Create: `rp01/evaluation/bootstrap_stats.py`
  - Test: `tests/test_phase_b_stats.py`
- **Interfaces:**
  - Consumes: 1D NumPy arrays (`logits`, `probs`, `y_true`, `patient_ids`).
  - Produces:
    - `TemperatureScaler` (`fit(val_logits: np.ndarray, val_labels: np.ndarray) -> float` optimizing log-$T$ with L-BFGS on Val NLL so $T > 0$ strictly; `transform(logits: np.ndarray) -> np.ndarray` returning calibrated probabilities).
    - `compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict` (`brier`, `ece`, `cal_intercept`, `cal_slope`, `reliability_bins`).
    - `paired_bootstrap_metric(y_true, scores_a, scores_b, patient_ids, metric_fn, n_boot: int = 2000, ci: float = 0.95, seed: int = 42) -> dict` (`metric_a`, `metric_b`, `diff`, `ci_low`, `ci_high`, `p_value`, `n_boot`).
    - `holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]` (step-down adjusted p-values clipped to `[0, 1]`).
- **Acceptance criteria:**
  - [ ] `TemperatureScaler` recovers `T > 1.5` on overconfident logits (`T_true = 2.5`) and strictly lowers Val NLL and Brier score.
  - [ ] `paired_bootstrap_metric` resamples unique `patient_id` clusters with replacement and returns reproducible 95% CIs bracketing the true effect.
  - [ ] `holm_bonferroni` matches exact textbook step-down values and preserves rank monotonicity.
- [ ] **Step 1: Write failing tests in `tests/test_phase_b_stats.py`** *(pins Review Focus #3)*
  - `test_temperature_scaler_reduces_overconfident_nll_and_brier`: synthesizes logits scaled by `2.5×`, fits strictly on Val, asserts `T > 1.5`, `val_nll_after < val_nll_before`, `brier_after < brier_before`.
  - `test_calibration_metrics_keys_and_bounds`: verifies `0 <= brier <= 1`, `0 <= ece <= 1`, finite `cal_intercept` & `cal_slope`, `len(reliability_bins) == 10`.
  - `test_paired_bootstrap_determinism_and_ci`: verifies `diff`, `ci_low < diff < ci_high` on model A > model B, and exact equality across identical seeds.
  - `test_holm_bonferroni_exact_values`: checks `{"a": 0.01, "b": 0.02, "c": 0.04} -> {"a": 0.03, "b": 0.04, "c": 0.04}`.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_phase_b_stats.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/evaluation/calibration.py` and `rp01/evaluation/bootstrap_stats.py`**
  - Use `scipy.optimize.minimize(..., method="L-BFGS-B")` on `log_t` bounded in `[-4.0, 4.0]` for numerical stability; fit calibration intercept/slope via unregularized logistic regression on logit-transformed clipped probabilities.
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_phase_b_stats.py -v`
  - Expected: `PASS` (`4/4`).
- [ ] **Step 5: Update `CONTEXT.md`**.

---

#### Task B9: Stress-Test, Risk–Coverage & One-Shot Locked Test CLI Runner
- **Estimated scope:** Medium (2 code files + 1 test file)
- **Dependencies:** Tasks B5, B7, B8
- **Files:**
  - Create: `rp01/evaluation/stress_test.py`
  - Create: `rp01/run_phase_b.py`
  - Test: `tests/test_phase_b_e2e.py`
- **Interfaces:**
  - Consumes: `PhaseBConfig`, `PatientSplitBundle`, feature cache, locked `best_dev_config.json`, fold checkpoints, `TemperatureScaler`, `paired_bootstrap_metric`, `holm_bonferroni`.
  - Produces:
    - `run_synthetic_stress_test(model, cache_arrays, test_idx, branch_drops=("lesion", "vessel_av", "global_image"), noise_scales=(0.0, 0.5, 1.0)) -> pd.DataFrame` (strictly tagged `stress_type="synthetic"`).
    - `evaluate_real_low_quality_subgroup(y_true, probs, qc_global_blur, blur_quantile=0.20) -> dict` (strictly tagged `stress_type="real_low_qc"`).
    - `compute_risk_coverage_curve(y_true, probs, reliability_score, coverages=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)) -> tuple[pd.DataFrame, float]` (Error–Retention curve + AURC).
    - CLI `python -m rp01.run_phase_b --config configs/phase_b.yaml --stage {splits,extract,dev,test,all} [--retfound-ckpt PATH] [--mock-retfound] [--limit N] [--unlock-test] [--force-rerun-test]`:
      - `--stage test` **refuses with `PermissionError` / non-zero exit** unless `--unlock-test` is supplied AND `best_dev_config.json` exists AND `test_evaluation_receipt.json` does not already exist (unless `--force-rerun-test` is passed for reproducibility audit).
      - Fits `TemperatureScaler` **strictly on Val logits**, evaluates locked Test **once**, runs paired bootstrap + Holm vs `Age–Sex` and `concat`/`equal_weight`/`global_qc_gating`, emits `test_evaluation_receipt.json`, `test_metrics.json`, `stress_test.csv`, `risk_coverage.csv`, and `PHASE_B_REPORT.md` (dual-split table + prior-shift warning + separate synthetic vs real low-QC tables + rejection rate + TRIPOD+AI checklist).
- **Acceptance criteria:**
  - [ ] `--stage test` fails cleanly without `--unlock-test` and blocks duplicate runs once `test_evaluation_receipt.json` is written.
  - [ ] `PHASE_B_REPORT.md` contains both `stratified_80_20` (primary) and `official_group_123` (secondary with prior-shift note), strictly separated synthetic vs real low-QC stress-test sections, Risk–Coverage AURC, rejection rate, and TRIPOD+AI checklist.
  - [ ] Full end-to-end synthetic pipeline runs on CPU in `< 15s`.
- [ ] **Step 1: Write failing tests in `tests/test_phase_b_e2e.py`** *(pins Review Focus #3, #4, #5)*
  - `test_test_stage_blocked_without_unlock_flag`: runs CLI `--stage test` without `--unlock-test`, asserts non-zero exit and message mentioning `--unlock-test`.
  - `test_test_stage_blocks_second_run_after_receipt`: asserts second `--unlock-test` run fails unless `--force-rerun-test` is explicitly set.
  - `test_phase_b_e2e_synthetic_pipeline`: runs `splits -> extract(mock) -> dev -> test(--unlock-test)` on a 60-patient synthetic cohort in `tmp_path`, asserts `PHASE_B_REPORT.md`, `test_evaluation_receipt.json`, `stress_test.csv` (contains both `"synthetic"` and `"real_low_qc"`), `risk_coverage.csv`, and both split sections (`stratified_80_20`, `official_group_123`) exist.
- [ ] **Step 2: Run pytest to verify FAIL**
  - Run: `python -m pytest tests/test_phase_b_e2e.py -v`
  - Expected: `FAIL`.
- [ ] **Step 3: Implement `rp01/evaluation/stress_test.py` and `rp01/run_phase_b.py`**
  - Keep CLI strictly portable (relative paths only); never import `dataset/CMIT` images during `--stage dev` or `--stage test` (consumes cached `.npz`/`.csv`).
- [ ] **Step 4: Run pytest to verify PASS**
  - Run: `python -m pytest tests/test_phase_b_e2e.py -v`
  - Expected: `PASS` (`3/3`).
- [ ] **Step 5: Run full Phase A + Phase B test suite & check absolute paths**
  - Run: `python -m pytest tests/ -v`
  - Expected: ALL tests GREEN (Phase A `27+` + Phase B `25+`).
- [ ] **Step 6: Update `CONTEXT.md`**.

#### Checkpoint 4 Gate (Complete)
- [ ] Full `python -m pytest tests/ -v` GREEN (Phase A + Phase B, zero failures).
- [ ] Zero hardcoded absolute paths across `configs/`, `rp01/`, `tests/`, and docs.
- [ ] Ready for Google Colab L4/A100 execution.

---

## Risks and Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| `RETFound_mae_natureCFP.pth` missing on fresh Colab runtime | Medium | Present & verified locally at `checkpoints/retfound/RETFound_mae_natureCFP.pth` (`3.77 GB`); upload/mount on Colab or pull via Hugging Face token from `YukunZhou/RETFound_mae_natureCFP`. Explicit `--retfound-ckpt` fails fast on real runs; `--mock-retfound` keeps CPU unit tests offline. |
| Full Phase A Colab run not yet executed | High | Phase B develops and tests cleanly against fixture calibrators; real `extract` stage requires `outputs/phase_a_native/reliability_calibrator.joblib` (and optionally compares `phase_a_sim512`). |
| `512×512` `China-Fundus-CIMT` resolution drop hurts `best_patch_lesion_model` (`2048px` native) | Medium | Run sensitivity comparison using both `phase_a_native` and `phase_a_sim512` calibrators; log `r_les` distribution & rejection rate. |
| Official `group=3` prior shift (`73.15%` Train → `50.0%` Val/Test, `n=100`) | Medium | Dual-split reporting: `stratified_80_20` (`n=581` Test, natural prevalence) is primary for TRIPOD+AI calibration & bootstrap CIs; `official_group_123` is secondary with explicit prior-shift warning. |
| Strong `Age–Sex` confounding in CIMT classification | Medium | Mandatory `Age–Sex` baseline + paired bootstrap ΔAUROC of `AdaptiveFusion + (True_age, gender)` vs `Age–Sex` alone with Holm correction. |

---

## Colab Execution Runbook Preview (Post-Implementation)

```bash
# Prerequisites on Google Colab (L4 24GB for extraction/fusion; A100 40GB for BMA-Net/fine-tuning):
# 1. Ensure Phase A outputs exist at outputs/phase_a_native/reliability_calibrator.joblib
# 2. Place RETFound_mae_natureCFP.pth at checkpoints/retfound/RETFound_mae_natureCFP.pth

# Step 1: Lock both patient-level splits (seconds, CPU/GPU)
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage splits

# Step 2: Resumable offline feature + reliability extraction (L4 24GB, bf16)
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage extract \
  --retfound-ckpt checkpoints/retfound/RETFound_mae_natureCFP.pth

# Step 3: 3-seed x 5-fold Dev CV, baselines, ablations & lock best_dev_config.json (L4/CPU)
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage dev

# Step 4 (Optional secondary / parallel): End-to-end bilateral BMA-Net (A100 40GB recommended)
# Invoked via rp01/models/bma_net.py trainer with identical locked splits

# Step 5: One-shot locked Test evaluation + Val-only Temperature Scaling + 2,000x Bootstrap + Report
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage test --unlock-test
```
