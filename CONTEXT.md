# CONTEXT.md — Persistent Project State for RP01 (`fundus_research_RP01`)

> **Mandatory workflow (see `AGENTS.md`):** Read this file at the start of every session. Update **Current State** and append an entry to **Session Log** after every meaningful change, run, or decision.

---

## 1. Project Overview & Repository
- **Research Project:** **RP01 — Reliability-Guided Adaptive Fusion** for binary classification of carotid intima-media thickness (**CIMT**) from bilateral 2D retinal fundus images.
- **GitHub Remote:** `https://github.com/nguyenthanhcong041006/fundus_research_RP01.git`
- **Branch / Last Pushed Commit:** `main` @ `d8cffd0` (`fix(phase-b): dev v3 natural-prevalence BCE, demo_skip warm-start, rel_scale=0.5`)
- **Key Documents:**
  - `AGENTS.md` — mandatory rules (no unapproved commit/push, always maintain `CONTEXT.md`, relative paths, anti-leakage)
  - `README.md` — English overview, detailed end-to-end RP01 Mermaid pipeline & stage walkthrough, 11 publication figures table, and Colab L4/A100 runbook
  - `phase1_verification_report.md` — final read-only Phase 1 audit sign-off (`GO`, 0 blockers)
  - `implementation_plan.md` — approved Phase A TDD plan (Tasks 1–6)
  - `implementation_plan_phase_b.md` — approved & implemented Phase B TDD plan (Tasks B1–B9, 4 checkpoints)
  - `rp01_pipeline_implementation_plan.md` — full 6-month RP01 roadmap
  - `project_fundus_rp01_context.md` — original RP01 proposal context

---

## 2. Current State

### Phase 1 — Data & Checkpoint Audit: **COMPLETE (`GO`, 0 blockers)**
Verified directly on disk (full details in `phase1_verification_report.md`):
- **`dataset/CMIT/` (`China-Fundus-CIMT` — Phase B target):**
  - 2,903 unique `patient_id` (0 NaN, 0 duplicates), all have both eyes = **5,806** `512×512` RGB PNGs (0 missing/orphan, 0 header errors, 0 decode errors on 100 random images).
  - Official definitions confirmed against *Scientific Data* 04/2025 (`DOI: 10.1038/s41597-025-04930-z`, `github.com/gongajuan/Fundus_CIMT_2903`):
    - `group`: `1 = Train (2,603; 73.15% pos)`, `2 = Val (200; 50/50)`, `3 = Test (100; 50/50)` (pairwise `patient_id` overlap = 0).
    - `gender`: `0 = Female (1,041: 281 normal / 760 thickened)`, `1 = Male (1,862: 568 normal / 1,294 thickened)`.
    - `thickness`: `mm` (`0.5–1.7 mm`); `< 0.9 mm` → `label=0` (849, 29.25%), `>= 0.9 mm` → `label=1` (2,054, 70.75%).
    - `True_age` (13–86) & min-max normalized `age` (`r=1.0`). No other clinical variables in release.
- **`dataset/MAPLES-DR_dataset/` + `dataset/MESSIDOR/`:**
  - `MAPLES-DR_dataset` renamed from `MAPLES-DR` to avoid collision with the cloned `MAPLES-DR/` Python library (`maples-dr 1.0.0`, installed editable with `xlrd 2.0.2` and `rich 15.0.0`).
  - `MESSIDOR` v1 (12 `Base11`..`Base34` dirs, 1,200 images) paired **198/198 (100.00%)** (200 with 2 upstream duplicates excluded via `DatasetSubset.ALL`).
  - Missing masks: **6** images lack `OpticCup` (`134/138` train, `58/60` test) and **1** train image lacks `Macula` (`20051020_55346_0100_PP`) → returned as `None` (never zeros).
  - Note: `maples_dr`'s `rec["mask"]` requires optional `scikit-image`, so `rp01` uses its own OpenCV `detect_fov_mask(rgb, threshold=10)`.
- **`dataset/idrid/` (`IDRiD`):**
  - `A. Segmentation`: 54 train / 27 test (`MA 81`, `HE 80`, `EX 81`, `SE 40`, `OD 81`); `B. Disease Grading` 413/103; `C. Localization` 413/103. No `patient_id` (only `image_id`).
- **`dataset/RETA/`:**
  - 54 train / 27 test (test vessel masks hidden in both `images/test/vessel/` and all 27 test `.mat` files).
  - Confirmed across all 81 `.mat` files: train labels are `('BV', 'M', 'OD')`, test labels are `('M', 'OD')`, and column 2 of `BV.sure_inds` on all 54 train `.mat` files only contains `[1]` → **NO A/V labels**.
  - Matches `IDRiD A. Segmentation` **81/81** (54/54 train, 27/27 test).
  - Decision: no `reta-benchmark.org` submission; `RETA train` (54) used exclusively for external validation of `best_vessel_model.pth`.
- **`dataset/LES-AV/`:**
  - 22/22 images matched across all 6 folders (0 decode errors, 0 shape mismatches; 21 × `1620×1444`, 1 × `2196×1958`).
  - `masks/*_mask.gif` is palette GIF (`mode='P'`, must `.convert('L') > 0`).
  - Pixel convention: `(255,0,0)` pure artery, `(0,0,255)` pure vein, `(0,255,0)` A/V crossing (52,847 overlap px across `arteries/` & `veins/`), `(255,255,255)` uncertain vessel → excluded via `ignore_masks["av"]` when scoring pure A/V Dice.
  - `Data.xlsx`: `22×9`, 0 NaN (`normal=11`, `NTG=6`, `POAG=5`). Known typo: `Identifier=42` has `SBP=412`.
- **`checkpoints/` (6 `.pth` files, pure `OrderedDict` `state_dict`, no metadata):**
  - Active 4 Phase A experts:
    - `vessels/best_vessel_model.pth` → `UNet(3, 1, norm_type="batch")`, 512px, trained on `DRIVE`
    - `artery_vein/best_av_model.pth` → `UNet(3, 3, norm_type="batch")`, 512px, trained on `RITE`
    - `optic_disc_cup/best_od_oc_model.pth` → `UNet(3, 2, norm_type="group", num_groups=8)`, 512px, trained on `REFUGE2` (covers both OD & OC; missing 7th `optic_disc/` file is non-blocking)
    - `lesions/best_patch_lesion_model.pth` → `AttentionUNet(3, 4)`, 2048px Ben Graham `sigma=30` + 512px sliding window, thresholds `(0.60, 0.65, 0.55, 0.55)`, pixel-level 4-class segmentation (`MA, HE, EX, SE`), trained on **`IDRiD train` (54)**
  - Extra 2 classifiers (unused in Phase A): `best_dr_classifier.pth` (EfficientNet-B0, APTOS), `best_odir_classifier.pth` (DenseNet-121, ODIR-5K).
  - Phase B foundation model (downloaded & forward-pass verified): `checkpoints/retfound/RETFound_mae_natureCFP.pth` (`3,769.39 MB`, `dict` keys `['model', 'optimizer', 'epoch', 'scaler', 'args']`, `398` keys in `ckpt['model']`, `294` encoder keys loaded `strict=True` after filtering `mask_token` and `decoder_*`). Real forward pass on `dataset/CMIT/Fundus_CIMT_2903 Dataset/2491006_L.png` (`14.71s` CPU):
    - `global_pool="token"`: `shape=(1024,)`, `float32`, `finite=True`, `norm=33.6459`, `mean=0.02262`, `std=1.05119`.
    - `global_pool="avg", fc_norm=False`: `shape=(1024,)`, `float32`, `finite=True`, `norm=16.3659`, `mean=0.03216`, `std=0.51042`.
    - Default `fc_norm=True` under `global_pool="avg"` drops `norm.weight/bias` and leaves `fc_norm` uninitialized — do NOT use.
- **Phase 1 Reference Excel:** `PHASE1_70_IMAGES_VERIFICATION.xlsx` (3 sheets, myopia 70-image cohort) — technical reference only.
- **Compute Plan:** Local machine is CPU-only (`Intel Iris Xe`, 15.71 GB RAM, `torch 2.15.0+cpu`). Training/full inference runs on **Google Colab (L4 24GB + A100 40/80GB)**.

### Phase A — Offline Expert Validation & Reliability Calibration: **COMPLETE ON COLAB L4 (`bf16`)**
Full Colab L4 runs completed for both `phase_a_native` (`2026-12-30 11:33:23`) and `phase_a_sim512` (`2026-12-30 11:51:58`, `~18.5 min` total), synced to Drive:
- **All 4 anti-leakage / anti-overfit locks confirmed in real outputs:** `od_oc` `n_fit=192` (`IDRiD` 81 OD-only excluded), `av` `model=ridge` (`n_fit=22 < 40`), `lesion` `n_empty_gt_excl=5` (no `IDRiD Train`), and `qc_*` uses `pred_od_mask` only.
- **`phase_a_native` (OOF Spearman ρ vs Global-QC baseline):**
  - `vessel` (`n=274`, `gbr`): `0.8967` vs `0.4580` (MAE `0.0277` vs `0.0732`, Reject `0.4%`); Dice: `MAPLES-DR 0.6131`, `RETA 0.5837`, `LES-AV 0.5551`.
  - `av` (`n=22`, `ridge`): `0.8498` vs `0.8227` (MAE `0.0532` vs `0.0542`, Reject `4.5%`); pure Mean A/V Dice `0.3639` (`A=0.2769`, `V=0.4508`, `A/V Acc=0.2829`).
  - `od_oc` (`n_fit=192/279`, `gbr`): `0.7082` vs `0.1613` (MAE `0.0930` vs `0.2812`, Reject `23.7%`); `MAPLES-DR` OD `0.5405`/Cup `0.3386`/Mean `0.4419`; `IDRiD` OD-only `0.7807`.
  - `lesion` (`n_fit=220/225`, `gbr`): `0.5436` vs `0.3234` (MAE `0.0970` vs `0.1051`, Reject `7.1%`); `IDRiD Test` Primary `0.4588` (MA `0.4072`, HE `0.3535`, EX `0.6516`, SE `0.4241`, Empty FP `11999.4 px`); `MAPLES-DR` Primary `0.1914` (MA `0.2295`, HE `0.0822`, EX `0.3142`, SE `0.0645`, Empty FP `1310.1 px`).
- **`phase_a_sim512` (512px simulated CIMT resolution — OOF ρ vs Global-QC):**
  - `vessel` (`n=274`, `ridge`): `0.9074` vs `0.4454` (Reject `0.4%`); Dice: `MAPLES-DR 0.5959`, `RETA 0.5833`, `LES-AV 0.5455`.
  - `av` (`n=22`, `ridge`): `0.8893` vs `0.8430` (Reject `4.5%`); Mean A/V Dice `0.3593` (`A=0.2761`, `V=0.4426`, `A/V Acc=0.2815`).
  - `od_oc` (`n_fit=192/279`, `gbr`): `0.6954` vs `0.1606` (Reject `22.9%`); `MAPLES-DR` Mean `0.4455`; `IDRiD` OD-only `0.7871`.
  - `lesion` (`n_fit=220/225`, `gbr`): `0.5353` vs `0.2496` (MAE `0.0725` vs `0.0805`, **Reject `45.8%`**); sharp degradation from 512px — `IDRiD Test` Primary `0.4588 -> 0.2940` (`HE 0.3535 -> 0.0806`, `SE 0.4241 -> 0.1385`), `MAPLES-DR` Primary `0.1914 -> 0.0983`.
- **Core RP01 Proof:** Branch-specific `r_j` **beats Global-QC on 4/4 branches in both `native` and `sim512`**.
- **Phase B Decision (Updated for Colab):** Switched `configs/phase_b.yaml` `phase_a_calibrator` to `outputs/phase_a_sim512/reliability_calibrator.joblib` (domain-matched to `512×512` `China-Fundus-CIMT`); added optional `--phase-a-calibrator` and `--lesion-batch-size` (default `16` on CUDA, `4` on CPU) CLI flags in `rp01/run_phase_b.py`. Keep `phase_a_native` for sensitivity comparison.
- Standalone package `rp01/` implemented via TDD across 6 tasks:
  - `configs/phase_a.yaml` (expanded with runtime, `lesion_batch_size`, and `reliability_*` CV/Ridge/GBR params wired into `rp01/config.py`, `estimator.py`, and `run_phase_a.py`), `configs/phase_b.yaml` (training/split/fusion/baseline/calibration/bootstrap config for Phase B)
  - `rp01/config.py`, `rp01/utils/image.py`
  - `rp01/experts/architectures.py`, `rp01/experts/wrappers.py`
  - `rp01/data/phase_a_datasets.py`
  - `rp01/evaluation/metrics.py`, `rp01/evaluation/eval_experts.py`
  - `rp01/reliability/qc.py`, `rp01/reliability/stability.py`, `rp01/reliability/estimator.py`
  - `rp01/run_phase_a.py`
- Locked constraints verified by tests:
  1. `compute_region_qc` always letterboxes to `512×512` (`cv2.INTER_AREA` on downscale); CLI supports `--simulate-cimt-res 512`.
  2. `run_phase_a.py` passes **predicted** `pred_od_mask` (never GT OD) into `compute_region_qc`, with deterministic fallback `qc_od_blur = qc_center_blur`, `qc_od_detected = 0.0`.
  3. `ReliabilityEstimator` locks: `Ridge`-only when `n_fit < 40` (`av` `n=22`), `od_oc` fits `r_j` only on 192 `MAPLES-DR` OD+OC images (`IDRiD` OD-only excluded), `lesion` uses `nanmean` over `gt_present` channels and excludes empty-GT healthy images (logs `n_empty_gt_excluded`).
  4. `compute_transform_stability` computes `av` macro-Dice over classes `1` & `2` only (excludes background `0`); empty–empty returns `1.0` (not `NaN`); always logs `stab_pred_pos_ratio`.
  5. Feature whitelist (`qc_*`, `stab_*`) + `FORBIDDEN_TOKENS` (`prob`, `logit`, `softmax`, `sigmoid`, `entropy`, `confidence`); odd-dim padding tests (`101×199`, `1444×1620`); real-image parity `atol=1e-4` against original training code (via optional `RP01_EYES_REF_DIR` env var).
- All tracked files contain **0 hardcoded absolute paths**.

### Pending / Next Action
1. **Uncommitted local files (awaiting user approval per `AGENTS.md` Rule 1):** governance docs (`AGENTS.md`, `CONTEXT.md`, `implementation_plan_phase_b.md`), Phase A config expansion (`configs/phase_a.yaml`, `rp01/config.py`, `rp01/reliability/estimator.py`, `rp01/run_phase_a.py`, `tests/test_image_utils.py`), and complete **Phase B** implementation (`configs/phase_b.yaml`, `rp01/data/{cimt_dataset,splits}.py`, `rp01/features/{__init__,retfound,biomarkers,extract_cimt}.py`, `rp01/models/{__init__,baselines,bma_net,adaptive_fusion}.py`, `rp01/train_phase_b.py`, `rp01/evaluation/{calibration,bootstrap_stats,stress_test}.py`, `rp01/run_phase_b.py`, and 9 Phase B test files).
2. **Next Colab execution milestone:**
   - **Phase A (Colab L4 24GB):** Run `outputs/phase_a_native/` and `outputs/phase_a_sim512/` using `README.md` Section 4; review both `PHASE_A_REPORT.md` files (`n_cup=192`, `n_empty_gt_excluded`, OOF Spearman ρ vs global QC).
   - **Phase B (Colab L4 24GB / A100 40GB):** Run `splits` → `extract` (with `RETFound_mae_natureCFP.pth` + `outputs/phase_a_native/reliability_calibrator.joblib`) → `dev` (3 seeds × 5 folds) → optional `BMA-Net` baseline (`rp01/models/bma_net.py`) → one-shot `--stage test --unlock-test`.

### Phase B — CIMT Classification & Adaptive Fusion: **DEV v3 COMPLETE (ALL `*_plus_age_sex` > `age_sex`); READY TO UNLOCK TEST**
- **Stage 1 Feature Extraction COMPLETE on Colab L4 (`bf16`, `phase_a_sim512` calibrator):** `2903/2903` patients (`5,806` bilateral `512×512` eyes) extracted & persisted directly to Google Drive (`17379.8s` = `4h49m39s`, `5.99s/patient`, `0.17 pat/s`):
  - `patient_features.npz` (`24 MB`, `24308.4 KB` verified on Drive), `patient_metadata.csv` (`124.4 KB`), `splits/stratified_80_20.json` (`286.1 KB`), 0 NaN (`global_image r=0.433±0.070`, `lesion r=0.246±0.042`, `vessel_av r=0.828±0.118`, missing `0.00/0.00/0.12%`).
- **Stage 2 Dev v2 Results on Colab (4 regularized configs, `8022bcb`, Test LOCKED):**
  - Overfitting cured (`Train Loss 0.38→0.29`, `Val Loss 0.37→0.30` through Epoch 50).
  - Image-only fusions: `concat 0.8065±0.0158` (`hp=3`), `equal_weight 0.8038±0.0191`, `branch_reliability_gating 0.8022±0.0165`, `global_qc_gating 0.8021±0.0183` (vs `retfound_linear 0.7420`, `biomarkers 0.7496`).
  - `*_plus_age_sex` lagged `age_sex` (`0.8485±0.0248`, Brier `0.1373`, NLL `0.4270`): `equal_weight_plus_age_sex 0.8347±0.0251` (Brier `0.1692`, NLL `0.5158`, peaking Ep 49/50), `branch_reliability_gating_plus_age_sex 0.8178±0.0347` (Brier `0.1888`).
- **Dev-Only Diagnostic (directly from Drive `oof_predictions.csv`, Test untouched):**
  - `concat (hp=3)`: `corr(vis,age)=0.825` | `Vis=0.8106` | `AgeSex=0.8485 (Brier=0.1373)` | `AgeSex+Vis=0.8495 (Brier=0.1374, +0.0011)`
  - `equal_weight (hp=3)`: `corr(vis,age)=0.833` | `Vis=0.8081` | `AgeSex+Vis=0.8490 (Brier=0.1374, +0.0005)`
  - `branch_reliability_gating (hp=3)`: `corr(vis,age)=0.821` | `Vis=0.8060` | `AgeSex+Vis=0.8490 (Brier=0.1374, +0.0005)`
  - `global_qc_gating (hp=3)`: `corr(vis,age)=0.829` | `Vis=0.8060` | `AgeSex+Vis=0.8489 (Brier=0.1374, +0.0004)`
- **Stage 2 Dev v3 Results on Colab (`d8cffd0`, Test LOCKED — ALL 8 `*_plus_age_sex` configs beat `age_sex` on AUROC, Brier & NLL!):**
  - `equal_weight_plus_age_sex (hp=1)`: **`0.8511 ± 0.0234`**, Brier **`0.1371`**, NLL **`0.4258`** (locked best model).
  - `branch_reliability_gating_plus_age_sex (hp=0)`: **`0.8507 ± 0.0238`**, Brier **`0.1372`**, NLL **`0.4262`**.
  - `age_sex`: `0.8485 ± 0.0248`, Brier `0.1373`, NLL `0.4270`.
  - Image-only: `concat 0.8043±0.0168` (`hp=3`), `equal_weight 0.8039±0.0186` (`hp=3`), `branch_reliability_gating 0.8012±0.0182` (`hp=2`, Brier `0.1595`), `global_qc_gating 0.8007±0.0201` (`hp=3`) vs `biomarkers 0.7496`, `retfound_linear 0.7420`.
- **Test-Stage Reporting Polish (Option 1 — no Dev re-run needed):**
  - `rp01/run_phase_b.py` + `rp01/evaluation/plots.py`: keep locked `best_model = equal_weight_plus_age_sex` unchanged, record `comparator_test_metrics` (incl. `age_sex` and all saved ablation checkpoints) in `test_metrics.json` & `PHASE_B_REPORT.md`, run dual-model synthetic stress-test (`equal_weight_plus_age_sex` vs `branch_reliability_gating_plus_age_sex`) with `model` column in `stress_test.csv`, and plot `gating_weights_distribution.png` from `branch_reliability_gating_plus_age_sex` (`gating_weights_source`).
  - Verified: `<eyes-venv>\Scripts\python.exe -m pytest tests/ -v` → **`59 passed, 1 skipped, 16 warnings in 148.37s`**.
- **Next milestone:** Run one-shot `--stage test --unlock-test` on Colab L4 (~30s) and inspect `PHASE_B_REPORT.md` + all 9 publication figures.
- Implemented all 9 TDD tasks (`B1–B9`) across 4 checkpoints with **0 hardcoded absolute paths** across all `53` source/config/doc files (`PATH_CHECK=CLEAN`):
  - **B1:** `PhaseBConfig` (nested dataclasses parsing all `configs/phase_b.yaml` sections) + `CIMTPatientRecord`/`load_cimt_records`/`CIMTBilateralImageDataset` (`2,903` patients, `5,806` verified files).
  - **B2:** `PatientSplitBundle`, `build_stratified_80_20_splits` (`581` Test / `2,322` Dev, 5-fold stratified), `build_official_group_splits` (`2,603 / 200 / 100` with dynamic prior-shift warning), `verify_zero_leakage`, SHA-256 lock on save/load.
  - **B3:** `RETFoundEncoder` (`strict=True` on `294` keys, fail-fast on missing weights, `--mock-retfound` for CPU tests), pure OpenCV/NumPy `extract_lesion_od_biomarkers` `(24,)` & `extract_vessel_av_biomarkers` `(16,)`, monotonic blur-gated `compute_global_image_reliability`, resumable `extract_cimt_feature_cache` (`.npz` + `.csv`; `r_ves = min(r_vessel, r_av)`, `m_ves = m_vessel | m_av`, predicted `pred_od_mask` only).
  - **B4:** `ConstantBaseline`, `AgeSexBaseline`, `BiomarkerTabularBaseline`, `RETFoundLinearProbe` (strict train-only `StandardScaler`) + `evaluate_baselines_cv`.
  - **B5:** Official `MultiMeDIA-Oxford/BMA-Net` port (`CBAM(160, 16, 7)` + `Dropout2d` after `efficientnet_b4.blocks[4]`, `EfficientNetB4_CBAM` `1792`-dim/eye, `BMANet` `3584 -> 512 -> 1`, `freeze`/`unfreeze`/`freeze_cbam`/`unfreeze_cbam`) + AMP `train_bma_net_fold`.
  - **B6:** `AdaptiveFusionNet` (`concat`, `equal_weight`, `global_qc_gating`, `branch_reliability_gating`, parameter parity `< 5%`, empty-set $A = \emptyset$ guard with zero `NaN` in forward/backward, incremental `demo_dim=2`).
  - **B7:** `train_fusion_fold` + `run_dev_experiments` (train-only scalers saved in checkpoints, auto `pos_weight`, budget guard `<= 20`, `dev_cv_summary.csv`, `oof_predictions.csv`, SHA-256 locked `best_dev_config.json`).
  - **B8:** Val-only `TemperatureScaler` (`L-BFGS-B`), `compute_calibration_metrics` (Brier, ECE, slope/intercept), `paired_bootstrap_metric` (patient-level clusters), `holm_bonferroni`.
  - **B9:** `run_synthetic_stress_test` (`stress_type="synthetic"`), `evaluate_real_low_quality_subgroup` (`stress_type="real_low_qc"`), `compute_risk_coverage_curve` (AURC), CLI `python -m rp01.run_phase_b` (hard `--unlock-test` + `test_evaluation_receipt.json` one-shot guard + dual-split `PHASE_B_REPORT.md` with TRIPOD+AI checklist).
  - **Plots, Epoch History & Progress UX (11 publication PNGs):** `rp01/evaluation/plots.py` (headless `Agg`, 300 DPI PNGs): Phase A `2` (`phase_a_reliability_scatter.png`, `phase_a_rj_vs_global_qc.png`) + Phase B `9` (`learning_curves.png`, `ablation_comparison.png`, `bootstrap_delta_auroc_forest.png`, `roc_and_pr_curves.png`, `calibration_reliability_diagram.png`, `clinical_decision_curve.png`, `stress_test_and_risk_coverage.png`, `gating_weights_distribution.png`, `subgroup_sensitivity_analysis.png`). Wired `comparator_checkpoints` in `best_dev_config.json` (Holm-corrected paired bootstrap vs Constant, Age–Sex, and fixed ablations), `subgroup_sensitivity.csv` (Sex, Age, QC), `tqdm.auto` progress bars & flushed logs (`extract_cimt.py` every 50 patients, `train_phase_b.py` `training_history.csv`, `bma_net.py` `bma_net_history.csv` + `bma_net_learning_curves.png`).
- Full test verification: `python -m pytest tests/ -v` → **`56 passed, 1 skipped, 16 warnings in 142.86s`** (1 skipped = optional `RP01_EYES_REF_DIR` parity test when env var unset).

---

## 3. Session Log (Append-Only)
- **2026-12-29 (Phase 1 Audit):** Created `audit_rp01.py`, audited `CMIT`, `checkpoints/` (6 `.pth` files traced to original repo), `MAPLES-DR`, `IDRiD`, `RETA` (verified 81/81 `IDRiD` overlap, 0 A/V labels in all 81 `.mat` files, col 2 of `BV.sure_inds` is `[1]` only), baselines, Phase 1 Excel, and local CPU-only hardware.
- **2026-12-29 (Data Onboarding):** Renamed `dataset/MAPLES-DR` → `dataset/MAPLES-DR_dataset`; cloned `MAPLES-DR` library and installed editable (`maples-dr 1.0.0`, `xlrd 2.0.2`, `rich 15.0.0`); verified **198/198** `MESSIDOR` pairing; downloaded & audited `dataset/LES-AV` (22/22 images, `Data.xlsx`, crossing/uncertain pixel mapping); confirmed `China-Fundus-CIMT` metadata against *Scientific Data* 2025; signed off Phase 1 as `GO` (0 blockers).
- **2026-12-29 (Phase A Implementation):** Initialized git repo with strict `.gitignore`; implemented `rp01/` Tasks 1–6 via strict TDD (commits `0599872` → `899745a`); verified `27/27` tests passing and `atol=1e-4` parity on real images (switched `compute_region_qc` downscale to `cv2.INTER_AREA`, replaced `maples_dr` `rec["mask"]` with `detect_fov_mask` to avoid `scikit-image`).
- **2026-12-29 (Docs & Repo Cleanup):** Added English `README.md` (`408f9fc`), removed all hardcoded absolute paths across all 31 tracked files (`065da7d`), re-verified `12/12` tests (with `RP01_EYES_REF_DIR` parity enabled), and pushed to `origin/main`.
- **2026-12-29 (Governance):** Created `AGENTS.md` (mandatory no-unapproved commit/push rule + mandatory `CONTEXT.md` workflow) and `CONTEXT.md`. **Left uncommitted** awaiting user approval per `AGENTS.md` Rule 1.
- **2026-12-29 (Config & Train Params):** Expanded `configs/phase_a.yaml` with runtime & reliability CV/Ridge/GBR hyperparameters wired into `rp01/config.py`, `rp01/reliability/estimator.py`, and `rp01/run_phase_a.py`; added `configs/phase_b.yaml` for Phase B CIMT training/fusion/baselines/calibration/bootstrap; verified `test_image_utils.py`, `test_reliability.py`, `test_metrics.py` GREEN + zero absolute paths in `configs/` & `rp01/`. **Left uncommitted** awaiting user approval per `AGENTS.md` Rule 1.
- **2026-12-29 (Phase B Plan):** Drafted `implementation_plan_phase_b.md` (and matching artifact) using `brainstorming`, `planning-and-task-breakdown`, and `writing-plans`: 9 TDD tasks (`B1–B9`), 4 checkpoints, dependency graph, 5 Review Focus edge cases, 4 `User Review Required` decisions, risks & Colab runbook. No Phase B code written yet; awaiting user review/approval. **Left uncommitted** awaiting user approval per `AGENTS.md` Rule 1.
- **2026-12-29 (RETFound Weight Verified):** Inspected `checkpoints/retfound/RETFound_mae_natureCFP.pth` (read-only): `3,769.39 MB`, keys `['model', 'optimizer', 'epoch', 'scaler', 'args']`, `398` keys in `ckpt['model']`. Verified `timm` `vit_large_patch16_224(num_classes=0, global_pool="token")` has `missing=[]` after stripping `mask_token`/`decoder_*` (whereas `global_pool="avg"` misses `fc_norm` and drops `norm`); updated `implementation_plan_phase_b.md` accordingly. User also approved dual-split reporting & one-shot `--unlock-test` guard. **Left uncommitted** awaiting user approval per `AGENTS.md` Rule 1.
- **2026-12-29 (Phase B Implemented & Verified):** Verified real `RETFound_mae_natureCFP.pth` forward pass on `2491006_L.png` (`294` encoder keys `strict=True`; `token` norm `33.6459`, `avg_no_fcnorm` norm `16.3659`, finite `float32`, `14.71s`). Inspected reference `MultiMeDIA-Oxford/BMA-Net` (`EfficientNetB4_CBAM` + `Siamese_EfficientNetB4_CBAM`, `CBAM(160)` after `blocks[4]`). Implemented all 9 Phase B TDD tasks (`B1–B9`) across 4 checkpoints (switched metadata/OOF cache to `.csv` to avoid `pyarrow`; fixed blur-gated `compute_global_image_reliability` monotonicity against black-border bleed; fixed E2E synthetic fixture prior shift to match 75%/50%). Verified full suite `python -m pytest tests/ -v` → **`55 passed, 1 skipped, 16 warnings in 132.28s`**, and `PATH_CHECK=CLEAN (0 matches across 53 files)`. **Left uncommitted** awaiting explicit user confirmation per `AGENTS.md` Rule 1.
- **2026-12-29 (Plots, Progress & History):** Added `rp01/evaluation/plots.py` (7 headless `matplotlib` `Agg` 300 DPI plots) + `tests/test_plots.py`, wired `tqdm.auto` progress bars, flushed prints (every 50 patients in `extract_cimt.py`, per-epoch in `train_phase_b.py`/`bma_net.py`, per-branch in `run_phase_a.py`), `training_history.csv` / `bma_net_history.csv`, and embedded `figures/*.png` into `PHASE_A_REPORT.md` & `PHASE_B_REPORT.md`. Verified `python -m pytest tests/ -v` → **`56 passed, 1 skipped, 16 warnings in 139.18s`** and `PATH_CHECK=CLEAN (0 matches across 55 files)`. **Left uncommitted** awaiting explicit user confirmation per `AGENTS.md` Rule 1.
- **2026-12-29 (Paper-Proof Figures & TRIPOD+AI Subgroups):** Extended `rp01/evaluation/plots.py` with 4 research proof figures (`phase_a_rj_vs_global_qc.png`, `bootstrap_delta_auroc_forest.png`, `subgroup_sensitivity_analysis.png`, `clinical_decision_curve.png`); saved `comparator_checkpoints` in `best_dev_config.json` for Holm-adjusted paired bootstrap vs fixed ablations and emitted `subgroup_sensitivity.csv` (Sex, Age, QC). Re-verified `python -m pytest tests/ -v` → **`56 passed, 1 skipped, 16 warnings in 142.86s`** and `PATH_CHECK=CLEAN (0 matches across 55 files)`. **Left uncommitted** awaiting explicit user confirmation per `AGENTS.md` Rule 1.
- **2026-12-29 (Detailed README & Approved Push):** Rewrote `README.md` with full end-to-end Mermaid pipeline diagram, stage-by-stage explanation (Phase A, 3 branches, Adaptive Fusion formula & empty-set guard, baselines + official `BMA-Net`, dual splits + TRIPOD+AI stats), 11-figure publication table, and complete Colab L4/A100 runbook. User explicitly authorized `git commit` and `git push`.
- **2026-12-30 (Phase A Colab Full Run Complete):** User executed both `phase_a_native` (`2026-12-30 11:33:23`) and `phase_a_sim512` (`2026-12-30 11:51:58`) on Google Colab L4 (`cuda/bf16`). All 4 anti-leakage locks passed (`od_oc n_fit=192`, `av ridge n=22`, `lesion n_empty_gt_excl=5`, `pred_od_mask` only). Branch-specific `r_j` beat Global-QC on 4/4 branches in both runs (`native`: `vessel 0.8967 vs 0.4580`, `av 0.8498 vs 0.8227`, `od_oc 0.7082 vs 0.1613`, `lesion 0.5436 vs 0.3234`; `sim512`: `0.9074 vs 0.4454`, `0.8893 vs 0.8430`, `0.6954 vs 0.1606`, `0.5353 vs 0.2496`). Key finding: 512px sharply hurts `lesion` (`IDRiD 0.4588 -> 0.2940`, `MAPLES-DR 0.1914 -> 0.0983`, `Reject% 7.1% -> 45.8%`) while `vessel`/`av`/`od_oc` stay stable.
- **2026-12-30 (Phase B Prep & Colab Guide):** Per user request to proceed with Phase B, switched `configs/phase_b.yaml` default `phase_a_calibrator` to `outputs/phase_a_sim512/reliability_calibrator.joblib`, added `--phase-a-calibrator` and `--lesion-batch-size` (default `16` CUDA / `4` CPU) to `rp01/run_phase_b.py`. Pushed as `df1479f`.
- **2026-12-30 (Phase B Extract Bugfix & CUDA Speedup):** On Colab L4, `extract` crashed at patient `40/2903` with `TypeError: ufunc 'isfinite'` when `od` was detected but `oc` was empty (`compute_vcdr` returned `None`). Fixed with TDD regression test `test_lesion_od_biomarkers_when_od_present_and_cup_empty` in `rp01/features/biomarkers.py`, added CUDA GPU fast-path for 2048px `lesion` separable Ben Graham blur (`k=181, sigma=30.0`, `mean_diff=0.016/255`) + GPU crop/resize before `.cpu()` in `rp01/experts/wrappers.py`, and lowered `save_every` from `50` to `25` in `rp01/features/extract_cimt.py`. Pushed as `de98923`.
- **2026-12-31 (Phase B Stage 1 Extract Complete):** Colab L4 completed `2903/2903` patients (`17379.8s` = `4h49m39s`, `5.99s/patient`, `0.17 pat/s`) using `phase_a_sim512` calibrator; `patient_features.npz` (`24 MB`) and `patient_metadata.csv` (`125 KB`) verified saved on Google Drive before session disconnect. Ready for Stage 2 (`dev` -> locked `test`). **Left `CONTEXT.md` edit uncommitted** per `AGENTS.md` Rule 1.
- **2026-12-31 (Phase B Dev v1 Review & v2 Regularization):** Cache verified (`2903` patients, 0 NaN; `global_image r=0.433`, `lesion r=0.246`, `vessel_av r=0.828`, missing `0.00/0.00/0.12%`). Initial Dev CV showed strong multi-branch gain (`retfound_linear 0.7420`, `biomarkers 0.7496` -> image-only fusion `0.796–0.799`), but severe Epoch-3 overfitting (`tr_loss 0.35->0.09`, `val_loss 0.32->0.56`) and Age–Sex drowning (`age_sex 0.8485` vs `fusion+age_sex 0.8168`). Per user Option A (before unlocking Test), added input dropout, `rel_scale * log(r_j)` gating prior, linear `demo_skip` residual head, `DEFAULT_DEV_GRID` (4 strongly regularized configs <= 20 budget), `equal_weight_plus_age_sex` comparator, full `val_brier_mean`/`val_nll_mean` reporting in `dev_cv_summary.csv`, and best-per-model dedup in `plot_ablation_comparison`. User explicitly authorized `git commit` and `git push` (`8022bcb`).
- **2026-12-31 (Phase B Dev v2 Diagnostic & Dev v3 Residual Fix):** Verified all Dev v2 files survived Colab disconnect via Drive symlink (`patient_features.npz 24308.4 KB`, `oof_predictions.csv 10868.5 KB`). Dev v2 cured overfitting (`Train 0.38→0.29`, `Val 0.37→0.30`) and pushed image-only fusion to `0.8021–0.8065` (`concat 0.8065`, `equal_weight 0.8038`, `branch_reliability_gating 0.8022`, `global_qc_gating 0.8021`), while `*_plus_age_sex` lagged `age_sex 0.8485` (`equal_weight_plus_age_sex 0.8347`, Brier `0.1692`). Dev-only diagnostic revealed `corr(vis,age)=0.821–0.833`, 3-seed `Vis=0.8060–0.8106`, and clean `AgeSex+Vis=0.8489–0.8495 (Brier=0.1374)` vs `AgeSex=0.8485 (Brier=0.1373)`. Per user Option A, implemented Dev v3 locally: `pos_weight_auto: false` (`configs/phase_b.yaml`), `rel_scale=0.5` (`rp01/models/adaptive_fusion.py`), train-fold `LogisticRegression` warm-start for `demo_skip` + zero-init `head[-1]` + `demo_params lr*0.2` (`rp01/train_phase_b.py`), and `test_demo_skip_warm_start_natural_prevalence_trains_cleanly` (`tests/test_train_phase_b.py`). Verified via full pytest suite (`59 passed, 1 skipped, 16 warnings in 148.44s`; 1 skipped = optional `RP01_EYES_REF_DIR` parity). Pushed as `d8cffd0`.
- **2026-12-31 (Phase B Dev v3 Colab Complete & Test Reporting Polish):** Dev v3 on Colab beat `age_sex` (`0.8485±0.0248`, Brier `0.1373`, NLL `0.4270`) across all 8 `*_plus_age_sex` runs: `equal_weight_plus_age_sex (hp=1)` **`0.8511±0.0234`** (Brier `0.1371`, NLL `0.4258`), `branch_reliability_gating_plus_age_sex (hp=0)` **`0.8507±0.0238`** (Brier `0.1372`, NLL `0.4262`). Image-only: `concat 0.8043`, `equal_weight 0.8039`, `branch_reliability_gating 0.8012` (Brier `0.1595`), `global_qc_gating 0.8007`. Per user Option 1 (before unlocking Test), updated `rp01/run_phase_b.py`, `rp01/evaluation/plots.py`, and `tests/test_phase_b_e2e.py` to log `comparator_test_metrics`, compare `equal_weight_plus_age_sex` vs `branch_reliability_gating_plus_age_sex` in `stress_test.csv` / `stress_test_and_risk_coverage.png`, and source `gating_weights_distribution.png` from `branch_reliability_gating_plus_age_sex`. Verified via full pytest suite (`59 passed, 1 skipped, 16 warnings in 148.37s`). User explicitly authorized `git commit` and `git push`.
