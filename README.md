# RP01 — Reliability-Guided Adaptive Fusion (Fundus CIMT)

Research codebase for **RP01**: **Reliability-Guided Adaptive Fusion** for patient-level binary classification of carotid intima-media thickness (**CIMT** `>= 0.9 mm`) from bilateral 2D retinal fundus images (`China-Fundus-CIMT`).

- **Phase 1 (Data & Checkpoint Audit):** Complete — **`GO` (0 blockers)**; see [phase1_verification_report.md](phase1_verification_report.md).
- **Phase A (Offline Expert Validation & Reliability Calibration):** Code complete & tested; ready for full Google Colab (L4 24GB) execution.
- **Phase B (CIMT Classification, Adaptive Fusion, Calibration & TRIPOD+AI Evaluation):** Code complete & tested (`56 passed, 1 skipped` full CPU suite, 0 hardcoded absolute paths, 11 publication-grade 300 DPI figures); ready for full Google Colab (L4 24GB / A100 40GB) execution.

---

## 1. End-to-End RP01 Pipeline & Architecture Walkthrough

RP01 separates **offline expert validation & reliability calibration (Phase A)** from **two-stage bilateral CIMT prediction & evaluation (Phase B)** so that branch reliability scores $r_j \in [0, 1]$ never leak class probabilities, ground-truth masks, or patient identities across splits.

```mermaid
flowchart TD
    subgraph PA["Phase A — Offline Expert Validation & Reliability Calibration (rp01/run_phase_a.py)"]
        A1["MAPLES-DR + MESSIDOR (198)<br/>IDRiD Test (27) / OD (81)<br/>RETA Train (54) | LES-AV (22)"] --> A2["4 Pre-Trained Segmentation Experts<br/>vessel | av | od_oc | lesion"]
        A2 --> A3["512px Region QC (pred_od_mask only)<br/>+ Discrete-Mask Stability (hflip, gamma)"]
        A3 --> A4["ReliabilityEstimator (qc_*, stab_* whitelist)<br/>Ridge-only if n_fit &lt; 40 | Empty-GT excluded"]
        A4 --> A5["outputs/phase_a_native/<br/>reliability_calibrator.joblib + 2 Figures"]
    end

    subgraph PB1["Phase B Stage 1 — Locked Splits & Resumable Feature Cache (Colab L4)"]
        B1["China-Fundus-CIMT<br/>2,903 patients / 5,806 bilateral 512x512 eyes"] --> B2["SHA-256 Locked Dual Splits (patient_id)<br/>stratified_80_20 (primary) + official_group_123"]
        B1 --> B3a["Branch 1: global_image<br/>Frozen RETFound ViT-L (1024-d) + blur-gated r_img"]
        B1 --> B3b["Branch 2: lesion<br/>AttentionUNet + OD/OC → 24-d biomarkers + r_les"]
        B1 --> B3c["Branch 3: vessel_av<br/>vessel + av U-Nets → 16-d biomarkers + min(r_v, r_av)"]
        A5 --> B3b
        A5 --> B3c
        B3a --> B4["Resumable Cache (every 50 patients)<br/>patient_features.npz + patient_metadata.csv"]
        B3b --> B4
        B3c --> B4
    end

    subgraph PB2["Phase B Stage 2 — Training, Ablation & One-Shot Test (rp01/run_phase_b.py)"]
        B4 --> C1["Baselines (train-only scaler)<br/>Constant | Age-Sex | Biomarkers | RETFound Probe"]
        B1 -. "End-to-end bilateral<br/>(Colab L4/A100)" .-> C2["Official BMA-Net Baseline<br/>EfficientNet-B4 + CBAM(160) Siamese"]
        B4 --> C3["AdaptiveFusionNet (3 seeds × 5 folds, ≤20 configs)<br/>concat | equal_weight | global_qc | branch_r_j (+Age-Sex)"]
        C1 --> C4["Locked best_dev_config.json<br/>+ comparator_checkpoints + training_history.csv"]
        C3 --> C4
        C4 --> C5["Val-Only Temperature Scaling<br/>(--stage test --unlock-test, one-shot receipt)"]
        C5 --> C6["2,000× Paired Patient Bootstrap + Holm<br/>Synthetic vs Real Low-QC | Risk-Coverage (AURC)<br/>TRIPOD+AI Report + 9 Publication Figures"]
    end
```

### Why Two-Stage Offline Caching?
Running all 5 vision backbones (`RETFound` ViT-Large, `AttentionUNet` 2048px sliding window, `vessel`, `av`, `od_oc`) end-to-end inside every seed × fold × ablation would waste days of GPU time and make parameter-matched ablation comparisons noisy. Instead, RP01 extracts per-eye embeddings, quantitative biomarkers, QC stats, and reliability scores **once** into resumable `.npz` + `.csv` files (saving every `50` patients with `tqdm` progress and `flush=True` logs). Stage 2 then runs all `3 seeds × 5 folds × 4 ablations` + baselines reproducibly in minutes (even on CPU), while end-to-end `BMA-Net` runs as a separate image-level bilateral benchmark on the exact same locked splits.

### Stage-by-Stage Technical Explanation

#### Phase A — Offline Expert Validation & Probability-Free Reliability (`r_j`)
1. **Leakage-free cohort assignment:** `best_patch_lesion_model.pth` was trained on `IDRiD Train` (54 images). Therefore, `load_idrid_samples(..., split="train", task="lesion")` raises a hard `ValueError`, and `RETA Train` (54 identical images to `IDRiD Train`) is strictly restricted to validating the binary `vessel` expert.
2. **512×512 normalized region QC (`rp01/reliability/qc.py`):** Every image is letterboxed to `512×512` (`cv2.INTER_AREA` when downscaling) before computing Laplacian sharpness (`qc_global_blur`, `qc_center_blur`, `qc_periph_blur`, `qc_od_blur`), contrast, brightness, exposure ratios, and FOV ratio — ensuring identical numeric scale with `China-Fundus-CIMT`. `qc_od_blur` **always** uses the predicted `pred_od_mask` from the `od_oc` expert (never ground-truth OD), with deterministic fallback (`qc_od_blur = qc_center_blur`, `qc_od_detected = 0.0`) when OD is undetected.
3. **Discrete-mask transformation stability (`rp01/reliability/stability.py`):** Measures mask agreement across `hflip`, `gamma_up` (`0.85`), and `gamma_down` (`1.15`) using discrete `pred_mask` outputs only (never logits/probabilities). For `av`, macro-Dice averages classes `1` (artery) and `2` (vein) only (excluding background `0`). Empty–empty pairs return `1.0` instead of `NaN`, and `stab_pred_pos_ratio` is always logged.
4. **Constrained `ReliabilityEstimator` (`rp01/reliability/estimator.py`):**
   - Enforces a strict whitelist (`qc_*`, `stab_*`) **and** a blocklist (`prob`, `logit`, `softmax`, `sigmoid`, `entropy`, `confidence`).
   - **Anti-overfit locks:** `Ridge`-only when `n_fit < 40` (including `av` on `LES-AV`, `n=22`); `od_oc` fits `r_j` exclusively on the `192` `MAPLES-DR` images with both OD & OC (`IDRiD` OD-only excluded); `lesion` computes `primary_dice = nanmean` across GT-present channels and excludes empty-GT healthy images (logging `n_empty_gt_excluded`).

#### Phase B — The 3 Branches & Zero-Leakage Reliability Mapping
| Branch | Representation $z_j$ | Dimension / Eye | Reliability $r_j \in [0, 1]$ & Missing Flag $m_j$ |
| :--- | :--- | :---: | :--- |
| `global_image` | Frozen `RETFound_mae_natureCFP.pth` (`vit_large_patch16_224`, `global_pool="token"`, `294` keys loaded `strict=True`, `224×224` ImageNet norm) | `1024` | Blur-gated monotonic composite strictly from `qc_*` (prevents black-border bleed under heavy defocus from inflating contrast score); flagged missing if `qc_fov_ratio < 0.20`, `qc_global_blur < 20.0`, or `r_img < 0.10`. |
| `lesion` | Pure OpenCV/NumPy lesion biomarkers from `best_patch_lesion_model.pth` + `od_oc`: `[area_ratio, log1p_count, max_cc_ratio, od_norm_mean_dist] × 4` + 4-quadrant total ratios + `[od_area_ratio, oc_area_ratio, vcdr, od_detected]` (FOV-center fallback if OD absent) | `24` | Directly predicted by Phase A `ReliabilityEstimator` for branch `"lesion"` (using `pred_od_mask` QC + discrete-mask stability). |
| `vessel_av` | Pure OpenCV/NumPy vascular biomarkers from `best_vessel_model.pth` + `best_av_model.pth`: vessel density, distance-transform width (mean/p90/std), Sobel edge/orientation proxy, connected components, A/V area ratios, AVR (area & width), peripapillary inner/outer ring densities (zero `scikit-image` dependency) | `16` | Conservative combination: $r_{\text{ves}} = \min(r_{\text{vessel}}, r_{\text{av}})$ and $m_{\text{ves}} = m_{\text{vessel}} \lor m_{\text{av}}$ (requires both vessel and A/V masks to be reliable). |

#### Reliability-Guided Adaptive Fusion Formula & Empty-Set Guard
For each eye, let $A = \{j \mid \neg m_j\}$ be the subset of available (non-rejected) branches:

$$s_j = g_j(z_j, r_j), \qquad w_j = \frac{\exp(s_j)}{\sum_{k \in A} \exp(s_k)}, \qquad z_{\text{eye}} = \sum_{j \in A} w_j \phi_j(z_j)$$

- **All-missing safety ($A = \emptyset$):** Masked logits use `torch.where(available, s, -1e9)` and unavailable branch projections are zeroed **before** summation so gradients never hit `0 × inf`. If one eye is completely rejected (`eye_rejected=True`), patient aggregation uses only the remaining eye. If **both** eyes are rejected (`patient_rejected=True`), the model outputs finite neutral logit `0.0` with finite zero-`NaN` gradients and logs the patient in `rejection_rate`.
- **Bilateral patient aggregation:** Left and right eye fused vectors $z_L, z_R$ are aggregated with `mean_and_max` concatenation, optionally concatenated with standardized `(True_age, gender)` in the incremental model (`demo_dim=2`), and fed into the binary CIMT classification head (`BCEWithLogitsLoss` with train-fold auto `pos_weight`).
- **4 parameter-matched ablation modes (`rp01/models/adaptive_fusion.py`):**
  1. `concat`: projects each available branch and concatenates them into the classifier head.
  2. `equal_weight`: assigns uniform weight $1 / |A|$ across available branches.
  3. `global_qc_gating`: gates branches using a shared global image-quality scalar (matched gate width → `< 5%` parameter count difference vs `branch_reliability_gating`).
  4. `branch_reliability_gating` **(RP01 proposed)**: gates each branch using its own Phase A calibrated reliability score $r_j$.

#### Baselines & Official `BMA-Net`
- **Tabular & cached baselines (`rp01/models/baselines.py`):** `ConstantBaseline` (train log-odds), `AgeSexBaseline` (`True_age`, `gender`), `BiomarkerTabularBaseline` (concatenated lesion + vessel/A–V `mean_and_max`), and `RETFoundLinearProbe` (`1024`-d `mean_and_max`), all using `StandardScaler` fit strictly inside each train fold. *(Explicitly documented: `China-Fundus-CIMT` contains no additional clinical labs such as HbA1c, lipids, or blood pressure.)*
- **End-to-end bilateral `BMA-Net` (`rp01/models/bma_net.py`):** Ported directly from `MultiMeDIA-Oxford/BMA-Net` (`EfficientNet-B4` + `CBAM(channels=160, reduction=16, kernel_size=7)` + `Dropout2d` after `blocks[4]`, `1792`-d/eye → Siamese concat `3584 -> 512 -> 1`, preserving `freeze`/`unfreeze`/`freeze_cbam`/`unfreeze_cbam`), trained with BF16 AMP, AdamW, CosineAnnealingLR, and early stopping on `val_auroc`.

#### Anti-Leakage, Calibration & TRIPOD+AI Statistical Rigor
- **Dual locked splits (`rp01/data/splits.py`, SHA-256 verified on load):**
  - `stratified_80_20` **(primary):** `2,322` Dev (5-fold CV stratified by `label × gender`) / `581` held-out Test preserving natural `70.75%` prevalence for reliable calibration and 2,000× bootstrap CIs.
  - `official_group_123` **(secondary):** official `2,603` Train / `200` Val / `100` Test for direct comparison with the 2025 *Scientific Data* paper, emitting an automatic **prior-shift warning** (`73.15%` Train vs `50.0%` Val/Test) because prior shift affects Brier score and calibration intercept.
- **Experiment discipline:** `3` seeds `(42, 123, 2025)`, hard budget guard (`max_configs_per_family <= 20`), train-fold-only `StandardScaler` & `pos_weight`, early stopping on `val_auroc`, and immutable `best_dev_config.json` (with `sha256` & `comparator_checkpoints`).
- **One-shot locked Test guard:** `python -m rp01.run_phase_b --stage test` **refuses to run** unless `--unlock-test` is explicitly supplied, `best_dev_config.json` exists, and no prior `test_evaluation_receipt.json` is present (override only via `--force-rerun-test` for explicit reproducibility audits).
- **Calibration & inference:** `TemperatureScaler` (`L-BFGS-B` over $\log T \in [-4, 4]$) fits **strictly on Validation/OOF logits**; paired **2,000× patient-level cluster bootstrap** computes 95% CIs and **Holm–Bonferroni** adjusted $p$-values against `Constant`, `Age–Sex`, and fixed fusion ablations.
- **Robustness & clinical utility:** Synthetic corruption/branch-drop stress-tests (`stress_type="synthetic"`) are strictly separated from real degraded fundus images (`stress_type="real_low_qc"`, bottom 20% Laplacian blur), accompanied by Risk–Coverage curves (AURC), TRIPOD+AI subgroup sensitivity (`Female`/`Male`, Age `<`/`≥` median, `Low-QC`/`High-QC`), and Decision Curve Analysis (Net Benefit).

---

## 2. Repository Structure

```text
.
├── configs/
│   ├── phase_a.yaml                     # Phase A runtime, thresholds, perturbations, Ridge/GBR CV params
│   └── phase_b.yaml                     # Phase B splits, seeds, fusion, baselines, calibration, bootstrap
├── rp01/                                # Standalone portable package (100% relative paths)
│   ├── config.py                        # PhaseAConfig & PhaseBConfig nested dataclasses
│   ├── utils/image.py                   # letterbox_rgb/mask, unpad_mask, ben_graham_equalize, FOV
│   ├── experts/
│   │   ├── architectures.py             # UNet (BatchNorm/GroupNorm), AttentionUNet, sliding_window
│   │   └── wrappers.py                  # load_expert() (strict=True) & BaseExpert.predict()
│   ├── data/
│   │   ├── phase_a_datasets.py          # Leakage-free loaders (MAPLES-DR, IDRiD, RETA, LES-AV)
│   │   ├── cimt_dataset.py              # CIMTPatientRecord, load_cimt_records, CIMTBilateralImageDataset
│   │   └── splits.py                    # Dual locked patient splits + SHA-256 zero-leakage guard
│   ├── features/
│   │   ├── retfound.py                  # Frozen RETFound ViT-L encoder (strict=True, fail-fast, --mock)
│   │   ├── biomarkers.py                # Lesion+OD/OC (24-d), Vessel+A/V (16-d), blur-gated r_img
│   │   └── extract_cimt.py              # Resumable bilateral cache extractor (every 50 patients + tqdm)
│   ├── models/
│   │   ├── baselines.py                 # Constant, Age-Sex, Biomarkers, RETFound linear probe
│   │   ├── bma_net.py                   # Official MultiMeDIA-Oxford BMA-Net + AMP trainer
│   │   └── adaptive_fusion.py           # AdaptiveFusionNet (4 modes + A={} safe guard)
│   ├── reliability/
│   │   ├── qc.py                        # 512x512-normalized region QC (predicted OD mask only)
│   │   ├── stability.py                 # Discrete-mask stability (hflip, gamma_up, gamma_down)
│   │   └── estimator.py                 # ReliabilityEstimator (qc_*/stab_* whitelist, Ridge if n<40)
│   ├── evaluation/
│   │   ├── metrics.py                   # Dice/IoU/Sens/Spec, pure A/V metrics, vCDR
│   │   ├── eval_experts.py              # evaluate_branch_on_samples() with leakage guard
│   │   ├── calibration.py               # Val-only TemperatureScaler, Brier, ECE, slope/intercept
│   │   ├── bootstrap_stats.py           # 2,000x paired patient-level bootstrap + Holm-Bonferroni
│   │   ├── stress_test.py               # Synthetic vs real low-QC, Risk-Coverage / AURC
│   │   └── plots.py                     # 11 headless publication-grade 300 DPI PNG figures
│   ├── run_phase_a.py                   # Phase A CLI runner
│   ├── train_phase_b.py                 # 3-seed x 5-fold Dev CV, budget guard, history & lock writer
│   └── run_phase_b.py                   # Phase B CLI runner (--unlock-test guard & report generator)
├── tests/                               # 16 test files (56 passed, 1 optional parity test skipped)
├── AGENTS.md                            # Mandatory repo rules (Git safety, CONTEXT.md, anti-leakage)
├── CONTEXT.md                           # Persistent project state & append-only session log
├── audit_rp01.py                        # Read-only Phase 1 data & checkpoint audit script
├── phase1_verification_report.md        # Final Phase 1 sign-off report
├── implementation_plan.md               # Approved Phase A TDD plan
├── implementation_plan_phase_b.md       # Approved Phase B TDD plan
├── project_fundus_rp01_context.md       # RP01 proposal context
└── rp01_pipeline_implementation_plan.md # 6-month pipeline roadmap
```

**Local assets excluded by `.gitignore`:** `dataset/`, `checkpoints/`, `outputs/`, `MAPLES-DR/`, `*.pth`, `*.joblib`, `*.zip`, `*.rar`, `*.tif`, `*.tiff`, `*.mat`, `*.docx`, `*.xlsx`.

---

## 3. Pre-Trained Checkpoints & Cohort Mapping (Leakage-Free)

| Stage / Branch | Checkpoint (`.pth`) | Architecture / Input | Cohort(s) | Explicitly Excluded |
| :--- | :--- | :--- | :--- | :--- |
| Phase A `vessel` | `checkpoints/vessels/best_vessel_model.pth` | U-Net (`BatchNorm`), 1-class, `512px` | `RETA Train` (54) + `MAPLES-DR` (198) + `LES-AV` (22) | `RETA Test` (hidden masks) |
| Phase A `av` | `checkpoints/artery_vein/best_av_model.pth` | U-Net (`BatchNorm`), 3-class, `512px` | `LES-AV` (22; crossing/uncertain excluded; `Ridge` only) | `RETA` (no A/V labels) |
| Phase A `od_oc` | `checkpoints/optic_disc_cup/best_od_oc_model.pth` | U-Net (`GroupNorm`), 2-class, `512px` | `MAPLES-DR` (192 OD+OC fit; 6 OD-only report) + `IDRiD` (81 OD-only) | `REFUGE2` train/val |
| Phase A `lesion` | `checkpoints/lesions/best_patch_lesion_model.pth` | Attention U-Net, 4-class (`MA,HE,EX,SE`), `2048px` Ben Graham + `512px` patches | `MAPLES-DR` (198; empty-GT excluded from fit) + `IDRiD Test` (27) | `IDRiD Train` / `RETA Train` (`ValueError`) |
| Phase B `global_image` | `checkpoints/retfound/RETFound_mae_natureCFP.pth` | `vit_large_patch16_224` (`global_pool="token"`, `294` keys `strict=True`, `224px`) | `China-Fundus-CIMT` (2,903 patients / 5,806 `512×512` PNGs) | Official `group=3` & holdout Test until `--unlock-test` |

*Note:* Obtain `RETFound_mae_natureCFP.pth` from the gated Hugging Face repository [`YukunZhou/RETFound_mae_natureCFP`](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP) (keep inside `checkpoints/retfound/`, ignored by git).

---

## 4. Publication-Grade Figures & Artifacts (11 PNGs, 300 DPI)

Generated automatically into `outputs/phase_a_*/figures/` and `outputs/phase_b/figures/` (headless `Agg` backend, embedded directly into `PHASE_A_REPORT.md` & `PHASE_B_REPORT.md`):

| Phase | File | What It Proves / Monitors |
| :--- | :--- | :--- |
| **Phase A** | `phase_a_reliability_scatter.png` | Predicted $r_j$ vs observed expert Dice per branch (OOF Spearman $\rho$, MAE). |
| **Phase A** | `phase_a_rj_vs_global_qc.png` | Core Phase A hypothesis: branch-specific $r_j$ beats Global-QC baseline on OOF $\rho$. |
| **Phase B (Dev)** | `learning_curves.png` | Train/Val BCE loss & Val AUROC across epochs (mean ± std across folds/seeds) + best epoch marker. |
| **Phase B (Dev)** | `ablation_comparison.png` | Ranked Dev CV AUROC comparison across all baselines, 4 fusion ablations, and `+Age–Sex`. |
| **Phase B (Test)** | `bootstrap_delta_auroc_forest.png` | Statistical superiority forest plot: paired bootstrap $\Delta\text{AUROC}$ (95% CI, $p_{\text{Holm}}$). |
| **Phase B (Test)** | `roc_and_pr_curves.png` | Discrimination on locked Test (ROC AUROC & Precision–Recall AP vs `Age–Sex` & `Constant`). |
| **Phase B (Test)** | `calibration_reliability_diagram.png` | Reliability curve before vs after Val-only Temperature Scaling (Brier, ECE, slope). |
| **Phase B (Test)** | `clinical_decision_curve.png` | Clinical Decision Curve Analysis (Net Benefit vs `Age–Sex`, `Treat All`, `Treat None`). |
| **Phase B (Test)** | `stress_test_and_risk_coverage.png` | Controlled `[syn]` branch corruption vs `[real]` low-QC subgroup + Risk–Coverage (AURC). |
| **Phase B (Test)** | `gating_weights_distribution.png` | Adaptive weight shift $w_j$ between High-QC and Low-QC (bottom 20% blur) real eyes. |
| **Phase B (Test)** | `subgroup_sensitivity_analysis.png` | TRIPOD+AI fairness/sensitivity across Sex, Age (< / ≥ median), and Image Quality. |

Additional logs/tables: `training_history.csv`, `dev_cv_summary.csv`, `oof_predictions.csv`, `best_dev_config.json`, `test_evaluation_receipt.json`, `test_metrics.json`, `stress_test.csv`, `risk_coverage.csv`, `subgroup_sensitivity.csv`, plus `bma_net_history.csv` & `bma_net_learning_curves.png` when running `BMA-Net`.

---

## 5. Local Verification (CPU)

```bash
# Run full Phase A + Phase B test suite (offline, CPU-only, no GPU or RETFound weights needed)
python -m pytest tests/ -v

# Optional: enable numerical parity test against the original training reference repo
RP01_EYES_REF_DIR=../eyes python -m pytest tests/test_experts.py -v
```

---

## 6. Full Google Colab Runbook (L4 24GB & A100 40GB)

```python
# Python cell: Mount Google Drive
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# Bash cell: 1. Clone repo & copy read-only assets from Drive to fast local SSD
mkdir -p /content/work && cd /content/work
git clone https://github.com/nguyenthanhcong041006/fundus_research_RP01.git .
cp -r /content/drive/MyDrive/fundus_research/{checkpoints,dataset,MAPLES-DR} /content/work/
pip install -q xlrd rich pyyaml tqdm matplotlib && pip install -q --no-deps -e /content/work/MAPLES-DR

# 2. Phase A (L4 24GB, BF16) — native resolution + 512px simulated CIMT check
python -m rp01.run_phase_a --config configs/phase_a.yaml --output-dir outputs/phase_a_native --device cuda --amp bf16
python -m rp01.run_phase_a --config configs/phase_a.yaml --output-dir outputs/phase_a_sim512 --device cuda --amp bf16 --simulate-cimt-res 512

# 3. Phase B Stage 1: Lock dual patient-level splits & extract resumable cache (L4 24GB, BF16)
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage splits
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage extract \
  --retfound-ckpt checkpoints/retfound/RETFound_mae_natureCFP.pth

# 4. Phase B Stage 2: 3-seed × 5-fold Dev CV, baselines, ablations & lock best_dev_config.json
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage dev

# 5. One-shot locked Test evaluation + Val-only Temperature Scaling + 2,000× Bootstrap + 9 Figures
python -m rp01.run_phase_b --config configs/phase_b.yaml --stage test --unlock-test

# 6. Sync all reports, caches, checkpoints, and figures back to Drive
cp -r /content/work/outputs/* /content/drive/MyDrive/fundus_research/outputs/
```

Quick inline preview of generated figures inside Colab:
```python
from pathlib import Path
from IPython.display import Image, display
for png in sorted(Path("outputs/phase_b/figures").glob("*.png")):
    display(Image(str(png)))
```

---

## 7. Primary Citations
- **China-Fundus-CIMT:** Guo et al., *Scientific Data* (2025), DOI: `10.1038/s41597-025-04930-z`.
- **RETFound:** Zhou et al., *Nature* (2023), `YukunZhou/RETFound_mae_natureCFP`.
- **BMA-Net:** *Bioengineering* (2026), `MultiMeDIA-Oxford/BMA-Net`.
- **MAPLES-DR:** Lepetit-Aimon et al., *Scientific Data* (2024), DOI: `10.1038/s41597-024-03739-6`.
- **MESSIDOR:** Decencière et al., *Image Analysis & Stereology* (2014), DOI: `10.5566/ias.1155`.
- **LES-AV:** Orlando et al., *MICCAI* (2018).
