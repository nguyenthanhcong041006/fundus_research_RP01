# RP01 — Reliability-Guided Adaptive Fusion (Fundus CIMT)

Research codebase for **RP01**: **Reliability-Guided Adaptive Fusion** for classifying carotid intima-media thickness (**CIMT**) from bilateral 2D retinal fundus images (`China-Fundus-CIMT`).

- **Phase 1 (Data & Checkpoint Audit):** Complete — **`GO` (0 blockers)**; see [phase1_verification_report.md](phase1_verification_report.md).
- **Phase A (Offline Expert Validation & Reliability Calibration):** Implemented as a self-contained `rp01/` package (`27/27` tests passing, numerical parity `atol=1e-4` against original training code), ready for full execution on Google Colab (L4 / A100).

---

## 1. Repository Structure

```text
.
├── configs/
│   └── phase_a.yaml                     # Paths, thresholds, seed, and perturbations for Phase A
├── rp01/                                # Standalone package (zero runtime dependency on external repos)
│   ├── config.py                        # PhaseAConfig dataclass & YAML loader
│   ├── utils/image.py                   # letterbox_rgb/mask, unpad_mask, ben_graham_equalize, FOV
│   ├── experts/
│   │   ├── architectures.py             # UNet (BatchNorm/GroupNorm), AttentionUNet, sliding_window
│   │   └── wrappers.py                  # load_expert() (strict=True) & BaseExpert.predict()
│   ├── data/phase_a_datasets.py         # Leakage-free loaders (MAPLES-DR, IDRiD, RETA, LES-AV)
│   ├── evaluation/
│   │   ├── metrics.py                   # Dice/IoU/Sens/Spec, pure A/V metrics, vCDR
│   │   └── eval_experts.py              # evaluate_branch_on_samples() with leakage guard
│   ├── reliability/
│   │   ├── qc.py                        # 512x512-normalized region QC (predicted OD mask only)
│   │   ├── stability.py                 # Transformation stability (hflip, gamma; discrete masks only)
│   │   └── estimator.py                 # ReliabilityEstimator (qc_*/stab_* whitelist, Ridge if n<40)
│   └── run_phase_a.py                   # CLI runner for CPU smoke tests & Colab L4/A100 full runs
├── tests/                               # 6 test files (27 unit & E2E smoke tests)
├── audit_rp01.py                        # Read-only Phase 1 data & checkpoint audit script
├── phase1_verification_report.md        # Final Phase 1 sign-off report
├── implementation_plan.md               # Approved Phase A implementation plan
├── project_fundus_rp01_context.md       # RP01 proposal context
└── rp01_pipeline_implementation_plan.md # 6-month pipeline roadmap
```

**Local assets excluded by `.gitignore`:** `dataset/`, `checkpoints/`, `MAPLES-DR/` (cloned `maples-dr` library), `outputs/`, `*.pth`, `*.joblib`, `*.zip`, `*.rar`, `*.tif`, `*.tiff`, `*.mat`, `*.docx`, `*.xlsx`.

---

## 2. Phase A Checkpoint ↔ Cohort Mapping (Leakage-Free)

| Branch | Checkpoint (`.pth`) | Architecture / Input | Phase A Validation Cohorts | Explicitly Excluded |
| --- | --- | --- | --- | --- |
| `vessel` | `checkpoints/vessels/best_vessel_model.pth` | U-Net (`BatchNorm`), 1-class, `512px` | `RETA Train` (54) + `MAPLES-DR` (198) + `LES-AV` (22) | `RETA Test` (masks hidden) |
| `av` | `checkpoints/artery_vein/best_av_model.pth` | U-Net (`BatchNorm`), 3-class, `512px` | `LES-AV` (22; crossing/uncertain excluded; `Ridge` only since `n<40`) | `RETA` (no A/V labels) |
| `od_oc` | `checkpoints/optic_disc_cup/best_od_oc_model.pth` | U-Net (`GroupNorm`), 2-class, `512px` | `MAPLES-DR` (192 OD+OC for `r_j` fit; 6 OD-only reported) + `IDRiD` (81 OD-only) | `REFUGE2` train/val |
| `lesion` | `checkpoints/lesions/best_patch_lesion_model.pth` | Attention U-Net, 4-class (`MA,HE,EX,SE`), `2048px` Ben Graham + `512px` patches | `MAPLES-DR` (198; empty-GT excluded from `r_j` fit) + `IDRiD Test` (27) | `IDRiD Train` / `RETA Train` (blocked via `ValueError`) |

**Phase B target cohort:** `dataset/CMIT/` (`China-Fundus-CIMT`: 2,903 patients / 5,806 `512×512` RGB PNGs; official `group`: `1=Train(2603)`, `2=Val(200)`, `3=Test(100)`; `gender`: `0=Female, 1=Male`; `thickness` in `mm`, threshold `0.9 mm`).

### Key Reliability (`r_j`) Design Constraints
- Region QC is always letterboxed to `512×512` (`cv2.INTER_AREA` when downscaling) to match `China-Fundus-CIMT` scale, and uses the **predicted** OD mask from `od_oc` (never GT OD) with deterministic fallback (`qc_od_blur = qc_center_blur`, `qc_od_detected = 0.0`).
- Transformation stability (`hflip`, `gamma_up`, `gamma_down`) evaluates discrete masks only (excluding background `0` for `av`; returning `1.0` for empty–empty pairs and logging `stab_pred_pos_ratio`).
- `ReliabilityEstimator` enforces both a column whitelist (`qc_*`, `stab_*`) and a blocklist of probability/confidence tokens (`prob`, `logit`, `softmax`, `sigmoid`, `entropy`, `confidence`).

---

## 3. Local Verification (CPU)

```bash
# Run inside your activated Python 3.11+ virtual environment
python -m pytest tests/ -v

# Optional: enable numerical parity test against the original eyes reference repo
RP01_EYES_REF_DIR=../eyes python -m pytest tests/test_experts.py -v
```

---

## 4. Full Phase A Run on Google Colab (L4 24GB / A100)

```python
# Python cell: Mount Google Drive
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# Bash cell: 1. Clone this repository into local Colab disk
mkdir -p /content/work && cd /content/work
git clone https://github.com/nguyenthanhcong041006/fundus_research_RP01.git .

# 2. Copy datasets, checkpoints, and maples-dr repo from Drive to avoid I/O bottlenecks
cp -r /content/drive/MyDrive/fundus_research/{checkpoints,dataset,MAPLES-DR} /content/work/

# 3. Install lightweight dependencies
pip install -q xlrd rich pyyaml && pip install -q --no-deps -e /content/work/MAPLES-DR

# 4a. Run full Phase A at native resolution (BF16)
python -m rp01.run_phase_a \
  --config configs/phase_a.yaml \
  --output-dir outputs/phase_a_native \
  --device cuda --amp bf16

# 4b. Run 512px simulated CIMT resolution stress check
python -m rp01.run_phase_a \
  --config configs/phase_a.yaml \
  --output-dir outputs/phase_a_sim512 \
  --device cuda --amp bf16 \
  --simulate-cimt-res 512

# 5. Sync outputs back to Google Drive
cp -r /content/work/outputs/phase_a_* /content/drive/MyDrive/fundus_research/outputs/
```

Each run produces: `metrics_{branch}.csv`, `reliability_features.csv`, `reliability_calibrator.joblib`, and `PHASE_A_REPORT.md`.

---

## 5. Primary Dataset Citations
- **China-Fundus-CIMT:** Guo et al., *Scientific Data* (2025), DOI: `10.1038/s41597-025-04930-z`.
- **MAPLES-DR:** Lepetit-Aimon et al., *Scientific Data* (2024), DOI: `10.1038/s41597-024-03739-6`.
- **MESSIDOR:** Decencière et al., *Image Analysis & Stereology* (2014), DOI: `10.5566/ias.1155`.
- **LES-AV:** Orlando et al., *MICCAI* (2018).
