# RP01 — Reliability-Guided Adaptive Fusion (Fundus CIMT)

Nghiên cứu **RP01**: kết hợp thích ứng theo độ tin cậy từng nhánh (`Reliability-Guided Adaptive Fusion`) để phân loại tăng dày lớp nội trung mạc động mạch cảnh (**CIMT**) từ ảnh chụp đáy mắt hai mắt (`China-Fundus-CIMT`).

- **Phase 1 (Data & Checkpoint Audit):** Hoàn tất — `GO` (**0 `BLOCKER`**), chi tiết tại [phase1_verification_report.md](phase1_verification_report.md).
- **Phase A (Offline Expert Validation & Reliability Calibration):** Đã triển khai độc lập trong `rp01/` (pass `27/27` tests, parity số học `atol=1e-4` với mã nguồn checkpoint gốc), chờ chạy full trên Google Colab L4/A100.

---

## 1. Cấu trúc thư mục

```text
.
├── configs/
│   └── phase_a.yaml                     # Đường dẫn, ngưỡng, seed, perturbation cho Pha A
├── rp01/                                # Package độc lập (không phụ thuộc repo ngoài khi chạy Colab)
│   ├── config.py                        # PhaseAConfig + YAML loader
│   ├── utils/image.py                   # letterbox_rgb/mask, unpad_mask, ben_graham_equalize, FOV
│   ├── experts/
│   │   ├── architectures.py             # UNet (BatchNorm/GroupNorm), AttentionUNet, sliding_window
│   │   └── wrappers.py                  # load_expert() strict=True & BaseExpert.predict()
│   ├── data/phase_a_datasets.py         # Loaders chống rò rỉ (MAPLES-DR, IDRiD, RETA, LES-AV)
│   ├── evaluation/
│   │   ├── metrics.py                   # Dice/IoU/Sens/Spec, A/V pure metrics, vCDR
│   │   └── eval_experts.py              # evaluate_branch_on_samples() + leakage guard
│   ├── reliability/
│   │   ├── qc.py                        # Region QC chuẩn hóa 512×512 (chỉ dùng pred_od_mask)
│   │   ├── stability.py                 # Transformation stability (hflip, gamma; không dùng prob_map)
│   │   └── estimator.py                 # ReliabilityEstimator (whitelist qc_*/stab_*, Ridge khi n<40)
│   └── run_phase_a.py                   # CLI runner: CPU smoke test & Colab L4/A100 full run
├── tests/                               # 6 test files (27 unit & E2E smoke tests)
├── audit_rp01.py                        # Script kiểm toán READ-ONLY Phase 1
├── phase1_verification_report.md        # Báo cáo kiểm toán chốt cuối Phase 1
├── implementation_plan.md               # Kế hoạch triển khai Pha A đã duyệt
├── project_fundus_rp01_context.md       # Ngữ cảnh đề cương RP01
└── rp01_pipeline_implementation_plan.md # Lộ trình tổng thể 6 tháng
```

**Tài nguyên cục bộ bị `.gitignore` chặn (không đẩy lên Git):** `dataset/`, `checkpoints/`, `MAPLES-DR/` (repo `maples-dr` đã clone), `outputs/`, `*.pth`, `*.joblib`, `*.zip`, `*.rar`, `*.tif`, `*.tiff`, `*.mat`, `*.docx`, `*.xlsx`.

---

## 2. Ánh xạ Checkpoint ↔ Tập kiểm định Pha A (chống rò rỉ)

| Nhánh | Checkpoint (`.pth`) | Kiến trúc / Input | Tập kiểm định Pha A | Không chấm trên |
| --- | --- | --- | --- | --- |
| `vessel` | `checkpoints/vessels/best_vessel_model.pth` | U-Net (`BatchNorm`), 1 lớp, `512px` | `RETA Train` (54) + `MAPLES-DR` (198) + `LES-AV` (22) | `RETA Test` (ẩn nhãn) |
| `av` | `checkpoints/artery_vein/best_av_model.pth` | U-Net (`BatchNorm`), 3 lớp, `512px` | `LES-AV` (22 — loại giao chéo & uncertain; fit `Ridge` duy nhất do `n<40`) | `RETA` (không có nhãn A/V) |
| `od_oc` | `checkpoints/optic_disc_cup/best_od_oc_model.pth` | U-Net (`GroupNorm`), 2 lớp, `512px` | `MAPLES-DR` (192 OD+OC fit $r_j$; 6 OD-only chỉ báo cáo) + `IDRiD` (81 OD-only) | `REFUGE2` train/val |
| `lesion` | `checkpoints/lesions/best_patch_lesion_model.pth` | Attention U-Net, 4 lớp (`MA,HE,EX,SE`), `2048px` Ben Graham + patch `512px` | `MAPLES-DR` (198; loại empty-GT khỏi fit $r_j$) + `IDRiD Test` (27) | `IDRiD Train` / `RETA Train` (bị chặn bằng `ValueError`) |

**Tập đích Pha B:** `dataset/CMIT/` (`China-Fundus-CIMT`, 2,903 người / 5,806 ảnh `512×512` PNG, `group`: `1=Train(2603)`, `2=Val(200)`, `3=Test(100)`, `gender`: `0=Nữ, 1=Nam`, `thickness`: `mm`, ngưỡng `0.9 mm`).

---

## 3. Chạy kiểm thử cục bộ (CPU)

```powershell
$env:PYTHONIOENCODING="utf-8"
& "C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe" -m pytest tests/ -v
```

---

## 4. Chạy Full Pha A trên Google Colab (L4 24GB / A100)

```python
# Ô Python: Mount Google Drive
from google.colab import drive
drive.mount("/content/drive")
```

```bash
# Ô Bash: 1. Clone code từ GitHub (hoặc copy từ Drive)
mkdir -p /content/work && cd /content/work
git clone https://github.com/<username>/<repo-name>.git .

# 2. Copy dữ liệu & checkpoint từ Drive sang ổ cục bộ để tránh nghẽn I/O
cp -r /content/drive/MyDrive/fundus_research/{checkpoints,dataset,MAPLES-DR} /content/work/

# 3. Cài phụ thuộc
pip install -q xlrd rich pyyaml && pip install -q --no-deps -e /content/work/MAPLES-DR

# 4a. Chạy Full Pha A ở độ phân giải gốc (BF16)
python -m rp01.run_phase_a \
  --config configs/phase_a.yaml \
  --output-dir outputs/phase_a_native \
  --device cuda --amp bf16

# 4b. Đối chiếu suy hao khi giả lập độ phân giải CIMT 512px
python -m rp01.run_phase_a \
  --config configs/phase_a.yaml \
  --output-dir outputs/phase_a_sim512 \
  --device cuda --amp bf16 \
  --simulate-cimt-res 512

# 5. Đồng bộ kết quả về Google Drive
cp -r /content/work/outputs/phase_a_* /content/drive/MyDrive/fundus_research/outputs/
```

Đầu ra mỗi lần chạy gồm: `metrics_{branch}.csv`, `reliability_features.csv`, `reliability_calibrator.joblib`, và `PHASE_A_REPORT.md`.

---

## 5. Trích dẫn dữ liệu chính
- **China-Fundus-CIMT:** Guo et al., *Scientific Data* (2025), DOI: `10.1038/s41597-025-04930-z`.
- **MAPLES-DR:** Lepetit-Aimon et al., *Scientific Data* (2024), DOI: `10.1038/s41597-024-03739-6`.
- **MESSIDOR:** Decencière et al., *Image Analysis & Stereology* (2014), DOI: `10.5566/ias.1155`.
- **LES-AV:** Orlando et al., *MICCAI* (2018).
