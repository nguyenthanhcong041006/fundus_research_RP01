# RP01 Phase A (Offline Expert Validation & Reliability Calibration) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` (user-selected inline execution) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây dựng package Python độc lập, không rò rỉ dữ liệu và sẵn sàng chạy trên Google Colab (`rp01/`) để kiểm định toàn bộ 4 mô hình chuyên gia phân đoạn đáy mắt (`vessel`, `av`, `od_oc`, `lesion`) trên 4 bộ dữ liệu đã kiểm toán (`MAPLES-DR+MESSIDOR`, `IDRiD Test`, `RETA Train`, `LES-AV`) và huấn luyện bộ ước lượng độ tin cậy từng nhánh $r_j \in [0, 1]$ dựa trên QC vùng ảnh và độ ổn định qua biến đổi (tuyệt đối không dùng xác suất lớp đầu ra).

**Architecture:** Kiến trúc modular `rp01/` đặt tại `C:\Users\THANH CONG\Downloads\fundus_research\rp01\`, không phụ thuộc runtime vào `C:\Users\THANH CONG\Documents\eyes\` để dễ nén/upload thẳng lên Google Colab. Các mô hình và hàm tiền xử lý khớp chính xác với lúc train (`letterbox 512` + `/255.0` cho 3 U-Net; `letterbox 2048` + `ben_graham_equalize(sigma=30.0)` + sliding-window `512px` Gaussian cho `AttentionUNet`). Một CLI duy nhất `python -m rp01.run_phase_a` phục vụ cả smoke test CPU cục bộ (`--limit 2`) lẫn full run trên Colab L4/A100 (`--device cuda --amp bf16`), xuất bảng CSV, `reliability_calibrator.joblib` và `PHASE_A_REPORT.md`.

**Tech Stack:** Python 3.11, PyTorch (`cpu` cục bộ / `cuda` `bf16` trên Colab L4 & A100), OpenCV, Pillow, NumPy, Pandas, SciPy, scikit-learn, joblib, PyYAML, `maples-dr`, `pytest`.

**Spec:** [rp01_pipeline_implementation_plan.md](file:///C:/Users/THANH%20CONG/Downloads/fundus_research/rp01_pipeline_implementation_plan.md), [project_fundus_rp01_context.md](file:///C:/Users/THANH%20CONG/Downloads/fundus_research/project_fundus_rp01_context.md), [phase1_verification_report.md](file:///C:/Users/THANH%20CONG/Downloads/fundus_research/phase1_verification_report.md).

---

## User Review Required

> [!IMPORTANT]
> Trước khi tôi bắt đầu thực thi 6 task bên dưới bằng `executing-plans`, vui lòng duyệt 3 quyết định thiết kế sau:
> 1. **Đóng gói độc lập `rp01/` (không import `Documents/eyes`):** Đã duyệt — chép tối thiểu `UNet`, `AttentionUNet`, `letterbox_rgb/mask`, `unpad_mask`, `ben_graham_equalize`, `sliding_window_inference` vào `rp01/`.
> 2. **Git repo:** Đã duyệt — khởi tạo `git init` với `.gitignore` chặn `dataset/`, `checkpoints/`, `outputs/`, `MAPLES-DR/`, `*.pth`, `*.joblib`, `*.zip`, `*.rar`, `*.tif`, `*.tiff`, `*.mat`, `*.docx`, `*.xlsx`.
> 3. **Thiết kế bộ ước lượng độ tin cậy nhánh $r_j$ + 5 ràng buộc kỹ thuật đã chốt:**
>    - **Chuẩn hóa QC 512×512:** `compute_region_qc` bắt buộc letterbox ảnh đầu vào về `512×512` trước khi tính mọi chỉ số độ nét/tương phản; CLI thêm `--simulate-cimt-res 512` để đo suy hao khi nguồn ảnh đầu vào chỉ `512px`.
>    - **Không dùng GT cho `od_blur`:** Pha A truyền `pred_od_mask` từ `od_oc` expert vào `compute_region_qc` (không truyền GT `od_mask`), kèm fallback xác định `qc_od_blur = qc_center_blur`, `qc_od_detected = 0.0` khi mask rỗng.
>    - **Khóa target & chống overfit cho $r_j$:** Nhánh `av` (hoặc bất kỳ nhánh nào `n_fit < 40`) chỉ fit `Ridge` (không chạy GBR); nhánh `od_oc` chỉ fit $r_{\text{od\_oc}}$ trên `192` ảnh `MAPLES-DR` có đủ cả OD & OC (báo cáo `IDRiD` OD-only riêng, `fit_reliability=False`); nhánh `lesion` dùng `primary_dice = nanmean` trên các kênh có GT dương tính và loại ảnh lành (empty GT) khỏi bước fit (log rõ `n_empty_gt_excluded`).
>    - **Edge cases cho `compute_transform_stability`:** Nhánh `av` tính macro-Dice riêng lớp `1` (artery) và lớp `2` (vein), loại bỏ background `0`; với mask rỗng ở cả gốc lẫn biến đổi trả `1.0` thay vì `NaN`, luôn log `stab_pred_pos_ratio`.
>    - **An toàn feature & test padding/parity:** Dùng whitelist (`qc_*`, `stab_*`) kết hợp `FORBIDDEN_TOKENS` trong `ReliabilityEstimator`, test `letterbox`/`unpad_mask` kích thước lẻ (`101×199`, `1444×1620`), và test parity 4 wrapper với mã gốc `Documents/eyes` trên ảnh thật.

## Global Constraints

- **READ-ONLY** tuyệt đối trên `dataset/`, `checkpoints/`, `MAPLES-DR/`, và `C:\Users\THANH CONG\Documents\eyes\`.
- **Chống rò rỉ dữ liệu cứng:** `load_idrid_samples(..., split="train", task="lesion")` bắt buộc `raise ValueError` (do `best_patch_lesion_model.pth` đã train trên 54 ảnh `IDRiD train`). `RETA train` (54 ảnh) chỉ được gán cho nhánh `vessel`, không bao giờ chấm `lesion`.
- **Cấu hình chính xác 4 checkpoint expert:**
  - `vessel` → `checkpoints/vessels/best_vessel_model.pth`: `UNet(in_channels=3, num_classes=1, norm_type="batch")`, input `512×512` RGB `/255.0`, sigmoid threshold `0.5`.
  - `av` → `checkpoints/artery_vein/best_av_model.pth`: `UNet(in_channels=3, num_classes=3, norm_type="batch")`, input `512×512` RGB `/255.0`, `argmax` (`0=bg, 1=artery, 2=vein`).
  - `od_oc` → `checkpoints/optic_disc_cup/best_od_oc_model.pth`: `UNet(in_channels=3, num_classes=2, norm_type="group", num_groups=8)`, input `512×512` RGB `/255.0`, sigmoid threshold `0.5` (`ch0=OD, ch1=OC`).
  - `lesion` → `checkpoints/lesions/best_patch_lesion_model.pth`: `AttentionUNet(in_channels=3, num_classes=4)`, input `2048×2048` letterbox + `ben_graham_equalize(sigma=30.0)` + `/255.0`, sliding-window `patch_size=512`, `stride=512` (cấu hình được `256`), sigmoid thresholds `(0.60, 0.65, 0.55, 0.55)` cho `(MA, HE, EX, SE)`.
- **Ánh xạ tổn thương `MAPLES-DR` ↔ `IDRiD`:** `ch0=MA ↔ microaneurysms`, `ch1=HE ↔ hemorrhages`, `ch2=EX ↔ exudates`, `ch3=SE ↔ cotton_wool_spots`. Vùng `brightUncertains` & `redUncertains` lưu riêng trong `ignore_masks` để báo cáo song song (bỏ qua vùng uncertain vs tính chặt).
- **Môi trường test cục bộ:** Toàn bộ `pytest tests/ -v` chạy offline trên CPU `.venv` (`C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe`) trong `< 30s`.

## Review Focus

1. **MAPLES-DR thiếu mask & 2 ảnh trùng:** 6 ảnh thiếu `OpticCup` (`134/138` train, `58/60` test), 1 ảnh thiếu `Macula`, `AdditionalData` chứa 2 ảnh trùng → loader chỉ dùng **198 ảnh đã loại trùng**, trả `None` (không trả mảng toàn 0) cho mask thiếu để evaluator bỏ qua thay vì chấm `Dice=0.0`.
2. **LES-AV giao chéo A/V, mạch uncertain, ảnh đa kích thước & mask palette GIF:** 21 ảnh `1620×1444` + 1 ảnh `2196×1958`, `masks/*_mask.gif` ở `mode='P'`, `RGB(0,255,0)` là giao chéo (nằm trong cả `arteries/` & `veins/`), `RGB(255,255,255)` là mạch uncertain → loader phải convert GIF sang bool và tạo `ignore_masks["av"] = crossing | uncertain`; evaluator chấm pure A/V Dice loại trừ vùng ignore và chấm overall binary vessel Dice trên `vessel-segmentations/`.
3. **Ground-truth tổn thương rỗng (empty GT):** Ảnh lành (`MAPLES-DR` R0) và `IDRiD Test` (13/27 ảnh không có Soft Exudates) có 0 pixel GT → `compute_binary_metrics` phải trả `gt_present=False, dice=np.nan` và theo dõi `pred_positive_px` (false-positive area) riêng, không trộn NaN làm hỏng trung bình trên nhóm `gt_present=True`.
4. **Lệch `GroupNorm` vs `BatchNorm2d` ở `best_od_oc_model.pth`:** Load bằng `BatchNorm2d` sẽ lỗi → `load_expert("od_oc", ...)` bắt buộc dùng `norm_type="group", num_groups=8` với `strict=True`.
5. **Tự tải ngầm Figshare trong `maples_dr.configure()`:** Truyền nhầm `MAPLES-DR_dataset` thay vì `MAPLES-DR_dataset/AdditionalData` khiến thư viện tự tải lại mạng → loader phải kiểm tra `(additional_data_dir / "dataset_record.yaml").is_file()` trước khi gọi `maples_dr.configure(...)`.

---

## File Structure

```text
configs/
└── phase_a.yaml                   # Khóa đường dẫn, ngưỡng, seed, perturbation cho Pha A (local + Colab override)
rp01/
├── __init__.py
├── config.py                      # Dataclass PhaseAConfig + YAML loader
├── utils/
│   ├── __init__.py
│   └── image.py                   # letterbox_rgb/mask, unpad_mask, ben_graham_equalize, detect_fov_mask
├── experts/
│   ├── __init__.py
│   ├── architectures.py           # UNet (BatchNorm/GroupNorm), AttentionUNet, sliding_window_inference
│   └── wrappers.py                # BaseExpert, ExpertOutput, load_expert() với strict=True
├── data/
│   ├── __init__.py
│   └── phase_a_datasets.py        # PhaseASample + 4 loaders (MAPLES-DR, IDRiD, RETA, LES-AV) + leakage guard
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py                 # compute_binary_metrics, compute_av_metrics, compute_vcdr
│   └── eval_experts.py            # evaluate_branch_on_samples() -> DataFrame
├── reliability/
│   ├── __init__.py
│   ├── qc.py                      # compute_region_qc() (global/central/peripheral/OD)
│   ├── stability.py               # compute_transform_stability() (unsupervised hflip + gamma)
│   └── estimator.py               # ReliabilityEstimator (OOF Ridge vs GBR, cấm prob columns, save/load)
└── run_phase_a.py                 # CLI runner: local CPU smoke test & Colab L4/A100 full run
tests/
├── test_image_utils.py
├── test_experts.py
├── test_phase_a_datasets.py
├── test_metrics.py
├── test_reliability.py
└── test_phase_a_e2e.py
```

---

## Proposed Changes (6 TDD Tasks)

### Task 1: Config & Image Preprocessing Utilities

**Files:**
- Create: `configs/phase_a.yaml`
- Create: `rp01/__init__.py`
- Create: `rp01/config.py`
- Create: `rp01/utils/__init__.py`
- Create: `rp01/utils/image.py`
- Test: `tests/test_image_utils.py`

**Interfaces:**
- Produces:
  - `PhaseAConfig.from_yaml(path: str | Path) -> PhaseAConfig` (fields: `data_root`, `checkpoints_dir`, `output_dir`, `seed`, `lesion_base_size`, `lesion_patch_size`, `lesion_stride`, `lesion_thresholds`, `expert_image_size`, `vessel_threshold`, `od_oc_threshold`, `perturbations`, `qc_blur_reject`, `qc_fov_min`)
  - `detect_fov_mask(image_rgb: np.ndarray, threshold: int = 10) -> np.ndarray` (bool/uint8 `(H, W)`)
  - `letterbox_rgb(image: np.ndarray, target_size: int = 512) -> tuple[np.ndarray, dict]`
  - `letterbox_mask(mask: np.ndarray, target_size: int = 512, pad_meta: dict | None = None) -> np.ndarray` (NEAREST, supports 2D & 3D CHW/HWC)
  - `unpad_mask(padded_mask: np.ndarray, pad_meta: dict) -> np.ndarray` (NEAREST, restores exact `(orig_h, orig_w)`)
  - `ben_graham_equalize(image_rgb: np.ndarray, sigma: float = 30.0, fov_mask: np.ndarray | None = None) -> np.ndarray`
  - `downsample_max_side(rgb: np.ndarray, max_side: int = 512) -> np.ndarray` (cho `--simulate-cimt-res`)
  - Test bổ sung kích thước lẻ (`101×199`, `1444×1620`) cho `letterbox_rgb`/`letterbox_mask`/`unpad_mask`.

- [ ] **Step 1: Write failing tests in `tests/test_image_utils.py`**

```python
def test_config_loads_defaults():
    cfg = PhaseAConfig.from_yaml("configs/phase_a.yaml")
    assert cfg.expert_image_size == 512
    assert cfg.lesion_base_size == 2048
    assert cfg.lesion_thresholds == (0.60, 0.65, 0.55, 0.55)

def test_letterbox_unpad_preserves_shape_and_labels():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[20:60, 50:150] = 2  # multi-class label must stay integer (no interpolation bleed)
    lb_img, meta = letterbox_rgb(img, target_size=128)
    lb_mask = letterbox_mask(mask, target_size=128, pad_meta=meta)
    restored = unpad_mask(lb_mask, meta)
    assert lb_img.shape == (128, 128, 3)
    assert set(np.unique(lb_mask)).issubset({0, 2})
    assert restored.shape == (100, 200)
    assert np.array_equal(restored, mask)

def test_ben_graham_zeros_outside_fov():
    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    fov = np.zeros((64, 64), dtype=np.uint8)
    fov[16:48, 16:48] = 1
    out = ben_graham_equalize(img, sigma=5.0, fov_mask=fov)
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.all(out[fov == 0] == 0)
```

- [ ] **Step 2: Run test to verify RED**
  - Run: `& "C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe" -m pytest tests/test_image_utils.py -v`
  - Expected: `ModuleNotFoundError: No module named 'rp01'`

- [ ] **Step 3: Implement `configs/phase_a.yaml`, `rp01/config.py`, and `rp01/utils/image.py`**
  - Giữ đúng công thức `ben_graham_equalize` (`cv2.addWeighted(rgb, 4.0, GaussianBlur(rgb, (0,0), sigma), -4.0, 128)`) và `letterbox_rgb/mask` + `unpad_mask` khớp 100% với `Documents/eyes/src/preprocessing/`.

- [ ] **Step 4: Run test to verify GREEN**
  - Expected: `3 passed`

---

### Task 2: Self-Contained Expert Architectures & Wrappers

**Files:**
- Create: `rp01/experts/__init__.py`
- Create: `rp01/experts/architectures.py`
- Create: `rp01/experts/wrappers.py`
- Test: `tests/test_experts.py`

**Interfaces:**
- Consumes: `letterbox_rgb`, `unpad_mask`, `ben_graham_equalize`, `detect_fov_mask` from Task 1.
- Produces:
  - `UNet(in_channels=3, num_classes=1, bilinear=True, norm_type="batch", num_groups=8)`
  - `AttentionUNet(in_channels=3, num_classes=4)`
  - `sliding_window_inference(model, image_tensor, patch_size=512, stride=512, batch_size=4, device="cpu", use_amp=False) -> torch.Tensor` (tự nhận `num_classes` từ output model thay vì hardcode `4`, hỗ trợ `torch.amp.autocast(..., dtype=torch.bfloat16)` khi `use_amp=True` & CUDA)
  - `@dataclass ExpertOutput(prob_map: np.ndarray, pred_mask: np.ndarray, pad_meta: dict)` (đã unpad về kích thước ảnh gốc `(H, W)` hoặc `(C, H, W)`)
  - `BaseExpert.predict(rgb: np.ndarray, fov_mask: np.ndarray | None = None) -> ExpertOutput`
  - `load_expert(branch: Literal["vessel","av","od_oc","lesion"], ckpt_path: Path, device: str = "cpu", **kwargs) -> BaseExpert` (dùng `strict=True`, `weights_only=False`)

- [ ] **Step 1: Write failing tests in `tests/test_experts.py`**
  - `test_load_all_four_real_checkpoints_strict()`: load trực tiếp cả 4 tệp `.pth` thật từ `checkpoints/` trên CPU (ghim chặt Review Focus #4: `od_oc` dùng `GroupNorm`).
  - `test_predict_output_shapes_restored()`: chạy forward trên ảnh tổng hợp `128×160` RGB (`base_size=512, stride=512` cho `lesion` để test chạy nhanh <5s trên CPU), khẳng định:
    - `vessel`: `pred_mask.shape == (128, 160)`, values ⊆ `{0, 1}`
    - `av`: `prob_map.shape == (3, 128, 160)`, `pred_mask.shape == (128, 160)`, values ⊆ `{0, 1, 2}`
    - `od_oc`: `pred_mask.shape == (2, 128, 160)`, values ⊆ `{0, 1}`
    - `lesion`: `pred_mask.shape == (4, 128, 160)`, values ⊆ `{0, 1}`
  - `test_unknown_branch_raises()`: `load_expert("invalid", ...)` → `ValueError`.

- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Implement `rp01/experts/architectures.py` and `rp01/experts/wrappers.py`**
- [ ] **Step 4: Run test to verify GREEN**
  - Run: `& "C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe" -m pytest tests/test_experts.py -v`
  - Expected: `3 passed`

---

### Task 3: Leakage-Free Phase A Dataset Loaders

**Files:**
- Create: `rp01/data/__init__.py`
- Create: `rp01/data/phase_a_datasets.py`
- Test: `tests/test_phase_a_datasets.py`

**Interfaces:**
- Produces:
  - `@dataclass PhaseASample(dataset: str, split: str, image_id: str, rgb: np.ndarray, fov_mask: np.ndarray, gt_masks: dict[str, np.ndarray | None], ignore_masks: dict[str, np.ndarray], meta: dict)`
  - `load_maples_dr_samples(additional_data_dir: Path, messidor_dir: Path, split: str = "all", limit: int | None = None) -> list[PhaseASample]` (chỉ dùng `train`/`test`/`all` = 198 ảnh loại trùng; **kiểm tra `dataset_record.yaml` tồn tại** trước khi gọi `maples_dr.configure`; trả `None` cho `optic_cup` thiếu ở 6 ảnh và `macula` thiếu ở 1 ảnh; lưu `bright_uncertain`, `red_uncertain` trong `ignore_masks`)
  - `load_idrid_samples(idrid_dir: Path, split: str = "test", task: str = "lesion", limit: int | None = None) -> list[PhaseASample]` (**LEAKAGE GUARD:** `if task == "lesion" and split != "test": raise ValueError(...)`)
  - `load_reta_samples(reta_dir: Path, limit: int | None = None) -> list[PhaseASample]` (54 ảnh `images/train/{img,mask,vessel}`, không dùng `test` vì ẩn mask)
  - `load_les_av_samples(les_av_dir: Path, limit: int | None = None) -> list[PhaseASample]` (22 ảnh; convert `masks/*_mask.gif` từ `'P'` → bool; tạo `ignore_masks["av"]` từ `(arteries & veins)` ∪ `(RGB == (255,255,255))` để loại trừ crossing & uncertain; đọc `Data.xlsx` vào `meta`)

- [ ] **Step 1: Write failing tests in `tests/test_phase_a_datasets.py`**
  - `test_idrid_lesion_train_leakage_guard()`: khẳng định `load_idrid_samples(..., split="train", task="lesion")` raise `ValueError`.
  - `test_maples_dr_rejects_wrong_dir_without_download()`: truyền `dataset/MAPLES-DR_dataset` (thiếu `dataset_record.yaml`) → `FileNotFoundError` ngay lập tức (ghim Review Focus #5).
  - `test_maples_dr_dedup_and_missing_cup_is_none()`: kiểm tra số lượng list ID = 198 (không trùng 2 ảnh duplicate), load mẫu `20051020_55346_0100_PP` → `gt_masks["macula"] is None` và load 1 trong 6 ảnh thiếu cup → `gt_masks["optic_cup"] is None` (ghim Review Focus #1).
  - `test_les_av_loads_all_22_and_handles_crossing_uncertain()`: kiểm tra 22/22 ảnh load sạch, `sizes` chứa cả `(1444, 1620)` và `(1958, 2196)`, `ignore_masks["av"].sum() > 0`, `gt_masks["artery"]` & `gt_masks["vein"]` sau khi trừ `ignore_masks["av"]` không giao nhau (ghim Review Focus #2).
  - `test_reta_loads_54_train_binary_vessels()`: kiểm tra 54 mẫu, mask nhị phân `{0, 1}`.

- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Implement `rp01/data/phase_a_datasets.py`**
- [ ] **Step 4: Run test to verify GREEN**

---

### Task 4: Segmentation Metrics & Offline Expert Evaluator

**Files:**
- Create: `rp01/evaluation/__init__.py`
- Create: `rp01/evaluation/metrics.py`
- Create: `rp01/evaluation/eval_experts.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `BaseExpert` (Task 2), `PhaseASample` (Task 3).
- Produces:
  - `compute_binary_metrics(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray | None = None) -> dict` (`dice`, `iou`, `sensitivity`, `specificity`, `precision`, `gt_positive_px`, `pred_positive_px`, `gt_present`; nếu `gt_positive_px == 0` thì `gt_present=False`, `dice=np.nan`, `iou=np.nan`, `sensitivity=np.nan`, `precision=np.nan`, vẫn tính `pred_positive_px` và `specificity`)
  - `compute_av_metrics(pred_3class: np.ndarray, gt_artery: np.ndarray, gt_vein: np.ndarray, gt_vessel: np.ndarray, valid_mask: np.ndarray, ignore_av_mask: np.ndarray) -> dict` (trả `artery_dice`, `vein_dice`, `mean_av_dice`, `vessel_dice`, `av_accuracy`, đồng thời trả `artery_dice_raw`, `vein_dice_raw` để đối chiếu)
  - `compute_vcdr(od_mask: np.ndarray | None, oc_mask: np.ndarray | None) -> float | None`
  - `evaluate_branch_on_samples(branch: str, expert: BaseExpert, samples: list[PhaseASample]) -> pd.DataFrame` (1 dòng / ảnh, kèm cột `primary_dice` chuẩn hóa cho Task 5; skip sạch `OpticCup=None` với `cup_dice=np.nan`; chặn `branch=="lesion"` nếu bất kỳ sample nào có `dataset=="RETA"` hoặc `dataset=="IDRiD" and split=="train"`)

- [ ] **Step 1: Write failing tests in `tests/test_metrics.py`**
  - `test_binary_metrics_exact_values()` (mask 4×4 biết trước Dice/IoU/Sens/Spec).
  - `test_binary_metrics_empty_gt_sets_nan_and_tracks_fp()` (ghim Review Focus #3).
  - `test_av_metrics_excludes_crossing_and_uncertain_pixels()` (ghim Review Focus #2).
  - `test_evaluator_skips_missing_cup_and_blocks_lesion_on_reta()`.

- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Implement `rp01/evaluation/metrics.py` and `rp01/evaluation/eval_experts.py`**
- [ ] **Step 4: Run test to verify GREEN**

---

### Task 5: Region-Aware QC, Transformation Stability & Reliability Estimator

**Files:**
- Create: `rp01/reliability/__init__.py`
- Create: `rp01/reliability/qc.py`
- Create: `rp01/reliability/stability.py`
- Create: `rp01/reliability/estimator.py`
- Test: `tests/test_reliability.py`

**Interfaces:**
- Consumes: `BaseExpert` (Task 2), `primary_dice` DataFrame (Task 4).
- Produces:
  - `compute_region_qc(rgb: np.ndarray, fov_mask: np.ndarray, od_mask: np.ndarray | None = None) -> dict[str, float]` (features: `global_blur`, `center_blur`, `periph_blur`, `od_blur`, `mean_brightness`, `contrast_std`, `green_contrast_std`, `underexposed_ratio`, `overexposed_ratio`, `fov_ratio`, `global_blur_only` — phục vụ ablation global-QC vs region-QC+stability)
  - `compute_transform_stability(expert: BaseExpert, rgb: np.ndarray, fov_mask: np.ndarray, perturbations: tuple[str, ...] = ("hflip", "gamma_up", "gamma_down")) -> dict[str, float]` (chỉ so khớp `pred_mask` rời rạc sau nghịch biến đổi bằng Dice/IoU; **không** đọc `prob_map`)
  - `ReliabilityEstimator`:
    - `FORBIDDEN_TOKENS = ("prob", "logit", "softmax", "sigmoid", "entropy", "confidence")` → raise `ValueError` nếu tên cột đặc trưng chứa từ khóa cấm.
    - `.fit(df_features: pd.DataFrame, target_col: str = "primary_dice", branch_col: str = "branch", cv_splits: int = 5) -> dict` (so sánh out-of-fold `Ridge` vs `GradientBoostingRegressor` với `GroupKFold`/stratified fallback khi `n < 20`, lưu đồng thời `global_qc_baseline` Spearman ρ / MAE để báo cáo ablation).
    - `.predict(df_features: pd.DataFrame, branch: str) -> tuple[np.ndarray, np.ndarray]` → `(r_j ∈ [0, 1], missing_flag bool)`.
    - `.save(path: Path)` / `.load(path: Path)` qua `joblib`.

- [ ] **Step 1: Write failing tests in `tests/test_reliability.py`**
  - `test_region_qc_detects_blur_and_darkening()`
  - `test_stability_is_one_for_equivariant_expert_and_drops_with_noise()`
  - `test_estimator_rejects_probability_columns()`
  - `test_estimator_fit_predict_bounds_and_rejection_flag()`

- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Implement `rp01/reliability/{qc,stability,estimator}.py`**
- [ ] **Step 4: Run test to verify GREEN**

---

### Task 6: End-to-End Phase A CLI Runner & Colab Execution Recipe

**Files:**
- Create: `rp01/run_phase_a.py`
- Test: `tests/test_phase_a_e2e.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces CLI:
  ```bash
  python -m rp01.run_phase_a \
    --config configs/phase_a.yaml \
    --output-dir outputs/phase_a \
    --device auto \
    --amp bf16 \
    --branches vessel av od_oc lesion \
    [--limit 2]
  ```
- Mapping cohort mặc định (khóa chống rò rỉ):
  - `vessel` → `RETA Train (54)` + `MAPLES-DR (198)` + `LES-AV (22)`
  - `av` → `LES-AV (22)` *(ngoài miền; tùy chọn `--rite-test-manifest` nếu muốn bổ sung 20 ảnh trong miền)*
  - `od_oc` → `MAPLES-DR (198 OD / 192 OC)` + `IDRiD A. Seg Test (27 OD)` *(+ Train 54 OD vì `best_od_oc_model` train trên REFUGE2)*
  - `lesion` → `MAPLES-DR (198)` + `IDRiD A. Seg Test (27)` *(KHÔNG có IDRiD Train / RETA Train)*
- Outputs:
  - `outputs/phase_a/metrics_{branch}.csv`
  - `outputs/phase_a/reliability_features.csv`
  - `outputs/phase_a/reliability_calibrator.joblib`
  - `outputs/phase_a/PHASE_A_REPORT.md` (bảng Dice/IoU/Sens/Spec theo nhánh × dataset, tỷ lệ empty-GT & FP, Spearman ρ / MAE của `r_j` so với baseline global-QC, và tỷ lệ mẫu bị đánh dấu `missing_flag`)

- [ ] **Step 1: Write failing E2E smoke test in `tests/test_phase_a_e2e.py`**
  - Chạy `run_phase_a.main(["--config", "configs/phase_a.yaml", "--output-dir", str(tmp_path), "--device", "cpu", "--branches", "vessel", "av", "od_oc", "--limit", "1"])`.
  - Assert cả 4 nhóm file output tồn tại, không rỗng, `reliability_features.csv` không chứa cột xác suất lớp.

- [ ] **Step 2: Run test to verify RED**
- [ ] **Step 3: Implement `rp01/run_phase_a.py`**
- [ ] **Step 4: Run full local test suite to verify GREEN**
  - Run: `& "C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe" -m pytest tests/ -v`
  - Expected: toàn bộ test pass offline trên CPU trong `< 30s`.

---

## Verification Plan

### Automated Tests (Local CPU)
```powershell
$env:PYTHONIOENCODING="utf-8"
& "C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe" -m pytest tests/ -v
```
- Smoke test CLI đầy đủ với `--limit 1` trên CPU cho cả 4 nhánh (nhánh `lesion` chạy chậm hơn trên CPU nên mặc định tách cờ hoặc dùng `--lesion-stride 512`).

### Full Run on Google Colab (L4 24GB — khuyến nghị cho Pha A)
```bash
# 1. Copy dữ liệu nén từ Google Drive sang ổ cục bộ /content/ để tránh nghẽn I/O
cp -r /content/drive/MyDrive/fundus_research/{rp01,configs,checkpoints,MAPLES-DR,dataset} /content/work/
# 2. Cài maples-dr editable + dependencies (Colab đã có sẵn torch CUDA + cv2 + sklearn)
pip install -q xlrd rich pyyaml && pip install -q --no-deps -e /content/work/MAPLES-DR
# 3. Chạy toàn bộ Pha A với BF16 trên L4 GPU
cd /content/work && python -m rp01.run_phase_a --config configs/phase_a.yaml --output-dir outputs/phase_a --device cuda --amp bf16
# 4. Đồng bộ kết quả về Google Drive
cp -r /content/work/outputs/phase_a /content/drive/MyDrive/fundus_research/outputs/
```

### Manual Verification
- Mở `outputs/phase_a/PHASE_A_REPORT.md`: kiểm tra (a) `lesion` chỉ chạy trên `MAPLES-DR` (198) và `IDRiD Test` (27), (b) `od_oc` trên `MAPLES-DR` báo `n_cup = 192` (loại đúng 6 ảnh thiếu cup), (c) `LES-AV` báo rõ `n = 22` với A/V Dice đã loại pixel giao chéo/uncertain, (d) Spearman ρ của `r_j` (region QC + stability) ≥ baseline global-QC trước khi chuyển sang Pha B.
