# Báo cáo Kiểm toán Dữ liệu & Checkpoint Giai đoạn 1 — RP01

- **Thời gian chạy:** `2026-12-29 18:04:27`
- **Workspace:** `C:\Users\THANH CONG\Downloads\fundus_research`
- **Script thực thi:** `C:\Users\THANH CONG\Downloads\fundus_research\audit_rp01.py`
- **Chế độ:** **READ-ONLY** (không sửa, xóa, di chuyển bất kỳ dữ liệu gốc hay checkpoint nào).

---
## 1. Kiểm toán `China-Fundus-CIMT` (`dataset/CMIT`)

### 1.1 Cấu trúc thư mục & file metadata
- `dataset/CMIT/`
  - `data_info.json` (754,105 bytes)
  - `Fundus_CIMT_2903 Dataset/` (5806 files)

**Toàn bộ file metadata (`.csv`, `.xlsx`, `.json`, `.txt`):** 1 tệp
- `dataset\CMIT\data_info.json` (754,105 bytes)

### 1.2 Schema, kiểu dữ liệu, tỷ lệ thiếu (NaN) & 5 dòng mẫu
- Định dạng gốc `data_info.json`: `dict` với **2,903** bản ghi khóa cấp cao.
- Tổng số cột (sau khi tách khóa JSON thành `patient_id`): **9** (`['patient_id', 'gender', 'thickness', 'label', 'group', 'True_age', 'age', 'right_eye', 'left_eye']`).

| Cột | Kiểu dữ liệu | Số NaN | % NaN | Chuỗi rỗng | Giá trị duy nhất |
| --- | --- | --- | --- | --- | --- |
| `patient_id` | `str` | 0 | 0.00% | 0 | 2903 |
| `gender` | `int64` | 0 | 0.00% | 0 | 2 |
| `thickness` | `float64` | 0 | 0.00% | 0 | 15 |
| `label` | `int64` | 0 | 0.00% | 0 | 2 |
| `group` | `int64` | 0 | 0.00% | 0 | 3 |
| `True_age` | `int64` | 0 | 0.00% | 0 | 71 |
| `age` | `float64` | 0 | 0.00% | 0 | 71 |
| `right_eye` | `str` | 0 | 0.00% | 0 | 2903 |
| `left_eye` | `str` | 0 | 0.00% | 0 | 2903 |

**5 dòng mẫu (đã băm SHA-256 phần định danh bệnh nhân):**

| patient_id | gender | thickness | label | group | True_age | age | right_eye | left_eye |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sha256:601a61a6 | 0 | 0.8 | 0 | 1 | 63 | 0.684931506849315 | sha256:601a61a6_R.png | sha256:601a61a6_L.png |
| sha256:936e98c5 | 1 | 1.2 | 1 | 1 | 61 | 0.6575342465753424 | sha256:936e98c5_R.png | sha256:936e98c5_L.png |
| sha256:0d23e2e3 | 1 | 1.2 | 1 | 1 | 64 | 0.6986301369863013 | sha256:0d23e2e3_R.png | sha256:0d23e2e3_L.png |
| sha256:6c6c47ac | 0 | 0.7 | 0 | 1 | 53 | 0.547945205479452 | sha256:6c6c47ac_R.png | sha256:6c6c47ac_L.png |
| sha256:ab72d15a | 0 | 1.2 | 1 | 1 | 66 | 0.7260273972602739 | sha256:ab72d15a_R.png | sha256:ab72d15a_L.png |

### 1.3 Xác nhận biến nhân khẩu học & lâm sàng
- `patient_id`: **CÓ** (khóa chính của `data_info.json`, trùng lặp: **0**).
- `eye` (L/R): **CÓ** (cột `left_eye` và `right_eye` tương ứng hậu tố `_L.png` / `_R.png`).
- `age`: **CÓ** (`True_age`: min=13, max=86, mean=47.9404, median=50.0000; `age`: min=0.0, max=1.0, mean=0.4786, median=0.5068).
  - Kiểm tra quan hệ `True_age` vs `age` (chuẩn hóa): Pearson r = `1.000000`.
- `sex`/`gender`: **CÓ** (cột `gender`, phân bố giá trị mã hóa: `{1: 1862, 0: 1041}` — lưu ý JSON không có từ điển giải thích 0/1 là Nam hay Nữ).
- Biến lâm sàng khác (huyết áp, HbA1c, lipid, DR, bệnh nền...): **KHÔNG TÌM THẤY**.

### 1.4 Đếm số người, số ảnh & đối chiếu metadata–ổ đĩa
- Số `patient_id` duy nhất trong JSON: **2,903** (tổng dòng: 2,903).
- Tổng số file ảnh trong `Fundus_CIMT_2903 Dataset/`: **5,806**.
- Theo metadata JSON: đủ 2 mắt = **2,903**, chỉ 1 mắt = **0**, 0 mắt = **0**.
- Kiểm chứng thực tế trên ổ đĩa: đủ 2 mắt = **2,903**, chỉ 1 mắt = **0**, 0 mắt = **0**.
- File ảnh được tham chiếu trong JSON nhưng thiếu trên ổ đĩa: **0**.
- File ảnh tồn tại trên ổ đĩa nhưng không có trong JSON (orphan): **0**.

### 1.5 Kiểm tra nhãn CIMT & phân bố lớp (cấp người)
**Nhãn nhị phân (`label`) ở cấp người:**

| `label` | Số người | Tỷ lệ |
| --- | --- | --- |
| 0 | 849 | 29.25% |
| 1 | 2054 | 70.75% |

**Số đo CIMT liên tục (`thickness`, đơn vị kỳ vọng mm — chưa có file README xác nhận đơn vị):** n_valid=2903, min=0.5000, p25=0.8000, median=1.0000, mean=0.9874, std=0.1874, p75=1.1000, max=1.7000, unique=15.

| `label` | n | thickness min | thickness median | thickness max |
| --- | --- | --- | --- | --- |
| 0 | 849 | 0.5000 | 0.8000 | 0.8000 |
| 1 | 2054 | 0.9000 | 1.1000 | 1.7000 |

**Đối chiếu chéo `label × gender` (khớp 100% bài báo *Scientific Data* 2025):**

| `label` | `gender=0` | `gender=1` | Tổng |
| --- | --- | --- | --- |
| 0 | 281 | 568 | 849 |
| 1 | 760 | 1294 | 2054 |
| All | 1041 | 1862 | 2903 |

- **Xác nhận từ bài báo gốc** (Guo et al., *Scientific Data* 04/2025, DOI `10.1038/s41597-025-04930-z`, `github.com/gongajuan/Fundus_CIMT_2903`):
  - `gender`: **`0` = Nữ (Female, 1,041)**, **`1` = Nam (Male, 1,862)**.
  - `thickness`: đơn vị **`mm`** (`0.5–1.7 mm`); ngưỡng cắt **`< 0.9 mm` → `label=0`**, **`≥ 0.9 mm` → `label=1`**.

### 1.6 Kiểm tra chia tập `train/val/test` & rò rỉ `patient_id`
- Tệp chia `train/val/test` rời (CSV/TXT/JSON): **KHÔNG CÓ**.
- Trường `group` trong `data_info.json`: các giá trị duy nhất = `[1, 2, 3]`.

| `group` | Số dòng | Unique `patient_id` | Số ca `label=1` | % `label=1` |
| --- | --- | --- | --- | --- |
| 1 | 2603 | 2603 | 1904 | 73.15% |
| 2 | 200 | 200 | 100 | 50.00% |
| 3 | 100 | 100 | 50 | 50.00% |

- Kiểm tra giao `patient_id` giữa các `group`: `group 1 ∩ group 2` = **0**, `group 1 ∩ group 3` = **0**, `group 2 ∩ group 3` = **0**.
- **Xác nhận chính thức từ bài báo gốc (*Scientific Data* 2025):** `group=1` = **Train (2,603)**, `group=2` = **Val (200, 50/50)**, `group=3` = **Test (100, 50/50)**. *Lưu ý phương pháp học:* do `group=3` chỉ có 100 người cân bằng nhân tạo 50/50, RP01 nên báo cáo song song split chính thức `1/2/3` và split phân tầng theo `patient_id` (80% Dev 5-fold CV / 20% Test ~581 người theo tỷ lệ tự nhiên 70.75%).

### 1.7 Kiểm tra kỹ thuật ảnh (Header toàn bộ + Full Decode mẫu 100 ảnh ngẫu nhiên)
- **Quét header toàn bộ 5,806 ảnh** (5.21s):
  - Kích thước `(W, H)`: `{(512, 512): 5806}`
  - Chế độ màu (`mode`): `{'RGB': 5806}`
  - Định dạng (`format`): `{'PNG': 5806}`
  - Số ảnh lỗi đọc header: **0**
- **Full pixel decode trên mẫu ngẫu nhiên 100 ảnh (seed=42):**
  - Kích thước `(W, H)`: `{(512, 512): 100}` | Chế độ màu: `{'RGB': 100}`
  - Số ảnh lỗi/corrupt: **0**

## 2. Kiểm toán `checkpoints/` & mã nguồn đi kèm

### 2.1 Danh sách tệp trong `checkpoints/`
- Tổng số tệp `.pth` tìm thấy: **6** (đề bài nêu 7 tệp — thư mục `checkpoints/optic_disc/` chỉ có `.gitkeep`, không có file `.pth`).

| Đường dẫn | Bytes | MB |
| --- | --- | --- |
| `checkpoints\artery_vein\best_av_model.pth` | 53,638,811 | 51.15 MB |
| `checkpoints\classification\.gitkeep` | 0 | 0.00 MB |
| `checkpoints\classification\best_dr_classifier.pth` | 16,361,769 | 15.60 MB |
| `checkpoints\classification\best_odir_classifier.pth` | 28,468,618 | 27.15 MB |
| `checkpoints\lesions\.gitkeep` | 0 | 0.00 MB |
| `checkpoints\lesions\best_patch_lesion_model.pth` | 125,682,923 | 119.86 MB |
| `checkpoints\optic_disc\.gitkeep` | 0 | 0.00 MB |
| `checkpoints\optic_disc_cup\.gitkeep` | 0 | 0.00 MB |
| `checkpoints\optic_disc_cup\best_od_oc_model.pth` | 53,589,289 | 51.11 MB |
| `checkpoints\vessels\.gitkeep` | 0 | 0.00 MB |
| `checkpoints\vessels\best_vessel_model.pth` | 53,638,763 | 51.15 MB |

### 2.2 Tìm mã nguồn, config & log đi kèm
- Trong `C:\Users\THANH CONG\Downloads\fundus_research` (loại trừ `dataset/` và `audit_rp01.py`): **23** tệp mã nguồn/config/log.
  - `MAPLES-DR\.github\workflows\documentation.yml`
  - `MAPLES-DR\docs\source\conf.py`
  - `MAPLES-DR\docs\source\examples\visualisation.ipynb`
  - `MAPLES-DR\examples\article_figures.ipynb`
  - `MAPLES-DR\examples\cleanup_export_biomarkers.ipynb`
  - `MAPLES-DR\examples\display_biomarkers.ipynb`
  - `MAPLES-DR\examples\display_biomarkers_jppype.ipynb`
  - `MAPLES-DR\examples\variability_study\intervariability_preselection.ipynb`
  - `MAPLES-DR\examples\variability_study\intervariability_study.ipynb`
  - `MAPLES-DR\examples\variability_study\variability_study_utils.py`
  - `MAPLES-DR\src\maples_dr\config.py`
  - `MAPLES-DR\src\maples_dr\dataset.py`
  - `MAPLES-DR\src\maples_dr\loader.py`
  - `MAPLES-DR\src\maples_dr\preprocessing.py`
  - `MAPLES-DR\src\maples_dr\quick_api.py`
  - `MAPLES-DR\src\maples_dr\utilities.py`
  - `MAPLES-DR\src\maples_dr\__init__.py`
  - `MAPLES-DR\tests\test_maples_dr_cache.py`
  - `MAPLES-DR\tests\test_maples_dr_config.py`
  - `MAPLES-DR\tests\test_maples_dr_dataset.py`
- Trong dự án gốc `C:\Users\THANH CONG\Documents\eyes`: **TÌM THẤY ĐẦY ĐỦ MÃ NGUỒN & CONFIG**:
  - Configs (5): `classification.yaml`, `evaluation.yaml`, `preprocessing.yaml`, `segmentation.yaml`, `train_config.yaml`
  - Models (7): `__init__.py`, `attention_unet.py`, `densenet.py`, `efficientnet.py`, `fusion_model.py`, `losses.py`, `unet.py`
  - Training scripts (9): `__init__.py`, `resume_utils.py`, `train_artery_vein.py`, `train_dr_grading.py`, `train_lesions.py`, `train_multi_disease.py`, `train_optic_disc_cup.py`, `train_patch_lesions.py`, `train_vessels.py`
  - Benchmark report: `MASTER_BENCHMARK_REPORT.md` (CÓ)
  - Số tệp `.pth` trong `Documents/eyes/checkpoints/`: **6** (khớp 100% số lượng và tên file với `fundus_research/checkpoints/`).

### 2.3 Kiểm tra cấu trúc chi tiết từng tệp `.pth`

#### `checkpoints\artery_vein\best_av_model.pth` (51.15 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **110** | Tổng số phần tử (params + buffers): **13,399,445**
- Họ kiến trúc nhận diện: **Classic U-Net (`src.models.unet.UNet`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `inc.double_conv.0.weight` | `(64, 3, 3, 3)` | `torch.float32` |
| `inc.double_conv.1.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.bias` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.running_mean` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.running_var` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `inc.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `inc.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `inc.double_conv.4.running_mean` | `(64,)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `up4.conv.double_conv.1.running_var` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `up4.conv.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `up4.conv.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.running_mean` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.running_var` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.num_batches_tracked` | `()` | `torch.int64` |
| `outc.conv.weight` | `(3, 64, 1, 1)` | `torch.float32` |
| `outc.conv.bias` | `(3,)` | `torch.float32` |
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_artery_vein.py`):**
  - Tập dữ liệu: RITE (`manifests/artery_vein/rite_train.csv`, val_split=0.2 seed=42; test: `rite_test.csv`)
  - Tiền xử lý/input: 512x512 RGB (letterbox)
  - Đầu ra: 3-class pixel segmentation logits (`0=bg, 1=artery, 2=vein`)
  - **Nguy cơ rò rỉ:** Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR (RITE xây từ DRIVE).

#### `checkpoints\classification\best_dr_classifier.pth` (15.60 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **360** | Tổng số phần tử (params + buffers): **4,056,018**
- Họ kiến trúc nhận diện: **EfficientNet-B0 (`src.models.efficientnet.FundusClassifier`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `base.features.0.0.weight` | `(32, 3, 3, 3)` | `torch.float32` |
| `base.features.0.1.weight` | `(32,)` | `torch.float32` |
| `base.features.0.1.bias` | `(32,)` | `torch.float32` |
| `base.features.0.1.running_mean` | `(32,)` | `torch.float32` |
| `base.features.0.1.running_var` | `(32,)` | `torch.float32` |
| `base.features.0.1.num_batches_tracked` | `()` | `torch.int64` |
| `base.features.1.0.block.0.0.weight` | `(32, 1, 3, 3)` | `torch.float32` |
| `base.features.1.0.block.0.1.weight` | `(32,)` | `torch.float32` |
| `base.features.1.0.block.0.1.bias` | `(32,)` | `torch.float32` |
| `base.features.1.0.block.0.1.running_mean` | `(32,)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `base.features.7.0.block.3.1.running_var` | `(320,)` | `torch.float32` |
| `base.features.7.0.block.3.1.num_batches_tracked` | `()` | `torch.int64` |
| `base.features.8.0.weight` | `(1280, 320, 1, 1)` | `torch.float32` |
| `base.features.8.1.weight` | `(1280,)` | `torch.float32` |
| `base.features.8.1.bias` | `(1280,)` | `torch.float32` |
| `base.features.8.1.running_mean` | `(1280,)` | `torch.float32` |
| `base.features.8.1.running_var` | `(1280,)` | `torch.float32` |
| `base.features.8.1.num_batches_tracked` | `()` | `torch.int64` |
| `base.classifier.1.weight` | `(5, 1280)` | `torch.float32` |
| `base.classifier.1.bias` | `(5,)` | `torch.float32` |
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_dr_grading.py`):**
  - Tập dữ liệu: APTOS 2019 (`manifests/dr_grading/aptos_train.csv`, val_split=0.2 seed=42)
  - Tiền xử lý/input: 512x512 RGB (letterbox)
  - Đầu ra: 5-class DR grading logits (`0..4`, softmax)
  - **Nguy cơ rò rỉ:** Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR (tuy nhiên cần kiểm tra trùng lặp ảnh ngoài nếu cần).

#### `checkpoints\classification\best_odir_classifier.pth` (27.15 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **727** | Tổng số phần tử (params + buffers): **7,045,825**
- Họ kiến trúc nhận diện: **DenseNet-121 (`src.models.densenet.FundusMultiLabelDenseNet`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `base.features.conv0.weight` | `(64, 3, 7, 7)` | `torch.float32` |
| `base.features.norm0.weight` | `(64,)` | `torch.float32` |
| `base.features.norm0.bias` | `(64,)` | `torch.float32` |
| `base.features.norm0.running_mean` | `(64,)` | `torch.float32` |
| `base.features.norm0.running_var` | `(64,)` | `torch.float32` |
| `base.features.norm0.num_batches_tracked` | `()` | `torch.int64` |
| `base.features.denseblock1.denselayer1.norm1.weight` | `(64,)` | `torch.float32` |
| `base.features.denseblock1.denselayer1.norm1.bias` | `(64,)` | `torch.float32` |
| `base.features.denseblock1.denselayer1.norm1.running_mean` | `(64,)` | `torch.float32` |
| `base.features.denseblock1.denselayer1.norm1.running_var` | `(64,)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `base.features.denseblock4.denselayer16.norm2.running_var` | `(128,)` | `torch.float32` |
| `base.features.denseblock4.denselayer16.norm2.num_batches_tracked` | `()` | `torch.int64` |
| `base.features.denseblock4.denselayer16.conv2.weight` | `(32, 128, 3, 3)` | `torch.float32` |
| `base.features.norm5.weight` | `(1024,)` | `torch.float32` |
| `base.features.norm5.bias` | `(1024,)` | `torch.float32` |
| `base.features.norm5.running_mean` | `(1024,)` | `torch.float32` |
| `base.features.norm5.running_var` | `(1024,)` | `torch.float32` |
| `base.features.norm5.num_batches_tracked` | `()` | `torch.int64` |
| `base.classifier.1.weight` | `(8, 1024)` | `torch.float32` |
| `base.classifier.1.bias` | `(8,)` | `torch.float32` |
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_multi_disease.py`):**
  - Tập dữ liệu: ODIR-5K (`manifests/multi_disease/odir_{train,val}.csv`)
  - Tiền xử lý/input: 512x512 RGB (letterbox)
  - Đầu ra: 8-class multi-label logits (`N, D, G, C, A, H, M, O`, sigmoid)
  - **Nguy cơ rò rỉ:** Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.

#### `checkpoints\lesions\best_patch_lesion_model.pth` (119.86 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **202** | Tổng số phần tử (params + buffers): **31,403,094**
- Họ kiến trúc nhận diện: **Attention U-Net (`src.models.attention_unet.AttentionUNet`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `conv1.conv.0.weight` | `(64, 3, 3, 3)` | `torch.float32` |
| `conv1.conv.1.weight` | `(64,)` | `torch.float32` |
| `conv1.conv.1.bias` | `(64,)` | `torch.float32` |
| `conv1.conv.1.running_mean` | `(64,)` | `torch.float32` |
| `conv1.conv.1.running_var` | `(64,)` | `torch.float32` |
| `conv1.conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `conv1.conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `conv1.conv.4.weight` | `(64,)` | `torch.float32` |
| `conv1.conv.4.bias` | `(64,)` | `torch.float32` |
| `conv1.conv.4.running_mean` | `(64,)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `up_conv2.conv.1.running_var` | `(64,)` | `torch.float32` |
| `up_conv2.conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `up_conv2.conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `up_conv2.conv.4.weight` | `(64,)` | `torch.float32` |
| `up_conv2.conv.4.bias` | `(64,)` | `torch.float32` |
| `up_conv2.conv.4.running_mean` | `(64,)` | `torch.float32` |
| `up_conv2.conv.4.running_var` | `(64,)` | `torch.float32` |
| `up_conv2.conv.4.num_batches_tracked` | `()` | `torch.int64` |
| `outc.weight` | `(4, 64, 1, 1)` | `torch.float32` |
| `outc.bias` | `(4,)` | `torch.float32` |

> **Kiểm tra đặc biệt `best_patch_lesion_model.pth`:**
> - Lớp đầu ra cuối: `outc.weight` shape `(4, 64, 1, 1)` (`ndim=4`, kernel `1x1 Conv2d`), `outc.bias` shape `(4,)`.
> - **Kết luận chắc chắn:** Đầu ra là **pixel-level segmentation mask logits** (KHÔNG phải patch classification logits), với **4 kênh lớp đầu ra** (xác nhận theo `train_patch_lesions.py` & `test_all_checkpoints.py`: `0=MA, 1=HE, 2=EX, 3=SE`).
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_patch_lesions.py`):**
  - Tập dữ liệu: IDRiD (`manifests/dr_lesions/idrid_lesions_train.csv`, val_split=0.2 seed=42; test: `idrid_lesions_test.csv`)
  - Tiền xử lý/input: 2048x2048 base (letterbox + Ben Graham equalize sigma=30), sliding-window patch 512x512
  - Đầu ra: 4-class pixel segmentation logits (`ch0=MA, ch1=HE, ch2=EX, ch3=SE`, sigmoid)
  - **Nguy cơ rò rỉ:** CẢNH BÁO CAO: ĐÃ TRAIN TRỰC TIẾP TRÊN TẬP TRAIN IDRiD (54 ảnh). Nếu kiểm định trên IDRiD train hoặc RETA train (cùng 54 ảnh IDRiD) sẽ bị RÒ RỈ DỮ LIỆU. Chỉ tập IDRiD Test (27 ảnh) là tách biệt với quá trình train (theo code).

#### `checkpoints\optic_disc_cup\best_od_oc_model.pth` (51.11 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **56** | Tổng số phần tử (params + buffers): **13,391,426**
- Họ kiến trúc nhận diện: **Classic U-Net (`src.models.unet.UNet`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `inc.double_conv.0.weight` | `(64, 3, 3, 3)` | `torch.float32` |
| `inc.double_conv.1.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.bias` | `(64,)` | `torch.float32` |
| `inc.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `inc.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `down1.maxpool_conv.1.double_conv.0.weight` | `(128, 64, 3, 3)` | `torch.float32` |
| `down1.maxpool_conv.1.double_conv.1.weight` | `(128,)` | `torch.float32` |
| `down1.maxpool_conv.1.double_conv.1.bias` | `(128,)` | `torch.float32` |
| `down1.maxpool_conv.1.double_conv.3.weight` | `(128, 128, 3, 3)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `up3.conv.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `up3.conv.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.0.weight` | `(64, 128, 3, 3)` | `torch.float32` |
| `up4.conv.double_conv.1.weight` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.1.bias` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `up4.conv.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `outc.conv.weight` | `(2, 64, 1, 1)` | `torch.float32` |
| `outc.conv.bias` | `(2,)` | `torch.float32` |

- Kiểu normalization thực tế trong checkpoint: **GroupNorm (không có `running_mean`/`running_var`)**.
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_optic_disc_cup.py`):**
  - Tập dữ liệu: REFUGE2 (`manifests/optic_disc_cup/refuge2_{train,val,test}.csv`, 400/400/400)
  - Tiền xử lý/input: 512x512 RGB (letterbox)
  - Đầu ra: 2-channel pixel segmentation logits (`ch0=Optic Disc, ch1=Optic Cup`, sigmoid)
  - **Nguy cơ rò rỉ:** Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.

#### `checkpoints\vessels\best_vessel_model.pth` (51.15 MB)
- Loại đối tượng gốc: `OrderedDict` — **state_dict thuần (OrderedDict/dict chỉ chứa Tensor)**
- Metadata đính kèm trong file `.pth`: **KHÔNG CÓ** (không có `epoch`/`config`/`args`/`classes`; khớp key wrapper: `[]`).
- Tổng số key tensor: **110** | Tổng số phần tử (params + buffers): **13,399,315**
- Họ kiến trúc nhận diện: **Classic U-Net (`src.models.unet.UNet`)**

*10 key đầu:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `inc.double_conv.0.weight` | `(64, 3, 3, 3)` | `torch.float32` |
| `inc.double_conv.1.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.bias` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.running_mean` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.running_var` | `(64,)` | `torch.float32` |
| `inc.double_conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `inc.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `inc.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `inc.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `inc.double_conv.4.running_mean` | `(64,)` | `torch.float32` |

*10 key cuối:*
| Key | Shape | Dtype |
| --- | --- | --- |
| `up4.conv.double_conv.1.running_var` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.1.num_batches_tracked` | `()` | `torch.int64` |
| `up4.conv.double_conv.3.weight` | `(64, 64, 3, 3)` | `torch.float32` |
| `up4.conv.double_conv.4.weight` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.bias` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.running_mean` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.running_var` | `(64,)` | `torch.float32` |
| `up4.conv.double_conv.4.num_batches_tracked` | `()` | `torch.int64` |
| `outc.conv.weight` | `(1, 64, 1, 1)` | `torch.float32` |
| `outc.conv.bias` | `(1,)` | `torch.float32` |
- **Truy vết nguồn huấn luyện (từ `C:\Users\THANH CONG\Documents\eyes\src\training\train_vessels.py`):**
  - Tập dữ liệu: DRIVE (`manifests/vessel/drive_train.csv`, val_split=0.2 seed=42; test: `drive_test.csv`)
  - Tiền xử lý/input: 512x512 RGB (letterbox)
  - Đầu ra: 1-class binary pixel segmentation logits (vessel mask, sigmoid)
  - **Nguy cơ rò rỉ:** Không trùng trực tiếp với IDRiD/RETA/MAPLES-DR.

### 2.4 Số dòng các tệp manifest huấn luyện/kiểm thử tìm thấy trong `Documents/eyes/manifests/`
| Manifest | Số dòng |
| --- | --- |
| `manifests/artery_vein/rite_train.csv` | 20 |
| `manifests/artery_vein/rite_test.csv` | 20 |
| `manifests/vessel/drive_train.csv` | 20 |
| `manifests/vessel/drive_test.csv` | 20 |
| `manifests/optic_disc_cup/refuge2_train.csv` | 400 |
| `manifests/optic_disc_cup/refuge2_val.csv` | 400 |
| `manifests/optic_disc_cup/refuge2_test.csv` | 400 |
| `manifests/dr_lesions/idrid_lesions_train.csv` | 54 |
| `manifests/dr_lesions/idrid_lesions_test.csv` | 27 |
| `manifests/dr_grading/aptos_train.csv` | 3662 |
| `manifests/multi_disease/odir_train.csv` | 2975 |
| `manifests/multi_disease/odir_val.csv` | 525 |

### 2.5 Quét từ khóa bộ dữ liệu trong `Documents/eyes/{configs,src/training}`
| Từ khóa dataset | Có nhắc tới? | Tệp xuất hiện |
| --- | --- | --- |
| `IDRID` | CÓ | `train_config.yaml`, `train_lesions.py`, `train_patch_lesions.py` |
| `MESSIDOR` | KHÔNG | - |
| `MAPLES` | KHÔNG | - |
| `RETA` | KHÔNG | - |
| `DRIVE` | CÓ | `train_config.yaml`, `train_vessels.py` |
| `RITE` | CÓ | `train_config.yaml`, `resume_utils.py`, `train_artery_vein.py`, `train_dr_grading.py`, `train_lesions.py`, `train_multi_disease.py`, `train_optic_disc_cup.py`, `train_patch_lesions.py`, `train_vessels.py` |
| `ODIR` | CÓ | `train_config.yaml`, `train_multi_disease.py` |
| `APTOS` | CÓ | `train_config.yaml`, `train_dr_grading.py` |
| `REFUGE2` | CÓ | `train_config.yaml`, `train_optic_disc_cup.py` |

## 3. Kiểm toán 4 bộ dữ liệu mắt (`MAPLES-DR`, `IDRiD`, `RETA`, `LES-AV`)

### 3.1 `MAPLES-DR` & ảnh gốc `MESSIDOR`

**`MAPLES-DR_dataset/MAPLES-DR/train/`** (tổng **1,651** file ảnh chú giải, **138** image stem duy nhất):

| Thư mục nhãn | Số file | Unique stems |
| --- | --- | --- |
| `BrightUncertains` | 138 | 138 |
| `CottonWoolSpots` | 138 | 138 |
| `Drusens` | 138 | 138 |
| `Exudates` | 138 | 138 |
| `Hemorrhages` | 138 | 138 |
| `Macula` | 137 | 137 |
| `Microaneurysms` | 138 | 138 |
| `Neovascularization` | 138 | 138 |
| `OpticCup` | 134 | 134 |
| `OpticDisc` | 138 | 138 |
| `RedUncertains` | 138 | 138 |
| `Vessels` | 138 | 138 |

**`MAPLES-DR_dataset/MAPLES-DR/test/`** (tổng **718** file ảnh chú giải, **60** image stem duy nhất):

| Thư mục nhãn | Số file | Unique stems |
| --- | --- | --- |
| `BrightUncertains` | 60 | 60 |
| `CottonWoolSpots` | 60 | 60 |
| `Drusens` | 60 | 60 |
| `Exudates` | 60 | 60 |
| `Hemorrhages` | 60 | 60 |
| `Macula` | 60 | 60 |
| `Microaneurysms` | 60 | 60 |
| `Neovascularization` | 60 | 60 |
| `OpticCup` | 58 | 58 |
| `OpticDisc` | 60 | 60 |
| `RedUncertains` | 60 | 60 |
| `Vessels` | 60 | 60 |

**`MAPLES-DR_dataset/AdditionalData/annotations/`** (tổng **2,393** file):

| Thư mục nhãn | Số file |
| --- | --- |
| `BrightUncertains` | 200 |
| `CottonWoolSpots` | 200 |
| `Drusens` | 200 |
| `Exudates` | 200 |
| `Hemorrhages` | 200 |
| `Macula` | 199 |
| `Microaneurysms` | 200 |
| `Neovascularization` | 200 |
| `OpticCup` | 194 |
| `OpticDisc` | 200 |
| `RedUncertains` | 200 |
| `Vessels` | 200 |

- **Kiểm tra ảnh gốc `MESSIDOR`:**
  - Tệp ảnh chứa chuỗi `messidor` trong `fundus_research/dataset/` & `Documents/eyes/datasets/`: **1200**.
  - Số stem ảnh gốc khớp 1-1 với **198** stem chú giải `MAPLES-DR` (tìm trong toàn bộ `dataset/` ngoài `MAPLES-DR_dataset`): **198/198 (100.00%)**.

- **File metadata trong `MAPLES-DR_dataset/AdditionalData/`:**
  - `MESSIDOR-ROIs.csv` (9,809 bytes): **200 dòng**, cột `['name', 'x0', 'y0', 'x1', 'y1', 'H', 'W']`
  - `dataset_record.yaml` (5,898 bytes): 229 dòng (mẫu 8 dòng đầu: `biomarkers:; - OpticDisc; - OpticCup; - Macula; - Vessels; - BrightUncertains; - Exudates; - CottonWoolSpots`)
  - `biomarkers_annotation_infos.xls` (108,544 bytes): 4 sheet — `bright` (200x6: ['name', 'Retinologist', 'Comment', 'Untranslated Comment', 'Time', 'Annotation #']); `red` (200x6: ['name', 'Retinologist', 'Comment', 'Untranslated Comment', 'Time', 'Annotation #']); `disk-macula` (200x7: ['name', 'Retinologist', 'Comment', 'Untranslated Comment', 'Time', 'Annotation #', 'Cup']); `vessels` (200x6: ['name', 'Retinologist', 'Comment', 'Untranslated Comment', 'Time', 'Annotation #'])
  - `diagnosis_infos.xls` (82,944 bytes): 4 sheet — `DR` (200x5: ['name', 'Consensus', 'RetinologistA', 'RetinologistB', 'RetinologistC']); `ME` (200x5: ['name', 'Consensus', 'RetinologistA', 'RetinologistB', 'RetinologistC']); `Comment` (200x4: ['name', 'RetinologistA', 'RetinologistB', 'RetinologistC']); `UntranslatedComment` (200x4: ['name', 'RetinologistA', 'RetinologistB', 'RetinologistC'])

### 3.2 `IDRiD` (`dataset/idrid`)
**`A. Segmentation` (ảnh gốc & mặt nạ chú giải):**

| Hạng mục | Train | Test | Tổng |
| --- | --- | --- | --- |
| Ảnh gốc (`Original Images`) | 54 | 27 | 81 |
| `1. Microaneurysms` | 54 | 27 | 81 |
| `2. Haemorrhages` | 53 | 27 | 80 |
| `3. Hard Exudates` | 54 | 27 | 81 |
| `4. Soft Exudates` | 26 | 14 | 40 |
| `5. Optic Disc` | 54 | 27 | 81 |

- **`B. Disease Grading`:** Train = **413** ảnh, Test = **103** ảnh.
- **`C. Localization`:** Train = **413** ảnh, Test = **103** ảnh.

**Các tệp nhãn CSV trong IDRiD:**

| Tệp CSV | Số dòng | Tên cột |
| --- | --- | --- |
| `B. Disease Grading\2. Groundtruths\a. IDRiD_Disease Grading_Training Labels.csv` | 413 | `['Image name', 'Retinopathy grade', 'Risk of macular edema ', 'Unnamed: 3', 'Unnamed: 4', 'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Unnamed: 8', 'Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11']` |
| `B. Disease Grading\2. Groundtruths\b. IDRiD_Disease Grading_Testing Labels.csv` | 103 | `['Image name', 'Retinopathy grade', 'Risk of macular edema ']` |
| `C. Localization\2. Groundtruths\1. Optic Disc Center Location\a. IDRiD_OD_Center_Training Set_Markups.csv` | 515 | `['Image No', 'X- Coordinate', 'Y - Coordinate', 'Unnamed: 3', 'Unnamed: 4', 'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Unnamed: 8', 'Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11', 'Unnamed: 12', 'Unnamed: 13', 'Unnamed: 14', 'Unnamed: 15', 'Unnamed: 16', 'Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22', 'Unnamed: 23', 'Unnamed: 24', 'Unnamed: 25', 'Unnamed: 26', 'Unnamed: 27', 'Unnamed: 28', 'Unnamed: 29', 'Unnamed: 30', 'Unnamed: 31', 'Unnamed: 32', 'Unnamed: 33', 'Unnamed: 34', 'Unnamed: 35', 'Unnamed: 36', 'Unnamed: 37', 'Unnamed: 38', 'Unnamed: 39', 'Unnamed: 40', 'Unnamed: 41', 'Unnamed: 42', 'Unnamed: 43', 'Unnamed: 44', 'Unnamed: 45', 'Unnamed: 46', 'Unnamed: 47']` |
| `C. Localization\2. Groundtruths\1. Optic Disc Center Location\b. IDRiD_OD_Center_Testing Set_Markups.csv` | 515 | `['Image No', 'X- Coordinate', 'Y - Coordinate', 'Unnamed: 3', 'Unnamed: 4', 'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Unnamed: 8', 'Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11', 'Unnamed: 12', 'Unnamed: 13', 'Unnamed: 14', 'Unnamed: 15', 'Unnamed: 16', 'Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22', 'Unnamed: 23', 'Unnamed: 24', 'Unnamed: 25', 'Unnamed: 26', 'Unnamed: 27', 'Unnamed: 28', 'Unnamed: 29', 'Unnamed: 30', 'Unnamed: 31', 'Unnamed: 32', 'Unnamed: 33', 'Unnamed: 34', 'Unnamed: 35', 'Unnamed: 36', 'Unnamed: 37', 'Unnamed: 38', 'Unnamed: 39', 'Unnamed: 40', 'Unnamed: 41', 'Unnamed: 42', 'Unnamed: 43', 'Unnamed: 44', 'Unnamed: 45', 'Unnamed: 46', 'Unnamed: 47']` |
| `C. Localization\2. Groundtruths\2. Fovea Center Location\IDRiD_Fovea_Center_Testing Set_Markups.csv` | 515 | `['Image No', 'X- Coordinate', 'Y - Coordinate', 'Unnamed: 3', 'Unnamed: 4', 'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Unnamed: 8', 'Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11', 'Unnamed: 12', 'Unnamed: 13', 'Unnamed: 14', 'Unnamed: 15', 'Unnamed: 16', 'Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22', 'Unnamed: 23', 'Unnamed: 24', 'Unnamed: 25', 'Unnamed: 26', 'Unnamed: 27', 'Unnamed: 28', 'Unnamed: 29', 'Unnamed: 30', 'Unnamed: 31', 'Unnamed: 32', 'Unnamed: 33', 'Unnamed: 34', 'Unnamed: 35', 'Unnamed: 36', 'Unnamed: 37', 'Unnamed: 38', 'Unnamed: 39', 'Unnamed: 40', 'Unnamed: 41', 'Unnamed: 42', 'Unnamed: 43', 'Unnamed: 44', 'Unnamed: 45', 'Unnamed: 46', 'Unnamed: 47']` |
| `C. Localization\2. Groundtruths\2. Fovea Center Location\IDRiD_Fovea_Center_Training Set_Markups.csv` | 515 | `['Image No', 'X- Coordinate', 'Y - Coordinate', 'Unnamed: 3', 'Unnamed: 4', 'Unnamed: 5', 'Unnamed: 6', 'Unnamed: 7', 'Unnamed: 8', 'Unnamed: 9', 'Unnamed: 10', 'Unnamed: 11', 'Unnamed: 12', 'Unnamed: 13', 'Unnamed: 14', 'Unnamed: 15', 'Unnamed: 16', 'Unnamed: 17', 'Unnamed: 18', 'Unnamed: 19', 'Unnamed: 20', 'Unnamed: 21', 'Unnamed: 22', 'Unnamed: 23', 'Unnamed: 24', 'Unnamed: 25', 'Unnamed: 26', 'Unnamed: 27', 'Unnamed: 28', 'Unnamed: 29', 'Unnamed: 30', 'Unnamed: 31', 'Unnamed: 32', 'Unnamed: 33', 'Unnamed: 34', 'Unnamed: 35', 'Unnamed: 36', 'Unnamed: 37', 'Unnamed: 38', 'Unnamed: 39', 'Unnamed: 40', 'Unnamed: 41', 'Unnamed: 42', 'Unnamed: 43', 'Unnamed: 44', 'Unnamed: 45', 'Unnamed: 46', 'Unnamed: 47']` |

- **Xác nhận `patient_id`:** **KHÔNG CÓ** — tên file và cột CSV chỉ chứa `Image name` / `Image No` (ví dụ `IDRiD_01`, `IDRiD_001`).

### 3.3 `RETA` (`dataset/RETA`)
- Gói nén (`.rar`/`.zip`/`.7z`) còn lại trong `RETA/`: `[]` (thư mục `mats/` **ĐÃ GIẢI NÉN**, **81** tệp `.mat`).

**Số tệp ảnh/mặt nạ trong `RETA/images/`:**

| Split | `img` | `mask` (FOV) | `vessel` |
| --- | --- | --- | --- |
| `train` | 54 | 54 | 54 |
| `test` | 27 | 27 | 0 |

**Đọc thực tế 3 tệp nhãn `images/train/vessel/`:**
- `IDRiD_01_vessel.png`: shape=`(1024, 1024, 3)`, dtype=`uint8`, unique_values=`[0, 255]` (tổng 2 giá trị duy nhất)
- `IDRiD_02_vessel.png`: shape=`(1024, 1024, 3)`, dtype=`uint8`, unique_values=`[0, 255]` (tổng 2 giá trị duy nhất)
- `IDRiD_03_vessel.png`: shape=`(1024, 1024, 3)`, dtype=`uint8`, unique_values=`[0, 255]` (tổng 2 giá trị duy nhất)
- `images/test/vessel/`: **0** tệp nhãn ảnh công khai.

**Đọc thực tế tệp `.mat` trong `RETA/mats/`:**
- Đối chiếu tệp `.mat`: tìm thấy **54/54** cho tập train, **27/27** cho tập test.
- **`[TRAIN] IDRiD_01_labeled.mat`** (keys: `['MAT']`):
  - `MAT` fields: `['I', 'I_cropped', 'enhC_cropped', 'enhG_cropped', 'mask_white_o', 'mask_white', 'dim_change', 'pos_data', 'annotations']`
  - `MAT.annotations` shape=`(3, 1)`, fields=`['label', 'category', 'sure_inds', 'unsure_inds']`:
    - `[0]` label=`['BV']`, category=`[4]`, sure_inds=`(90488, 2)`, unsure_inds=`(0, 1)`
    - `[1]` label=`['OD']`, category=`[1]`, sure_inds=`(17812, 1)`, unsure_inds=`(0, 1)`
    - `[2]` label=`['M']`, category=`[3]`, sure_inds=`(7793, 1)`, unsure_inds=`(0, 0)`
- **`[TRAIN] IDRiD_02_labeled.mat`** (keys: `['MAT']`):
  - `MAT` fields: `['I', 'I_cropped', 'enhC_cropped', 'enhG_cropped', 'mask_white_o', 'mask_white', 'dim_change', 'pos_data', 'annotations']`
  - `MAT.annotations` shape=`(3, 1)`, fields=`['label', 'category', 'sure_inds', 'unsure_inds']`:
    - `[0]` label=`['BV']`, category=`[4]`, sure_inds=`(70569, 2)`, unsure_inds=`(0, 1)`
    - `[1]` label=`['OD']`, category=`[1]`, sure_inds=`(18490, 1)`, unsure_inds=`(0, 1)`
    - `[2]` label=`['M']`, category=`[3]`, sure_inds=`(7213, 1)`, unsure_inds=`(0, 0)`
- **`[TRAIN] IDRiD_03_labeled.mat`** (keys: `['MAT']`):
  - `MAT` fields: `['I', 'I_cropped', 'enhC_cropped', 'enhG_cropped', 'mask_white_o', 'mask_white', 'dim_change', 'pos_data', 'annotations']`
  - `MAT.annotations` shape=`(3, 1)`, fields=`['label', 'category', 'sure_inds', 'unsure_inds']`:
    - `[0]` label=`['BV']`, category=`[4]`, sure_inds=`(91425, 2)`, unsure_inds=`(0, 1)`
    - `[1]` label=`['OD']`, category=`[1]`, sure_inds=`(20254, 1)`, unsure_inds=`(0, 1)`
    - `[2]` label=`['M']`, category=`[3]`, sure_inds=`(23769, 1)`, unsure_inds=`(0, 1)`
- **`[TEST] IDRiD_55_labeled.mat`** (keys: `['MAT']`):
  - `MAT` fields: `['I', 'I_cropped', 'enhC_cropped', 'enhG_cropped', 'mask_white_o', 'mask_white', 'dim_change', 'pos_data', 'annotations']`
  - `MAT.annotations` shape=`(2, 1)`, fields=`['label', 'category', 'sure_inds', 'unsure_inds']`:
    - `[0]` label=`['OD']`, category=`[1]`, sure_inds=`(16615, 1)`, unsure_inds=`(0, 1)`
    - `[1]` label=`['M']`, category=`[3]`, sure_inds=`(6721, 1)`, unsure_inds=`(0, 0)`
- **`[TEST] IDRiD_56_labeled.mat`** (keys: `['MAT']`):
  - `MAT` fields: `['I', 'I_cropped', 'enhC_cropped', 'enhG_cropped', 'mask_white_o', 'mask_white', 'dim_change', 'pos_data', 'annotations']`
  - `MAT.annotations` shape=`(2, 1)`, fields=`['label', 'category', 'sure_inds', 'unsure_inds']`:
    - `[0]` label=`['OD']`, category=`[1]`, sure_inds=`(14925, 1)`, unsure_inds=`(0, 1)`
    - `[1]` label=`['M']`, category=`[3]`, sure_inds=`(7605, 1)`, unsure_inds=`(0, 0)`

- **Tổng hợp toàn bộ nhãn `MAT.annotations[*].label` trên 54 `.mat` train:** `{('BV', 'M', 'OD'): 54}`
- **Tổng hợp toàn bộ nhãn `MAT.annotations[*].label` trên 27 `.mat` test:** `{('M', 'OD'): 27}`
- **Tập tất cả giá trị `label` duy nhất trong 81 file `.mat`:** `['BV', 'M', 'OD']`
- **Kết luận thực chứng về RETA:**
  - (a) Mặt nạ mạch máu nhị phân (`vessel` / `BV`): **CÓ ở tập train** (`images/train/vessel/` = 54 PNG nhị phân `[0, 255]`, `mats` train có nhãn `BV`: `True`).
  - (b) Nhãn phân loại động–tĩnh mạch (A/V): **KHÔNG TÌM THẤY** trong `images/*/vessel` và trong toàn bộ 81 file `MAT.annotations[*].label` (`['BV', 'M', 'OD']`). Đã kiểm tra thêm cột thứ 2 của `BV.sure_inds` trên toàn bộ 54 file `.mat` train: `n_cols ∈ [1, 2]`, các giá trị duy nhất của cột 2 chỉ là `[1]` (không có mã hóa A/V).
  - (c) Nhãn tập test công khai hay bị ẩn: **BỊ ẨN** (`images/test/vessel/` = 0 file; 27 file `.mat` test có nhãn `BV`: `False` — xem bảng nhãn trên).
  - (d) Khớp tên ảnh với 81 ảnh IDRiD: xác nhận ở mục đối chiếu bên dưới.

**Đối chiếu tên file `RETA` (81 ảnh) vs `IDRiD A. Segmentation` (81 ảnh):**
- Mẫu tên file RETA train: `['IDRiD_01', 'IDRiD_02', 'IDRiD_03']` | test: `['IDRiD_55', 'IDRiD_56', 'IDRiD_57']`
- Mẫu tên file IDRiD train: `['IDRiD_01', 'IDRiD_02', 'IDRiD_03']` | test: `['IDRiD_55', 'IDRiD_56', 'IDRiD_57']`
- Khớp exact stem thô: **81/81**
- Khớp sau khi bỏ hậu tố (`_img`/`_labeled`): RETA train ∩ IDRiD train = **54/54**, RETA test ∩ IDRiD test = **27/27**, tổng = **81/81**.

- **Tài nguyên bổ sung phát hiện trong `RETA/supports/public datasets/` (12 bộ):** `['AFIO', 'ARIA', 'CHASEDB1', 'DRHAGIS', 'DRIVE', 'DualModal2019', 'HRF', 'LES-AV', 'ORVS', 'STARE', 'TREND', 'UoA-DR']`.

### 3.4 `LES-AV` (`dataset/LES-AV` — kiểm định ngoài miền A/V)

| Thư mục | Số file | Định dạng |
| --- | --- | --- |
| `images/` | 22 | .png |
| `masks/` | 22 | .gif |
| `vessel-segmentations/` | 22 | .png |
| `arteries/` | 22 | .png |
| `veins/` | 22 | .png |
| `arteries-and-veins/` | 22 | .png |
- **Khớp stem 1-1 cả 6 thư mục:** **22/22 (100%)**.
- **Kích thước `(W, H)`:** `{(1620, 1444): 21, (2196, 1958): 1}` | **Lỗi decode:** `0` | **Lệch kích thước:** `0`.
- **Image modes:** `masks={'P': 22}` (palette GIF — cần `.convert('L') > 0`), `arteries={'1': 22}`, `veins={'1': 22}`, `vessel={'L': 22}`.
- **Quy ước `arteries-and-veins/`:** RGB xuất hiện `{(0, 0, 0): 22, (0, 0, 255): 22, (0, 255, 0): 22, (255, 0, 0): 22, (255, 255, 255): 22}` — `(255,0,0)`=Động mạch thuần, `(0,0,255)`=Tĩnh mạch thuần, `(0,255,0)`=Giao chéo A/V (tổng **52,847** pixel chồng lấn giữa `arteries/` & `veins/`), `(255,255,255)`=Mạch chưa xác định A/V (có trong `vessel/`, không có trong `arteries/` hay `veins/`).
- **`Data.xlsx`:** `22×9`, NaN=`0`, cột=`['Diagnosis5', 'Identifier', 'SEX (0=female)', 'Age', 'eye', 'SBP', 'DBP', 'HR', 'IOP']`, `Diagnosis5={'normal': 11, 'NTG': 6, 'POAG': 5}`, ngoại lệ `SBP>250`=`[{'Identifier': 42, 'SBP': 412}]`.

## 4. Kiểm toán đối chứng (`RETFound`, `BMA-Net`) & bảng Excel giai đoạn 1

### 4.1 Tìm trọng số / repo `RETFound` & `BMA-Net`
- Trong `C:\Users\THANH CONG\Downloads\fundus_research`: **KHÔNG TÌM THẤY**
- Trong `C:\Users\THANH CONG\Documents\eyes`: **KHÔNG TÌM THẤY**

### 4.2 Schema bảng Excel giai đoạn 1
- Đã xác nhận bản trong workspace: `C:\Users\THANH CONG\Downloads\fundus_research\PHASE1_70_IMAGES_VERIFICATION.xlsx` (43,213 bytes) — chỉ dùng tham khảo kỹ thuật (cohort cận thị 70 ảnh, không chứa nhãn CIMT).

| Sheet | Số dòng (max_row) | Số cột (max_column) | Tên cột (tối đa 15 cột đầu) |
| --- | --- | --- | --- |
| `01_Doi_Chieu_70_Anh_GD1` | 71 | 36 | `['STT', 'Ma_HS_An_Danh', 'Mat', 'Truong', 'Dot_Kham', 'Phan_Nhom_Lam_Sang', 'Link_Anh_Goc', 'Link_Anh_Overlay_AI', 'YC1_Tom_Tat_Dia_Thi', 'HDD_mm', 'VDD_mm', 'vCDR', 'Ovality', 'Torsion_deg', 'Trang_Thai_Nghieng']` ... |
| `02_Theo_Doi_35_Cap_Va_LLM` | 36 | 30 | `['Ma_HS_An_Danh', 'Mat', 'Truong', 'Phan_Nhom_Lam_Sang', 'r1_se', 'r2_se', 'Delta_SE', 'r1_al', 'r2_al', 'Delta_AL', 'Tien_Trien_Song_Song_OR', 'R1_HDD_mm', 'R2_HDD_mm', 'R1_vCDR', 'R2_vCDR']` ... |
| `03_Kiem_Dinh_Xu_Huong_4_YC` | 10 | 13 | `['Dot_Kham', 'Phan_Nhom_Lam_Sang', 'So_Anh', 'SE_TB', 'AL_TB', 'HDD_TB_mm', 'vCDR_TB', 'Ovality_TB', 'PPA_TB_mm2', 'Delta_PPA_TB_mm2', 'AVR_TB', 'Mat_Do_Mach_TB_Pct', 'FTD_3DD_TB_Pct']` |

## 5. Kiểm toán hạ tầng & môi trường chạy

### 5.1 Phần cứng
- **OS:** `Windows-10-10.0.26300-SP0`
- **`nvidia-smi`:** `KHÔNG TÌM THẤY / LỖI CHẠY: FileNotFoundError: [WinError 2] The system cannot find the file specified`
- **GPU hệ thống (`Win32_VideoController`):** `Intel(R) Iris(R) Xe Graphics | AdapterRAM=2147479552 | Driver=32.0.101.7095` (lưu ý: WMI `AdapterRAM` trên Intel tích hợp là giới hạn 32-bit/shared memory, không phải VRAM rời CUDA).
- **CPU:** `11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz | Cores=4 | Logical=8` | `os.cpu_count()` = **8**
- **RAM hệ thống:** Tổng **15.71 GB**, trống khả dụng **2.89 GB** (mức sử dụng **81%**).
- **Ổ đĩa tại `C:\Users\THANH CONG\Downloads\fundus_research`:** Tổng **460.94 GB**, đã dùng **418.52 GB**, còn trống **42.42 GB**.

### 5.2 Phiên bản Python & thư viện ML (trong `.venv` đang chạy)
- **Python executable:** `C:\Users\THANH CONG\Documents\eyes\.venv\Scripts\python.exe`
- **Python version:** `3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]`
- **CUDA trong PyTorch:** `torch.version.cuda = None`, `torch.cuda.is_available() = False`
- **MPS available:** `False`

| Thư viện | Phiên bản | Trạng thái |
| --- | --- | --- |
| `torch` | `2.15.0+cpu` | OK |
| `torchvision` | `0.29.2+cpu` | OK |
| `timm` | `1.0.30` | OK |
| `albumentations` | `2.0.8` | OK |
| `scikit-learn` | `1.9.1` | OK |
| `opencv-python (cv2)` | `5.0.0` | OK |
| `pandas` | `3.1.0` | OK |
| `numpy` | `2.4.6` | OK |
| `scipy` | `1.17.1` | OK |
| `openpyxl` | `3.1.5` | OK |
| `Pillow (PIL)` | `13.0.0` | OK |
| `PyYAML` | `6.0.3` | OK |
| `h5py` | — | MISSING (`ModuleNotFoundError`) |
| `xlrd` | `2.0.2` | OK |
| `psutil` | — | MISSING (`ModuleNotFoundError`) |

- **Python hệ thống khác:** `C:\Users\THANH CONG\AppData\Local\Programs\Python\Python311\python.exe | 3.11.9 (tags/v3.11.9:de54cf5, Apr  2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]` (không dùng làm môi trường chính).

## 6. Bảng tổng hợp trạng thái & Quyết định chốt Phase 1 (Sign-off)

### 6.1 Tóm tắt trạng thái (`PASS` / `WARNING` / `BLOCKER`)

| Hạng mục kiểm toán | Trạng thái | Ghi chú thực chứng từ ổ đĩa |
| --- | --- | --- |
| China-Fundus-CIMT (Metadata & Nhãn) | **PASS** | 2,903 người, NaN=0%; đã xác nhận từ *Scientific Data* 2025: `gender` (0=Nữ, 1=Nam), `thickness` (mm, ngưỡng 0.9 mm). Không có biến lâm sàng ngoài tuổi–giới. |
| China-Fundus-CIMT (Split & Ảnh) | **PASS** | 5,806 ảnh 512x512 RGB PNG, 0 lỗi đọc, 0 thiếu/orphan; `group` chính thức `1=Train(2603) / 2=Val(200) / 3=Test(100)` (giao patient_id=0). Khuyến nghị báo cáo thêm split phân tầng 80/20 cho calibration/bootstrap. |
| Checkpoints (.pth) | **PASS** | Có 6 tệp `.pth` (`best_od_oc_model.pth` phủ cả OD & OC nên đủ dùng cho toàn bộ RP01, không cần tệp thứ 7). Full code/config đã xác minh tại `Documents/eyes`; `best_patch_lesion_model.pth` là AttentionUNet segmentation 4 lớp pixel-level; cả 6 file lưu raw `state_dict`. |
| Rò rỉ checkpoint vs tập kiểm định | **WARNING** | `best_patch_lesion_model.pth` train trên IDRiD train (54 ảnh) → tuyệt đối không chấm trên IDRiD train / RETA train; chỉ chấm trên `MAPLES-DR+MESSIDOR` (198) và `IDRiD Test` (27). |
| MAPLES-DR & MESSIDOR | **PASS** | Có 198 stem chú giải MAPLES-DR (train+test), khớp 1-1 với ảnh gốc MESSIDOR: 198/198 (100.00%). |
| IDRiD | **PASS** | Đủ A. Segmentation (54 train / 27 test, 5 loại mask), B. Disease Grading (413/103), C. Localization (413/103); chỉ có `image_id`, không có `patient_id`. |
| RETA (Mạch nhị phân & IDRiD overlap) | **WARNING** | 54 train / 27 test (ẩn mask mạch test); không có nhãn A/V (chỉ có `BV`, `M`, `OD`); trùng 100% (81/81) ảnh với IDRiD. Đã chốt: không nộp leaderboard, chỉ dùng 54 ảnh train kiểm định ngoài miền `best_vessel_model.pth`. |
| LES-AV (A/V ngoài miền) | **PASS** | 22/22 ảnh khớp 1-1 đủ 6 thư mục, 0 lỗi decode; có nhãn A/V riêng + `Data.xlsx` (0 NaN, ngoại lệ `ID=42 SBP=412`). Cần loại pixel giao chéo `(0,255,0)` & uncertain `(255,255,255)` khi chấm A/V Dice. |
| RETFound & BMA-Net | **WARNING** | Chưa có trọng số hoặc repo `RETFound` / `BMA-Net` trên ổ đĩa (chỉ thấy nhắc tên trong tài liệu kế hoạch/proposal). |
| PHASE1_70_IMAGES_VERIFICATION.xlsx | **PASS** | Đã xác nhận có mặt trong workspace; 3 sheet cohort cận thị 70 ảnh, chỉ dùng tham khảo kỹ thuật. |
| GPU & PyTorch CUDA | **WARNING (RESOLVED — Colab L4/A100)** | Máy cục bộ không có GPU NVIDIA (`torch 2.15.0+cpu` CPU-only). Đã chốt chiến lược chạy GPU trên **Google Colab (L4 24GB + A100 40/80GB)** cho Pha A/B, máy cục bộ dùng viết code, unit test & bootstrap. |
| CPU / RAM / Ổ đĩa / Thư viện | **PASS** | RAM 15.71 GB, ổ trống 42.42 GB, đủ thư viện lõi trong `.venv` (thiếu `h5py`, `psutil` — không chặn pipeline ảnh). |

### 6.2 Các quyết định đã chốt cuối Phase 1 (Sign-off)

- [x] **1. `China-Fundus-CIMT` (`data_info.json`):** Đã xác minh khớp 100% với *Scientific Data* 04/2025 (`DOI: 10.1038/s41597-025-04930-z`): `group=1` Train (2,603), `group=2` Val (200, 50/50), `group=3` Test (100, 50/50); `gender` `0=Nữ (1,041)`, `1=Nam (1,862)`; `thickness` đơn vị `mm` (`0.5–1.7 mm`), ngưỡng cắt `0.9 mm`.
- [x] **2. Chiến lược chia tập CIMT:** Báo cáo song song split chính thức `1/2/3` (so sánh bài báo gốc) và split phân tầng theo `patient_id` (80% Dev 5-fold CV / 20% Test ~581 người) cho hiệu chuẩn & bootstrap 2,000 lần.
- [x] **3. Checkpoints (6 tệp `.pth`):** Đã xác nhận đủ 4 nhánh chuyên gia cho RP01 (`best_od_oc_model.pth` GroupNorm phủ cả OD & OC; `best_patch_lesion_model.pth` là AttentionUNet segmentation 4 lớp pixel-level; không cần tệp thứ 7).
- [x] **4. `MAPLES-DR` + `MESSIDOR`:** Đã đổi tên `MAPLES-DR_dataset`, cài `maples-dr 1.0.0`, `xlrd 2.0.2`, `rich 15.0.0`, ghép khớp **198/198 (100.00%)** (200 gồm 2 ảnh trùng). Đã đọc đủ 2 file `.xls`.
- [x] **5. `RETA` & `IDRiD`:** Không nộp leaderboard `reta-benchmark.org`. Chống rò rỉ tuyệt đối: `best_patch_lesion_model.pth` chỉ chấm trên `MAPLES-DR+MESSIDOR` (198) và `IDRiD Test` (27); `RETA train` (54) chỉ dùng kiểm định ngoài miền `best_vessel_model.pth`.
- [x] **6. `LES-AV` gốc:** Đã tải và kiểm tra đủ 22/22 ảnh + mask A/V + `Data.xlsx` cho kiểm định ngoài miền `best_av_model.pth` (chấm loại trừ điểm giao chéo `(0,255,0)` & uncertain `(255,255,255)`).
- [x] **7. Excel GĐ1:** Đã xác nhận `PHASE1_70_IMAGES_VERIFICATION.xlsx` trong workspace chỉ dùng tham khảo kỹ thuật.
- [x] **8. Hạ tầng GPU:** Chạy huấn luyện/inference nặng trên **Google Colab (L4 24GB + A100 40/80GB)**; máy cục bộ phát triển code, unit test & phân tích thống kê.

> **Kết luận Phase 1: `GO` (0 `BLOCKER` còn lại) — Sẵn sàng triển khai Pha A (`implementation_plan.md`).**


---
*Tổng thời gian chạy kiểm toán: 86.39 giây.*
