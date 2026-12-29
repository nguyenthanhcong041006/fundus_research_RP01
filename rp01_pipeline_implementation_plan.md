# RP01: Reliability-Guided Adaptive Fusion — Pipeline & Implementation Plan (Pha chính CIMT)

Tài liệu này tổng hợp kiến trúc pipeline, lộ trình triển khai 6 tháng, ma trận thí nghiệm bắt buộc, cấu trúc mã nguồn gợi ý và danh sách kiểm tra đầu vào cho đề cương **RP01** trên 4 bộ dữ liệu hiện có (**China-Fundus-CIMT**, **MAPLES-DR + MESSIDOR**, **IDRiD**, **RETA**). Pha kiểm định thận trên **AI-READI v4** và phân tích chuyển miền trên **mBRSET v1.0** được giữ ở trạng thái tách biệt, chỉ mở khi có đủ quyền truy cập.

---

## 1. Pipeline tổng thể cho RP01 (Pha chính CIMT)

Thiết kế tách rõ **Pha A** (kiểm định mô hình chuyên gia và định chuẩn độ tin cậy offline) và **Pha B** (huấn luyện, hiệu chuẩn và đánh giá dự đoán CIMT ở cấp người).

```text
================================================================================
PHA A: KIỂM ĐỊNH CHUYÊN GIA & ĐỊNH CHUẨN ĐỘ TIN CẬY (OFFLINE)
================================================================================
[MAPLES-DR + MESSIDOR] & [IDRiD] ──► Kiểm định best_patch_lesion / od_oc (Dice/IoU)
[RETA (81 ảnh trùng IDRiD)]      ──► Kiểm định best_vessel / av (Dice, A/V acc)
                                            │
                                            ▼
                        Đo sai số theo chất lượng vùng ảnh & độ ổn định
                        (Xây bộ ước lượng độ tin cậy r_j, KHÔNG dùng xác suất lớp)

================================================================================
PHA B: PIPELINE DỰ ĐOÁN CIMT (CHINA-FUNDUS-CIMT — 2.903 NGƯỜI, ẢNH 512x512)
================================================================================
[Ảnh 2 mắt cùng người (L/R)] ──► Khóa chia tập theo Patient ID (20% Test, 80% Dev CV)
            │
            ▼
   [QC theo vùng ảnh] ──► Ghi nhận vùng mờ/lỗi & tỷ lệ loại ảnh
            │
            ├─────────────────────────┬─────────────────────────┐
            ▼                         ▼                         ▼
  [Nhánh 1: Ảnh toàn cục]    [Nhánh 2: Tổn thương]     [Nhánh 3: Mạch / A–V]
   Encoder (RETFound/...)     best_patch_lesion         best_vessel + best_av
   (đóng băng ban đầu)        (kèm chuẩn hóa OD/OC)     + chỉ dấu định lượng
            │                         │                         │
            ▼                         ▼                         ▼
     (z_img, r_img)            (z_les, r_les)            (z_ves, r_ves)
     + cờ thiếu m_img          + cờ thiếu m_les          + cờ thiếu m_ves
            │                         │                         │
            └─────────────────────────┴─────────────────────────┘
                                      ▼
            [Reliability-Guided Adaptive Fusion (trên tập nhánh khả dụng A)]
               s_j = g(z_j, r_j)  ──►  w_j = softmax(s_j)  ──►  z = Σ w_j φ_j(z_j)
               (Nhánh dưới ngưỡng QC bị đánh dấu thiếu; báo cáo tỷ lệ từ chối)
                                      │
                                      ▼
            [Gộp hai mắt ở cấp người] (+ Tuổi & Giới tính ở phân tích tăng thêm)
                                      │
                                      ▼
            [Bộ phân loại CIMT (BCE Loss)] ──► Hiệu chuẩn Temperature Scaling (Val)
                                      │
                                      ▼
            [Đánh giá 1 lần trên Test giữ kín + Stress-Test (2.000x Bootstrap CI)]
             • Chính: AUROC (so Age–Sex & Fixed Fusion)
             • Phụ:   Brier score, Calibration plot, Risk–Coverage (Error–Retention)
             • Bền:   Hỏng/mất nhánh tổng hợp vs. ảnh thực kém chất lượng
```

### Công thức kết hợp thích ứng theo độ tin cậy

Cơ chế gán trọng số thích ứng giữa các nhánh khả dụng $A \subseteq \{\text{ảnh}, \text{tổn thương}, \text{mạch}\}$ được định nghĩa như sau:

$$s_j = g(z_j, r_j), \quad w_j = \frac{\exp(s_j)}{\sum_{k \in A} \exp(s_k)}, \quad z = \sum_{j \in A} w_j \phi_j(z_j)$$

Trong đó:
* $z_j$: vector đặc trưng trích xuất từ nhánh $j$.
* $r_j$: điểm tin cậy của nhánh $j$, ước lượng từ chất lượng vùng ảnh, độ ổn định qua biến đổi ảnh và sai số trên tập tinh chỉnh có chú giải (không dùng trực tiếp xác suất lớp đầu ra).
* $\phi_j$: phép chiếu tuyến tính/phi tuyến đưa đặc trưng các nhánh về cùng không gian số chiều trước khi tổng hợp.

---

## 2. Implementation Plan chi tiết (6 tháng — 5 giai đoạn)

| Giai đoạn | Thời gian | Đầu việc kỹ thuật cụ thể | Đầu ra & Điều kiện qua mốc (Go / No-Go) |
| :--- | :--- | :--- | :--- |
| **Phase 1: Kiểm toán dữ liệu & Checkpoint** | Tháng 1 | • Kiểm toán `China-Fundus-CIMT`: mã người (`patient_id`), số mắt/người, phân bố nhãn CIMT, biến tuổi–giới, biến lâm sàng hợp lệ, chất lượng ảnh 512×512.<br>• Truy xuất mã nguồn, kiến trúc, tiền xử lý và nguồn tập train gốc của 7 tệp `.pth` trong `checkpoints.zip`.<br>• Ghép ảnh MESSIDOR với MAPLES-DR; kiểm tra thực tế nhãn A/V trong RETA; đánh dấu bảng Excel giai đoạn 1 chỉ là tham khảo kỹ thuật. | **Data Audit Report + Checkpoint Provenance Log.**<br>*Qua mốc:* Xác nhận đủ nhãn CIMT, không nhầm nhãn/rò rỉ tập train của checkpoint với IDRiD–RETA và MESSIDOR–MAPLES-DR. |
| **Phase 2: Xác thực chuyên gia & Dựng Baselines** | Tháng 2 | • Khóa tập chia theo `patient_id` (ưu tiên split chính thức nếu không trùng người; nếu chia mới: khóa 20% test, 5-fold CV theo người trên 80% dev).<br>• Chấm Dice/IoU, precision/recall cho nhánh tổn thương (IDRiD, MAPLES-DR) và mạch/A–V (RETA, cấp ảnh).<br>• Dựng đầy đủ 6 nhóm đối chứng (Constant, Age–Sex, Clinical tabular, chỉ dấu định lượng, RETFound chỉ dùng ảnh, BMA-Net hai mắt) với cùng người và quy tắc chuẩn hóa chỉ fit trên tập train. | **Locked Splits + Baseline Benchmark Table (Dev set).**<br>*Qua mốc:* Tái lập được đầu ra checkpoint; kiểm tra nghiêm ngặt mức độ mạnh của đối chứng tuổi–giới trên CIMT. |
| **Phase 3: Xây dựng độ tin cậy & Adaptive Fusion** | Tháng 3–4 | • Thiết kế bộ QC theo vùng và bộ ước lượng độ tin cậy nhánh $r_j$ (tách biệt với chất lượng toàn ảnh).<br>• Triển khai mô hình RP01 (đóng băng encoder ban đầu; chỉ mở fine-tune ở phân tích phụ sau khi xem đường học theo cỡ mẫu).<br>• Chạy ma trận Ablation trên Dev set: 3 random seeds, tối đa 20 cấu hình/họ mô hình, early stopping theo AUROC; so sánh nối đặc trưng, trọng số đều, gating theo chất lượng toàn ảnh và gating theo nhánh $r_j$. | **RP01 Fusion Codebase + Dev Ablation & Learning Curves.**<br>*Qua mốc:* Chốt duy nhất 1 kiến trúc/siêu tham số tốt nhất trên Dev set trước khi chạm tập Test. |
| **Phase 4: Hiệu chuẩn, Khóa mô hình & Đánh giá Test** | Tháng 5 | • Fit Temperature Scaling và chọn ngưỡng phân loại **chỉ trên tập tinh chỉnh (Val)**.<br>• Mở khóa và chạy đánh giá **đúng 1 lần** trên tập Test giữ kín.<br>• Tính 95% CI ghép cặp bằng 2.000 lần bootstrap theo người; áp dụng hiệu chỉnh Holm cho kiểm định phụ.<br>• Chạy bộ Stress-test: làm hỏng/mất từng nhánh có kiểm soát và đối chiếu riêng trên nhóm ảnh thực kém chất lượng; vẽ đường cong Risk–Coverage (Error–Retention). | **Final Test Results (AUROC, Brier, CI 95%) + Error Analysis.**<br>*Qua mốc:* Đầy đủ phân tích sai số, phân tích độ nhạy theo tuổi/giới/chất lượng ảnh và báo cáo tỷ lệ từ chối. |
| **Phase 5: Đóng gói tái lập & Viết bài báo** | Tháng 6 | • Kiểm tra tái lập toàn bộ pipeline từ raw data đến bảng kết quả.<br>• Soạn bản thảo chuẩn **TRIPOD+AI**, công khai rõ giới hạn (chưa mở pha thận AI-READI v4 / mBRSET nếu chưa có quyền).<br>• Chuẩn bị mã nguồn và danh mục dữ liệu/trọng số trong phạm vi giấy phép cho phép. | **Manuscript Draft (TRIPOD+AI) + Reproducible Repo.**<br>*Qua mốc:* Khớp toàn bộ số liệu, bảng CI, mã tái lập và giới hạn lâm sàng. |

---

## 3. Ma trận thí nghiệm bắt buộc

Mã nguồn cần hỗ trợ cấu hình chạy công bằng toàn bộ 4 nhóm thử nghiệm sau:

1. **Nhóm Baseline (đối chứng bắt buộc):**
   * Dự đoán hằng (Constant) $\rightarrow$ Tuổi–giới (Age–Sex) $\rightarrow$ Biến lâm sàng đã xác minh $\rightarrow$ Chỉ dấu định lượng mạch/tổn thương $\rightarrow$ RETFound chỉ dùng ảnh $\rightarrow$ BMA-Net dùng ảnh hai mắt.
2. **Nhóm Fusion Ablation (chứng minh điểm mới RP01):**
   * Nối đặc trưng (Concat) vs. Trọng số đều vs. Gating theo **chất lượng toàn ảnh** vs. Gating theo **độ tin cậy từng nhánh $r_j$** (cùng encoder, cùng số tham số và ngân sách tinh chỉnh).
3. **Nhóm Component & Mask Ablation:**
   * Bỏ từng nhánh (lesion / vessel / A–V); so sánh mặt nạ ground-truth với mặt nạ dự đoán trên IDRiD/MAPLES-DR/RETA để đo phần sai số sinh ra từ mô hình chuyên gia.
4. **Nhóm Robustness & Calibration:**
   * Tạo lỗi cục bộ (làm mờ/nhiễu/cắt mất 1 nhánh ở các mức cố định) tách riêng với nhóm ảnh thực kém chất lượng; đo điểm Brier, hệ số chặn/độ dốc hiệu chuẩn và tỷ lệ mẫu bị từ chối.

---

## 4. Cấu trúc thư mục dự án gợi ý

```text
rp01-fundus-cimt/
├── configs/                 # YAML khóa seed (3 seeds), split, hyperparams (<=20 runs/family)
├── data/
│   ├── audit/               # Script kiểm toán nhãn, patient_id, độ phân giải, trùng ảnh
│   ├── splits/              # File CSV khóa cứng partition theo người (không chỉnh sửa sau Phase 2)
│   └── loaders/             # Dataset loaders cho CIMT, MAPLES-DR+MESSIDOR, IDRiD, RETA
├── experts/
│   ├── checkpoints/         # 7 tệp .pth từ checkpoints.zip + manifest nguồn gốc
│   ├── wrappers/            # Kiến trúc mạng & tiền xử lý tương ứng từng chuyên gia
│   └── eval_experts.py      # Chấm Dice/IoU/A-V trên IDRiD, MAPLES-DR, RETA
├── models/
│   ├── baselines/           # Tabular (Age-Sex), RETFound, BMA-Net, Fixed Fusion
│   ├── reliability.py       # QC theo vùng + ước lượng điểm tin cậy r_j + cờ thiếu
│   └── adaptive_fusion.py   # Gating softmax w_j + gộp 2 mắt + classifier
├── evaluation/
│   ├── calibration.py       # Temperature scaling (Val only), Brier, reliability diagram
│   ├── bootstrap_stats.py   # 2.000x patient-level bootstrap CI, Holm correction
│   └── stress_test.py       # Hỏng nhánh tổng hợp, tách ảnh kém thật, risk-coverage curve
└── reports/                 # Bảng kết quả tự sinh, learning curves, checklist TRIPOD+AI
```

---

## 5. Checklist cần xác nhận trước khi chốt chi tiết kỹ thuật

- [ ] **1. Tình trạng mã nguồn của `checkpoints.zip`:** Đã có sẵn mã nguồn định nghĩa kiến trúc mạng (model class), thông số tiền xử lý (resize, normalize) và danh sách bộ dữ liệu từng dùng để train 7 tệp `.pth` chưa? `best_patch_lesion_model.pth` xuất ra mặt nạ pixel hay xác suất theo từng patch?
- [ ] **2. Chi tiết thực tế bộ `China-Fundus-CIMT`:** Metadata có đủ `patient_id`, `eye` (L/R), `age`, `sex` không? Nhãn CIMT là nhị phân hay có kèm số đo liên tục (mm)? Có tệp chia `train/val/test` chính thức không?
- [ ] **3. Trạng thái 3 bộ dữ liệu mắt (`MAPLES-DR`, `IDRiD`, `RETA`):** Đã ghép xong ảnh gốc MESSIDOR với MAPLES-DR chưa? Gói RETA (`mats.rar`) tải về có sẵn nhãn phân loại A/V hay chỉ có mặt nạ mạch nhị phân?
- [ ] **4. Lựa chọn Global Encoder & Đối chứng:** Đã tải sẵn trọng số RETFound và có dự định cài lại BMA-Net làm đối chứng hai mắt không?
- [ ] **5. Hạ tầng GPU & Tiến độ thực tế:** Cấu hình GPU dự kiến (VRAM bao nhiêu GB) và khung thời gian thực tế (6 tháng hay rút gọn 2–3 tháng)?