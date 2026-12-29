# Project Context: Project FUNDUS — RP01 (Reliability-Guided Adaptive Fusion)

> **Mục đích tệp này:** Cung cấp đầy đủ ngữ cảnh để tiếp tục triển khai nghiên cứu **RP01** trong phiên trò chuyện mới mà không cần giải thích lại từ đầu.

---

## 1. Tổng quan & Lựa chọn Đề cương
* **Dự án:** Project FUNDUS (nghiên cứu AI y sinh trên ảnh chụp đáy mắt 2D).
* **Đề cương đã chốt:** **RP01 — Reliability-Guided Adaptive Fusion** cho bài toán phân loại tăng dày lớp nội trung mạc động mạch cảnh (**CIMT**).
* **Lý do chọn RP01:** Thực thi được trọn vẹn pha nghiên cứu chính ngay lập tức với 4 bộ dữ liệu đang có trong tay, không bị chặn bởi quyền truy cập dữ liệu thận (`AI-READI v4` cho RP03) hay dữ liệu đa nhiệm (`mBRSET v1.0` cho RP04).

---

## 2. Hiện trạng Dữ liệu & Tài nguyên

### A. Đã có sẵn (Đủ để chạy trọn vẹn Pha chính CIMT của RP01)
1. **China-Fundus-CIMT** *(Bộ đích chính)*:
   * Quy mô: 2.903 người, ảnh hai mắt (trái/phải), nhãn tăng dày CIMT từ siêu âm.
   * Giới hạn cần kiểm toán: Ảnh phát hành kích thước `512x512` (cần kiểm tra mất tín hiệu vi tổn thương); cần xác minh `patient_id`, phân bố nhãn, biến tuổi–giới, tập chia chính thức và quyền sử dụng. Không mặc định có HbA1c, DR hay nhãn thận.
2. **MAPLES-DR** *(kèm ảnh gốc **MESSIDOR**)* & **IDRiD**:
   * Vai trò: Kiểm định nhánh tổn thương (`best_patch_lesion_model.pth`, OD/OC), đo sai số giữa mặt nạ thật và mặt nạ dự đoán.
   * Lưu ý: MAPLES-DR cần ghép với ảnh gốc MESSIDOR; IDRiD đánh giá ở cấp ảnh do chưa xác minh `patient_id`.
3. **RETA**:
   * Vai trò: Kiểm định nhánh mạch máu (`best_vessel_model.pth`) và phân loại động–tĩnh mạch (`best_av_model.pth`).
   * Lưu ý quan trọng: RETA kế thừa trực tiếp đúng **81 ảnh** từ IDRiD (không phải đoàn hệ độc lập — cần tránh rò rỉ dữ liệu). Gói công khai trên Figshare ẩn nhãn tập test và có thể chỉ có mặt nạ mạch nhị phân (cần kiểm tra thực tế có nhãn A/V hay không).

### B. Đang chờ duyệt (Không chặn pha chính RP01)
* **AI-READI v4 (FAIRhub Controlled Access):** Chỉ dùng cho pha kiểm định thận (eGFR/UACR) tách biệt hoàn toàn với pha CIMT; chỉ mở khi có đủ quyền truy cập biến giới tính.
* **mBRSET v1.0 (PhysioNet — đang chờ duyệt credential):** Chỉ dùng cho phân tích thăm dò và kiểm tra chuyển miền ảnh di động (chỉ có 46 ca nephropathy tự khai, không thay thế xét nghiệm).

### C. Tài nguyên thí điểm hiện có
* **`checkpoints.zip`** (7 tệp `.pth`, gồm lesion, vessel, A/V, OD/OC...): Bắt buộc phải xác minh lại mã nguồn kiến trúc, tiền xử lý và nguồn tập huấn luyện gốc để tránh rò rỉ dữ liệu với cặp `IDRiD–RETA` và `MESSIDOR–MAPLES-DR`.
* **`kết quả chạy giai đoạn 1.xlsx`**: Chỉ dùng tham khảo kỹ thuật (0/70 dòng được bác sĩ duyệt, thiếu nhãn CIMT/thận).

---

## 3. Tóm tắt Kiến trúc & Quy chuẩn Thí nghiệm RP01

### Pipeline 2 pha
* **Pha A (Offline Expert Validation & Reliability):** Kiểm định các mô hình chuyên gia trên `MAPLES-DR (+ MESSIDOR)`, `IDRiD`, `RETA`; xây dựng bộ QC theo vùng ảnh và bộ ước lượng độ tin cậy từng nhánh $r_j$ (dựa trên chất lượng vùng ảnh, độ ổn định qua biến đổi và sai số xác thực — **không** dùng trực tiếp xác suất lớp đầu ra).
* **Pha B (CIMT Prediction trên China-Fundus-CIMT):**
  * Khóa tập chia theo `patient_id` (ưu tiên split chính thức nếu không trùng người; nếu chia mới: 20% Test giữ kín, 80% Dev dùng 5-fold CV theo người).
  * 3 nhánh đặc trưng: (1) Ảnh toàn cục (`RETFound` hoặc encoder đóng băng ban đầu), (2) Tổn thương (`best_patch_lesion` + chuẩn hóa OD/OC), (3) Mạch/A–V (`best_vessel` + `best_av` + chỉ dấu định lượng).
  * **Adaptive Fusion** trên tập nhánh khả dụng $A$:
    $$s_j = g(z_j, r_j), \quad w_j = \frac{\exp(s_j)}{\sum_{k \in A} \exp(s_k)}, \quad z = \sum_{j \in A} w_j \phi_j(z_j)$$
  * Gộp hai mắt ở cấp người $\rightarrow$ Bộ phân loại CIMT (BCE Loss) $\rightarrow$ Hiệu chuẩn Temperature Scaling (**chỉ fit trên Val**).
  * Đánh giá **đúng 1 lần** trên Test giữ kín: 95% CI ghép cặp bằng 2.000 lần bootstrap theo người, hiệu chỉnh Holm cho kiểm định phụ.

### Ma trận đối chứng & Ablation bắt buộc
* **6 nhóm Baseline:** Hằng số $\rightarrow$ Tuổi–Giới (cảnh báo baseline rất mạnh trên CIMT) $\rightarrow$ Biến lâm sàng xác minh $\rightarrow$ Chỉ dấu định lượng mạch/tổn thương $\rightarrow$ `RETFound` chỉ dùng ảnh $\rightarrow$ `BMA-Net` hai mắt.
* **Fusion Ablation:** Nối đặc trưng (Concat) vs. Trọng số đều vs. Gating theo chất lượng toàn ảnh vs. Gating theo độ tin cậy từng nhánh $r_j$.
* **Stress-test & Calibration:** Brier score, Risk–Coverage (Error–Retention), báo cáo tỷ lệ từ chối, tách riêng hỏng nhánh tổng hợp với ảnh thực kém chất lượng.
* **Chuẩn báo cáo:** TRIPOD+AI (kế hoạch chuẩn 6 tháng / 5 phases).

---

## 4. Trạng thái hiện tại & 5 điểm cần xác nhận để đi tiếp

Đã hoàn thành thiết kế pipeline và khung implementation plan 6 tháng cho RP01. **Bước tiếp theo ngay lập tức** là chốt 5 thông tin thực tế dưới đây để lập **Checklist Kiểm toán Dữ liệu Tháng 1** và thiết kế chi tiết từng module code:

1. **Mã nguồn `checkpoints.zip`:** Đã có sẵn model class, thông số tiền xử lý và danh sách tập train gốc của 7 tệp `.pth` chưa? `best_patch_lesion_model.pth` xuất mặt nạ pixel hay xác suất theo patch?
2. **Metadata `China-Fundus-CIMT`:** Có đủ cột `patient_id`, `eye`, `age`, `sex`, nhãn CIMT (nhị phân hay liên tục mm) và tệp chia `train/val/test` chính thức không?
3. **Trạng thái `MAPLES-DR` & `RETA`:** Đã ghép xong ảnh gốc MESSIDOR với MAPLES-DR chưa? Gói `RETA` (`mats.rar`) thực tế có nhãn A/V hay chỉ có mặt nạ mạch nhị phân?
4. **Global Encoder & Đối chứng:** Đã có trọng số `RETFound` và dự định cài `BMA-Net` chưa?
5. **Hạ tầng & Tiến độ:** Cấu hình GPU (VRAM bao nhiêu GB) và khung thời gian thực tế (6 tháng hay cần rút gọn)?