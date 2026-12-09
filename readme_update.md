# BÁO CÁO CẬP NHẬT DỰ ÁN (`readme_update.md`)

**Dự án:** Đồ án cuối kỳ môn Xử lý ảnh số (UTE) — Đề tài 19: *Ứng dụng nhận dạng biển báo giao thông Việt Nam*  
**Cập nhật lần cuối:** 2026-12-09  
**Nhánh Git:** `main` (`https://github.com/cmphat/xlas_project`)

---

## 1. Tóm tắt những gì đã làm & thay đổi

### A. Tiền xử lý & Kiểm toán dữ liệu (`src/preprocessing/`, `scripts/`)
* **[src/preprocessing/pipeline.py](src/preprocessing/pipeline.py)**:
  * Chuẩn hóa màu **Shades-of-Gray** (`correct_color_cast`), cân bằng sáng cục bộ **CLAHE trên kênh $L^*$ (CIE-LAB)** (`apply_clahe`), khử nhiễu **Bilateral / Median / Gaussian** (`denoise_image`), tăng nét có ngưỡng chắn nhiễu (`sharpen_detail`), và `resize_letterbox` bảo toàn tỉ lệ hình học.
  * Augmentation giữ quy tắc **không lật ngang mặc định** (`allow_horizontal_flip=False`) để không làm sai nghĩa biển báo định hướng.
  * Cung cấp `compute_surface_material_map` (heuristic màu QCVN + biên Scharr + độ phẳng Laplacian) và `measure_image_quality` (đo độ sắc nét Laplacian, tương phản RMS, chỉ số lệch màu).
* **[src/preprocessing/dodg_clbp.py](src/preprocessing/dodg_clbp.py)** *(Mới — Bước E)*:
  * Triển khai đặc trưng kết cấu 2D **Difference of Derivative Gaussians (DoDG)** bậc 1 & 2 với $(\sigma, \sigma') = (0.7, 1.0)$ kết hợp mã hóa **CLBP** (`CLBP_S/M/C`, mapping `riu2`, 176 chiều) thích ứng cho crop ảnh tĩnh từ bài báo *SPIC 2021* (chỉ mặt phẳng không gian XY, tùy chọn bật/tắt độc lập).
* **[scripts/audit_dataset.py](scripts/audit_dataset.py) & [scripts/create_splits.py](scripts/create_splits.py)**:
  * Kiểm toán dữ liệu VNTS (52 lớp QCVN 41:2019) và tạo bộ chia `outputs/metrics/split_70_15_15/` (`2.162` train / `507` val / `522` test = `3.191` ảnh có nhãn).
  * Lưu ý minh bạch: Split này khác hoàn toàn với `dataset/prepared/splits/` của nhánh YOLO (`2.254` / `480` / `482` = `3.216` ảnh gồm 25 ảnh nền trống và có giao chéo giữa các tập), do đó không so sánh trực tiếp phần trăm giữa hai split khác nhau.

### B. Mô hình cổ điển & Lộ trình cải tiến B → C → D → E ([src/models/classical.py](src/models/classical.py))
* **Đặc trưng & Phân loại crop:** `ClassicalTrafficSignClassifier` dùng `resize_letterbox` 64×64, HOG 2 tỉ lệ (toàn cục 8×8 + vùng tâm 4×4), Histogram màu đồng tâm `HSV + CIE-LAB` (tách lõi tâm và vành viền, loại nhiễu 4 góc), phép chiếu `PCA(320)` + `RBF-SVC`, kèm lưu prototype $L_2$ kiểm soát ngoài phân phối.
* **Bước B (Sửa lỗi `Solidity`):** Khắc phục lỗi truyền `convexHull` vào `_classify_contour_geometry()` làm `solidity` luôn bằng `1.0`. Hiện đã truyền **contour thật** và tính đúng `solidity = contour_area / hull_area` cùng `approxPolyDP` trên contour thật.
* **Bước C (Tìm vùng đa độ phân giải):** Bổ sung `multi_scale=True` trong `detect_candidates()` — kết hợp lượt toàn cảnh `960 px` với 2 tile chồng lấn ở dải chân trời phía trên (`72%` chiều cao ảnh) ở độ phân giải gốc (`<= 1280 px`) để bảo toàn biển báo nhỏ tầm xa (`< 32×32 px`), sau đó gộp bằng NMS (`IoU = 0.40`).
* **Bước D (Bộ lọc Biển/Nền & Hard-Negative Mining):** Bổ sung `train_sign_gate()` & `predict_sign_gate()` (bộ phân loại nhị phân Biển báo / Nền). Trong quy trình train, mẫu âm được khai thác **chỉ trên tập `train`** (IoU `< 0.08` với nhãn thật + Hard-Negative Mining vòng 2), chọn ngưỡng `gate_threshold` **chỉ trên tập `val`**, tuyệt đối không chạm tập `test`.
* **Bước E (Tùy chọn DoDG + CLBP):** Bật qua cờ `--use-dodg-clbp` để kiểm chứng riêng đóng góp của đặc trưng DoDG+CLBP trên cùng split.

### C. Đánh giá định lượng & Giao diện Huấn luyện quan sát (`src/evaluation/`, `scripts/`, `app/`, `server/`)
* **[src/evaluation/detection_metrics.py](src/evaluation/detection_metrics.py)**:
  * Bổ sung `evaluate_proposals_by_size()` (đo Proposal Recall theo kích thước `<32px`, `32–96px`, `>=96px`) và `compute_detection_map()` (tính **VOC all-point interpolated AP@0.5 / mAP@0.5**).
* **[app/streamlit_app.py](app/streamlit_app.py) & [app/training_panel.py](app/training_panel.py) & [scripts/train_observed.py](scripts/train_observed.py)**:
  * Giao diện Streamlit gồm 2 mục: **Huấn luyện & kết quả** và **Nhận diện**.
  * Nút **"Bắt đầu TRAIN SVM + đánh giá"** chỉ khởi chạy tiến trình con khi người dùng tự bấm; ghi log thực, theo dõi PID/CPU/RAM thật, lưu từng lần chạy vào thư mục riêng `outputs/training/<run-id>/` (không ghi đè checkpoint cũ), đối chiếu `SHA256` checkpoint với báo cáo, tách biệt rõ chỉ số **crop** và chỉ số **toàn cảnh**.
  * Tích hợp 3 ô chọn cấu hình thí nghiệm cho **Bước C, D, E** trực tiếp trên giao diện.
* **[server/app.py](server/app.py)**:
  * Server FastAPI (`GET /`, `GET /health`, `POST /predict`, `WS /live`) phục vụ thử nghiệm upload ảnh và camera qua LAN.

---

## 2. Kết quả kiểm nghiệm đã thực hiện trên máy

### A. Kiểm thử phần mềm (Software Verification — đã chạy sau chỉnh sửa cuối cùng)
* **Toàn bộ bộ test tự động (`.\.venv\Scripts\python.exe -m pytest -v`):**
  * **Kết quả:** **`45 / 45` PASSED** (`3.82s`), bao phủ: `test_adaptive.py` (8), `test_dataset_audit.py` (4), `test_fair_benchmark.py` (3), `test_inference.py` (2), `test_metrics.py` (4), `test_minh_pipeline.py` (11 — gồm kiểm thử `Solidity`, `multi_scale`, `Sign/Bg gate + VOC mAP`, `DoDG+CLBP`), `test_observed_training.py` (5), `test_robustness.py` (4), `test_server.py` (1), `test_yolo.py` (3).
* **Kiểm tra dữ liệu tiền huấn luyện (`.\.venv\Scripts\python.exe scripts/train_observed.py --check-only`):**
  * **Kết quả:** Exit code `0` (`52` lớp, `2.162 train / 507 val / 522 test`, `training_started: false`).
* **Kiểm tra biên dịch mã nguồn (`python -m compileall -q src scripts app server tests`):**
  * **Kết quả:** Exit code `0`.

*(Lưu ý: Kiểm thử phần mềm xác nhận logic, cấu trúc dữ liệu và API hoạt động đúng; không thay thế cho kết quả đánh giá nhận diện trên tập test thực tế.)*

### B. Số liệu thực nghiệm đã ghi nhận trên đĩa (Artifact tham chiếu)
1. **Mốc Baseline SVM (`outputs/training/20261208_010510_0def42/summary.json` — chạy trước khi bật C/D/E):**
   * `val_crop_metrics` (`1.312` crop): Accuracy `94.51%`, Macro-F1 `90.33%`.
   * `test_crop_metrics` (`1.324` crop): Accuracy `95.39%`, Macro-F1 `92.97%`, Weighted-F1 `95.13%`.
   * `test_scene_metrics` (`522` ảnh test, IoU $\ge 0.5$, ngưỡng `0.42`): `tp = 265`, `fp = 2.386`, `fn = 1.059` → Precision `10.00%`, Recall `20.02%`, F1 `13.33%`.
2. **Artifact YOLO (`outputs/runs/detect/test_best_yolo11s_960/metrics.json` — chạy trên split `dataset/prepared/data.yaml`, `482` ảnh test, `1.511` instances):**
   * Precision `88.37%`, Recall `90.04%`, `mAP50 = 92.59%`, `mAP50-95 = 72.27%`.
3. **Trạng thái các thí nghiệm C, C+D, C+D+E:**
   * Mã nguồn và giao diện đã hoàn thiện và qua `45/45` kiểm thử phần mềm.
   * **Chưa tự chạy huấn luyện** trên tập VNTS (theo quy tắc người dùng tự bấm nút Train trên Streamlit để sinh các `<run-id>` đối chứng mới và so với mốc `20261208_010510_0def42`).

---

## 3. Các thành phần không đưa lên Git (theo `.gitignore`)
* Bộ dữ liệu thô & zip nguồn (`data/`, `dataset/*` trừ `dataset/prepared/data.yaml` và `splits/*.txt`, `*.zip`).
* Thư mục lưu trữ cũ & môi trường (`_archive/`, `.venv/`, `VNTS_Algorithm_Experiments*/`, `.pytest_tmp*/`).
* Trọng số nhị phân & thư mục chạy cục bộ (`*.pt`, `*.pth`, `*.pkl`, `outputs/training/`).
