# HƯỚNG DẪN VẬN HÀNH HỆ THỐNG GIÁM SÁT & NHẬN DẠNG BIỂN BÁO (`dev-minh`)

Tài liệu này hướng dẫn chạy toàn bộ hệ thống đã được tái cấu trúc theo tiêu chuẩn **Camera Giám sát Độ nét cao — Chuẩn màu — Phân biệt Chất liệu Phản quang — Chống rò rỉ dữ liệu chuỗi Video**.

---

## 1. Cài đặt môi trường

```powershell
cd C:\Hk1_Dot1\XLAS\xlas_project-main\xlas_project-main
python -m pip install -r requirements.txt
```

---

## 2. Kiểm toán Dữ liệu, Chia tập Chống rò rỉ Video & Huấn luyện Mô hình

```powershell
# Bước 1: Kiểm toán 3.216 ảnh / 8.334 biển báo / 52 lớp QCVN 41:2019 & bản đồ nhiệt vị trí
python scripts/audit_dataset.py

# Bước 2: Chia tập 70/15/15 theo cụm chuỗi khung hình video (0% trùng đoạn video giữa Train/Val/Test)
python scripts/create_splits.py

# Bước 3: Huấn luyện bộ phân loại Multi-Scale HOG + Phổ màu Đồng tâm (HSV + CIE-LAB) + RBF-SVM
python scripts/train_classical.py

# Bước 4: Đánh giá định lượng trên Val/Test, chạy Ablation Study, xuất Ma trận nhầm lẫn & Phân tích lỗi
python scripts/evaluate_classical.py

# Bước 5: Sinh sơ đồ kiến trúc Pipeline & Bảng giám định Chất liệu Phản quang 8 khung (300 DPI)
python scripts/generate_pipeline_diagram.py
python scripts/generate_preprocessing_figure.py
```

**Toàn bộ minh chứng đầu ra (chuẩn 300 DPI cho Báo cáo >= 40 trang & Video vấn đáp):**
- `outputs/metrics/dataset_audit/dataset_summary.json`, `class_catalog.csv`, `dataset_distribution.png`
- `outputs/metrics/split_70_15_15/split_summary.json`, `train_files.txt`, `val_files.txt`, `test_files.txt`
- `outputs/checkpoints/classical_svm.pkl`
- `outputs/metrics/classical_evaluation_summary.json`, `classical_ablation_comparison.md`, `classical_per_class_report.csv`
- `outputs/figures/system_pipeline_diagram.png` *(Tiêu chí 1.1 & 3.3)*
- `outputs/figures/preprocessing_comparison.png` *(Tiêu chí 1.2 — Phân biệt chất liệu phản quang & khôi phục màu)*
- `outputs/figures/classical_confusion_matrix.png`, `top_confused_pairs.png`, `error_analysis_cases.png` *(Tiêu chí 2.3 & 2.4)*
- `guides/IEEE_REFERENCES_MINH.md` *(Tiêu chí 3.3 & 3.4 — Pseudo-code & 14 tài liệu chuẩn IEEE)*

---

## 3. Khởi chạy Trung tâm Giám định Quang học Streamlit

```powershell
streamlit run app/streamlit_app.py
```
- Hỗ trợ **2 chế độ**: Giám sát Toàn cảnh (tự động phát hiện chất liệu/hình học + NMS + định danh mã QCVN) và Giám định Cận cảnh Biển báo (Top-5 xác suất).
- Đo đạc trực tiếp **Độ sắc nét Laplacian**, **Độ lệch màu (Color Cast)** và hiển thị **Bản đồ Chất liệu Phản quang (`Material Score`)**.

---

## 4. Khởi chạy Server Camera Giám sát Thời gian thực (PC <-> Điện thoại LAN)

```powershell
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```
- Xem địa chỉ IPv4 Wi-Fi của máy tính bằng `ipconfig`, sau đó mở trình duyệt điện thoại cùng mạng Wi-Fi vào `http://<IP_CUA_PC>:8000`.
- Hỗ trợ chọn độ phân giải **HD `1280×720`**, **FullHD `1920×1080`**, hoặc **SD `640×480`**, điều tiết luồng chống nghẽn khung hình (Backpressure-aware WebSocket) và vẽ trực tiếp khung ngắm HUD mã biển báo QCVN + tiếng Việt.
- Nếu trình duyệt di động chặn `getUserMedia` trên giao thức HTTP không mã hóa, nút **Chụp/Tải ảnh gốc** ngay trên thanh điều khiển sẽ lấy trực tiếp ảnh độ phân giải tối đa từ camera sau của điện thoại gửi về `/predict`.

---

## 5. Chạy Bộ Kiểm thử Tự động

```powershell
pytest tests/test_minh_pipeline.py -v
```
