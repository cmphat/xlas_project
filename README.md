# XLAS Final Project — Đề tài 19: Nhận diện Biển báo Giao thông Việt Nam

## 1. Giới thiệu đề tài
Đồ án cuối kỳ môn **Xử lý ảnh số (UTE)** — **Đề tài 19: Ứng dụng nhận dạng biển báo giao thông Việt Nam**.
- **Nhiệm vụ chính**: Phân loại (Recognition / Classification) các biển báo đường bộ Việt Nam (dừng lại, cấm rẽ trái, giới hạn tốc độ, ...).
- **Hướng tiếp cận dự kiến**: Xây dựng pipeline tiền xử lý ảnh kết hợp so sánh giữa mô hình xử lý ảnh cổ điển (`HOG + HSV Color Histogram + SVM`) và Deep Learning (`Custom CNN`, `Transfer Learning: MobileNetV2 / ResNet18`), kèm giao diện Web Demo bằng **Streamlit**.

## 2. Mục tiêu
1. Chuẩn bị và thống kê dataset biển báo giao thông Việt Nam thực tế (`width x height`, định dạng, số lớp, tỉ lệ `train/val/test`, minh chứng hình ảnh). *(TODO)*
2. Xây dựng và so sánh ít nhất 2 cấu hình tiền xử lý ảnh (`Resize + Normalize` cơ bản và `CLAHE + Denoise + Augmentation` an toàn cho biển báo định hướng). *(TODO)*
3. Triển khai và đối chứng các mô hình:
   - Baseline cổ điển: `HOG + HSV Histogram + SVM`. *(TODO)*
   - Deep Learning: `Custom CNN` và `Transfer Learning (MobileNetV2 / ResNet18)`. *(TODO)*
4. Đánh giá định lượng bằng `Accuracy`, `Precision`, `Recall`, `F1-score` (macro & weighted), `Confusion Matrix` và bảng so sánh mô hình / tiền xử lý. *(TODO)*
5. Xây dựng ứng dụng Web Demo chạy được bằng **Streamlit** cho phép upload ảnh biển báo và hiển thị kết quả dự đoán. *(TODO)*

## 3. Cấu trúc thư mục
```text
E:\XLAS\Final_Project\
├── Document\                      # Tài liệu gốc môn học (GIỮ NGUYÊN, chỉ đọc)
├── configs\
│   └── config.yaml                # Cấu hình dữ liệu, tiền xử lý và siêu tham số mặc định
├── src\
│   ├── __init__.py
│   ├── preprocessing\
│   │   └── pipeline.py            # Khung tiền xử lý ảnh (resize, normalize, clahe, denoise, augment)
│   ├── models\
│   │   ├── classical.py           # Khung mô hình cổ điển (HOG + HSV + SVM)
│   │   └── cnn.py                 # Khung Custom CNN và Transfer Learning (MobileNetV2/ResNet18)
│   └── evaluation\
│       └── metrics.py             # Khung tính chỉ số đánh giá và xuất bảng so sánh
├── app\
│   └── streamlit_app.py           # Khung giao diện Web Demo Streamlit (placeholder)
├── .gitignore
├── requirements.txt
└── README.md
```

> **Ghi chú TODO về thư mục dữ liệu & đầu ra**: Các thư mục `data/raw/`, `data/processed/`, `outputs/checkpoints/` sẽ được tạo ở giai đoạn chuẩn bị dataset và huấn luyện (đã được khai báo trong `.gitignore`).

## 4. Hướng dẫn cài đặt *(TODO — kiểm tra tương thích môi trường thực tế)*
Môi trường mục tiêu: **Python 3.12.10** trên **Windows 11**.

```powershell
# 1. Tạo và kích hoạt môi trường ảo (TODO: thực hiện ở bước thiết lập môi trường)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài đặt thư viện lõi (TODO: khóa phiên bản sau khi kiểm tra CPU/GPU)
pip install -r requirements.txt
```

## 5. Hướng dẫn chạy demo *(TODO — chưa có mô hình thật)*
```powershell
streamlit run app/streamlit_app.py
```
> Hiện tại `app/streamlit_app.py` chỉ là khung placeholder và sẽ `raise NotImplementedError` cho đến khi triển khai giao diện và tích hợp mô hình huấn luyện xong.

## 6. Danh sách công việc còn lại (TODO)
- [ ] Kiểm tra thư viện đã cài và phần cứng CPU/GPU trên máy.
- [ ] Đọc tiêu chí chấm điểm từ `Document\Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`.
- [ ] Xác minh URL gốc và tải bộ dữ liệu `Vietnamese Traffic Sign Dataset`, cập nhật `class_names` trong `configs/config.yaml`.
- [ ] Cài đặt logic thật cho `src/preprocessing/pipeline.py`, `src/models/classical.py`, `src/models/cnn.py`, `src/evaluation/metrics.py`.
- [ ] Bổ sung pipeline huấn luyện, đánh giá, xuất biểu đồ/ảnh minh họa cho báo cáo (>= 40 trang chuẩn IEEE).
- [ ] Hoàn thiện giao diện demo thực tế trong `app/streamlit_app.py`.
