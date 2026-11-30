# QUY TRÌNH PHỐI HỢP KỸ THUẬT: P (COLAB) & MINH (LOCAL GPU)

---

### 1. Phân vai kỹ thuật và nguyên tắc làm việc

```
[ Bạn (P) ]                                                    [ Minh (M) ]
Soạn Code mô hình + Metrics                                   Chuẩn bị Dataset + Tiền xử lý
Test nhanh trên Google Colab                                   Sở hữu PC có GPU NVIDIA
Commit & Push Git  ──────────────────────────────────────────>  Pull Git về máy GPU
                                                               Chạy huấn luyện chính thức (nhiều Epochs)
                                                               Lưu Checkpoints (.pth / .pt) vào outputs/
Nhận số liệu/weights/log <──────────────────────────────────   Dựng FastAPI GPU Server + Web App
Hoàn thiện Báo cáo, Biểu đồ & Robustness                       Chạy thử nghiệm thời gian thực với Mobile Camera
```

---

### 2. Quy trình 4 bước từ soạn code đến train hoàn chỉnh

#### Bước 1: P viết module mô hình & test trên Google Colab
* **Nhiệm vụ của P**:
  * Viết code mô hình chuẩn hóa trong thư mục `src/models/` (Custom CNN, MobileNetV2, hoặc YOLO config).
  * Viết script chạy `train.py` nhận tham số từ file cấu hình `configs/config.yaml`.
  * Mở Google Colab (chọn Runtime: T4 GPU), kéo repo Git về hoặc upload thư mục code.
  * Chạy thử nghiệm 1–2 epoch để kiểm tra:
    * Dữ liệu nạp vào DataLoader có đúng kích thước `(B, C, H, W)` không?
    * Hàm loss có giảm không?
    * Biểu đồ loss/accuracy có log ra đúng định dạng JSON/CSV không?
  * Khi code chạy trơn tru, không báo lỗi $\rightarrow$ Commit & Push lên Github.

#### Bước 2: Minh chuẩn bị môi trường GPU nội bộ & dữ liệu
* **Nhiệm vụ của Minh**:
  * Kiểm tra GPU và phiên bản CUDA trên máy tính:
    ```powershell
    nvidia-smi
    python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0))"
    ```
  * Tải và giải nén Dataset vào đúng cấu trúc quy định:
    ```text
    data/
    ├── raw/              # Ảnh gốc tải về
    ├── processed/        # Ảnh đã qua xử lý chia train/val/test
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels.csv / data.yaml
    ```
  * Cài đặt thư viện theo `requirements.txt`:
    ```powershell
    pip install -r requirements.txt
    ```

#### Bước 3: Minh cắm máy huấn luyện chính thức
* Minh chỉ cần cập nhật code mới từ Git và chạy đúng lệnh:
  ```powershell
  git pull origin main
  # Huấn luyện mô hình Deep Learning
  python train.py --config configs/config.yaml --model mobilenet_v2 --epochs 30
  ```
* Hệ thống sẽ tự động xuất ra:
  * Checkpoint mô hình tốt nhất: `outputs/checkpoints/best_model.pth`
  * Log lịch sử train/val qua từng epoch: `outputs/metrics/history.json`
  * Bảng chỉ số đánh giá: `outputs/metrics/classification_report.csv`

#### Bước 4: Tích hợp vào Web Demo và Báo cáo
* **Minh**: Lấy file `best_model.pth` (hoặc `best.pt` của YOLO) nạp vào ứng dụng Web Demo (`app/streamlit_app.py` hoặc FastAPI backend) để kiểm thử camera điện thoại truyền qua mạng LAN.
* **P**: Lấy file `history.json` và kết quả test để vẽ biểu đồ phục vụ bài viết báo cáo tối thiểu 40 trang và tiến hành bài kiểm thử độ bền vững (Robustness test).

---

### 3. Quy tắc đặt tên và quản lý Git
* **Nhánh làm việc**:
  * Nhánh `main`: Chỉ chứa code đã chạy thành công, không commit code lỗi lên main.
  * Nhánh `dev-p`: P dùng để cập nhật kiến trúc mô hình, hàm tính độ đo, kiểm thử Colab.
  * Nhánh `dev-minh`: Minh dùng để cập nhật dataset, tiền xử lý, giao diện app và FastAPI.
* **Quy ước Commit Message**: Gắn mã tiêu chí theo barem điểm để dễ làm minh chứng vấn đáp:
  * Ví dụ: `feat(P-1.3): Trien khai MobileNetV2 transfer learning va custom head`
  * Ví dụ: `feat(M-1.2): Cai dat bo loc CLAHE va tien xu ly anh tren khong gian mau HSV`
  * Ví dụ: `data(M-2.1): Audit dataset bien bao va chia split 70-15-15`
