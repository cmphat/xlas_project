# HƯỚNG DẪN CHI TIẾT NHIỆM VỤ DÀNH CHO P

> **Vai trò**: Phụ trách Mô hình Deep Learning, Thực nghiệm & Độ đo, Đánh giá Độ bền vững (Robustness) và Kiểm soát Cấu trúc Báo cáo học thuật.
> **Tổng thang điểm đảm nhận**: **165 điểm** (Mục 1: 50đ $\rightarrow$ Max 40đ | Mục 2: 50đ $\rightarrow$ Max 40đ | Mục 3: 65đ $\rightarrow$ Max 40đ $\rightarrow$ **Tổng: 100/100 Điểm A**).

---

### MỤC 1: GIẢI PHÁP VÀ CÀI ĐẶT XỬ LÝ ẢNH

#### 1. Tiêu chí 1.3: Cài đặt mô hình Deep Learning chính (Thang điểm: 30đ)
* **Mục tiêu**: Xây dựng ít nhất 2 kiến trúc mạng nơ-ron học sâu hoàn chỉnh cho nhận dạng biển báo:
  1. `Custom CNN`: Kiến trúc mạng nhẹ do nhóm tự thiết kế (3–4 Conv Blocks + BatchNorm + Dropout) để chứng minh hiểu sâu cơ chế tích chập.
  2. `Transfer Learning (MobileNetV2 hoặc ResNet18)`: Tận dụng trọng số tiền huấn luyện ImageNet, thay thế lớp phân loại cuối cùng (Classifier Head) bằng số lớp biển báo Việt Nam.
  3. *(Tùy chọn mở rộng)*: Cấu hình `YOLOv8n / YOLOv11n` cho bài toán phát hiện biển báo trên ảnh toàn cảnh.
* **Các file code P cần viết và sở hữu**:
  * [src/models/cnn.py](file:///e:/XLAS/Final_Project/src/models/cnn.py): Cài đặt lớp `TrafficSignCustomCNN` và hàm khởi tạo `build_transfer_model`.
  * `train.py`: Script huấn luyện độc lập, nhận tham số từ `configs/config.yaml`.
* **Nội dung cần giải thích khi vấn đáp**:
  * Vì sao chọn MobileNetV2? (Mô hình sử dụng *Inverted Residual Block* và *Depthwise Separable Convolution*, số lượng tham số chỉ khoảng 2.2M - 3.5M parameters, tốc độ suy luận nhanh cực kỳ phù hợp cho thiết bị nhúng và camera thời gian thực).
  * Công thức hàm mất mát (Cross-Entropy Loss): $\mathcal{L}_{CE} = -\sum_{i=1}^C y_i \log(\hat{y}_i)$.
  * Tác dụng của Batch Normalization và Dropout (chống overfitting).

#### 2. Tiêu chí 1.4: Đề xuất & thực nghiệm cải tiến mô hình (Thang điểm: 20đ)
* **Mục tiêu**: Bắt buộc phải có cải tiến so với mô hình gốc và kiểm chứng bằng số liệu thực nghiệm (Ablation Study).
* **Các hướng cải tiến đề xuất**:
  * *Cải tiến 1 (Data-centric)*: Tích hợp module tiền xử lý thích nghi (Adaptive Contrast Enhancement) vào trực tiếp trước khi đưa qua mạng CNN.
  * *Cải tiến 2 (Architecture)*: Thêm cơ chế chú ý kênh *Squeeze-and-Excitation (SE Block)* hoặc *CBAM* vào giữa các tầng tích chập của Custom CNN để mạng tập trung vào hình khối và màu sắc đặc trưng của biển báo (viền đỏ, nền vàng/xanh).
  * *Cải tiến 3 (Optimization)*: Áp dụng kỹ thuật tinh chỉnh trọng số 2 giai đoạn (Two-phase Fine-tuning): Giai đoạn 1 đóng băng (freeze) backbone chỉ huấn luyện Classifier Head; Giai đoạn 2 mở khóa (unfreeze) một số tầng cuối với learning rate nhỏ ($10^{-5}$) kết hợp Cosine Annealing LR Scheduler.

---

### MỤC 2: THỰC NGHIỆM VÀ ĐÁNH GIÁ KHOA HỌC

#### 3. Tiêu chí 2.2: Thu thập kết quả & đo đạc định lượng (Thang điểm: 25đ)
* **Mục tiêu**: Đánh giá toàn diện mô hình trên tập Test độc lập (không chạm trong lúc train/val).
* **Các độ đo bắt buộc phải tính**:
  * **Accuracy** (Độ chính xác tổng thể): $\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$.
  * **Precision, Recall, Macro-F1 & Weighted-F1**:
    $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
  * **Tốc độ suy luận (Inference Speed)**: Đo thời gian chạy trung bình trên GPU và CPU (FPS, latency theo ms cho từng frame).
* **File code P cần hoàn thiện**: [src/evaluation/metrics.py](file:///e:/XLAS/Final_Project/src/evaluation/metrics.py) để tự động xuất ra bảng so sánh DataFrame lưu file CSV và vẽ biểu đồ Loss/Accuracy qua từng Epoch.

#### 4. Tiêu chí 2.5: Đánh giá độ bền vững (Robustness & Ablation) (Thang điểm: 25đ)
* **Mục tiêu**: Kiểm tra mô hình có bị sụp đổ khi gặp điều kiện thực tế khắc nghiệt ngoài đường hay không.
* **Thiết kế kịch bản Stress Test (P phụ trách tạo tập test biến đổi)**:
  1. *Độ sáng thay đổi (Lighting variations)*: Giảm độ sáng 50% (mô phỏng trời tối/chập choạng) và tăng độ sáng 40% (ngược sáng/chói nắng).
  2. *Nhiễu hạt (Noise)*: Thêm nhiễu Gaussian ($\sigma = 15, 25$) và nhiễu muối tiêu (Salt & Pepper).
  3. *Mờ chuyển động (Motion Blur)*: Áp dụng kernel lọc mờ mô phỏng xe đang chạy nhanh qua biển báo.
  4. *Góc chụp nghiêng / méo (Perspective / Affine transform)*: Xoay nghiêng góc nhìn $15^\circ - 30^\circ$.
* **Đầu ra cần nộp**: Bảng so sánh độ tụt giảm F1-score giữa ảnh gốc và các điều kiện nhiễu; minh chứng cho thấy kỹ thuật tiền xử lý cải tiến giúp mô hình giữ được độ chính xác cao hơn bao nhiêu %.

---

### MỤC 3: BÁO CÁO ĐỒ ÁN VÀ TÍNH HỌC THUẬT

#### 5. Tiêu chí 3.1, 3.2, 3.5: Kiểm soát cấu trúc, nội dung và định dạng báo cáo (Thang điểm: 65đ)
* **Mục tiêu**: Đảm bảo báo cáo chuẩn chỉnh theo quy định nhà trường:
  * **Độ dài**: Tối thiểu **40 trang nội dung chính** (không tính bìa, mục lục, phụ lục).
  * **Đúng 8 chương bắt buộc**:
    1. Giới thiệu đề tài & lý do chọn bài toán (4 trang - P viết)
    2. Tổng quan cơ sở lý thuyết xử lý ảnh số (7 trang - M viết)
    3. Mô tả bài toán và bộ dữ liệu thực tế (6 trang - M viết)
    4. Phương pháp đề xuất và kiến trúc mô hình (10 trang - P viết phần DL & Cải tiến, M viết phần Tiền xử lý)
    5. Thực nghiệm, kết quả và đối chứng (12 trang - P viết phần Metric, Robustness, Ablation; M viết phần Baseline & Lỗi)
    6. Demo ứng dụng & triển khai hệ thống (5 trang - M viết)
    7. Kết luận và hướng phát triển (2 trang - P viết)
    8. Tài liệu tham khảo chuẩn IEEE (M tổng hợp, P rà soát)
  * **Định dạng chuẩn học thuật (P rà soát)**:
    * Font chữ: Times New Roman, cỡ chữ 13, giãn dòng 1.3 - 1.5 lines.
    * Canh lề: Trên 2.5cm, Dưới 2.5cm, Trái 3.5cm (để đóng gáy), Phải 2.0cm.
    * Đánh số thứ tự tất cả Hình ảnh, Bảng biểu theo chương (ví dụ: Hình 4.1, Bảng 5.2).

---

### TÓM TẮT CÔNG VIỆC TRƯỚC MẮT CỦA P:
1. Soạn hoàn chỉnh code mạng trong `src/models/cnn.py` và file huấn luyện `train.py`.
2. Tạo notebook `notebooks/train_colab.ipynb` để chạy test thử trên Google Colab.
3. Khi chạy mượt mà, chuyển giao script cho Minh để Minh cắm train trên máy GPU.
4. Lấy kết quả logs từ Minh để lập bảng số liệu, vẽ biểu đồ và bắt đầu viết Chương 4, Chương 5 của báo cáo.
