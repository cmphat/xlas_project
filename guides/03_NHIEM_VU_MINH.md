# HƯỚNG DẪN CHI TIẾT NHIỆM VỤ DÀNH CHO MINH (M)

> **Vai trò**: Phụ trách Dữ liệu (Dataset Audit), Xử lý ảnh truyền thống & Baseline (HOG+SVM), Giao diện Ứng dụng Web Realtime (Streamlit / Camera Mobile) và Phân tích Lỗi.
> **Tổng thang điểm đảm nhận**: **165 điểm** (Mục 1: 60đ $\rightarrow$ Max 40đ | Mục 2: 60đ $\rightarrow$ Max 40đ | Mục 3: 45đ $\rightarrow$ Max 40đ $\rightarrow$ **Tổng: 100/100 Điểm A**).

---

### MỤC 1: GIẢI PHÁP VÀ CÀI ĐẶT XỬ LÝ ẢNH

#### 1. Tiêu chí 1.1: Phân tích bài toán & Sơ đồ pipeline tổng thể (Thang điểm: 20đ)
* **Mục tiêu**: Xây dựng tài liệu phân tích và vẽ sơ đồ kiến trúc hoàn chỉnh từ ảnh đầu vào đến kết quả cuối cùng.
* **Nội dung cần thực hiện**:
  * Phân tích đặc tính ảnh: Kích thước đa dạng, độ phân giải thấp khi biển ở xa, kênh màu RGB/HSV, điều kiện chụp thực tế (ngược sáng, bóng râm cây cối, mưa mờ, rung lắc camera khi đi xe).
  * Vẽ sơ đồ Pipeline tổng thể bằng công cụ trực quan (Draw.io, Lucidchart hoặc Figma):
    $$\text{Ảnh đầu vào (Upload / Camera)} \longrightarrow \text{Tiền xử lý (Resize, CLAHE, Denoise)} \longrightarrow \text{Trích xuất đặc trưng / Deep Learning} \longrightarrow \text{Hậu xử lý (NMS, Threshold)} \longrightarrow \text{Hiển thị kết quả & Ảnh trung gian}$$
* **Sản phẩm nộp**: Sơ đồ độ phân giải cao đưa vào Chương 4 của Báo cáo và Slide thuyết trình.

#### 2. Tiêu chí 1.2: Cài đặt tiền xử lý ảnh & Augmentation (Thang điểm: 20đ)
* **Mục tiêu**: Viết code và xuất bộ ảnh so sánh trước/sau khi qua các bộ lọc xử lý ảnh.
* **File code Minh cần hoàn thiện**: [src/preprocessing/pipeline.py](file:///e:/XLAS/Final_Project/src/preprocessing/pipeline.py)
* **Các kỹ thuật bắt buộc phải có code thực tế**:
  1. *Chuyển đổi không gian màu (Color Space Conversion)*: BGR $\rightarrow$ RGB $\rightarrow$ HSV/LAB. Giải thích tại sao xử lý màu biển báo trên không gian HSV lại hiệu quả hơn RGB (tách biệt độ rực màu Hue và cường độ sáng Value).
  2. *Cân bằng Histogram cục bộ thích nghi (CLAHE)*: Áp dụng trên kênh $L$ của không gian màu $LAB$ hoặc kênh $V$ của $HSV$ để tăng độ nét biển báo trong bóng tối mà không bị cháy sáng nền trời.
  3. *Lọc khử nhiễu (Denoising)*: So sánh bộ lọc Gaussian Blur, Median Filter và Bilateral Filter (lọc song phương - giữ nguyên cạnh biên sắc nét của biển báo).
  4. *Tăng cường dữ liệu (Data Augmentation)*: Xoay $\pm 10^\circ$, đổi độ sáng.
     > [!WARNING]
     > **QUY TẮC SỐNG CÒN**: Tuyệt đối **KHÔNG** dùng lật ngang (`horizontal_flip`) cho toàn bộ tập dữ liệu vì sẽ làm sai bản chất của các biển báo có tính định hướng (biển cấm rẽ trái bị biến thành cấm rẽ phải!). Minh phải giải thích được chi tiết này khi quay video vấn đáp!
* **Đầu ra**: Xuất file ảnh lưới minh họa `outputs/figures/preprocessing_comparison.png` gồm 4 ô: Ảnh gốc $\rightarrow$ Ảnh xám $\rightarrow$ Ảnh qua CLAHE $\rightarrow$ Ảnh sau Bilateral Filter.

#### 3. Tiêu chí 1.5: Xây dựng Giao diện Demo Ứng dụng Web (Thang điểm: 20đ)
* **Mục tiêu**: Xây dựng ứng dụng chạy trực tiếp khi bảo vệ đồ án.
* **Phương án triển khai**:
  * **Cách 1: Web Streamlit ([app/streamlit_app.py](file:///e:/XLAS/Final_Project/app/streamlit_app.py))**:
    * Cho phép người dùng kéo thả upload ảnh biển báo từ máy tính.
    * Hiển thị bảng điều khiển (Sidebar): Cho phép bật/tắt CLAHE, chọn mô hình (HOG+SVM vs CNN vs MobileNetV2).
    * Hiển thị kết quả: Tên biển báo tiếng Việt, độ tin cậy Confidence (%), và **hiển thị toàn bộ các ảnh trung gian của quá trình tiền xử lý** (đây là điểm cộng lớn trong phiếu chấm).
  * **Cách 2: Trình diễn Camera điện thoại Realtime qua mạng LAN (FastAPI)**:
    * Minh dùng PC có GPU chạy backend FastAPI (`POST /predict` hoặc WebSocket `/live`).
    * Mở trình duyệt trên điện thoại truy cập vào địa chỉ IP nội bộ của PC: `https://<IP_PC>:8000`.
    * Camera điện thoại quét biển báo $\rightarrow$ truyền frame về GPU PC xử lý $\rightarrow$ trả kết quả bounding box và tên biển báo hiển thị mượt mà trên màn hình điện thoại.

---

### MỤC 2: THỰC NGHIỆM VÀ ĐÁNH GIÁ

#### 4. Tiêu chí 2.1: Xây dựng & Thống kê Dataset (Thang điểm: 20đ)
* **Mục tiêu**: Chuẩn bị dataset chuẩn, minh bạch nguồn gốc và chia tập đúng khoa học.
* **Nhiệm vụ của Minh**:
  * Tải dataset *Vietnamese Traffic Sign Dataset* và kiểm tra tính toàn vẹn (loại bỏ ảnh hỏng, kiểm tra định dạng `.jpg`/`.png`).
  * Thực hiện chia tập theo tỉ lệ **70% Train - 15% Validation - 15% Test** (chia theo Stratified Split để đảm bảo mọi lớp biển báo đều có mặt ở cả 3 tập).
  * Chống rò rỉ dữ liệu (Data Leakage): Các ảnh trích từ cùng 1 đoạn video clip biển báo phải được xếp chung vào cùng 1 tập (Train hoặc Test), không được phân mảnh cả hai.
  * Xuất biểu đồ phân bố số lượng ảnh từng lớp: `outputs/figures/dataset_distribution.png` đưa vào Chương 3 của báo cáo.

#### 5. Tiêu chí 2.3: Phân tích định tính & Các ca nhận diện sai (Thang điểm: 20đ)
* **Mục tiêu**: Chứng minh nhóm hiểu sâu bài toán bằng cách mổ xẻ nguyên nhân khi mô hình đoán sai.
* **Đầu ra cần chuẩn bị**:
  * Vẽ **Ma trận nhầm lẫn (Confusion Matrix)** trên tập test bằng `seaborn.heatmap`.
  * Trích xuất các cặp biển báo dễ bị nhầm lẫn nhất (ví dụ: Biển *Cấm đi ngược chiều* và *Cấm đỗ xe* do cùng hình tròn viền đỏ; Biển *Hạn chế tốc độ 50* và *60* do số bị mờ).
  * Chụp lại các ảnh thực tế bị sai (False Positive, False Negative) và chỉ rõ lý do: do bị che khuất góc, do chói nắng, hoặc do độ phân giải ảnh quá nhỏ.

#### 6. Tiêu chí 2.4: Xây dựng Baseline cổ điển HOG + SVM (Thang điểm: 20đ)
* **Mục tiêu**: Tạo mô hình chuẩn truyền thống để đối chứng với Deep Learning của P.
* **File code Minh cần hoàn thiện**: [src/models/classical.py](file:///e:/XLAS/Final_Project/src/models/classical.py)
* **Pipeline cổ điển**:
  1. Trích xuất đặc trưng góc hướng gradient **HOG (Histogram of Oriented Gradients)** để nắm bắt hình dạng viền và ký hiệu biển báo.
  2. Trích xuất biểu đồ màu **HSV Color Histogram** để nắm bắt đặc trưng màu sắc (đỏ, xanh, vàng).
  3. Nối (concatenate) hai vector đặc trưng $\rightarrow$ Huấn luyện bộ phân loại **Support Vector Machine (SVM / LinearSVC)**.
* **So sánh**: Lập bảng so sánh giữa `HOG + SVM` và `MobileNetV2` (chỉ ra Deep Learning vượt trội hơn ở trường hợp nào và tốc độ tính toán chênh lệch ra sao).

---

### MỤC 3: HỖ TRỢ BÁO CÁO VÀ HỌC THUẬT

#### 7. Tiêu chí 3.3 & 3.4: Hình ảnh minh họa và Trích dẫn chuẩn IEEE (Thang điểm: 45đ)
* **Hình ảnh (3.3)**: Minh chịu trách nhiệm xuất toàn bộ các ảnh chụp màn hình ứng dụng, sơ đồ kiến trúc, ảnh trước/sau xử lý, biểu đồ phân bố dữ liệu với độ phân giải cao $\ge 300\text{ DPI}$. Bổ sung pseudo-code cho thuật toán HOG và CLAHE.
* **Tài liệu tham khảo (3.4)**: Minh lập danh mục tối thiểu 10–15 tài liệu tham khảo theo đúng chuẩn **IEEE**:
  * *Mẫu bài báo*: [1] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *CVPR*, 2005.
  * *Mẫu sách*: [2] R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed., Pearson, 2018.
  * Đảm bảo mọi tài liệu trong danh mục đều được trích dẫn xuất hiện trong thân bài báo cáo (ví dụ: "...được đề xuất bởi Dalal và cộng sự [1]").

---

### TÓM TẮT CÔNG VIỆC TRƯỚC MẮT CỦA MINH:
1. Tải và kiểm tra dataset, chạy script thống kê số lượng lớp và chia train/val/test.
2. Hoàn thiện code các hàm lọc trong `src/preprocessing/pipeline.py` và lưu ảnh minh họa trước/sau.
3. Cài đặt mô hình `src/models/classical.py` (HOG + SVM) và chạy test thử trên tập dữ liệu.
4. Chuẩn bị môi trường máy tính có GPU để sẵn sàng kéo code `train.py` từ P về cắm train!
