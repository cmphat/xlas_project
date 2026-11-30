# HỆ THỐNG HƯỚNG DẪN NHIỆM VỤ ĐỒ ÁN CUỐI KỲ XỬ LÝ ẢNH SỐ (UTE)
## Đề tài 19: Ứng dụng nhận dạng biển báo giao thông Việt Nam

---

### 1. Tổng quan phân công và cơ chế tính điểm
Đồ án được chia cho nhóm **2 thành viên: P và Minh (M)** dựa trên phân công trong file kế hoạch `Document/Plan_19_4_tuan_P_M_realtime.docx` và tiêu chuẩn chấm điểm trong `Document/Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`.

> [!IMPORTANT]
> **Cơ chế tính điểm của trường:**
> - Thang điểm toàn phiếu: **330 điểm** (chia 3 mục lớn, mỗi mục 110 điểm).
> - Mỗi mục lớn giới hạn trần: **tối đa 40 điểm / sinh viên**.
> - Điểm tổng kết mỗi sinh viên: $\text{MIN}(100, \text{Mục 1} + \text{Mục 2} + \text{Mục 3})$.
> - **Mỗi tiêu chí (1.1 đến 3.5) chỉ do 1 người đứng tên vấn đáp**, có video minh chứng riêng.
> - Cả 2 bạn đều được giao tổng điểm thang trên 150 điểm, đảm bảo khi nhân tỉ lệ đạt vẫn chạm trần **40 + 40 + 40 = 100/100 điểm (Điểm A)**.

---

### 2. Bảng phân công ma trận tiêu chí chấm điểm

| Mã tiêu chí | Nội dung tiêu chí | Thang điểm | Người phụ trách | Vai trò chính |
| :---: | :--- | :---: | :---: | :--- |
| **MỤC 1** | **GIẢI PHÁP VÀ CÀI ĐẶT XỬ LÝ ẢNH** | **110đ** | | *(Trần tối đa 40đ/người)* |
| **1.1** | Phân tích bài toán, đặc điểm ảnh & vẽ sơ đồ pipeline tổng thể | 20đ | **Minh (M)** | Sơ đồ luồng ảnh $\rightarrow$ tiền xử lý $\rightarrow$ trích đặc trưng/mô hình $\rightarrow$ output |
| **1.2** | Cài đặt tiền xử lý & augmentation (minh họa ảnh trước/sau) | 20đ | **Minh (M)** | Code `pipeline.py`, CLAHE, Denoise, Color Space, Augment hợp lệ |
| **1.3** | Cài đặt mô hình chính (Deep Learning: YOLO / CNN / MobileNet) | 30đ | **P** | Code kiến trúc, loss function, optimizer, training loop, weights |
| **1.4** | Đề xuất & thực nghiệm cải tiến (Ablation study, Adaptive CLAHE) | 20đ | **P** | So sánh trước/sau cải tiến, kiểm chứng tính hiệu quả |
| **1.5** | Giao diện Web / App Demo (Upload ảnh + Realtime Camera) | 20đ | **Minh (M)** | Web Streamlit / FastAPI WSS kết nối camera điện thoại |
| **MỤC 2** | **THỰC NGHIỆM VÀ ĐÁNH GIÁ** | **110đ** | | *(Trần tối đa 40đ/người)* |
| **2.1** | Xây dựng dataset, gán nhãn, train/val/test split, thống kê lớp | 20đ | **Minh (M)** | Thống kê số lượng, kích thước, biểu đồ phân bố lớp, chống rò rỉ dữ liệu |
| **2.2** | Đo đạc thực nghiệm định lượng (Accuracy, F1, mAP, FPS, Latency) | 25đ | **P** | Thu thập metric, vẽ biểu đồ Loss/Accuracy curves, đo FPS GPU |
| **2.3** | Phân tích định tính: Confusion Matrix, ca nhận diện đúng/sai | 20đ | **Minh (M)** | Phân tích lỗi nhận nhầm giữa các biển tương đồng, trường hợp góc khuất |
| **2.4** | So sánh mô hình đề xuất với Baseline cổ điển (`HOG + SVM`) | 20đ | **Minh (M)** | Xây dựng pipeline `HOG + HSV + SVM`, so sánh số liệu với Deep Learning |
| **2.5** | Đánh giá độ bền vững (Robustness: nhiễu, mờ, thiếu sáng, xoay) | 25đ | **P** | Thí nghiệm stress test trên tập ảnh nhiễu/tối để chứng minh độ ổn định |
| **MỤC 3** | **BÁO CÁO ĐỒ ÁN VÀ HÌNH THỨC** | **110đ** | | *(Trần tối đa 40đ/người)* |
| **3.1** | Đảm bảo cấu trúc đủ 8 chương bắt buộc, $\ge 40$ trang nội dung | 25đ | **P** | Chủ trì dàn ý, gom file Word, kiểm duyệt độ dày và logic báo cáo |
| **3.2** | Trình bày chi tiết khảo sát, thiết kế và quy trình huấn luyện | 20đ | **P** | Viết sâu phần toán học, hàm mất mát, siêu tham số, quy trình lặp |
| **3.3** | Hệ thống sơ đồ, ảnh trung gian, bảng biểu, pseudo-code rõ nét | 25đ | **Minh (M)** | Trực quan hóa hình ảnh từng bước tiền xử lý, thuật toán, bảng so sánh |
| **3.4** | Trích dẫn tài liệu tham khảo đúng chuẩn IEEE trong bài viết | 20đ | **Minh (M)** | Danh mục IEEE, trích dẫn chuẩn [1], [2] ở các phần lý thuyết |
| **3.5** | Định dạng văn bản, canh lề, mục lục, học thuật theo chuẩn UTE | 20đ | **P** | Kiểm soát format Word, font Times New Roman, canh lề chuẩn trường |

---

### 3. Cấu trúc các tài liệu hướng dẫn trong thư mục này

1. [01_QUY_TRINH_PHOI_HOP.md](file:///e:/XLAS/Final_Project/guides/01_QUY_TRINH_PHOI_HOP.md): Quy trình phối hợp kỹ thuật giữa P (soạn code + Google Colab) và Minh (chạy train máy GPU + dựng server FastAPI).
2. [02_NHIEM_VU_P.md](file:///e:/XLAS/Final_Project/guides/02_NHIEM_VU_P.md): Bản hướng dẫn chi tiết từng việc, từng đoạn code và tiêu chí của **P** (Mô hình, Colab, Robustness, Báo cáo chuẩn).
3. [03_NHIEM_VU_MINH.md](file:///e:/XLAS/Final_Project/guides/03_NHIEM_VU_MINH.md): Bản hướng dẫn chi tiết từng việc, từng lệnh và tiêu chí của **Minh** (Dataset, Preprocessing, Baseline HOG+SVM, Web Camera Realtime, Phân tích lỗi).
4. [04_CHECKLIST_NGHIEM_THU_VAN_DAP.md](file:///e:/XLAS/Final_Project/guides/04_CHECKLIST_NGHIEM_THU_VAN_DAP.md): Danh sách kiểm tra nghiệm thu trước ngày nộp, kịch bản quay 15 video vấn đáp riêng theo đúng barem phiếu điểm.
