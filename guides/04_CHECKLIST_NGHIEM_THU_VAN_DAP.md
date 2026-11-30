# CHECKLIST NGHIỆM THU ĐỒ ÁN VÀ KỊCH BẢN QUAY VIDEO VẤN ĐÁP

Theo hướng dẫn từ trường trong file `Document/Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`, **mỗi nội dung (1.1 đến 3.5) chỉ do đúng 1 sinh viên trình bày vấn đáp bằng video riêng**, đính kèm link video vào phiếu điểm khi nộp bài.

---

### 1. Bảng phân công 15 Video Vấn đáp chi tiết

| Mã tiêu chí | Sinh viên | Thời lượng gợi ý | Trọng tâm kịch bản quay video vấn đáp |
| :---: | :---: | :---: | :--- |
| **1.1** | **Minh** | 2 – 3 phút | Mở file sơ đồ pipeline tổng thể, giải thích đặc điểm ảnh đầu vào (kích thước, kênh màu, điều kiện ánh sáng ngoài đường) và luồng xử lý từ input đến output. |
| **1.2** | **Minh** | 2 – 3 phút | Mở code `src/preprocessing/pipeline.py`, chạy script hiển thị ảnh trước/sau khi qua CLAHE, Bilateral Filter. Giải thích vì sao KHÔNG lật ngang dữ liệu biển báo định hướng. |
| **1.3** | **P** | 3 – 4 phút | Mở code `src/models/cnn.py` và `train.py`. Giải thích kiến trúc mạng MobileNetV2 (Inverted Residuals, Depthwise Separable Conv), hàm mất mát Cross-Entropy, Optimizer và quá trình huấn luyện lưu weights. |
| **1.4** | **P** | 2 – 3 phút | Trình bày giải pháp cải tiến (cơ chế Adaptive CLAHE hoặc Attention Block). Mở bảng thực nghiệm Ablation chứng minh mô hình cải tiến tăng độ chính xác so với mô hình gốc. |
| **1.5** | **Minh** | 3 – 4 phút | Mở giao diện Web Demo (Streamlit hoặc Web Camera điện thoại). Thực hiện upload ảnh hoặc lia camera trước biển báo, show màn hình nhận diện realtime kèm các ảnh trung gian từng bước. |
| **2.1** | **Minh** | 2 – 3 phút | Trình bày nguồn gốc bộ dữ liệu *Vietnamese Traffic Sign Dataset*, mở file mã nguồn chia tập 70/15/15, mở biểu đồ số lượng ảnh từng lớp và giải thích cách chống rò rỉ dữ liệu. |
| **2.2** | **P** | 2 – 3 phút | Mở file `outputs/metrics/classification_report.csv` và biểu đồ Loss/Accuracy qua từng epoch. Phân tích các chỉ số Accuracy, Precision, Recall, Macro-F1 và đo đạc tốc độ FPS/Latency trên GPU. |
| **2.3** | **Minh** | 2 – 3 phút | Mở ảnh ma trận nhầm lẫn (Confusion Matrix). Phân tích chi tiết các cặp lớp thường bị nhận diện nhầm và giải thích nguyên nhân khách quan (màu sắc tương đồng, góc khuất, biển bị bẩn/mờ). |
| **2.4** | **Minh** | 2 – 3 phút | Mở code `src/models/classical.py` (HOG + HSV + SVM). Trình bày bảng so sánh đối chứng giữa Baseline cổ điển và Deep Learning: chỉ ra ưu thế tốc độ/tài nguyên và độ chính xác của từng bên. |
| **2.5** | **P** | 3 – 4 phút | Mở kịch bản kiểm thử độ bền vững (Robustness Test). Trình diễn mô hình khi gặp ảnh bị làm tối 50%, ảnh mờ chuyển động và ảnh nhiễu hạt để chứng minh khả năng kháng nhiễu trong thực tế. |
| **3.1** | **P** | 2 phút | Mở file báo cáo Word, cuộn trang chứng minh báo cáo đầy đủ 8 chương theo đúng yêu cầu đề bài và đạt độ dày $\ge 40$ trang nội dung chính. |
| **3.2** | **P** | 2 – 3 phút | Trình bày tóm tắt nội dung Chương 4 và Chương 5 trong báo cáo: thể hiện quá trình khảo sát thuật toán, thiết kế thí nghiệm khoa học và quy trình kiểm thử tái lập được. |
| **3.3** | **Minh** | 2 phút | Mở các trang báo cáo có sơ đồ, bảng biểu số liệu, các đoạn pseudo-code giải thuật và hệ thống hình ảnh minh họa sắc nét có chú thích hình đầy đủ. |
| **3.4** | **Minh** | 2 phút | Mở phần Tài liệu tham khảo cuối báo cáo, chỉ ra cách định dạng chuẩn IEEE và các vị trí trích dẫn tài liệu tương ứng trong thân bài viết. |
| **3.5** | **P** | 2 phút | Mở chế độ xem bố cục file Word, chứng minh canh lề chuẩn quy định UTE (Trái 3.5cm, Trên/Dưới 2.5cm, Phải 2.0cm), font Times New Roman 13, mục lục tự động và tính học thuật cao. |

---

### 2. Quy chuẩn kỹ thuật khi quay Video vấn đáp
* **Thời lượng mỗi video**: Từ **2 đến 4 phút** (ngắn gọn, tập trung thẳng vào minh chứng, không nói lan man).
* **Hình thức quay**:
  * Quay màn hình (dùng OBS Studio hoặc phím tắt `Windows + Alt + R` trên Windows).
  * Khuyến khích bật webcam nhỏ ở góc màn hình hoặc nói thuyết minh rõ ràng bằng micro để chứng minh chính chủ thực hiện.
  * Mở sẵn tab code, terminal đang chạy hoặc file Word để không mất thời gian chờ đợi.
* **Cách lưu trữ và nộp**:
  * Upload toàn bộ 15 video lên Google Drive (để quyền xem: *"Bất kỳ ai có đường liên kết"*).
  * Đặt tên video theo cấu trúc: `P_1.3_Cai_dat_mo_hinh_CNN.mp4`, `M_1.2_Tien_xu_ly_anh.mp4`.
  * Copy link dán vào cột "Link video vấn đáp" trong file `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`.

---

### 3. Checklist nghiệm thu đồ án trước ngày nộp bài

- [ ] **Mã nguồn (Source Code)**:
  - [ ] Code chạy không lỗi cú pháp trên cả CPU và GPU.
  - [ ] Các thư viện đã được khóa phiên bản trong `requirements.txt`.
  - [ ] Có file `README.md` hướng dẫn chạy chi tiết từ A-Z.
- [ ] **Mô hình & Kết quả**:
  - [ ] Đã lưu file trọng số tốt nhất `best_model.pth` (hoặc `best.pt` của YOLO).
  - [ ] Đã xuất đầy đủ bảng số liệu CSV và biểu đồ đồ thị trong `outputs/figures/`.
- [ ] **Giao diện Demo**:
  - [ ] Web Streamlit chạy mượt mà bằng lệnh `streamlit run app/streamlit_app.py`.
  - [ ] Có thể trình diễn nhận dạng qua camera điện thoại hoặc upload ảnh trực tiếp.
- [ ] **Báo cáo Word**:
  - [ ] Đạt tối thiểu **40 trang nội dung** (tính từ Chương 1 đến Chương 7, không tính phụ lục).
  - [ ] Đầy đủ 8 chương theo mẫu bắt buộc của trường.
  - [ ] Đã kiểm tra chính tả và canh lề chuẩn đóng cuốn.
- [ ] **Phiếu điểm và Video**:
  - [ ] Đã điền đầy đủ tên thành viên, MSSV vào file Excel `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`.
  - [ ] Đã dán đủ 15 link video minh chứng cho 15 tiêu chí (7 video của P, 8 video của Minh).
