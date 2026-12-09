# Huấn luyện và kiểm chứng phần Minh

## Bắt đầu bằng nút Train

Mở PowerShell:

```powershell
cd C:\Hk1_Dot1\XLAS\xlas_project-main
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Vào **Huấn luyện & kết quả**. Đọc thông tin dữ liệu rồi bấm **Bắt đầu TRAIN SVM + đánh giá**. Nút này chạy một tiến trình Python thật, dùng đúng môi trường Python đang chạy Streamlit. Không cần GPU cho SVM. Không có model mới trước khi bạn bấm nút.

## Biết máy có thực sự đang train

- PID hiển thị là PID của tiến trình con. Mở Task Manager → Details, tìm PID này để đối chiếu CPU và bộ nhớ.
- Log lưu ngay xuống `outputs/training/<run-id>/train.log`; có thời gian, giai đoạn, số crop/ảnh xử lý.
- Trích đặc trưng và đánh giá có tiến độ theo số mẫu thực. PCA/SVM fit không cung cấp phần trăm hay epoch, nên màn hình chỉ hiển thị trạng thái tiến trình và tài nguyên hệ điều hành.
- CPU tích lũy tăng cho biết tiến trình thực sự tiêu thụ CPU; PID tồn tại một mình không bảo đảm tiến trình không bị treo. Không có thời gian hoàn tất ước đoán.
- Chỉ báo hoàn tất khi tiến trình kết thúc với exit code 0 và có báo cáo hoàn tất. Lỗi và lệnh dừng không được báo thành công. Có thể tải log đầy đủ.
- Nếu tắt máy chủ Streamlit, tiến trình có thể còn chạy. Kiểm tra PID và log trước khi mở thêm lần train. Mở lại trang không tự phục hồi quyền điều khiển tiến trình cũ; kết quả hoàn tất vẫn đọc được từ đĩa.

## Dữ liệu và phạm vi thí nghiệm

Quy trình này dùng VNTS 52 lớp, crop từ bounding box nhãn thật, theo các danh sách trong `outputs/metrics/split_70_15_15`. Không dùng VR-TSD 55 lớp và không dùng split YOLO. Lần kiểm tra trước huấn luyện ghi nhận 2162/507/522 ảnh train/val/test; đây không phải toàn bộ 3216 ảnh của split YOLO. Không so sánh trực tiếp hai bảng điểm này như cùng điều kiện.

Preflight kiểm tra ảnh/nhãn tồn tại, phạm vi class ID và tọa độ, ánh xạ mã lớp, tên ảnh trùng, ảnh trùng byte xuyên split. Hash toàn bộ ảnh/nhãn được lưu. Chưa kiểm tra ảnh gần trùng hoặc cùng video; cần rà soát nhóm cảnh trước khi dùng kết quả làm benchmark nghiên cứu. Không điều chỉnh ngưỡng trên test: ngưỡng điểm toàn cảnh khóa ở 0.42, IoU 0.5.

SVM học HOG + HSV/LAB → PCA → SVM từ crop, không học bộ khoanh vùng. Bộ đề xuất vùng màu/hình học có thể bỏ sót biển nhỏ và lấy nhầm bảng quảng cáo. Train lại SVM không tự giải quyết hạn chế đó. Điểm hiển thị là điểm thuật toán, chưa hiệu chuẩn thành xác suất đúng. Bản đồ màu/biên không đo vật liệu phản quang.

## Đọc kết quả

Trong thư mục mỗi lần chạy:

| File | Ý nghĩa |
|---|---|
| `command.json`, `train.log`, `status.json` | Lệnh, log và trạng thái thực |
| `inputs.json`, `splits.json`, `config.json`, `provenance.json` | Đầu vào, cấu hình, phiên bản và SHA256 dữ liệu/mã nguồn/checkpoint |
| `classical_svm.pkl` | Model mới, không ghi đè model cũ |
| `summary.json` | Chỉ số crop và toàn cảnh tách biệt |
| `test_crop_predictions.json`, `test_per_class.csv` | Dự đoán từng crop, Precision/Recall/F1 từng lớp |
| `test_confusion_matrix.csv` | Ma trận 52×52 theo thứ tự class ID trong config |
| `test_scene_predictions.jsonl` | Nhãn thật và tất cả dự đoán trên từng ảnh test |
| `scene_examples/` | 20 ảnh đầu danh sách test, không chọn riêng ca đúng; xanh GT, đỏ PRED |

Crop metrics đánh giá phân loại khi đã biết vị trí biển. Scene metrics đếm TP/FP/FN bằng ghép một-một cùng lớp tại IoU ≥ 0.5, báo Precision/Recall/F1 tại ngưỡng cố định; không phải mAP. Bảng điểm toàn cảnh thấp phải được giữ nguyên để phân tích lỗi, không che bằng accuracy crop.

Sau khi hoàn tất, chép đường dẫn `classical_svm.pkl` mới vào trường checkpoint ở mục **Nhận diện**. Báo cáo được đối chiếu SHA256 với checkpoint. Checkpoint cũ vẫn dùng được để thử nhưng không có bằng chứng tái lập theo quy trình mới.

## Kiểm tra dữ liệu mà không train

```powershell
.\.venv\Scripts\python.exe scripts/train_observed.py --check-only
```

Quy trình hiện tại chỉ cho phần mô hình truyền thống của Minh. Huấn luyện YOLO là quy trình khác. Chưa có kết luận mô hình nào tốt nhất trước khi chạy thí nghiệm công bằng. Không có thao tác commit, push hay deploy trong nút Train.
