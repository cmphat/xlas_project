# XLAS — Nhận diện biển báo giao thông Việt Nam

Đồ án Xử lý ảnh số, đề tài 19. YOLO11s phát hiện và phân lớp biển báo trên ảnh đường phố. Pipeline của Minh dùng vùng ứng viên màu và hình dạng, kết hợp HOG, HSV và SVM. Baseline SVM được đánh giá riêng trên ảnh crop từ nhãn chuẩn.

## Cài đặt và chạy local

Mở PowerShell tại thư mục chứa README này.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Streamlit có tải ảnh và xem các bước tiền xử lý. Để chạy FastAPI cho upload và camera, dùng:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Mở `http://127.0.0.1:8000/` để dùng demo truyền thống và `http://127.0.0.1:8000/docs` để thử `POST /predict/yolo` với `outputs/checkpoints/best.pt`. Để dùng camera điện thoại, chạy Uvicorn trên mạng LAN bằng `--host 0.0.0.0` và cấu hình HTTPS với chứng chỉ được điện thoại tin cậy. Điện thoại và PC cần cùng mạng. Upload ảnh vẫn dùng được để kiểm tra qua LAN.

## Dataset

| Dữ liệu | Vị trí |
|---|---|
| Ảnh và nhãn VNTS gốc dùng cho SVM | `data/archive/archive/` |
| VNTS 52 lớp, split YOLO đã kiểm tra | `dataset/prepared/data.yaml` |
| VR‑TSD v1, 55 lớp | `dataset/vr_tsd_official/datasets/VR-TSD.v1i.yolov8/data.yaml` |
| Nhãn COCO khớp bộ YOLO VR‑TSD | `coco_annotations/` nằm cùng cấu hình VR‑TSD |

Ảnh và nhãn được giữ cục bộ. Tải [VNTS từ Kaggle](https://www.kaggle.com/datasets/maitam/vietnamese-traffic-signs) và giải nén `images`, `labels` cùng các file lớp vào `data/archive/archive/`. Để giữ đúng split đã theo dõi trong Git, chạy `python sanitize_vnts.py`. Khi cần tạo split mới, chạy `python prepare_vnts.py` rồi `python sanitize_vnts.py --split-dir dataset/splits`. [VR‑TSD v1](https://universe.roboflow.com/vietnam-traffic-sign-recognition-benchmark/vr-tsd/dataset/1) có cấu hình và bộ lớp riêng.

## Kiểm tra và benchmark

```powershell
python -m pytest -q --basetemp=.pytest_tmp
python audit_dataset.py
python train_yolo.py --check-only
python benchmark_yolo.py --experiments baseline_960 no_mixup_960 smooth_luminance_960 object_crops_960 --seeds 42 --dry-run
```

Trước khi huấn luyện trên GPU, chạy `python verify_environment.py`. Chạy thử một epoch bằng `python benchmark_yolo.py --device 0 --experiments baseline_960 --seeds 42 --smoke-test`. Chọn cấu hình trên validation và chấm test sau khi đã khóa cấu hình. Chạy `python experiment_report.py` khi có kết quả benchmark. Các lệnh trong mục này cần chạy bằng Python của môi trường vừa cài.

### Pipeline GPU hoàn chỉnh cho phần P

Pipeline mới train sạch từ `yolo11s.pt`, không cần checkpoint `best.pt` hoặc
`last.pt` từ máy khác. Nó thực hiện ablation tại ảnh 960, xác nhận ba seed, test
sau khi khóa ứng viên, robustness toàn split và benchmark FPS/P95. Chạy theo đúng
thứ tự trong [hướng dẫn phần P trên GPU](guides/P_COMPLETE_GPU.md).

Thí nghiệm cải tiến model-agnostic **CSB-Zoom** so sánh paired YOLO11n/YOLO11s
được chạy bằng `run_csb_zoom.py`. Công thức, bước kiểm tra crop và toàn bộ lệnh
nằm trong [hướng dẫn CSB-Zoom](guides/CSB_ZOOM_RUN.md).

## Tự bấm Train và kiểm chứng kết quả

Mở Streamlit bằng lệnh ở trên, chọn **Huấn luyện & kết quả**, rồi bấm **Bắt đầu TRAIN SVM + đánh giá**. Ứng dụng không tự train khi mở trang. Xem [hướng dẫn chi tiết](guides/TRAIN_MINH.md).

Màn hình hiển thị PID thật, CPU/RAM từ hệ điều hành, CPU tích lũy, log từng bước và exit code. SVM không có epoch/loss như CNN; trong bước fit không hiển thị phần trăm ước lượng. Kết quả mới nằm riêng tại `outputs/training/<run-id>/`, gồm checkpoint, cấu hình, SHA256 đầu vào, dự đoán, chỉ số crop và chỉ số toàn cảnh. Không tự ghi đè checkpoint cũ.

## Tài liệu kết quả có sẵn (chưa tái lập bằng quy trình mới)

Các số dưới đây được đọc từ artifact đã có; không phải kết quả vừa train trên máy bạn. Báo cáo SVM cũ chưa liên kết SHA256 checkpoint, và chỉ đánh giá crop có sẵn nhãn. Không dùng nó để khẳng định demo toàn cảnh nhận diện tốt. UI mới chỉ hiển thị báo cáo nhận diện khi mã SHA256 khớp checkpoint đang chọn.

- [YOLO11s, kết quả test VNTS](outputs/runs/detect/test_best_yolo11s_960/metrics.json). mAP50 **92,59%**, mAP50–95 **72,27%** trên 482 ảnh.
- [Ma trận nhầm lẫn YOLO](outputs/runs/detect/test_best_yolo11s_960/confusion_matrix_normalized.png) và [ảnh dự đoán](outputs/runs/detect/test_best_yolo11s_960/val_batch0_pred.jpg).
- [Baseline SVM](outputs/metrics/classical_evaluation_summary.json). Accuracy **95,39%**, Macro-F1 **92,97%** trên 1.324 crop test. Với bản tải từ Git, chạy `python scripts/train_classical.py` sau khi giải nén VNTS để tạo checkpoint SVM.

Kết quả benchmark VR‑TSD sẽ được ghi riêng khi thực nghiệm hoàn tất. Xem [phân công của Minh](guides/03_NHIEM_VU_MINH.md) và [hướng dẫn nghiệm thu](guides/04_CHECKLIST_NGHIEM_THU_VAN_DAP.md).
