# Chạy hoàn chỉnh phần P trên máy NVIDIA GPU

Pipeline này **train mới hoàn toàn từ `yolo11s.pt`**, không dùng `best.pt` hoặc
`last.pt` có sẵn. Dataset và output train không được commit lên GitHub.

## 1. Chuẩn bị

```powershell
git clone https://github.com/cmphat/xlas_project.git
cd xlas_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
nvidia-smi
```

Đặt dataset tại:

```text
dataset/prepared/data.yaml
dataset/prepared/images/
dataset/prepared/labels/
dataset/prepared/splits/train.txt
dataset/prepared/splits/val.txt
dataset/prepared/splits/test.txt
```

## 2. Kiểm tra và chuẩn bị ablation

```powershell
python run_yolo_v2.py check --device 0
python run_yolo_v2.py prepare --device 0
```

## 3. Sàng lọc seed 42 trên validation

```powershell
python run_yolo_v2.py screen --device 0
```

Ba cấu hình đều bắt đầu mới từ cùng pretrained model:

- `baseline_960`: cấu hình gốc;
- `no_mixup_960`: ablation bỏ MixUp;
- `object_crops_960`: thêm object-centric crop chỉ trên train, ưu tiên biển nhỏ/lớp hiếm.

Nếu máy bị tắt giữa lúc train, chạy lại lệnh để train lại run chưa hoàn tất từ đầu.
Run đã có `metrics_val.json` sẽ được bỏ qua. Không chép `last.pt` từ máy khác.

## 4. Xác nhận ứng viên bằng ba seed

```powershell
python run_yolo_v2.py confirm --candidate auto --device 0
```

Ứng viên cải tiến có mAP50-95 validation cao nhất được chọn tự động. Baseline và
ứng viên được chạy seed 42, 123 và 2026 để báo cáo mean ± std.

## 5. Đánh giá test sau khi khóa ứng viên

```powershell
python run_yolo_v2.py test --candidate auto --device 0
```

Không dùng kết quả test để quay lại chọn hyperparameter.

## 6. Robustness toàn tập test

Thay tên ứng viên theo dòng `AUTO candidate` được in ở bước 5:

```powershell
$candidate = "object_crops_960"
$best = "outputs/benchmarks/yolo_v2_realtime/$candidate/seed_42/train/weights/best.pt"

python benchmark_robustness.py --checkpoint $best `
  --data dataset/prepared/data.yaml --split test --imgsz 960 --device 0
```

## 7. FPS, latency trung bình và P95

```powershell
python benchmark_runtime.py $best dataset/prepared/images `
  --sizes 640 768 960 --device 0 --warmup 20 --iterations 200
```

## 8. Kiểm tra bằng chứng phần P

```powershell
python finalize_p_evidence.py
```

Chỉ khi `outputs/P_EVIDENCE.md` ghi **ĐỦ bằng chứng kỹ thuật phần P** thì thực
nghiệm kỹ thuật của P mới hoàn tất. Cần giữ lại:

- toàn bộ `outputs/benchmarks/yolo_v2_realtime/`;
- `best.pt` của ứng viên cuối;
- `outputs/benchmarks/robustness/`;
- `outputs/metrics/runtime_benchmark.json` và `.csv`;
- `outputs/P_EVIDENCE.md`.

Không push dataset, `.pt`, `.engine`, cache hoặc thư mục output lên GitHub.
