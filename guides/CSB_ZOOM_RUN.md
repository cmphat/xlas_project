# Chạy CSB-Zoom trên máy GPU

CSB-Zoom là augmentation chỉ dành cho tập train. Nó kết hợp độ nhỏ của bounding
box và độ hiếm của lớp, lấy mẫu bằng deterministic Gumbel-top-k, rồi tính kích
thước context crop từ target occupancy. Validation/test không bị biến đổi và
inference không có thêm bước xử lý.

## Công thức được cài đặt

Với lớp có `n_c` instance:

```text
effective_weight(c) = (1 - beta) / (1 - beta^n_c)
priority(i) = 0.60 * small_score(i) + 0.40 * rarity_score(c_i)
P(select i) = 0.10 + 0.80 * priority(i)
crop_area(i) = box_area(i) / target_occupancy
```

`target_occupancy` được lấy log-uniform trong `[0.01, 0.04]`. Mặc định mỗi ảnh
sinh tối đa một crop, visibility tối thiểu 70%.

## 1. Cài đặt và dữ liệu

```powershell
git clone https://github.com/cmphat/xlas_project.git
cd xlas_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
nvidia-smi
```

Đặt ảnh/nhãn cục bộ tại `dataset/prepared/` theo `data.yaml` và ba split cố định.

## 2. Kiểm tra cấu hình và xem crop trước

```powershell
python run_csb_zoom.py check --device 0
python preview_csb_zoom.py --samples 36
```

Mở `outputs/figures/csb_zoom_preview/contact_sheet.jpg`. Không train nếu box xanh
sai vị trí, biển bị cắt, hoặc crop mất hoàn toàn ngữ cảnh giao thông.

## 3. Tạo cache train-only

```powershell
python run_csb_zoom.py prepare --device 0
```

Kiểm tra `dataset/csb_zoom_cache/train_augmentation/baseline/csb_zoom/manifest.json`.
Manifest ghi số ảnh mới, trọng số effective-number, số crop theo lớp và thống kê
priority/occupancy. Val/test phải giữ nguyên số ảnh.

## 4. Smoke test bốn cấu hình

```powershell
python run_csb_zoom.py screen --device 0 --smoke-test
```

Đây chỉ là kiểm tra một epoch, không dùng số liệu `_smoke` trong báo cáo.

## 5. Sàng lọc seed 42

```powershell
python run_csb_zoom.py screen --device 0
python report_csb_zoom.py
```

Bốn run được tạo mới từ pretrained weights:

```text
YOLO11n baseline       ↔ YOLO11n + CSB-Zoom
YOLO11s baseline       ↔ YOLO11s + CSB-Zoom
```

Chỉ tiếp tục khi CSB-Zoom không giảm rõ rệt và có tín hiệu tăng trên hai model.
Nếu một model giảm, giữ kết quả và điều chỉnh đúng một nhóm tham số; không xem test.

## 6. Xác nhận ba seed

```powershell
python run_csb_zoom.py confirm --device 0
python report_csb_zoom.py
```

Lệnh chạy seed `42, 123, 2026`. Run đã có `metrics_val.json` được bỏ qua. Run dở
không dùng `last.pt`; khi chạy lại, run đó bắt đầu mới từ pretrained model.

## 7. Mở test sau khi khóa thuật toán

```powershell
python run_csb_zoom.py test --device 0
python report_csb_zoom.py `
  --input outputs/benchmarks/csb_zoom_models/summary_test.json `
  --output outputs/benchmarks/csb_zoom_models/CSB_ZOOM_TEST_REPORT.md
```

## File cần lấy về

- `outputs/benchmarks/csb_zoom_models/summary_val.csv` và `.json`;
- `runs_val.csv`, `summary_test.*`, `runs_test.csv`;
- `CSB_ZOOM_REPORT.md`, `CSB_ZOOM_TEST_REPORT.md`;
- `best.pt`, `results.csv`, confusion matrix và ảnh dự đoán của từng run;
- manifest cache CSB-Zoom;
- contact sheet kiểm tra nhãn.

Dataset, cache, `.pt` và output không push lên GitHub.
