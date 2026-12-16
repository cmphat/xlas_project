"""Build one auditable Markdown handoff for all technical criteria assigned to P."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def main() -> int:
    parser = argparse.ArgumentParser(description="Gom bằng chứng kỹ thuật phần P.")
    parser.add_argument("--benchmark-dir", default="outputs/benchmarks/yolo_v2_realtime")
    parser.add_argument("--robustness-dir", default="outputs/benchmarks/robustness")
    parser.add_argument("--runtime", default="outputs/metrics/runtime_benchmark.json")
    parser.add_argument("--output", default="outputs/P_EVIDENCE.md")
    args = parser.parse_args()
    benchmark_dir = Path(args.benchmark_dir).expanduser().resolve()
    robustness_dir = Path(args.robustness_dir).expanduser().resolve()
    runtime_path = Path(args.runtime).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    validation = load_json(benchmark_dir / "summary_val.json", [])
    test = load_json(benchmark_dir / "summary_test.json", [])
    robustness = load_json(robustness_dir / "degradation.json", [])
    runtime = load_json(runtime_path, [])
    non_baseline = [row for row in validation if row.get("experiment") != "baseline_960"]
    winner = max(non_baseline, key=lambda row: float(row.get("map50_95_mean", -1)), default=None)

    lines = [
        "# Bằng chứng hoàn thành phần P",
        "",
        "Tài liệu này chỉ tổng hợp số liệu đã thực sự sinh ra; ô chưa đạt không được tự suy diễn.",
        "",
        "## 1.3 và 1.4 — YOLO gốc và cải tiến",
        "",
    ]
    if validation:
        lines.extend(
            [
                "| Cấu hình | Số seed | Precision | Recall | mAP50 | mAP50-95 | Δ baseline |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sorted(validation, key=lambda item: float(item.get("map50_95_mean", 0)), reverse=True):
            lines.append(
                f"| {row['experiment']} | {int(row['runs'])} | {float(row['precision_mean']):.4f} | "
                f"{float(row['recall_mean']):.4f} | {float(row['map50_mean']):.4f} | "
                f"{float(row['map50_95_mean']):.4f} | {float(row.get('map50_95_delta_vs_baseline', 0)):+.4f} |"
            )
        if winner:
            lines.extend(["", f"Ứng viên cải tiến tốt nhất trên validation: **{winner['experiment']}**."])
    else:
        lines.append("**CHƯA ĐẠT:** chưa có `summary_val.json`; cần chạy screen và confirm.")

    lines.extend(["", "## 2.2 — Kết quả test và tốc độ", ""])
    if test:
        lines.append("Đã có đánh giá test cuối cùng: `summary_test.json` và `runs_test.csv`.")
    else:
        lines.append("**CHƯA ĐẠT:** chưa chạy stage `test` sau khi khóa ứng viên bằng validation.")
    if runtime:
        lines.extend(
            [
                "",
                "| Kích thước | Mean latency (ms) | P95 (ms) | FPS |",
                "|---:|---:|---:|---:|",
            ]
        )
        for row in runtime:
            lines.append(
                f"| {int(row['imgsz'])} | {float(row['latency_mean_ms']):.2f} | "
                f"{float(row['latency_p95_ms']):.2f} | {float(row['fps_from_mean']):.2f} |"
            )
    else:
        lines.append("**CHƯA ĐẠT:** chưa có benchmark FPS/latency/P95 trên GPU triển khai.")

    lines.extend(["", "## 2.5 — Ablation và robustness", ""])
    if validation:
        lines.append("Ablation được thể hiện bởi baseline / no-mixup / object-crops với cùng split, seed và imgsz.")
    if robustness:
        lines.extend(
            [
                "",
                "| Điều kiện | mAP50-95 | Mức giảm tuyệt đối | Mức giảm (%) |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in robustness:
            lines.append(
                f"| {row['condition']} | {float(row.get('map50_95', 0)):.4f} | "
                f"{float(row.get('map50_95_drop', 0)):.4f} | {float(row.get('map50_95_drop_percent', 0)):.2f} |"
            )
    else:
        lines.append("**CHƯA ĐẠT:** chưa chạy robustness toàn split.")

    completed = bool(validation and test and runtime and robustness)
    lines.extend(
        [
            "",
            "## Kết luận kiểm tra",
            "",
            ("**ĐỦ bằng chứng kỹ thuật phần P.**" if completed else "**Chưa đủ; hoàn thành các mục CHƯA ĐẠT ở trên.**"),
            "",
            "Các file số liệu JSON/CSV, checkpoint `best.pt`, biểu đồ train và ảnh dự đoán phải được nộp kèm; không chỉ nộp riêng file Markdown này.",
            "",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)
    return 0 if completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
