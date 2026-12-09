"""Generate a concise Markdown report from fair benchmark metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Xuất báo cáo thực nghiệm benchmark.")
    parser.add_argument(
        "--input", default="outputs/benchmarks/fair_vnts/summary_val.csv"
    )
    parser.add_argument(
        "--output", default="outputs/benchmarks/fair_vnts/EXPERIMENT_REPORT.md"
    )
    args = parser.parse_args()
    source = Path(args.input)
    if not source.is_file():
        raise FileNotFoundError(f"Chưa có summary: {source}")
    with source.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rows.sort(key=lambda row: float(row.get("map50_95_mean", 0)), reverse=True)
    winner = rows[0]
    lines = [
        "# Báo cáo thực nghiệm cải tiến VNTS",
        "",
        "| Hạng | Thí nghiệm | Run | Ảnh train | Giờ train | Precision | Recall | mAP50 | mAP50-95 | Δ baseline |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {row['experiment']} | {row['runs']} | "
            f"{int(float(row.get('train_images', 0)))} | "
            f"{float(row.get('training_hours_mean', 0)):.2f} | "
            f"{float(row['precision_mean']):.4f} | {float(row['recall_mean']):.4f} | "
            f"{float(row['map50_mean']):.4f} | {float(row['map50_95_mean']):.4f} | "
            f"{float(row['map50_95_delta_vs_baseline']):+.4f} |"
        )
    minimum_runs = min(int(row["runs"]) for row in rows)
    lines.extend(
        [
            "",
            f"Ứng viên đứng đầu trên validation: **{winner['experiment']}** "
            f"với mAP50-95 = **{float(winner['map50_95_mean']):.4f}**.",
            "",
            (
                "Kết quả hiện chỉ là sàng lọc một seed; cần chạy 3 seed trước khi kết luận."
                if minimum_runs < 3
                else "Kết quả đã có tối thiểu 3 run cho mỗi cấu hình; báo cáo mean ± std."
            ),
            "Không chọn mô hình bằng test. Chỉ đánh giá test sau khi đã khóa ứng viên trên validation.",
            "",
        ]
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
