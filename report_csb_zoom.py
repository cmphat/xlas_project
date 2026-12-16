"""Create a paired Markdown report for baseline versus CSB-Zoom."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


PAIRS = (
    ("YOLO11n", "yolo11n_baseline_960", "yolo11n_csb_zoom_960"),
    ("YOLO11s", "yolo11s_baseline_960", "yolo11s_csb_zoom_960"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Báo cáo paired CSB-Zoom.")
    parser.add_argument("--input", default="outputs/benchmarks/csb_zoom_models/summary_val.json")
    parser.add_argument("--output", default="outputs/benchmarks/csb_zoom_models/CSB_ZOOM_REPORT.md")
    args = parser.parse_args()
    source = Path(args.input).expanduser().resolve()
    rows = json.loads(source.read_text(encoding="utf-8"))
    by_name = {row["experiment"]: row for row in rows}
    lines = [
        "# Báo cáo paired CSB-Zoom",
        "",
        "| Model | Seed/run | Baseline mAP50-95 | CSB-Zoom mAP50-95 | Delta | Kết luận |",
        "|---|---:|---:|---:|---:|---|",
    ]
    deltas: list[float] = []
    minimum_runs = 999
    for label, baseline_name, improved_name in PAIRS:
        if baseline_name not in by_name or improved_name not in by_name:
            raise ValueError(f"Thiếu cặp kết quả {label}.")
        baseline, improved = by_name[baseline_name], by_name[improved_name]
        runs = min(int(baseline["runs"]), int(improved["runs"]))
        minimum_runs = min(minimum_runs, runs)
        baseline_map = float(baseline["map50_95_mean"])
        improved_map = float(improved["map50_95_mean"])
        delta = improved_map - baseline_map
        deltas.append(delta)
        conclusion = "tăng" if delta > 0 else "giảm/không tăng"
        lines.append(
            f"| {label} | {runs} | {baseline_map:.4f} | {improved_map:.4f} | {delta:+.4f} | {conclusion} |"
        )
    lines.extend(["", f"Trạng thái: **{'đã xác nhận 3 seed' if minimum_runs >= 3 else 'mới sàng lọc; chưa được kết luận'}**.", ""])
    if all(delta > 0 for delta in deltas):
        lines.append("CSB-Zoom tăng mAP50-95 trên cả hai mức năng lực YOLO11 trong kết quả hiện có.")
    else:
        lines.append("CSB-Zoom chưa tăng nhất quán trên cả hai model; không được tuyên bố cải tiến tổng quát.")
    destination = Path(args.output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
