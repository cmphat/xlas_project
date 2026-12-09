"""Create a P-2.2 metrics report from an Ultralytics results.csv file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.evaluation.detection_metrics import build_detection_report, export_comparison_table


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tổng hợp metrics YOLO và latency cho tiêu chí P-2.2."
    )
    parser.add_argument("results_csv", help="File results.csv do YOLO tạo.")
    parser.add_argument("--name", default="yolo_baseline", help="Tên thí nghiệm.")
    parser.add_argument(
        "--latency-json",
        help="JSON là list latency (ms), hoặc object có khóa latency_ms.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "metrics"),
        help="Thư mục báo cáo đầu ra.",
    )
    return parser.parse_args(argv)


def _read_latency(path: str | None) -> list[float] | None:
    if path is None:
        return None
    source = Path(path).expanduser().resolve()
    content = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(content, dict):
        content = content.get("latency_ms")
    if not isinstance(content, list):
        raise ValueError("latency JSON phải là list hoặc có khóa latency_ms.")
    return [float(value) for value in content]


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    try:
        latency = _read_latency(args.latency_json)
        report = build_detection_report(args.name, args.results_csv, latency)
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{args.name}.json"
        csv_path = output_dir / f"{args.name}.csv"
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        export_comparison_table([report], csv_path)
        print(f"Đã xuất báo cáo P-2.2: {json_path}")
        print(f"Đã xuất bảng so sánh: {csv_path}")
        return 0
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

