"""Run the paired CSB-Zoom experiment without using test for selection."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from benchmark_yolo import main as benchmark_main
from src.evaluation.fair_benchmark import load_benchmark_config


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "csb_zoom_models.yaml"
EXPERIMENTS = (
    "yolo11n_baseline_960",
    "yolo11n_csb_zoom_960",
    "yolo11s_baseline_960",
    "yolo11s_csb_zoom_960",
)


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CSB-Zoom trên YOLO11n/s.")
    parser.add_argument("stage", choices=("check", "prepare", "screen", "confirm", "test"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", default="0")
    parser.add_argument("--data")
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def benchmark_args(args: argparse.Namespace) -> list[str]:
    values = [
        "--config",
        str(Path(args.config).expanduser().resolve()),
        "--device",
        str(args.device),
        "--experiments",
        *EXPERIMENTS,
    ]
    for option in ("data", "output_dir", "cache_dir"):
        value = getattr(args, option)
        if value:
            values.extend([f"--{option.replace('_', '-')}", str(value)])
    if args.smoke_test:
        values.append("--smoke-test")
    if args.force:
        values.append("--force")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    load_benchmark_config(config_path, PROJECT_ROOT, data_override=args.data)
    if args.stage == "check":
        print(f"Cấu hình hợp lệ: {config_path}")
        print("Thứ tự bắt buộc: prepare -> screen -> confirm -> test")
        print("Bốn run paired: YOLO11n/s × baseline/CSB-Zoom.")
        return 0
    values = benchmark_args(args)
    if args.stage == "prepare":
        return benchmark_main(values + ["--prepare-only"])
    if args.stage == "screen":
        return benchmark_main(values + ["--seeds", "42"])
    if args.stage == "confirm":
        return benchmark_main(values)
    return benchmark_main(values + ["--eval-split", "test"])


if __name__ == "__main__":
    raise SystemExit(main())
