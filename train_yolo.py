"""Local entry point for P's YOLO baseline training workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.models.yolo import (
    DatasetConfigError,
    build_training_arguments,
    load_yaml,
    train_yolo,
    validate_dataset_yaml,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_console_encoding() -> None:
    """Use UTF-8 for Vietnamese CLI messages on Windows consoles."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dataset và huấn luyện YOLO baseline cho XLAS."
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="Đường dẫn tới cấu hình dự án.",
    )
    parser.add_argument("--data", help="Ghi đè đường dẫn data.yaml.")
    parser.add_argument("--device", help="Thiết bị: cpu, 0, 0,1, ...")
    parser.add_argument("--name", help="Tên thư mục kết quả của lần chạy.")
    parser.add_argument(
        "--project",
        help="Ghi đè thư mục lưu kết quả (hữu ích khi lưu checkpoint lên Google Drive).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Chỉ kiểm tra cấu hình/dataset, không huấn luyện.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Chạy đúng 3 epoch để kiểm tra toàn bộ pipeline.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    try:
        config = load_yaml(args.config)
        training_args = build_training_arguments(
            project_config=config,
            project_root=PROJECT_ROOT,
            data_yaml=args.data,
            smoke_test=args.smoke_test,
            device=args.device,
            run_name=args.name,
        )
        if args.project:
            training_args["project"] = str(Path(args.project).expanduser().resolve())

        dataset = validate_dataset_yaml(training_args["data"])
        class_count = len(dataset["names"])
        print(f"Dataset hợp lệ: {training_args['data']}")
        print(f"Số lớp: {class_count}")
        print(f"Chế độ: {'smoke test' if args.smoke_test else 'full training'}")

        if args.check_only:
            print("Kiểm tra hoàn tất; chưa khởi động huấn luyện.")
            return 0

        model_name = str(config["training"]["yolo"]["model"])
        train_yolo(model_name, training_args)
        return 0
    except (DatasetConfigError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

