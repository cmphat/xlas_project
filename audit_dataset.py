"""Command-line YOLO dataset audit for Minh's M-2.1 deliverable."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from src.data.audit import audit_yolo_dataset


PROJECT_ROOT = Path(__file__).resolve().parent


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit dataset YOLO trước khi train.")
    parser.add_argument(
        "data_yaml",
        nargs="?",
        default=str(PROJECT_ROOT / "dataset" / "prepared" / "data.yaml"),
        help="Đường dẫn data.yaml.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "metrics" / "dataset_audit.json"),
        help="File JSON báo cáo.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    try:
        report = audit_yolo_dataset(args.data_yaml)
        destination = Path(args.output).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Dataset valid: {report['valid']}")
        print(f"Báo cáo: {destination}")
        return 0 if report["valid"] else 1
    except (FileNotFoundError, OSError, TypeError, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
