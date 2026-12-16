"""Safe staged runner for the realtime-oriented YOLO V2 experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from benchmark_yolo import main as benchmark_main
from src.evaluation.fair_benchmark import load_benchmark_config, resolve_path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "yolo_v2_realtime.yaml"
SCREENING_EXPERIMENTS = ("baseline_960", "no_mixup_960", "object_crops_960")
FINAL_CANDIDATE = "object_crops_no_mixup_960"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chay YOLO V2 theo tung giai doan, khong dung test de chon model."
    )
    parser.add_argument(
        "stage",
        choices=("check", "prepare", "screen", "confirm", "test"),
        help=(
            "check: kiem tra; prepare: tao cache; screen: seed 42 tren val; "
            "confirm: 3 seed tren val; test: danh gia test sau khi chot model."
        ),
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--candidate",
        choices=("auto", "no_mixup_960", "object_crops_960", FINAL_CANDIDATE),
        default="auto",
        help="Mac dinh auto: chon ung vien cai tien co mAP50-95 validation cao nhat.",
    )
    parser.add_argument("--data")
    parser.add_argument("--output-dir")
    parser.add_argument("--cache-dir")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _benchmark_args(args: argparse.Namespace, experiments: Sequence[str]) -> list[str]:
    values = [
        "--config",
        str(Path(args.config).expanduser().resolve()),
        "--device",
        str(args.device),
        "--experiments",
        *experiments,
    ]
    if args.smoke_test:
        values.append("--smoke-test")
    if args.force:
        values.append("--force")
    for option in ("data", "output_dir", "cache_dir"):
        value = getattr(args, option)
        if value:
            values.extend([f"--{option.replace('_', '-')}", str(value)])
    return values


def _auto_candidate(args: argparse.Namespace, config: dict) -> str:
    output_dir = resolve_path(args.output_dir or config["output_dir"], PROJECT_ROOT)
    if args.smoke_test:
        output_dir = output_dir / "_smoke"
    summary_path = output_dir / "summary_val.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Chua co {summary_path}. Hay chay stage screen truoc."
        )
    import json

    rows = json.loads(summary_path.read_text(encoding="utf-8"))
    candidates = [row for row in rows if row["experiment"] != "baseline_960"]
    if not candidates:
        raise ValueError("Summary validation chua co ung vien cai tien.")
    # Sau confirm, không để một cấu hình mới chỉ có 1 seed vượt qua ứng viên
    # đã được xác nhận 3 seed chỉ vì phương sai ngẫu nhiên.
    maximum_runs = max(int(row.get("runs", 0)) for row in candidates)
    candidates = [row for row in candidates if int(row.get("runs", 0)) == maximum_runs]
    winner = max(candidates, key=lambda row: float(row["map50_95_mean"]))
    print(
        f"AUTO candidate: {winner['experiment']} "
        f"(val mAP50-95={float(winner['map50_95_mean']):.4f})"
    )
    return str(winner["experiment"])


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    config = load_benchmark_config(config_path, PROJECT_ROOT, data_override=args.data)

    if args.stage == "check":
        print(f"Cau hinh hop le: {config_path}")
        print("Thu tu: prepare -> screen -> confirm -> test")
        print("Test chi duoc chay sau khi da chot candidate bang validation.")
        return 0

    if args.stage == "prepare":
        return benchmark_main(
            _benchmark_args(args, SCREENING_EXPERIMENTS) + ["--prepare-only"]
        )

    if args.stage == "screen":
        return benchmark_main(
            _benchmark_args(args, SCREENING_EXPERIMENTS) + ["--seeds", "42"]
        )

    try:
        candidate = _auto_candidate(args, config) if args.candidate == "auto" else args.candidate
    except (FileNotFoundError, ValueError) as exc:
        print(f"Loi: {exc}", file=sys.stderr)
        return 2

    experiments = ("baseline_960", str(candidate))
    if args.stage == "confirm":
        return benchmark_main(_benchmark_args(args, experiments))

    # Chay test tren dung checkpoint da tao. Khong --force de tranh train lai.
    return benchmark_main(_benchmark_args(args, experiments) + ["--eval-split", "test"])


if __name__ == "__main__":
    raise SystemExit(main())
