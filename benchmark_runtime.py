"""Benchmark end-to-end YOLO latency at deployment image sizes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter
from typing import Sequence

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Do latency/FPS cua .pt hoac TensorRT .engine tai 640/768/960."
    )
    parser.add_argument("model")
    parser.add_argument("source", help="Anh hoac thu muc anh dai dien camera.")
    parser.add_argument("--sizes", nargs="+", type=int, default=[640, 768, 960])
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", default="outputs/metrics/runtime_benchmark.json")
    return parser.parse_args(argv)


def _images(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]
    if source.is_dir():
        return sorted(
            path for path in source.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
        )
    raise FileNotFoundError(f"Khong tim thay anh/thu muc anh: {source}")


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_path = Path(args.model).expanduser().resolve()
    source = Path(args.source).expanduser().resolve()
    if not model_path.is_file():
        print(f"Loi: khong tim thay model: {model_path}", file=sys.stderr)
        return 2
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Loi: chua cai ultralytics.", file=sys.stderr)
        return 2

    paths = _images(source)
    if not paths:
        print("Loi: thu muc khong co anh hop le.", file=sys.stderr)
        return 2
    frames = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in paths]
    if any(frame is None for frame in frames):
        print("Loi: co anh khong doc duoc.", file=sys.stderr)
        return 2

    model = YOLO(str(model_path))
    records: list[dict[str, float | int | str]] = []
    for image_size in args.sizes:
        for index in range(max(0, args.warmup)):
            model.predict(
                frames[index % len(frames)],
                imgsz=image_size,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )
        samples: list[float] = []
        for index in range(args.iterations):
            started = perf_counter()
            model.predict(
                frames[index % len(frames)],
                imgsz=image_size,
                conf=args.conf,
                device=args.device,
                verbose=False,
            )
            samples.append((perf_counter() - started) * 1000.0)
        average = mean(samples)
        records.append(
            {
                "model": str(model_path),
                "imgsz": image_size,
                "iterations": len(samples),
                "latency_mean_ms": average,
                "latency_median_ms": median(samples),
                "latency_p95_ms": _percentile(samples, 95),
                "fps_from_mean": 1000.0 / average if average else 0.0,
            }
        )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records, ensure_ascii=False, indent=2))
    print(f"Da luu: {output}")
    print(f"Da luu: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
