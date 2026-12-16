"""Run a fair, restartable YOLO benchmark and aggregate mean ± std across seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any, Sequence

import yaml

from src.evaluation.fair_benchmark import (
    dataset_fingerprint,
    enabled_experiments,
    extract_ultralytics_metrics,
    load_benchmark_config,
    prepare_variant_dataset,
    prepare_train_augmentation_dataset,
    resolve_path,
    split_image_count,
    summarize_results,
    write_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark YOLO công bằng và tái lập.")
    parser.add_argument("--config", default="configs/benchmark_fair.yaml")
    parser.add_argument("--experiments", nargs="*", help="Tên experiment cần chạy.")
    parser.add_argument("--seeds", nargs="*", type=int, help="Ghi đè seed trong YAML.")
    parser.add_argument("--device", help="Ví dụ 0, cpu.")
    parser.add_argument("--data", help="Ghi đè đường dẫn data.yaml.")
    parser.add_argument("--output-dir", help="Ghi đè thư mục lưu kết quả.")
    parser.add_argument("--cache-dir", help="Ghi đè cache dataset.")
    parser.add_argument("--eval-split", choices=("val", "test"), help="Ghi đè split đánh giá.")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="1 epoch để kiểm tra.")
    parser.add_argument("--force", action="store_true", help="Chạy lại dù đã có metrics.json.")
    return parser.parse_args(argv)


def _json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _collect_records(output_dir: Path, split: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in output_dir.glob(f"*/seed_*/metrics_{split}.json"):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def _summarize(output_dir: Path, split: str) -> None:
    records = _collect_records(output_dir, split)
    summary = summarize_results(records)
    _json_dump(summary, output_dir / f"summary_{split}.json")
    write_csv(records, output_dir / f"runs_{split}.csv")
    write_csv(summary, output_dir / f"summary_{split}.csv")
    print(f"Đã tổng hợp {len(records)} lần chạy: {output_dir / f'summary_{split}.csv'}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_benchmark_config(args.config, PROJECT_ROOT, data_override=args.data)
    output_dir = resolve_path(args.output_dir or config["output_dir"], PROJECT_ROOT)
    if args.smoke_test:
        output_dir = output_dir / "_smoke"
    eval_split = args.eval_split or str(config["evaluation"].get("split", "val"))
    if args.summarize_only:
        _summarize(output_dir, eval_split)
        return 0

    source_data = resolve_path(args.data or config["data"], PROJECT_ROOT)
    cache_dir = resolve_path(args.cache_dir or config["cache_dir"], PROJECT_ROOT)
    experiments = enabled_experiments(config, args.experiments)
    seeds = args.seeds if args.seeds else [int(seed) for seed in config["seeds"]]
    plan = [
        {
            "experiment": item["name"],
            "preprocessing": item.get("preprocessing", "baseline"),
            "train_augmentation": item.get("train_augmentation", "none"),
            "seed": seed,
            "eval_split": eval_split,
        }
        for item in experiments
        for seed in seeds
    ]
    print(yaml.safe_dump({"runs": plan}, allow_unicode=True, sort_keys=False))
    if args.dry_run:
        return 0

    source_fingerprint = dataset_fingerprint(source_data)
    prepared: dict[str, Path] = {}
    for experiment in experiments:
        variant = str(experiment.get("preprocessing", "baseline"))
        if variant not in prepared:
            prepared[variant] = prepare_variant_dataset(
                source_data,
                cache_dir,
                variant,
                config.get("preprocessing"),
                source_fingerprint=source_fingerprint,
            )
            print(f"Dataset {variant}: {prepared[variant]}")
    experiment_data: dict[str, Path] = {}
    augmentation_root = cache_dir / "train_augmentation"
    for experiment in experiments:
        name = str(experiment["name"])
        variant = str(experiment.get("preprocessing", "baseline"))
        policy = str(experiment.get("train_augmentation", "none"))
        if policy == "none":
            experiment_data[name] = prepared[variant]
        else:
            destination = augmentation_root / variant
            experiment_data[name] = prepare_train_augmentation_dataset(
                prepared[variant],
                destination,
                policy,
                config.get("train_augmentation", {}).get(policy, {}),
            )
            print(f"Train augmentation {name}: {experiment_data[name]}")
    if args.prepare_only:
        return 0

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        print("Thiếu torch/ultralytics; hãy cài requirements.txt.", file=sys.stderr)
        return 2

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "device": args.device,
        "config": config["_config_path"],
        "dataset_fingerprint": source_fingerprint,
    }
    _json_dump(environment, output_dir / "environment.json")

    for experiment in experiments:
        name = str(experiment["name"])
        variant = str(experiment.get("preprocessing", "baseline"))
        train_augmentation = str(experiment.get("train_augmentation", "none"))
        for seed in seeds:
            run_root = output_dir / name / f"seed_{seed}"
            metrics_path = run_root / f"metrics_{eval_split}.json"
            if metrics_path.exists() and not args.force:
                print(f"Bỏ qua run đã hoàn tất: {name}, seed={seed}")
                continue

            train_args = dict(config["fixed"])
            train_args.update(experiment.get("train", {}))
            train_args.update(
                {
                    "data": str(experiment_data[name]),
                    "seed": seed,
                    "project": str(run_root),
                    "name": "train",
                    "exist_ok": True,
                    "epochs": 1 if args.smoke_test else int(train_args["epochs"]),
                }
            )
            if args.device:
                train_args["device"] = args.device
            best = run_root / "train" / "weights" / "best.pt"
            manifest_path = run_root / "manifest.json"
            complete_path = run_root / "training_complete.json"
            manifest = {
                "experiment": experiment,
                "seed": seed,
                "model": str(experiment.get("model", config["model"])),
                "dataset_fingerprint": environment["dataset_fingerprint"],
                "train_augmentation": train_augmentation,
                "train": train_args,
            }
            if not complete_path.is_file() or args.force:
                _json_dump(manifest, manifest_path)
                print(f"TRAIN FRESH {name}, seed={seed}")
                model = YOLO(str(experiment.get("model", config["model"])))
                training_started = perf_counter()
                model.train(**train_args)
                session_seconds = perf_counter() - training_started
                manifest["training_seconds"] = session_seconds
                manifest["training_source"] = "fresh_from_pretrained_model"
                _json_dump(manifest, manifest_path)
                if not best.is_file():
                    raise FileNotFoundError(f"Train đã kết thúc nhưng thiếu checkpoint: {best}")
                _json_dump(
                    {"status": "complete", "source": "trained", "checkpoint": str(best)},
                    complete_path,
                )
            else:
                print(f"Dùng run đã hoàn tất: {best}")
                if manifest_path.is_file():
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not best.is_file():
                raise FileNotFoundError(f"Không tìm thấy checkpoint: {best}")

            eval_args = dict(config["evaluation"])
            eval_args.update(experiment.get("evaluation", {}))
            eval_args["split"] = eval_split
            eval_args.update(
                {
                    "data": str(experiment_data[name]),
                    "imgsz": int(train_args["imgsz"]),
                    "project": str(run_root),
                    "name": "test",
                    "exist_ok": True,
                }
            )
            if args.device:
                eval_args["device"] = args.device
            print(f"TEST  {name}, seed={seed}")
            results = YOLO(str(best)).val(**eval_args)
            metrics = {
                "experiment": name,
                "model": str(experiment.get("model", config["model"])),
                "baseline_experiment": str(
                    experiment.get("baseline_experiment", "baseline_960")
                ),
                "preprocessing": variant,
                "train_augmentation": train_augmentation,
                "seed": seed,
                "checkpoint": str(best),
                "split": eval_split,
                "train_images": split_image_count(experiment_data[name], "train"),
                "training_seconds": manifest.get("training_seconds"),
                **extract_ultralytics_metrics(results),
            }
            _json_dump(metrics, metrics_path)
            _summarize(output_dir, eval_split)

    _summarize(output_dir, eval_split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
