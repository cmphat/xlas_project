"""Train and checkpoint the calibrated Multi-Scale HOG + Concentric HSV/LAB + SVM model."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.classical import ClassicalTrafficSignClassifier
import numpy as np
from PIL import Image
import yaml


def read_crops(
    dataset: Path,
    filenames: list[str],
    context_pad: float = 0.06,
    max_crops: int | None = None,
) -> tuple[list[np.ndarray], list[int], list[dict]]:
    """Extract traffic-sign crops from YOLO ground-truth boxes with slight border context."""
    images: list[np.ndarray] = []
    labels: list[int] = []
    meta: list[dict] = []

    for filename in filenames:
        image_path = dataset / "images" / filename
        label_path = dataset / "labels" / f"{Path(filename).stem}.txt"
        if not image_path.exists() or not label_path.exists():
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        height, width = image.shape[:2]

        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id, xc, yc, bw, bh = map(float, parts)
            w_px = bw * width
            h_px = bh * height
            pad_x = w_px * context_pad
            pad_y = h_px * context_pad
            x1 = max(0, int(round((xc - bw / 2.0) * width - pad_x)))
            y1 = max(0, int(round((yc - bh / 2.0) * height - pad_y)))
            x2 = min(width, int(round((xc + bw / 2.0) * width + pad_x)))
            y2 = min(height, int(round((yc + bh / 2.0) * height + pad_y)))
            if x2 - x1 >= 6 and y2 - y1 >= 6:
                images.append(image[y1:y2, x1:x2])
                labels.append(int(class_id))
                meta.append(
                    {
                        "file": filename,
                        "bbox": [x1, y1, x2, y2],
                        "width_px": int(round(w_px)),
                        "height_px": int(round(h_px)),
                    }
                )
            if max_crops and len(images) >= max_crops:
                return images, labels, meta
    return images, labels, meta


def load_metadata(dataset: Path, config_path: Path) -> tuple[dict, list[str], list[str]]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    class_names = list(cfg.get("class_names") or [])
    class_codes = list(cfg.get("class_codes") or [])
    if not class_names and (dataset / "classes_vie.txt").exists():
        class_names = [x.strip() for x in (dataset / "classes_vie.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not class_codes and (dataset / "classes.txt").exists():
        class_codes = [x.strip() for x in (dataset / "classes.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    return cfg, class_names, class_codes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/archive/archive")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split-file", default="outputs/metrics/split_70_15_15/train_files.txt")
    parser.add_argument("--output", default="outputs/checkpoints/classical_svm.pkl")
    parser.add_argument("--max-crops", type=int, default=None)
    args = parser.parse_args()

    dataset = Path(args.dataset_dir)
    cfg, class_names, class_codes = load_metadata(dataset, Path(args.config))
    filenames = Path(args.split_file).read_text(encoding="utf-8").split()

    t0 = time.perf_counter()
    images, labels, _ = read_crops(dataset, filenames, max_crops=args.max_crops)
    if len(set(labels)) < 2:
        raise ValueError("training data must contain at least two classes")

    classifier = ClassicalTrafficSignClassifier(
        config=cfg,
        class_names=class_names,
        class_codes=class_codes,
    )
    classifier.train(images, labels)
    elapsed_s = time.perf_counter() - t0

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(classifier, handle)

    info = {
        "train_crops": len(images),
        "classes_trained": len(set(labels)),
        "total_catalog_classes": len(class_names),
        "train_seconds": round(elapsed_s, 2),
        "checkpoint": str(output),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
