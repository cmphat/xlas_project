"""Create a non-destructive, boundary-safe VNTS training copy."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import yaml


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "data" / "archive" / "archive"
DATASET = PROJECT / "dataset"
OUTPUT = DATASET / "prepared"


def clamp_box(xc: float, yc: float, width: float, height: float) -> tuple[float, float, float, float]:
    margin = 1e-6
    x1 = max(margin, xc - width / 2)
    y1 = max(margin, yc - height / 2)
    x2 = min(1.0 - margin, xc + width / 2)
    y2 = min(1.0 - margin, yc + height / 2)
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=OUTPUT / "splits",
        help="Directory containing train.txt, val.txt, and test.txt manifests.",
    )
    args = parser.parse_args()
    manifests = {
        split: (args.split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        for split in ("train", "val", "test")
    }
    image_output = OUTPUT / "images"
    label_output = OUTPUT / "labels"
    split_output = OUTPUT / "splits"
    for directory in (image_output, label_output, split_output):
        directory.mkdir(parents=True, exist_ok=True)

    fixed = 0
    for image_path in sorted((ROOT / "images").glob("*.jpg")):
        destination = image_output / image_path.name
        if not destination.exists():
            try:
                os.link(image_path, destination)
            except OSError:
                shutil.copy2(image_path, destination)

        source_label = ROOT / "labels" / f"{image_path.stem}.txt"
        cleaned_lines: list[str] = []
        for line in source_label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            class_id, *values = line.split()
            xc, yc, width, height = map(float, values)
            corrected = clamp_box(xc, yc, width, height)
            if any(abs(before - after) > 1e-9 for before, after in zip((xc, yc, width, height), corrected, strict=True)):
                fixed += 1
            cleaned_lines.append(class_id + " " + " ".join(f"{value:.8f}" for value in corrected))
        (label_output / f"{image_path.stem}.txt").write_text(
            "\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""), encoding="utf-8"
        )

    for split, entries in manifests.items():
        names = [Path(line.strip()).name for line in entries if line.strip()]
        (split_output / f"{split}.txt").write_text(
            "\n".join(f"./../images/{name}" for name in names) + "\n", encoding="utf-8"
        )

    names = (ROOT / "classes_vie.txt").read_text(encoding="utf-8-sig").splitlines()
    (OUTPUT / "data.yaml").write_text(
        yaml.safe_dump(
            {"train": "splits/train.txt", "val": "splits/val.txt", "test": "splits/test.txt", "nc": len(names), "names": names},
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    report = {"images": len(list(image_output.glob("*.jpg"))), "boxes_clamped": fixed, "original_preserved": True}
    (OUTPUT / "sanitization_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
