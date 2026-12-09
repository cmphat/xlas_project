"""Sequence-aware Group-Stratified 70/15/15 splitter for Vietnamese Traffic Signs.

Prevents frame-to-frame video data leakage: consecutive dashcam frames sharing
resolution and overlapping traffic-sign classes are grouped into indivisible
video segments before greedy multi-label stratified assignment (70/15/15).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image


def build_video_segments(dataset: Path, max_segment_len: int = 8) -> list[dict]:
    segments: list[dict] = []
    cur_files: list[str] = []
    cur_classes: Counter[int] = Counter()
    prev_size: tuple[int, int] | None = None
    prev_set: set[int] = set()
    prev_num: int | None = None

    for image_path in sorted((dataset / "images").glob("*.jpg")):
        label_path = dataset / "labels" / f"{image_path.stem}.txt"
        if not label_path.exists():
            continue
        lines = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        valid = [int(parts[0]) for parts in lines if len(parts) == 5]
        if not valid:
            continue

        with Image.open(image_path) as img:
            size = img.size

        stem_num = int(image_path.stem) if image_path.stem.isdigit() else None
        cls_set = set(valid)

        if cur_files:
            consecutive = stem_num is not None and prev_num is not None and (stem_num - prev_num) == 1
            same_size = size == prev_size
            overlap = bool(cls_set & prev_set)
            if not (consecutive and same_size and overlap and len(cur_files) < max_segment_len):
                segments.append({"files": cur_files, "class_counts": dict(cur_classes)})
                cur_files = []
                cur_classes = Counter()

        cur_files.append(image_path.name)
        cur_classes.update(valid)
        prev_size = size
        prev_set = cls_set
        prev_num = stem_num

    if cur_files:
        segments.append({"files": cur_files, "class_counts": dict(cur_classes)})
    return segments


def assign_segments_stratified(
    segments: list[dict],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> tuple[dict[str, list[str]], dict]:
    rng = random.Random(seed)
    total_frames = sum(len(seg["files"]) for seg in segments)
    total_class_counts: Counter[int] = Counter()
    for seg in segments:
        total_class_counts.update(seg["class_counts"])

    split_names = ["train", "val", "test"]
    target_frames = {name: total_frames * r for name, r in zip(split_names, ratios)}
    target_class = {
        name: {cid: cnt * r for cid, cnt in total_class_counts.items()}
        for name, r in zip(split_names, ratios)
    }

    # Order segments by their rarest class first so scarce classes distribute cleanly
    indexed = list(enumerate(segments))
    rng.shuffle(indexed)
    indexed.sort(key=lambda item: min(total_class_counts[cid] for cid in item[1]["class_counts"]))

    split_files: dict[str, list[str]] = {name: [] for name in split_names}
    split_class_counts: dict[str, Counter[int]] = {name: Counter() for name in split_names}
    split_segments: dict[str, list[int]] = {name: [] for name in split_names}

    for seg_idx, seg in indexed:
        rarest_cid = min(seg["class_counts"], key=lambda cid: total_class_counts[cid])
        # Ensure train always gets at least one segment of ultra-rare classes first
        if split_class_counts["train"][rarest_cid] == 0:
            chosen = "train"
        else:
            best_score = float("inf")
            chosen = "train"
            for name in split_names:
                frame_fill = len(split_files[name]) / max(1.0, target_frames[name])
                class_fills = [
                    split_class_counts[name][cid] / max(0.5, target_class[name][cid])
                    for cid in seg["class_counts"]
                ]
                score = 0.72 * (sum(class_fills) / len(class_fills)) + 0.28 * frame_fill
                if score < best_score:
                    best_score = score
                    chosen = name

        split_files[chosen].extend(seg["files"])
        split_class_counts[chosen].update(seg["class_counts"])
        split_segments[chosen].append(seg_idx)

    for name in split_names:
        split_files[name].sort()

    seg_sets = [set(split_segments[name]) for name in split_names]
    overlap_segments = len((seg_sets[0] & seg_sets[1]) | (seg_sets[0] & seg_sets[2]) | (seg_sets[1] & seg_sets[2]))

    report = {
        "total_labeled_images": total_frames,
        "total_video_segments": len(segments),
        "segment_overlap_across_splits": overlap_segments,
        "image_overlap_across_splits": len(
            (set(split_files["train"]) & set(split_files["val"]))
            | (set(split_files["train"]) & set(split_files["test"]))
            | (set(split_files["val"]) & set(split_files["test"]))
        ),
        "splits": {
            name: {
                "images": len(split_files[name]),
                "ratio": round(len(split_files[name]) / max(1, total_frames), 4),
                "segments": len(split_segments[name]),
                "objects": int(sum(split_class_counts[name].values())),
                "classes_present": len([c for c, v in split_class_counts[name].items() if v > 0]),
            }
            for name in split_names
        },
    }
    return split_files, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/archive/archive")
    parser.add_argument("--output-dir", default="outputs/metrics/split_70_15_15")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = Path(args.dataset_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    segments = build_video_segments(dataset)
    split_files, report = assign_segments_stratified(segments, seed=args.seed)

    for name, values in split_files.items():
        (output / f"{name}_files.txt").write_text("\n".join(values) + "\n", encoding="utf-8")
    (output / "split_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
