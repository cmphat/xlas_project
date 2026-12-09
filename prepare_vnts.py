"""Create deterministic group-aware 70/15/15 YOLO splits for the VNTS dataset."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import yaml


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / "data" / "archive" / "archive"
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
GROUP_SIZE = 5


def labels_for(image: Path) -> Counter[int]:
    label_path = ROOT / "labels" / f"{image.stem}.txt"
    counts: Counter[int] = Counter()
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            counts[int(line.split()[0])] += 1
    return counts


def main() -> int:
    images = sorted((ROOT / "images").glob("*.jpg"))
    groups: dict[int, list[Path]] = defaultdict(list)
    image_labels: dict[Path, Counter[int]] = {}
    global_counts: Counter[int] = Counter()
    for image in images:
        image_labels[image] = labels_for(image)
        global_counts.update(image_labels[image])
        groups[int(image.stem) // GROUP_SIZE].append(image)

    rng = random.Random(SEED)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(
        key=lambda item: (
            max(
                (1.0 / global_counts[class_id] for image in item[1] for class_id in image_labels[image]),
                default=0.0,
            ),
            len(item[1]),
        ),
        reverse=True,
    )

    target_images = {name: len(images) * ratio for name, ratio in RATIOS.items()}
    target_classes = {
        name: {class_id: count * ratio for class_id, count in global_counts.items()}
        for name, ratio in RATIOS.items()
    }
    assigned: dict[str, list[Path]] = {name: [] for name in RATIOS}
    assigned_classes: dict[str, Counter[int]] = {name: Counter() for name in RATIOS}

    mandatory_train_classes = {
        class_id for class_id, count in global_counts.items() if count <= GROUP_SIZE
    }
    remaining_groups: list[tuple[int, list[Path]]] = []
    for group_id, group_images in group_items:
        group_counts: Counter[int] = Counter()
        for image in group_images:
            group_counts.update(image_labels[image])
        if mandatory_train_classes.intersection(group_counts):
            assigned["train"].extend(group_images)
            assigned_classes["train"].update(group_counts)
        else:
            remaining_groups.append((group_id, group_images))

    for _, group_images in remaining_groups:
        group_counts: Counter[int] = Counter()
        for image in group_images:
            group_counts.update(image_labels[image])
        choices: list[tuple[float, str]] = []
        for split in RATIOS:
            new_size = len(assigned[split]) + len(group_images)
            fill_cost = new_size / target_images[split]
            class_need = 0.0
            for class_id, addition in group_counts.items():
                target = target_classes[split][class_id]
                deficit = max(0.0, target - assigned_classes[split][class_id])
                class_need += min(float(addition), deficit) / (target + 1.0)
            overflow = max(0.0, new_size - target_images[split] - GROUP_SIZE)
            choices.append((fill_cost - 0.15 * class_need + 100.0 * overflow, split))
        _, chosen = min(choices)
        assigned[chosen].extend(group_images)
        assigned_classes[chosen].update(group_counts)

    split_dir = PROJECT / "dataset" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split, split_images in assigned.items():
        split_images.sort()
        (split_dir / f"{split}.txt").write_text(
            "\n".join(f"./../../data/archive/archive/images/{image.name}" for image in split_images) + "\n",
            encoding="utf-8",
        )

    names = (ROOT / "classes_vie.txt").read_text(encoding="utf-8-sig").splitlines()
    data_yaml = {
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "test": "splits/test.txt",
        "nc": len(names),
        "names": names,
    }
    (split_dir.parent / "vnts_raw.yaml").write_text(
        yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    summary = {
        "seed": SEED,
        "group_size": GROUP_SIZE,
        "splits": {name: len(values) for name, values in assigned.items()},
        "class_presence": {
            name: sum(assigned_classes[name][class_id] > 0 for class_id in range(len(names)))
            for name in RATIOS
        },
    }
    (split_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
