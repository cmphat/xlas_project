"""Generate P-1.4 ablation images and a reproducibility record locally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import cv2

from src.models.yolo import load_yaml
from src.preprocessing.adaptive import create_ablation_variants


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Xuất ảnh đối chứng cho cải tiến P-1.4."
    )
    parser.add_argument("input", help="Đường dẫn ảnh đầu vào.")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "outputs" / "figures" / "ablation"),
        help="Thư mục chứa các ảnh đối chứng và metadata JSON.",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="Cấu hình dự án.",
    )
    return parser.parse_args(argv)


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    configure_console_encoding()
    args = parse_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Lỗi: Không đọc được ảnh: {input_path}", file=sys.stderr)
        return 2

    config = load_yaml(args.config)
    adaptive_config = config.get("improvement", {}).get("adaptive_enhancement", {})
    variants, decision = create_ablation_variants(image, adaptive_config)

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    for variant_name, variant_image in variants.items():
        output_path = output_dir / f"{stem}__{variant_name}.png"
        if not cv2.imwrite(str(output_path), variant_image):
            print(f"Lỗi: Không ghi được ảnh: {output_path}", file=sys.stderr)
            return 2

    metadata = {
        "input": str(input_path),
        "decision": decision.to_dict(),
        "variants": list(variants),
    }
    metadata_path = output_dir / f"{stem}__metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Đã xuất đối chứng P-1.4: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

