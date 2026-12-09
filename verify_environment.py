"""Verify the training environment before spending GPU time."""

from __future__ import annotations

import sys


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    try:
        import cv2
        import torch
        import ultralytics
    except ImportError as exc:
        print(f"Thiếu thư viện: {exc}")
        return 2
    print(f"Python: {sys.version.split()[0]}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("Cài lại PyTorch CUDA từ pytorch.org trước khi train.")
        return 1
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        print(f"GPU {index}: {props.name}; VRAM={props.total_memory / 1024**3:.1f} GiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

