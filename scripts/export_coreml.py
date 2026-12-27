"""Export an Ultralytics YOLOv8n/YOLO26n PyTorch model (.pt) to CoreML (.mlpackage)
and place it in ios/Models/GolfBallDetector.mlpackage for automatic Xcode bundling.

Usage:
  python scripts/export_coreml.py --weights path/to/best.pt
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights to CoreML .mlpackage for iOS.")
    parser.add_argument("--weights", required=True, help="Path to trained Ultralytics .pt weights (e.g. yolov8n best.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size (default: 640)")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    exported = Path(model.export(format="coreml", nms=True, half=True, imgsz=args.imgsz))

    dest_dir = Path(__file__).resolve().parents[1] / "ios" / "Models"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "GolfBallDetector.mlpackage"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(exported, dest)
    print(f"Bundled CoreML package at: {dest}")


if __name__ == "__main__":
    main()
