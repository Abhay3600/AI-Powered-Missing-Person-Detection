"""Manual dev check running YOLOv8n person detection on a single image.

First run downloads the yolov8n.pt weights into data/models/yolov8n.pt.
"""

import argparse
import sys
from pathlib import Path

import cv2

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ensure_data_dirs, get_settings
from app.services.factories import build_detector


def parse_args() -> argparse.Namespace:
    """Parse path to input image."""
    parser = argparse.ArgumentParser(
        description=(
            "Detect people in an image with YOLOv8n and save an annotated copy. "
            "Note: the first run downloads yolov8n.pt weights into data/models/yolov8n.pt."
        )
    )
    parser.add_argument("image", type=Path, help="Path to the input image")
    return parser.parse_args()


def main() -> None:
    """Load the real YOLOv8n detector, run inference, print boxes, and write annotated output."""
    args = parse_args()
    settings = get_settings()
    ensure_data_dirs(settings)

    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        print(f"Could not decode image: {args.image}")
        sys.exit(1)

    detector = build_detector(settings)
    detector.load()

    boxes = detector.detect(img)
    print(f"Detected {len(boxes)} person(s):")
    annotated = img.copy()
    for idx, box in enumerate(boxes, start=1):
        print(
            f"  #{idx}: ({box.x1:.1f}, {box.y1:.1f}, {box.x2:.1f}, {box.y2:.1f}) "
            f"conf={box.conf:.4f}"
        )
        pt1 = (round(box.x1), round(box.y1))
        pt2 = (round(box.x2), round(box.y2))
        cv2.rectangle(annotated, pt1, pt2, (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"person {box.conf:.2f}",
            (pt1[0], max(15, pt1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    out_path = args.image.with_name(f"{args.image.stem}_detected.jpg")
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved annotated image to: {out_path}")


if __name__ == "__main__":
    main()
