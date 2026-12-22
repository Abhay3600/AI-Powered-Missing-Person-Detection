"""Manual dev check comparing two face images with the real InsightFace engine.

First run downloads the InsightFace buffalo_l model (~300 MB) into data/models/insightface.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import ensure_data_dirs, get_settings
from app.services.factories import build_face_engine


def parse_args() -> argparse.Namespace:
    """Parse paths for the two images to compare."""
    parser = argparse.ArgumentParser(
        description=(
            "Embed two images with InsightFace buffalo_l and print their cosine similarity. "
            "Note: the first run downloads the buffalo_l model (~300 MB) into "
            "data/models/insightface."
        )
    )
    parser.add_argument("image_a", type=Path, help="Path to the first image")
    parser.add_argument("image_b", type=Path, help="Path to the second image")
    return parser.parse_args()


def _report_image(label: str, path: Path, engine: object) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"{label} ({path}): could not decode image")
        return None
    vec = engine.embed(img)  # type: ignore[attr-defined]
    if vec is None:
        print(f"{label} ({path}): face found = False")
        return None
    norm = float(np.linalg.norm(vec))
    print(f"{label} ({path}): face found = True, shape = {vec.shape}, norm = {norm:.6f}")
    return vec


def main() -> None:
    """Load the real InsightFace engine, embed both images, and compare similarity."""
    args = parse_args()
    settings = get_settings()
    ensure_data_dirs(settings)

    engine = build_face_engine(settings)
    engine.load()

    vec_a = _report_image("Image A", args.image_a, engine)
    vec_b = _report_image("Image B", args.image_b, engine)
    if vec_a is None or vec_b is None:
        print("Cannot compute similarity: at least one image had no usable face.")
        sys.exit(1)

    similarity = float(np.dot(vec_a, vec_b))
    threshold = settings.FACE_SIMILARITY_THRESHOLD
    is_match = similarity >= threshold
    print(f"Cosine similarity: {similarity:.4f}")
    print(f"FACE_SIMILARITY_THRESHOLD: {threshold:.4f}")
    print(f"Match: {is_match}")


if __name__ == "__main__":
    main()
