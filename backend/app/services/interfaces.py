"""Protocol contracts for detector and face-embedding services."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class Box:
    """Person detection bounding box in source-frame pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float


class Detector(Protocol):
    """Contract implemented by person detectors (YOLO in Step 5, stubs in tests)."""

    available: bool

    def load(self) -> None:
        """Load model weights; raise an exception on failure."""
        ...

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        """Detect people in a BGR frame and return bounding boxes."""
        ...


class FaceEngine(Protocol):
    """Contract implemented by face embedding engines (InsightFace in Step 9, stubs in tests)."""

    available: bool

    def load(self) -> None:
        """Load model weights; raise an exception on failure."""
        ...

    def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Return an L2-normalized float32[512] embedding for the best face, or None."""
        ...
