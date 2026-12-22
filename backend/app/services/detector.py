"""YOLOv8n person detector service (CPU-only, COCO class 0, BGR input)."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

from app.config import Settings
from app.services.interfaces import Box

MODEL_FILENAME = "yolov8n.pt"
PERSON_CLASS_ID = 0
WARMUP_SIZE = 640
ULTRALYTICS_SOURCE = "https://github.com/ultralytics/assets"


def _to_numpy(value: Any) -> np.ndarray:
    """Convert a torch-like tensor with .cpu().numpy() (or array-like) to a numpy array."""
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


class YoloDetector:
    """Detector implementation backed by Ultralytics YOLOv8n on CPU."""

    def __init__(
        self,
        settings: Settings,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._model_factory = model_factory
        self._model: Any = None
        self._lock = threading.Lock()
        self.available: bool = False

    @property
    def model_path(self) -> Path:
        """Canonical weights path inside data/models."""
        return self._settings.models_dir / MODEL_FILENAME

    def load(self) -> None:
        """Load YOLOv8n weights from data/models and execute one 640x640 CPU warm-up."""
        target_path = self.model_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            factory = self._model_factory
            if factory is None:
                from ultralytics import YOLO

                factory = YOLO

            model = factory(str(target_path))
            warmup = np.zeros((WARMUP_SIZE, WARMUP_SIZE, 3), dtype=np.uint8)
            with self._lock:
                model.predict(
                    warmup,
                    conf=self._settings.CONFIDENCE_THRESHOLD,
                    classes=[PERSON_CLASS_ID],
                    verbose=False,
                    device="cpu",
                )
            self._model = model
            self.available = True
            logger.info("YOLOv8n detector loaded from {} (device=cpu)", target_path)
        except Exception as exc:
            self._model = None
            self.available = False
            logger.error(
                "Failed to load YOLOv8n detector from {} (download source: {}): {}",
                target_path,
                ULTRALYTICS_SOURCE,
                exc,
            )
            raise

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        """Detect people (class 0) in a BGR frame and return sorted, clamped Boxes."""
        if not self.available or self._model is None:
            return []

        if (
            not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
        ):
            return []

        height, width = frame_bgr.shape[:2]
        if height <= 0 or width <= 0:
            return []

        threshold = float(self._settings.CONFIDENCE_THRESHOLD)
        try:
            with self._lock:
                results = self._model.predict(
                    frame_bgr,
                    conf=threshold,
                    classes=[PERSON_CLASS_ID],
                    verbose=False,
                    device="cpu",
                )

            boxes: list[Box] = []
            if results:
                for result in results:
                    result_boxes = getattr(result, "boxes", None)
                    if result_boxes is None:
                        continue
                    xyxy = _to_numpy(result_boxes.xyxy)
                    confs = _to_numpy(result_boxes.conf)
                    classes = _to_numpy(result_boxes.cls)

                    for coords, score, cls_id in zip(xyxy, confs, classes, strict=False):
                        if round(float(cls_id)) != PERSON_CLASS_ID:
                            continue
                        conf_val = float(score)
                        if conf_val < threshold:
                            continue
                        x1 = max(0.0, min(float(coords[0]), float(width)))
                        y1 = max(0.0, min(float(coords[1]), float(height)))
                        x2 = max(0.0, min(float(coords[2]), float(width)))
                        y2 = max(0.0, min(float(coords[3]), float(height)))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        boxes.append(Box(x1=x1, y1=y1, x2=x2, y2=y2, conf=conf_val))
        except Exception as exc:  # noqa: BLE001
            logger.warning("YOLOv8n detection inference failed: {}", exc)
            return []

        boxes.sort(key=lambda box: box.conf, reverse=True)
        return boxes
