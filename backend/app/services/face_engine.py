"""InsightFace buffalo_l face embedding service (CPU-only, BGR input)."""

import math
import threading
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from loguru import logger

from app.config import Settings

EMBEDDING_DIM = 512
MIN_CROP_SIDE = 50
UPSCALE_TARGET_SIDE = 112


class InsightFaceEngine:
    """FaceEngine implementation backed by InsightFace buffalo_l on CPU."""

    def __init__(
        self,
        settings: Settings,
        analysis_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._settings = settings
        self._analysis_factory = analysis_factory
        self._app: Any = None
        self._lock = threading.Lock()
        self.available: bool = False

    def load(self) -> None:
        """Load InsightFace buffalo_l on CPUExecutionProvider; re-raise on failure."""
        model_root = self._settings.models_dir / "insightface"
        model_root.mkdir(parents=True, exist_ok=True)
        try:
            factory = self._analysis_factory
            if factory is None:
                from insightface.app import FaceAnalysis

                factory = FaceAnalysis

            analysis = factory(
                name="buffalo_l",
                providers=["CPUExecutionProvider"],
                root=str(model_root),
            )
            analysis.prepare(ctx_id=-1, det_size=(640, 640))
            self._app = analysis
            self.available = True
            logger.info(
                "InsightFace buffalo_l loaded (CPUExecutionProvider, det_size=(640, 640))"
            )
        except Exception as exc:
            self._app = None
            self.available = False
            logger.error("Failed to load InsightFace engine: {}", exc)
            raise

    def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Return an L2-normalized float32[512] embedding for the top-scoring face, or None."""
        if not self.available or self._app is None:
            return None

        if (
            not isinstance(image_bgr, np.ndarray)
            or image_bgr.size == 0
            or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3
            or image_bgr.dtype != np.uint8
        ):
            return None

        height, width = image_bgr.shape[:2]
        min_side = min(height, width)
        if min_side <= 0:
            return None

        if min_side < MIN_CROP_SIDE:
            scale = UPSCALE_TARGET_SIDE / float(min_side)
            new_w = max(UPSCALE_TARGET_SIDE, math.ceil(width * scale))
            new_h = max(UPSCALE_TARGET_SIDE, math.ceil(height * scale))
            work_img = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        else:
            work_img = image_bgr

        try:
            with self._lock:
                faces = self._app.get(work_img)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Face embedding inference failed: {}", exc)
            return None

        if not faces:
            return None

        best_face = max(faces, key=lambda face: float(getattr(face, "det_score", 0.0) or 0.0))
        raw = getattr(best_face, "normed_embedding", None)
        if raw is None:
            raw = getattr(best_face, "embedding", None)
        if raw is None:
            return None

        try:
            vec = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError):
            return None

        if vec.shape != (EMBEDDING_DIM,) or not np.all(np.isfinite(vec)):
            return None

        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm < 1e-6:
            return None

        return (vec / norm).astype(np.float32, copy=False)
