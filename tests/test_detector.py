"""Unit and integration tests for YoloDetector using a fake Ultralytics model."""

import concurrent.futures
import os
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.config import Settings
from app.main import create_app
from app.services.detector import YoloDetector
from app.services.factories import build_detector
from app.services.interfaces import Box
from httpx import ASGITransport, AsyncClient
from loguru import logger

from tests.stubs import StubFaceEngine


class _FakeTensor:
    def __init__(self, data: Any) -> None:
        self._arr = np.asarray(data, dtype=np.float32)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


@dataclass
class _FakeBoxes:
    xyxy: _FakeTensor
    conf: _FakeTensor
    cls: _FakeTensor


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None


class _FakeYoloModel:
    def __init__(
        self,
        *,
        results: list[_FakeResult] | None = None,
        predict_exc: Exception | None = None,
        warmup_exc: Exception | None = None,
        overlap_tracker: dict[str, Any] | None = None,
    ) -> None:
        self.results = results if results is not None else []
        self.predict_exc = predict_exc
        self.warmup_exc = warmup_exc
        self.overlap_tracker = overlap_tracker
        self.calls: list[dict[str, Any]] = []

    def predict(self, frame: np.ndarray, **kwargs: Any) -> list[_FakeResult]:
        call_idx = len(self.calls)
        self.calls.append({"frame": frame, "kwargs": kwargs})

        if call_idx == 0 and self.warmup_exc is not None:
            raise self.warmup_exc

        if self.overlap_tracker is not None and call_idx > 0:
            with self.overlap_tracker["guard"]:
                self.overlap_tracker["active"] += 1
                self.overlap_tracker["max_active"] = max(
                    self.overlap_tracker["max_active"],
                    self.overlap_tracker["active"],
                )
            try:
                time.sleep(0.015)
            finally:
                with self.overlap_tracker["guard"]:
                    self.overlap_tracker["active"] -= 1

        if call_idx > 0 and self.predict_exc is not None:
            raise self.predict_exc
        return self.results


def _make_loaded_detector(
    settings: Settings,
    model: _FakeYoloModel,
) -> YoloDetector:
    det = YoloDetector(settings, model_factory=lambda _path: model)
    det.load()
    return det


def _result_from_rows(
    rows: list[tuple[float, float, float, float, float, float]],
) -> list[_FakeResult]:
    if not rows:
        return [_FakeResult(boxes=_FakeBoxes(_FakeTensor(np.empty((0, 4))), _FakeTensor([]), _FakeTensor([])))]
    xyxy = [[r[0], r[1], r[2], r[3]] for r in rows]
    conf = [r[4] for r in rows]
    cls = [r[5] for r in rows]
    return [_FakeResult(boxes=_FakeBoxes(_FakeTensor(xyxy), _FakeTensor(conf), _FakeTensor(cls)))]


def test_predict_called_with_required_arguments(settings: Settings) -> None:
    """predict receives exact threshold, classes=[0], verbose=False, device='cpu', unchanged BGR."""
    model = _FakeYoloModel(results=_result_from_rows([]))
    detector = _make_loaded_detector(settings, model)

    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    frame[:, :, 0] = 10
    frame[:, :, 1] = 20
    frame[:, :, 2] = 240
    snapshot = frame.copy()

    detector.detect(frame)
    call = model.calls[1]
    assert call["kwargs"] == {
        "conf": settings.CONFIDENCE_THRESHOLD,
        "classes": [0],
        "verbose": False,
        "device": "cpu",
    }
    assert call["frame"] is frame
    assert np.array_equal(call["frame"], snapshot)


def test_boxes_converted_sorted_and_typed(settings: Settings) -> None:
    """Returned Boxes use float fields in source pixel coordinates sorted by conf descending."""
    model = _FakeYoloModel(
        results=_result_from_rows(
            [
                (10, 20, 50, 80, 0.65, 0),
                (100, 50, 180, 200, 0.92, 0),
                (30, 40, 90, 150, 0.78, 0),
            ]
        )
    )
    detector = _make_loaded_detector(settings, model)
    boxes = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))

    assert len(boxes) == 3
    assert all(isinstance(b, Box) for b in boxes)
    assert [round(b.conf, 2) for b in boxes] == [0.92, 0.78, 0.65]
    assert boxes[0].x1 == 100.0 and isinstance(boxes[0].x1, float)
    assert boxes[0].y2 == 200.0 and isinstance(boxes[0].conf, float)


def test_filters_wrong_class_low_confidence_and_degenerate_boxes(settings: Settings) -> None:
    """Wrong class, below-threshold confidence, and zero/negative-area boxes are discarded."""
    model = _FakeYoloModel(
        results=_result_from_rows(
            [
                (10, 10, 60, 80, 0.90, 0),   # valid
                (10, 10, 60, 80, 0.95, 2),   # wrong class (car)
                (10, 10, 60, 80, 0.49, 0),   # below default 0.50 threshold
                (50, 10, 50, 80, 0.90, 0),   # zero width
                (10, 50, 60, 40, 0.90, 0),   # negative height
            ]
        )
    )
    detector = _make_loaded_detector(settings, model)
    boxes = detector.detect(np.zeros((200, 200, 3), dtype=np.uint8))
    assert len(boxes) == 1
    assert abs(boxes[0].conf - 0.90) < 1e-5


def test_boxes_clamped_to_frame_bounds(settings: Settings) -> None:
    """Out-of-bounds coordinates are clamped to [0, width] and [0, height]."""
    model = _FakeYoloModel(
        results=_result_from_rows([(-15, -10, 500, 400, 0.85, 0)])
    )
    detector = _make_loaded_detector(settings, model)
    boxes = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    assert len(boxes) == 1
    assert boxes[0].x1 == 0.0
    assert boxes[0].y1 == 0.0
    assert boxes[0].x2 == 320.0
    assert boxes[0].y2 == 240.0


def test_no_detections_returns_empty_list(settings: Settings) -> None:
    """Empty predictions produce []."""
    model = _FakeYoloModel(results=_result_from_rows([]))
    detector = _make_loaded_detector(settings, model)
    assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)) == []

    none_model = _FakeYoloModel(results=[_FakeResult(boxes=None)])
    assert _make_loaded_detector(settings, none_model).detect(
        np.zeros((100, 100, 3), dtype=np.uint8)
    ) == []


def test_predict_exception_returns_empty_list_and_logs(settings: Settings) -> None:
    """predict() errors are logged and return [] without raising."""
    model = _FakeYoloModel(predict_exc=RuntimeError("inference boom"))
    detector = _make_loaded_detector(settings, model)

    messages: list[str] = []
    hid = logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)) == []
    finally:
        logger.remove(hid)

    assert any("inference boom" in msg for msg in messages)


def test_invalid_inputs_return_empty_list(settings: Settings) -> None:
    """None, empty arrays, 2-D grayscale, and float arrays return [] without invoking predict."""
    model = _FakeYoloModel(results=_result_from_rows([(0, 0, 10, 10, 0.9, 0)]))
    detector = _make_loaded_detector(settings, model)
    warmup_calls = len(model.calls)

    for bad in (
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
    ):
        assert detector.detect(bad) == []  # type: ignore[arg-type]

    assert len(model.calls) == warmup_calls


def test_load_success_sets_available_and_runs_one_warmup_inference(settings: Settings) -> None:
    """load() marks detector available and runs exactly one 640x640 warm-up prediction."""
    model = _FakeYoloModel()
    detector = YoloDetector(settings, model_factory=lambda _path: model)
    assert detector.available is False

    detector.load()
    assert detector.available is True
    assert len(model.calls) == 1
    assert model.calls[0]["frame"].shape == (640, 640, 3)
    assert model.calls[0]["kwargs"]["classes"] == [0]
    assert model.calls[0]["kwargs"]["device"] == "cpu"


def test_load_and_warmup_failure_keep_unavailable_and_raise(settings: Settings) -> None:
    """Failures during model construction or warm-up leave available=False and re-raise."""
    def _failing_factory(_path: str) -> Any:
        raise OSError("network offline")

    det_build = YoloDetector(settings, model_factory=_failing_factory)
    with pytest.raises(OSError, match="network offline"):
        det_build.load()
    assert det_build.available is False

    warmup_model = _FakeYoloModel(warmup_exc=RuntimeError("warmup failed"))
    det_warmup = YoloDetector(settings, model_factory=lambda _path: warmup_model)
    with pytest.raises(RuntimeError, match="warmup failed"):
        det_warmup.load()
    assert det_warmup.available is False


def test_model_path_is_inside_models_dir(settings: Settings) -> None:
    """The weights path passed to model_factory resides in data/models/yolov8n.pt."""
    captured: list[str] = []

    def _factory(path: str) -> _FakeYoloModel:
        captured.append(path)
        return _FakeYoloModel()

    detector = YoloDetector(settings, model_factory=_factory)
    detector.load()
    assert len(captured) == 1
    assert captured[0] == str(settings.models_dir / "yolov8n.pt")


def test_concurrent_detect_calls_do_not_overlap_inside_predict(settings: Settings) -> None:
    """Thread lock serializes concurrent detect() calls so predict() is never re-entered."""
    tracker = {"guard": threading.Lock(), "active": 0, "max_active": 0}
    model = _FakeYoloModel(results=_result_from_rows([]), overlap_tracker=tracker)
    detector = _make_loaded_detector(settings, model)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(detector.detect, frame) for _ in range(8)]
        for future in futures:
            assert future.result() == []

    assert tracker["max_active"] == 1


def test_factory_returns_unloaded_yolo_detector(settings: Settings) -> None:
    """build_detector returns an unloaded YoloDetector."""
    detector = build_detector(settings)
    assert isinstance(detector, YoloDetector)
    assert detector.available is False


@pytest.mark.asyncio
async def test_app_starts_with_failing_detector_and_health_is_degraded(
    settings: Settings,
) -> None:
    """Failing YoloDetector lets the app start degraded and blocks stream start with 503."""
    def _boom(_path: str) -> Any:
        raise RuntimeError("missing weights")

    failing_det = YoloDetector(settings, model_factory=_boom)
    app = create_app(
        settings=settings,
        detector=failing_det,
        face_engine=StubFaceEngine(),
    )
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                health = (await ac.get("/api/health")).json()
                assert health["detector"] == "unavailable"
                assert health["status"] == "degraded"

                cam = (
                    await ac.post("/api/v1/cameras/", json={"name": "Cam", "stream_url": "0"})
                ).json()
                start_resp = await ac.post(f"/api/v1/cameras/{cam['id']}/start")
                assert start_resp.status_code == 503
        finally:
            logger.remove()


@pytest.mark.models
@pytest.mark.skipif(
    os.getenv("TRACEAI_RUN_MODEL_TESTS") != "1",
    reason="Set TRACEAI_RUN_MODEL_TESTS=1 to run real YOLOv8n model tests",
)
def test_real_model_detect(settings: Settings) -> None:
    """Smoke test loading real YOLOv8n and detecting on a blank frame."""
    from app.config import BACKEND_DIR

    cfg = (
        settings.model_copy(update={"DATA_DIR": BACKEND_DIR / "data"})
        if (BACKEND_DIR / "data" / "models" / "yolov8n.pt").is_file()
        else settings
    )
    detector = build_detector(cfg)
    detector.load()
    assert detector.available is True
    assert detector.detect(np.zeros((640, 640, 3), dtype=np.uint8)) == []
