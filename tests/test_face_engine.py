"""Tests for InsightFaceEngine using an injected fake FaceAnalysis."""

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from app.config import Settings
from app.services.face_engine import InsightFaceEngine
from app.services.factories import build_face_engine
from loguru import logger


def _unit_vec(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(512).astype(np.float32)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


@dataclass
class _FakeFace:
    det_score: float
    normed_embedding: np.ndarray | None


class _FakeAnalysis:
    def __init__(
        self,
        *,
        faces: list[_FakeFace] | None = None,
        get_exc: Exception | None = None,
        init_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.faces = faces if faces is not None else []
        self.get_exc = get_exc
        self.init_kwargs = init_kwargs or {}
        self.prepare_calls: list[dict[str, Any]] = []
        self.received_shapes: list[tuple[int, ...]] = []

    def prepare(self, **kwargs: Any) -> None:
        self.prepare_calls.append(kwargs)

    def get(self, img: np.ndarray) -> list[_FakeFace]:
        self.received_shapes.append(img.shape)
        if self.get_exc is not None:
            raise self.get_exc
        return self.faces


def _make_loaded_engine(
    settings: Settings,
    fake: _FakeAnalysis,
) -> InsightFaceEngine:
    engine = InsightFaceEngine(settings, analysis_factory=lambda **_: fake)
    engine.load()
    return engine


def test_small_crop_is_upscaled(settings: Settings) -> None:
    """Crops with either side < 50 px are upscaled so shorter side >= 112; larger stay unchanged."""
    fake = _FakeAnalysis(faces=[_FakeFace(det_score=0.9, normed_embedding=_unit_vec(1))])
    engine = _make_loaded_engine(settings, fake)

    small = np.zeros((40, 30, 3), dtype=np.uint8)
    assert engine.embed(small) is not None
    small_h, small_w, small_c = fake.received_shapes[0]
    assert min(small_h, small_w) >= 112
    assert small_c == 3

    large = np.zeros((200, 200, 3), dtype=np.uint8)
    assert engine.embed(large) is not None
    assert fake.received_shapes[1] == (200, 200, 3)


def test_picks_highest_det_score_face(settings: Settings) -> None:
    """When multiple faces are returned, the highest det_score face embedding is selected."""
    low_vec = _unit_vec(10)
    high_vec = _unit_vec(20)
    fake = _FakeAnalysis(
        faces=[
            _FakeFace(det_score=0.55, normed_embedding=low_vec),
            _FakeFace(det_score=0.92, normed_embedding=high_vec),
            _FakeFace(det_score=0.71, normed_embedding=_unit_vec(30)),
        ]
    )
    engine = _make_loaded_engine(settings, fake)
    out = engine.embed(np.zeros((160, 160, 3), dtype=np.uint8))
    assert out is not None
    assert np.allclose(out, high_vec, atol=1e-5)


def test_output_is_float32_512_unit_norm(settings: Settings) -> None:
    """Returned embedding is float32, shape (512,), and L2-normalized defensively."""
    unnormalized = (_unit_vec(42) * 3.5).astype(np.float64)
    fake = _FakeAnalysis(faces=[_FakeFace(det_score=0.95, normed_embedding=unnormalized)])
    engine = _make_loaded_engine(settings, fake)

    out = engine.embed(np.zeros((160, 160, 3), dtype=np.uint8))
    assert out is not None
    assert out.dtype == np.float32
    assert out.shape == (512,)
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5

    zero_fake = _FakeAnalysis(faces=[_FakeFace(det_score=0.9, normed_embedding=np.zeros(512))])
    assert _make_loaded_engine(settings, zero_fake).embed(
        np.zeros((160, 160, 3), dtype=np.uint8)
    ) is None

    nan_vec = _unit_vec(43)
    nan_vec[5] = np.nan
    nan_fake = _FakeAnalysis(faces=[_FakeFace(det_score=0.9, normed_embedding=nan_vec)])
    assert _make_loaded_engine(settings, nan_fake).embed(
        np.zeros((160, 160, 3), dtype=np.uint8)
    ) is None


def test_no_face_returns_none(settings: Settings) -> None:
    """Empty detection list produces None."""
    fake = _FakeAnalysis(faces=[])
    engine = _make_loaded_engine(settings, fake)
    assert engine.embed(np.zeros((160, 160, 3), dtype=np.uint8)) is None


def test_inference_exception_returns_none_and_logs(settings: Settings) -> None:
    """Inference exceptions are logged and treated as no face."""
    fake = _FakeAnalysis(get_exc=RuntimeError("boom in onnx"))
    engine = _make_loaded_engine(settings, fake)

    messages: list[str] = []
    handler_id = logger.add(lambda msg: messages.append(str(msg)), level="WARNING")
    try:
        assert engine.embed(np.zeros((160, 160, 3), dtype=np.uint8)) is None
    finally:
        logger.remove(handler_id)

    assert any("boom in onnx" in msg for msg in messages)


def test_invalid_inputs_return_none(settings: Settings) -> None:
    """None, empty arrays, grayscale 2-D arrays, and wrong dtypes return None without raising."""
    fake = _FakeAnalysis(faces=[_FakeFace(det_score=0.99, normed_embedding=_unit_vec(7))])
    engine = _make_loaded_engine(settings, fake)

    for bad_input in (
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((100, 100), dtype=np.uint8),
        np.zeros((100, 100, 4), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.float32),
    ):
        assert engine.embed(bad_input) is None  # type: ignore[arg-type]

    assert fake.received_shapes == []


def test_load_failure_leaves_unavailable_and_raises(settings: Settings) -> None:
    """A failing factory leaves available=False and propagates the exception."""

    def _failing_factory(**_kwargs: Any) -> Any:
        raise RuntimeError("missing model pack")

    engine = InsightFaceEngine(settings, analysis_factory=_failing_factory)
    assert engine.available is False
    with pytest.raises(RuntimeError, match="missing model pack"):
        engine.load()
    assert engine.available is False


def test_load_uses_cpu_provider_and_det_size(settings: Settings) -> None:
    """load() initializes FaceAnalysis with buffalo_l, CPUExecutionProvider, ctx_id=-1, (640,640)."""
    captured: dict[str, Any] = {}
    fake = _FakeAnalysis()

    def _capturing_factory(**kwargs: Any) -> _FakeAnalysis:
        captured.update(kwargs)
        return fake

    engine = InsightFaceEngine(settings, analysis_factory=_capturing_factory)
    engine.load()

    assert engine.available is True
    assert captured["name"] == "buffalo_l"
    assert captured["providers"] == ["CPUExecutionProvider"]
    assert captured["root"] == str(settings.models_dir / "insightface")
    assert fake.prepare_calls == [{"ctx_id": -1, "det_size": (640, 640)}]


def test_factory_returns_insightface_engine_unloaded(settings: Settings) -> None:
    """build_face_engine returns an unloaded InsightFaceEngine."""
    engine = build_face_engine(settings)
    assert isinstance(engine, InsightFaceEngine)
    assert engine.available is False


@pytest.mark.models
@pytest.mark.skipif(
    os.getenv("TRACEAI_RUN_MODEL_TESTS") != "1",
    reason="Set TRACEAI_RUN_MODEL_TESTS=1 to run real InsightFace model tests",
)
def test_real_model_embed(settings: Settings) -> None:
    """Smoke test loading real buffalo_l and embedding a synthetic image."""
    from app.config import BACKEND_DIR

    cfg = (
        settings.model_copy(update={"DATA_DIR": BACKEND_DIR / "data"})
        if (BACKEND_DIR / "data" / "models" / "insightface" / "models" / "buffalo_l").is_dir()
        else settings
    )
    engine = build_face_engine(cfg)
    engine.load()
    assert engine.available is True
    result = engine.embed(np.zeros((200, 200, 3), dtype=np.uint8))
    assert result is None or (result.shape == (512,) and result.dtype == np.float32)
