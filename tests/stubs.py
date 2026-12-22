"""Deterministic detector and face-engine stubs shared across automated tests."""

import asyncio
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
from app.services.interfaces import Box

EMBEDDING_DIM = 512


def _seeded_unit_vector(seed: int) -> np.ndarray:
    """Return a deterministic 512-d unit vector from an integer seed."""
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(EMBEDDING_DIM).astype(np.float64)
    return vec / np.linalg.norm(vec)


def expected_similarity(variant: int) -> float:
    """Return theoretical cosine similarity between variant 0 and variant g."""
    return 1.0 / math.sqrt(1.0 + (variant / 100.0) ** 2)


def make_face_image(identity: int, variant: int = 0, size: int = 200) -> np.ndarray:
    """Build a synthetic BGR image encoding (identity, variant) in the top-left pixel."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = np.uint8(identity)
    img[:, :, 1] = np.uint8(variant)
    img[:, :, 2] = 128
    return img


def png_bytes(img: np.ndarray) -> bytes:
    """Encode a BGR image losslessly as PNG bytes."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode test PNG image")
    return buf.tobytes()


def frame_with_people(
    width: int,
    height: int,
    people: list[tuple[Box, int, int]],
) -> np.ndarray:
    """Build a BGR frame painting each box solid (B=identity, G=variant, R=128)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for box, identity, variant in people:
        x1 = max(0, min(int(box.x1), width))
        y1 = max(0, min(int(box.y1), height))
        x2 = max(0, min(int(box.x2), width))
        y2 = max(0, min(int(box.y2), height))
        if x2 > x1 and y2 > y1:
            frame[y1:y2, x1:x2, 0] = np.uint8(identity)
            frame[y1:y2, x1:x2, 1] = np.uint8(variant)
            frame[y1:y2, x1:x2, 2] = 128
    return frame


class StubDetector:
    """Scripted person detector for deterministic tests without YOLO weights."""

    def __init__(
        self,
        script: list[list[Box]] | None = None,
        *,
        raise_on_load: bool = False,
        raise_on_call: int | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.script: list[list[Box]] = list(script) if script is not None else []
        self.raise_on_load = raise_on_load
        self.raise_on_call = raise_on_call
        self._raise_exc = raise_exc
        self.available: bool = True
        self.load_called: bool = False
        self.call_count: int = 0

    def load(self) -> None:
        """Simulate model loading, optionally raising to test degraded mode."""
        self.load_called = True
        if self.raise_on_load:
            self.available = False
            raise self._raise_exc or RuntimeError("stub detector load failed")

    def detect(self, frame_bgr: np.ndarray) -> list[Box]:
        """Return scripted boxes for the current call, or [] after script exhaustion."""
        _ = frame_bgr
        self.call_count += 1
        if self.raise_on_call is not None and self.call_count == self.raise_on_call:
            raise self._raise_exc or RuntimeError(f"stub detector failed on call {self.call_count}")
        idx = self.call_count - 1
        if idx < len(self.script):
            return list(self.script[idx])
        return []


class StubFaceEngine:
    """Deterministic face embedding engine driven by top-left pixel (B=id, G=variant)."""

    def __init__(
        self,
        *,
        raise_on_load: bool = False,
        raise_exc: Exception | None = None,
    ) -> None:
        self.raise_on_load = raise_on_load
        self._raise_exc = raise_exc
        self.available: bool = True
        self.load_called: bool = False
        self.call_count: int = 0

    def load(self) -> None:
        """Simulate model loading, optionally raising to test degraded mode."""
        self.load_called = True
        if self.raise_on_load:
            self.available = False
            raise self._raise_exc or RuntimeError("stub face engine load failed")

    def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
        """Map top-left pixel B=identity, G=variant to a unit float32[512] vector (or None)."""
        self.call_count += 1
        identity = int(image_bgr[0, 0, 0])
        variant = int(image_bgr[0, 0, 1])
        if identity == 0:
            return None

        base = _seeded_unit_vector(identity * 1000 + 1)
        raw_noise = _seeded_unit_vector(identity * 1000 + 2)
        noise = raw_noise - float(np.dot(raw_noise, base)) * base
        noise = noise / np.linalg.norm(noise)

        vec = base + (variant / 100.0) * noise
        vec = vec / np.linalg.norm(vec)
        return vec.astype(np.float32)


class FakeProcessor:
    """Controllable StreamProcessor fake recording start/stop calls and stats."""

    def __init__(
        self,
        *,
        fps: float = 10.0,
        frame_count: int = 42,
        raise_on_start: Exception | None = None,
        raise_on_stop: Exception | None = None,
        start_delay: float = 0.0,
    ) -> None:
        self._fps = fps
        self._frame_count = frame_count
        self.raise_on_start = raise_on_start
        self.raise_on_stop = raise_on_stop
        self.start_delay = start_delay
        self.start_calls: int = 0
        self.stop_calls: int = 0
        self.started: bool = False

    async def start(self) -> None:
        """Record start invocation and optionally delay or raise."""
        self.start_calls += 1
        if self.start_delay > 0:
            await asyncio.sleep(self.start_delay)
        if self.raise_on_start is not None:
            raise self.raise_on_start
        self.started = True

    async def stop(self) -> None:
        """Record stop invocation and optionally raise."""
        self.stop_calls += 1
        self.started = False
        if self.raise_on_stop is not None:
            raise self.raise_on_stop

    def stats(self) -> dict[str, Any]:
        """Return configured fake stream metrics."""
        return {"fps": self._fps, "frame_count": self._frame_count}


class FakeWebSocket:
    """Controllable async WebSocket fake for ConnectionManager unit tests."""

    def __init__(
        self,
        *,
        raise_on_send: Exception | None = None,
        send_delay: float = 0.0,
        raise_on_close: Exception | None = None,
        close_delay: float = 0.0,
        on_send: Callable[[str], Any] | None = None,
    ) -> None:
        self.raise_on_send = raise_on_send
        self.send_delay = send_delay
        self.raise_on_close = raise_on_close
        self.close_delay = close_delay
        self.on_send = on_send
        self.accepted: bool = False
        self.sent: list[str] = []
        self.closed: bool = False
        self.close_code: int | None = None
        self.in_flight: int = 0
        self.max_in_flight: int = 0

    async def accept(self) -> None:
        """Record accept call."""
        self.accepted = True

    async def send_text(self, data: str) -> None:
        """Track concurrency, optionally delay or raise, and append sent text."""
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.on_send is not None:
                self.on_send(data)
            if self.send_delay > 0:
                await asyncio.sleep(self.send_delay)
            if self.raise_on_send is not None:
                raise self.raise_on_send
            self.sent.append(data)
        finally:
            self.in_flight -= 1

    async def close(self, code: int = 1000) -> None:
        """Record close call and code, optionally delaying or raising."""
        if self.close_delay > 0:
            await asyncio.sleep(self.close_delay)
        self.closed = True
        self.close_code = code
        if self.raise_on_close is not None:
            raise self.raise_on_close


class FakeCapture:
    """Scripted cv2.VideoCapture fake recording call counts, properties, and thread IDs."""

    def __init__(
        self,
        frames: list[np.ndarray] | None = None,
        *,
        opened: bool = True,
        fps: float = 25.0,
        fail_grab_on: set[int] | None = None,
        fail_retrieve_on: set[int] | None = None,
        fail_all_grabs: bool = False,
        open_delay: float = 0.0,
    ) -> None:
        self.frames: list[np.ndarray] = list(frames) if frames is not None else []
        self._opened = opened
        self._fps = fps
        self._fail_grab_on: set[int] = set(fail_grab_on) if fail_grab_on else set()
        self._fail_retrieve_on: set[int] = set(fail_retrieve_on) if fail_retrieve_on else set()
        self._fail_all_grabs = fail_all_grabs
        self._pos = 0
        self._last_frame: np.ndarray | None = None

        self.is_opened_calls = 0
        self.grab_calls = 0
        self.retrieve_calls = 0
        self.get_calls: list[int] = []
        self.set_calls: list[tuple[int, float]] = []
        self.release_calls = 0
        self.released = False
        self.thread_ids: set[int] = set()
        self.retrieved_grab_numbers: list[int] = []

        if open_delay > 0:
            time.sleep(open_delay)

    def _record_thread(self) -> None:
        self.thread_ids.add(threading.get_ident())

    def isOpened(self) -> bool:
        """Return configured open status."""
        self._record_thread()
        self.is_opened_calls += 1
        return self._opened and not self.released

    def grab(self) -> bool:
        """Advance frame cursor unless configured to fail or at EOF."""
        self._record_thread()
        self.grab_calls += 1
        if self._fail_all_grabs or self.grab_calls in self._fail_grab_on:
            return False
        if self._pos >= len(self.frames):
            return False
        self._last_frame = self.frames[self._pos]
        self._pos += 1
        return True

    def retrieve(self) -> tuple[bool, np.ndarray | None]:
        """Return the last grabbed frame unless configured to fail."""
        self._record_thread()
        self.retrieve_calls += 1
        self.retrieved_grab_numbers.append(self.grab_calls)
        if self.retrieve_calls in self._fail_retrieve_on or self._last_frame is None:
            return (False, None)
        return (True, self._last_frame.copy())

    def get(self, prop: int) -> float:
        """Return CAP_PROP_FPS (prop 5) or 0.0."""
        self._record_thread()
        self.get_calls.append(prop)
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def set(self, prop: int, value: float) -> bool:
        """Handle CAP_PROP_POS_FRAMES rewind."""
        self._record_thread()
        self.set_calls.append((prop, value))
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._pos = max(0, int(value))
            return True
        return False

    def release(self) -> None:
        """Mark capture released."""
        self._record_thread()
        self.release_calls += 1
        self.released = True
