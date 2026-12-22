"""Tests for LiveStreamProcessor, preview broadcasting, recovery, and API integration."""

import asyncio
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.main import create_app
from app.models import Camera, CameraStatus, Detection, Person, WatchlistStatus
from app.services import preview as preview_mod
from app.services import stream_processor as sp_mod
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery
from app.services.interfaces import Box
from app.services.pipeline import FramePipeline
from app.services.recorder import CameraContext
from app.services.stream_manager import StreamManager, StreamOpenError
from app.services.stream_processor import LiveStreamProcessor
from app.services.ws_manager import ConnectionManager
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import select

from tests.stubs import (
    FakeCapture,
    FakeWebSocket,
    StubDetector,
    StubFaceEngine,
    frame_with_people,
    make_face_image,
)


def _blank_frame(w: int = 320, h: int = 240, val: int = 30) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


class _FakeStopObserver:
    def __init__(self) -> None:
        self.recorded_calls = 0
        self.stop_calls: list[tuple[int, datetime]] = []

    async def on_recorded(self, _session, _camera, _recorded, _analysis, _ts):
        self.recorded_calls += 1
        return []

    async def on_stream_stop(self, camera: CameraContext, _sf: Any, timestamp: datetime) -> None:
        self.stop_calls.append((camera.id, timestamp))


class _FakeClock:
    def __init__(self, step: float = 0.05) -> None:
        self.now = 100.0
        self.step = step

    def __call__(self) -> float:
        val = self.now
        self.now += self.step
        return val


async def _setup_env(tmp_path: Path, **setting_overrides: Any):
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", **setting_overrides)
    for d in (settings.db_dir, settings.snapshots_dir, settings.embeddings_dir, settings.uploads_dir):
        d.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    async with sf() as session:
        cam = Camera(name="TestCam", stream_url="0", location="Lobby", zone="Entry")
        session.add(cam)
        await session.commit()
        cam_id = cam.id
    gallery = Gallery(settings)
    await gallery.refresh(sf)
    ws_manager = ConnectionManager()
    return settings, engine, sf, cam_id, gallery, ws_manager


async def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


@pytest.mark.asyncio
async def test_T18_unopenable_source_sets_error_and_returns_502(tmp_path: Path) -> None:
    """Unopenable source returns 502, marks camera error, registers nothing; good start recovers."""
    should_open = False

    def _cap_factory(_src: int | str) -> FakeCapture:
        return FakeCapture(frames=[_blank_frame()] * 5, opened=should_open)

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "Cam", "stream_url": "0"})
                ).json()["id"]

                bad = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert bad.status_code == 502
                assert (await ac.get(f"/api/v1/cameras/{cid}")).json()["status"] == "error"
                assert app.state.stream_manager.running_count() == 0

                should_open = True
                ok = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert ok.status_code == 200
                assert ok.json()["status"] == "active"
                assert app.state.stream_manager.running_count() == 1
                await ac.post(f"/api/v1/cameras/{cid}/stop")
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_open_timeout_counts_as_open_failure(tmp_path: Path) -> None:
    """A blocking capture open triggers StreamOpenError and releases late-created capture."""
    created: list[FakeCapture] = []

    def _blocking_factory(_src: int | str) -> FakeCapture:
        cap = FakeCapture(opened=True, open_delay=0.25)
        created.append(cap)
        return cap

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path)
    try:
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="SlowOpen"),
            stream_url="rtsp://slow.example/stream",
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=_blocking_factory,
            open_timeout=0.05,
        )
        with pytest.raises(StreamOpenError, match="Timed out"):
            await proc.start()
        # Allow the background thread to finish opening and self-release.
        await asyncio.sleep(0.3)
        assert created and created[0].release_calls == 1
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_T19_file_source_loops_and_is_paced_to_video_fps(tmp_path: Path) -> None:
    """File source loops with sleep(2), CAP_PROP_POS_FRAMES=0, and paces reads to video FPS."""
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake")

    cap = FakeCapture(frames=[_blank_frame()] * 10, fps=20.0)
    sleeps: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        await asyncio.sleep(0)

    clock = _FakeClock(step=0.005)
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=2)
    try:
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="FileCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: cap,
            sleep=_fake_sleep,
            clock=clock,
        )
        await proc.start()
        await _wait_until(lambda: proc.stats()["frame_count"] >= 23)
        await proc.stop()

        assert cap.set_calls.count((cv2.CAP_PROP_POS_FRAMES, 0.0)) >= 2
        assert sleeps.count(2.0) >= 2
        # Pacing sleeps for 20 FPS (0.05 s interval) minus small elapsed time must appear
        assert any(0.0 < d < 0.05 for d in sleeps)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_unreadable_file_exits_errored_after_5_failed_rewinds(tmp_path: Path) -> None:
    """An unreadable/empty file exits errored after 5 consecutive failed rewinds."""
    video_file = tmp_path / "empty.mp4"
    video_file.write_bytes(b"")
    cap = FakeCapture(frames=[], fail_all_grabs=True)

    async def _fast_sleep(_d: float) -> None:
        await asyncio.sleep(0)

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path)
    try:
        mgr = StreamManager(settings, sf, StubDetector)
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="BadFile"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=mgr,
            capture_factory=lambda _s: cap,
            sleep=_fast_sleep,
        )
        await proc.start()
        await _wait_until(
            lambda: proc._task is not None and proc._task.done(),
        )
        async with sf() as session:
            assert (await session.get(Camera, cam_id)).status == CameraStatus.ERROR  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_device_source_backoff_sequence_and_reset_then_errored(tmp_path: Path) -> None:
    """Device failures back off 1,2,4,8,10s, reopen each retry, reset on read, exit errored at 5."""
    caps: list[FakeCapture] = []

    def _cap_factory(_src: int | str) -> FakeCapture:
        idx = len(caps)
        if idx == 0:
            # First capture fails immediately -> backoff 1.0, reopen caps[1].
            cap = FakeCapture(frames=[], fail_all_grabs=True)
        elif idx == 1:
            # Reopened capture succeeds grab 1 (resets counter!), then fails grab 2.
            cap = FakeCapture(frames=[_blank_frame()], fail_grab_on={2})
        else:
            # Subsequent reopened captures fail immediately (consecutive 2..5 -> 2, 4, 8, 10).
            cap = FakeCapture(frames=[], fail_all_grabs=True)
        caps.append(cap)
        return cap

    sleeps: list[float] = []

    async def _record_sleep(delay: float) -> None:
        sleeps.append(delay)
        await asyncio.sleep(0)

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=1)
    try:
        mgr = StreamManager(settings, sf, StubDetector)
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="Device"),
            stream_url="0",
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=mgr,
            capture_factory=_cap_factory,
            sleep=_record_sleep,
        )
        await proc.start()
        await _wait_until(lambda: proc._task is not None and proc._task.done())

        # First 1.0 was reset by success on grab 2; then consecutive failures 1..5 -> 1,2,4,8,10
        assert sleeps == [1.0, 1.0, 2.0, 4.0, 8.0, 10.0]
        assert len(caps) == 6
        assert all(c.release_calls == 1 for c in caps[:5])
        async with sf() as session:
            assert (await session.get(Camera, cam_id)).status == CameraStatus.ERROR  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_frame_skip_uses_grab_and_decodes_only_every_third_frame(tmp_path: Path) -> None:
    """With FRAME_SKIP=3 and 10 frames, retrieve runs 3 times for frames 3, 6, 9; frame_count=10."""
    video_file = tmp_path / "ten.mp4"
    video_file.write_bytes(b"vid")
    cap = FakeCapture(frames=[_blank_frame()] * 10, fps=100.0)
    entered_rewind = asyncio.Event()

    async def _sleep(delay: float) -> None:
        if delay == 2.0:
            entered_rewind.set()
            await asyncio.sleep(60)
        await asyncio.sleep(0)

    clock = _FakeClock(step=0.1)
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=3)
    try:
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="SkipCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: cap,
            sleep=_sleep,
            clock=clock,
        )
        await proc.start()
        await asyncio.wait_for(entered_rewind.wait(), timeout=2.0)
        await proc.stop()

        assert cap.retrieve_calls == 3
        assert cap.retrieved_grab_numbers == [3, 6, 9]
        assert proc.stats()["frame_count"] == 10
        assert proc.stats()["fps"] > 0.0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stats_fps_is_positive_and_smoothed(tmp_path: Path) -> None:
    """Processing FPS uses EMA smoothing (alpha=0.2) across varying frame intervals."""
    video_file = tmp_path / "fps.mp4"
    video_file.write_bytes(b"vid")
    # Each (skip, processed) pair calls clock() 2 + 3 = 5 times:
    # Processed 1: t=0.0 (no dt yet)
    # Processed 2: t=0.2 -> inst = 2/0.2 = 10.0 -> fps = 10.0
    # Processed 3: t=1.2 -> inst = 2/1.0 = 2.0  -> fps = 0.2*2.0 + 0.8*10.0 = 8.4
    times = iter([0.0] * 5 + [0.2] * 5 + [1.2] * 5)
    last_t = 1.2

    def _clock() -> float:
        nonlocal last_t
        try:
            last_t = next(times)
        except StopIteration:
            pass
        return last_t

    eof = asyncio.Event()

    async def _sleep(delay: float) -> None:
        if delay == 2.0:
            eof.set()
            await asyncio.sleep(60)
        await asyncio.sleep(0)

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=2)
    try:
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="FpsCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 6, fps=1000.0),
            sleep=_sleep,
            clock=_clock,
        )
        await proc.start()
        await asyncio.wait_for(eof.wait(), timeout=2.0)
        await proc.stop()

        fps = proc.stats()["fps"]
        assert fps == pytest.approx(8.4, abs=0.05)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_T16_live_end_to_end_and_matched_watchlist_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmed tracks persist detections/snapshots starting at frame 3 with watchlist flag."""
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(
        tmp_path,
        FRAME_SKIP=1,
        TRACK_MIN_HITS=3,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    try:
        face_engine = StubFaceEngine()
        vec = face_engine.embed(make_face_image(identity=7, variant=0))
        assert vec is not None
        async with sf() as session:
            person = Person(name="Watchlisted Alice", watchlist_status=WatchlistStatus.MISSING)
            session.add(person)
            await session.flush()
            emb_path = save_embedding(settings, person.id, vec)
            person.embedding_path = str(emb_path)
            await session.commit()
            person_id = person.id
        await gallery.refresh(sf)

        box1 = Box(20, 20, 120, 180, 0.92)
        box2 = Box(180, 20, 280, 180, 0.88)
        frame = frame_with_people(320, 240, [(box1, 7, 10), (box2, 99, 0)])
        script = [[box1, box2] for _ in range(8)]
        detector = StubDetector(script=script)

        video_file = tmp_path / "live.mp4"
        video_file.write_bytes(b"vid")
        cap = FakeCapture(frames=[frame] * 8, fps=100.0)
        done = asyncio.Event()

        async def _sleep(delay: float) -> None:
            if delay == 2.0:
                done.set()
                await asyncio.sleep(60)
            await asyncio.sleep(0)

        per_frame_recorded: list[int] = []
        orig_process = FramePipeline.process_frame

        async def _spy_process(self, frm, ts):
            res = await orig_process(self, frm, ts)
            per_frame_recorded.append(len(res.recorded))
            return res

        monkeypatch.setattr(FramePipeline, "process_frame", _spy_process)

        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="LiveCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=detector,
            face_engine=face_engine,
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: cap,
            sleep=_sleep,
        )
        await proc.start()
        await asyncio.wait_for(done.wait(), timeout=3.0)
        await proc.stop()

        # No detections before the 3rd processed frame (min_hits=3)
        assert per_frame_recorded == [0, 0, 2, 2, 2, 2, 2, 2]

        async with sf() as session:
            rows = (await session.execute(select(Detection).where(Detection.camera_id == cam_id))).scalars().all()

        # 2 tracks confirmed from frame 3 through 8 -> 6 frames * 2 = 12 rows
        assert len(rows) == 12
        matched_rows = [r for r in rows if r.person_id == person_id]
        unmatched_rows = [r for r in rows if r.person_id is None]
        assert len(matched_rows) == 6
        assert len(unmatched_rows) == 6
        assert all(r.is_watchlist_hit for r in matched_rows)
        assert all(not r.is_watchlist_hit for r in unmatched_rows)
        for r in rows:
            assert r.snapshot_path is not None
            assert (settings.snapshots_dir / r.snapshot_path).is_file()
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_preview_broadcast_skip_when_no_clients_and_error_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Previews broadcast for 0-observation frames with clients, skip with none, survive errors."""
    video_file = tmp_path / "prev.mp4"
    video_file.write_bytes(b"vid")

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(
        tmp_path,
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
    )
    try:
        box = Box(30, 30, 120, 180, 0.9)
        detector = StubDetector(script=[[box], []])
        fake_ws = FakeWebSocket()
        await ws_mgr.connect(fake_ws)
        fake_ws.sent.clear()

        cap = FakeCapture(frames=[_blank_frame()] * 2, fps=100.0)
        eof = asyncio.Event()

        async def _sleep(delay: float) -> None:
            if delay == 2.0:
                eof.set()
                await asyncio.sleep(60)
            await asyncio.sleep(0)

        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="PrevCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=detector,
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: cap,
            sleep=_sleep,
        )
        await proc.start()
        await asyncio.wait_for(eof.wait(), timeout=2.0)
        await proc.stop()

        frames_sent = [json.loads(msg) for msg in fake_ws.sent]
        assert len(frames_sent) == 2
        expected_keys = {"type", "camera_id", "fps", "detections", "frame_b64"}
        assert set(frames_sent[0].keys()) == expected_keys
        assert set(frames_sent[1].keys()) == expected_keys
        assert frames_sent[0]["type"] == "frame"
        assert frames_sent[0]["camera_id"] == cam_id
        assert frames_sent[0]["detections"] == 1
        assert isinstance(frames_sent[0]["frame_b64"], str) and len(frames_sent[0]["frame_b64"]) > 0
        assert frames_sent[1]["detections"] == 0
        assert isinstance(frames_sent[1]["frame_b64"], str) and len(frames_sent[1]["frame_b64"]) > 0

        # No clients -> render_preview must NOT be called, detections still recorded
        async with sf() as session:
            before_count = len((await session.execute(select(Detection))).scalars().all())
        ws_mgr.disconnect(fake_ws)
        encode_calls = 0

        def _spy_render(_frame, _obs):
            nonlocal encode_calls
            encode_calls += 1
            return "AA=="

        monkeypatch.setattr(sp_mod, "render_preview", _spy_render)
        eof2 = asyncio.Event()

        async def _sleep2(delay: float) -> None:
            if delay == 2.0:
                eof2.set()
                await asyncio.sleep(60)
            await asyncio.sleep(0)

        proc2 = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="NoClients"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(script=[[box]]),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()], fps=100.0),
            sleep=_sleep2,
        )
        await proc2.start()
        await asyncio.wait_for(eof2.wait(), timeout=2.0)
        await proc2.stop()
        assert encode_calls == 0
        async with sf() as session:
            after_count = len((await session.execute(select(Detection))).scalars().all())
        assert after_count == before_count + 1

        # Preview failure does not stop the loop
        await ws_mgr.connect(fake_ws)

        def _boom_render(_frame, _obs):
            raise RuntimeError("encode boom")

        monkeypatch.setattr(sp_mod, "render_preview", _boom_render)
        eof3 = asyncio.Event()

        async def _sleep3(delay: float) -> None:
            if delay == 2.0:
                eof3.set()
                await asyncio.sleep(60)
            await asyncio.sleep(0)

        proc3 = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="PrevBoom"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 3, fps=100.0),
            sleep=_sleep3,
        )
        await proc3.start()
        await asyncio.wait_for(eof3.wait(), timeout=2.0)
        assert proc3.stats()["frame_count"] == 3
        await proc3.stop()
        _ = preview_mod
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pipeline_error_resilience_and_50_consecutive_errors_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single pipeline error continues; 50 consecutive errors exit errored and notify manager."""
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=1)
    try:
        video_file = tmp_path / "pipeerr.mp4"
        video_file.write_bytes(b"vid")
        calls = 0
        orig_process = FramePipeline.process_frame

        async def _flaky(self, frame, ts):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient error")
            return await orig_process(self, frame, ts)

        monkeypatch.setattr(FramePipeline, "process_frame", _flaky)
        eof = asyncio.Event()

        async def _sleep(delay: float) -> None:
            if delay == 2.0:
                eof.set()
                await asyncio.sleep(60)
            await asyncio.sleep(0)

        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="Flaky"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=None,
            capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 3, fps=100.0),
            sleep=_sleep,
        )
        await proc.start()
        await asyncio.wait_for(eof.wait(), timeout=2.0)
        assert proc.stats()["frame_count"] == 3
        await proc.stop()

        async def _always_boom(self, _frame, _ts):
            raise RuntimeError("persistent boom")

        monkeypatch.setattr(FramePipeline, "process_frame", _always_boom)
        mgr = StreamManager(settings, sf, StubDetector)
        obs = _FakeStopObserver()
        proc2 = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="Boom50"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=mgr,
            observers=[obs],
            capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 60, fps=1000.0),
            sleep=lambda _d: asyncio.sleep(0),
        )
        await proc2.start()
        await _wait_until(lambda: proc2._task is not None and proc2._task.done())
        assert len(obs.stop_calls) == 1
        assert proc2.stats()["frame_count"] == 50
        async with sf() as session:
            assert (await session.get(Camera, cam_id)).status == CameraStatus.ERROR  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stop_prompt_idempotent_no_notify_exit_and_capture_off_loop(tmp_path: Path) -> None:
    """stop() cancels sleeps promptly, runs shutdown once, skips notify_exit, runs capture off-loop."""
    loop_tid = threading.get_ident()
    cap = FakeCapture(frames=[_blank_frame()] * 2, fps=10.0)
    obs = _FakeStopObserver()
    notify_calls: list[tuple[int, bool]] = []

    class _SpyManager:
        async def notify_exit(self, cid: int, errored: bool) -> None:
            notify_calls.append((cid, errored))

    in_sleep = asyncio.Event()

    async def _long_sleep(_d: float) -> None:
        in_sleep.set()
        await asyncio.sleep(60)

    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path, FRAME_SKIP=1)
    try:
        video_file = tmp_path / "stop.mp4"
        video_file.write_bytes(b"vid")
        proc = LiveStreamProcessor(
            camera=CameraContext(id=cam_id, name="StopCam"),
            stream_url=str(video_file),
            settings=settings,
            session_factory=sf,
            detector=StubDetector(),
            face_engine=StubFaceEngine(),
            gallery=gallery,
            ws_manager=ws_mgr,
            manager=_SpyManager(),
            observers=[obs],
            capture_factory=lambda _s: cap,
            sleep=_long_sleep,
        )
        await proc.start()
        await asyncio.wait_for(in_sleep.wait(), timeout=2.0)

        await asyncio.wait_for(proc.stop(), timeout=1.0)
        await proc.stop()  # idempotent

        assert cap.release_calls == 1
        assert len(obs.stop_calls) == 1
        assert notify_calls == []
        assert loop_tid not in cap.thread_ids
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_independent_trackers_restart_resets_ids_and_gallery_refresh_interval(
    tmp_path: Path,
) -> None:
    """Each run gets a fresh Tracker (id 1) and passes GALLERY_REFRESH_SECONDS to FramePipeline."""
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(
        tmp_path,
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
        GALLERY_REFRESH_SECONDS=7,
    )
    try:
        box = Box(10, 10, 80, 120, 0.9)
        video_file = tmp_path / "trk.mp4"
        video_file.write_bytes(b"vid")

        async def _run_once(camera_id: int) -> LiveStreamProcessor:
            eof = asyncio.Event()

            async def _sleep(d: float) -> None:
                if d == 2.0:
                    eof.set()
                    await asyncio.sleep(60)
                await asyncio.sleep(0)

            p = LiveStreamProcessor(
                camera=CameraContext(id=camera_id, name=f"C{camera_id}"),
                stream_url=str(video_file),
                settings=settings,
                session_factory=sf,
                detector=StubDetector(script=[[box]]),
                face_engine=StubFaceEngine(),
                gallery=gallery,
                ws_manager=ws_mgr,
                manager=None,
                capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()], fps=100.0),
                sleep=_sleep,
            )
            await p.start()
            await asyncio.wait_for(eof.wait(), timeout=2.0)
            await p.stop()
            return p

        async with sf() as session:
            c2 = Camera(name="Cam2", stream_url=str(video_file))
            session.add(c2)
            await session.commit()
            cam2_id = c2.id

        p1 = await _run_once(cam_id)
        p2 = await _run_once(cam2_id)
        p1_restart = await _run_once(cam_id)

        assert p1._pipeline is not None and p1._pipeline._refresh_interval == 7
        assert p1._pipeline.tracker is not p2._pipeline.tracker  # type: ignore[union-attr]
        assert p1._pipeline.tracker is not p1_restart._pipeline.tracker  # type: ignore[union-attr]

        async with sf() as session:
            d1 = (await session.execute(select(Detection.track_id).where(Detection.camera_id == cam_id))).scalars().all()
            d2 = (await session.execute(select(Detection.track_id).where(Detection.camera_id == cam2_id))).scalars().all()
        assert d1 == [1, 1]
        assert d2 == [1]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_manager_integration_via_api(tmp_path: Path) -> None:
    """Full API start -> growing stats -> stop -> inactive, plus shutdown cleanup."""
    video_file = tmp_path / "api.mp4"
    video_file.write_bytes(b"vid")

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 30, fps=60.0),
    )
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post(
                        "/api/v1/cameras/",
                        json={"name": "ApiLive", "stream_url": str(video_file)},
                    )
                ).json()["id"]

                started = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert started.status_code == 200
                assert started.json()["status"] == "active"

                await _wait_until(
                    lambda: (app.state.stream_manager.stats(cid) or {}).get("frame_count", 0) >= 3
                )
                stats = (await ac.get(f"/api/v1/cameras/{cid}/stats")).json()
                assert stats["running"] is True
                assert stats["frame_count"] >= 3

                stopped = await ac.post(f"/api/v1/cameras/{cid}/stop")
                assert stopped.status_code == 200
                assert stopped.json()["status"] == "inactive"
                assert app.state.stream_manager.running_count() == 0
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_self_exit_notifies_manager_clears_registry_and_sets_error(tmp_path: Path) -> None:
    """When a registered LiveStreamProcessor exits errored, StreamManager clears it and sets error."""
    video_file = tmp_path / "selfexit.mp4"
    video_file.write_bytes(b"")
    settings, engine, sf, cam_id, gallery, ws_mgr = await _setup_env(tmp_path)
    try:
        created: list[LiveStreamProcessor] = []

        def _factory(camera: Camera, _state: Any, mgr: StreamManager) -> LiveStreamProcessor:
            proc = LiveStreamProcessor(
                camera=CameraContext.from_camera(camera),
                stream_url=str(video_file),
                settings=settings,
                session_factory=sf,
                detector=StubDetector(),
                face_engine=StubFaceEngine(),
                gallery=gallery,
                ws_manager=ws_mgr,
                manager=mgr,
                capture_factory=lambda _s: FakeCapture(frames=[], fail_all_grabs=True),
                sleep=lambda _d: asyncio.sleep(0),
            )
            created.append(proc)
            return proc

        mgr = StreamManager(settings, sf, StubDetector, processor_factory=_factory)
        await mgr.start(cam_id)
        assert mgr.is_running(cam_id) is True
        assert mgr.running_count() == 1

        await _wait_until(lambda: not mgr.is_running(cam_id))
        assert mgr.running_count() == 0
        async with sf() as session:
            assert (await session.get(Camera, cam_id)).status == CameraStatus.ERROR  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_api_shutdown_stops_live_processor(tmp_path: Path) -> None:
    """Exiting app lifespan stops running LiveStreamProcessor instances and releases captures."""
    video_file = tmp_path / "shut.mp4"
    video_file.write_bytes(b"vid")
    caps: list[FakeCapture] = []

    def _cap_factory(_src: int | str) -> FakeCapture:
        cap = FakeCapture(frames=[_blank_frame()] * 100, fps=30.0)
        caps.append(cap)
        return cap

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac,
    ):
        cid = (
            await ac.post(
                "/api/v1/cameras/",
                json={"name": "ShutLive", "stream_url": str(video_file)},
            )
        ).json()["id"]
        assert (await ac.post(f"/api/v1/cameras/{cid}/start")).status_code == 200
        assert app.state.stream_manager.running_count() == 1

    logger.remove()
    assert app.state.stream_manager.running_count() == 0
    assert caps and caps[0].release_calls == 1
