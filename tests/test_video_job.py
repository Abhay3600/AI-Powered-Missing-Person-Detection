"""Unit and integration tests for JobRunner and run_video_job (Step 16)."""

import asyncio
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.main import create_app
from app.models import (
    Alert,
    Camera,
    Detection,
    JobStatus,
    Person,
    TimelineEvent,
    WatchlistStatus,
)
from app.services import video_job as vj_mod
from app.services.embedding_store import save_embedding
from app.services.interfaces import Box
from app.services.pipeline import FramePipeline
from app.services.recorder import CameraContext
from app.services.stream_processor import LiveStreamProcessor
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

BASE_TS = datetime(2026, 12, 20, 9, 0, 0, tzinfo=timezone.utc)  # noqa: UP017


def _blank_frame(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 30, dtype=np.uint8)


async def _wait_until(pred, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if pred():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Timed out waiting for condition")


async def _poll_job(ac: AsyncClient, job_id: str, target: set[str], timeout: float = 5.0) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        body = (await ac.get(f"/api/v1/upload/jobs/{job_id}")).json()
        if body["status"] in target:
            return body
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach {target}")


class _BlockingCapture(FakeCapture):
    """FakeCapture that blocks on grab() until an Event is set."""

    def __init__(self, frames: list[np.ndarray], entered: threading.Event, gate: threading.Event) -> None:
        super().__init__(frames=frames, fps=25.0)
        self._entered = entered
        self._gate = gate
        self._blocked_once = False

    def grab(self) -> bool:
        if not self._blocked_once:
            self._blocked_once = True
            self._entered.set()
            self._gate.wait(timeout=5.0)
        return super().grab()


@pytest.mark.asyncio
async def test_queued_until_first_job_finishes(tmp_path: Path) -> None:
    """Second upload remains queued while first job is blocked, then completes."""
    entered = threading.Event()
    gate = threading.Event()
    call_num = 0

    def _cap_factory(_src: int | str) -> FakeCapture:
        nonlocal call_num
        call_num += 1
        # Calls 1 and 3 are probes; call 2 is job 1 run; call 4 is job 2 run.
        if call_num == 2:
            return _BlockingCapture([_blank_frame()], entered, gate)
        return FakeCapture(frames=[_blank_frame()], fps=25.0)

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r1 = await ac.post("/api/v1/upload/video", files={"file": ("1.mp4", b"v", "video/mp4")})
            j1 = r1.json()["job_id"]
            await asyncio.to_thread(entered.wait, 2.0)

            r2 = await ac.post("/api/v1/upload/video", files={"file": ("2.mp4", b"v", "video/mp4")})
            j2 = r2.json()["job_id"]
            await asyncio.sleep(0.05)

            assert (await ac.get(f"/api/v1/upload/jobs/{j1}")).json()["status"] == "processing"
            assert (await ac.get(f"/api/v1/upload/jobs/{j2}")).json()["status"] == "queued"

            gate.set()
            assert (await _poll_job(ac, j1, {"completed"}))["status"] == "completed"
            assert (await _poll_job(ac, j2, {"completed"}))["status"] == "completed"
        finally:
            gate.set()
            logger.remove()


@pytest.mark.asyncio
async def test_progress_every_25_and_unknown_total_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Progress persists every 25 processed frames; unknown total_frames keeps progress 0 until done."""
    progress_updates: list[tuple[int, float]] = []
    orig_update = vj_mod._update_job

    async def _spy_update(sf: Any, jid: str, **vals: Any) -> None:
        if "processed_frames" in vals and "progress_percent" in vals:
            progress_updates.append((int(vals["processed_frames"]), float(vals["progress_percent"])))
        await orig_update(sf, jid, **vals)

    monkeypatch.setattr(vj_mod, "_update_job", _spy_update)

    class _CountingCapture(FakeCapture):
        def __init__(self, n: int, report_total: int) -> None:
            super().__init__(frames=[_blank_frame()] * n, fps=25.0)
            self._report_total = report_total

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return float(self._report_total)
            return super().get(prop)

    report_total = 60
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    box = Box(10, 10, 80, 120, 0.9)
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(120)]),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: _CountingCapture(60, report_total),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r = await ac.post("/api/v1/upload/video", files={"file": ("prog.mp4", b"v", "video/mp4")})
            final = await _poll_job(ac, r.json()["job_id"], {"completed"})
            assert final["total_frames"] == 60
            assert final["processed_frames"] == 60
            assert final["detection_count"] == 60
            assert final["progress_percent"] == 100.0
            assert [pf for pf, _pct in progress_updates] == [25, 50, 60]
            assert progress_updates[0][1] > 0.0

            # Unknown total frame count -> progress stays 0 until completed (100)
            progress_updates.clear()
            report_total = -1
            r2 = await ac.post("/api/v1/upload/video", files={"file": ("unk.mp4", b"v", "video/mp4")})
            j2 = await _poll_job(ac, r2.json()["job_id"], {"completed"})
            assert j2["total_frames"] == 0
            assert j2["progress_percent"] == 100.0
            assert progress_updates[:2] == [(25, 0.0), (50, 0.0)]
            assert progress_updates[-1] == (60, 100.0)
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_private_gallery_loaded_once_and_face_engine_unavailable(tmp_path: Path) -> None:
    """Enrolling a person mid-job does not match later frames; unavailable face engine stores unmatched."""
    box = Box(40, 20, 140, 180, 0.9)
    frame = frame_with_people(320, 240, [(box, 7, 0)])
    entered = threading.Event()
    gate = threading.Event()
    call_num = 0

    def _cap_factory(_src: int | str) -> FakeCapture:
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            return _BlockingCapture([frame] * 5, entered, gate)
        return FakeCapture(frames=[frame] * 5, fps=25.0)

    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(20)]),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r = await ac.post("/api/v1/upload/video", files={"file": ("priv.mp4", b"v", "video/mp4")})
            jid = r.json()["job_id"]
            cid = r.json()["camera_id"]
            await asyncio.to_thread(entered.wait, 2.0)

            # Enroll identity 7 AFTER job started and refresh shared gallery
            async with app.state.session_factory() as session:
                p = Person(name="Late", watchlist_status=WatchlistStatus.SUSPECT)
                session.add(p)
                await session.flush()
                vec = app.state.face_engine.embed(make_face_image(identity=7, variant=0))
                p.embedding_path = str(save_embedding(settings, p.id, vec))
                await session.commit()
            await app.state.gallery.refresh(app.state.session_factory)
            gate.set()

            await _poll_job(ac, jid, {"completed"})
            async with app.state.session_factory() as session:
                dets = (await session.execute(select(Detection).where(Detection.camera_id == cid))).scalars().all()
            assert len(dets) == 5
            assert all(d.person_id is None for d in dets)

            # Face engine unavailable -> still completes with unmatched detections
            app.state.face_engine.available = False
            r2 = await ac.post("/api/v1/upload/video", files={"file": ("nofe.mp4", b"v", "video/mp4")})
            j2 = await _poll_job(ac, r2.json()["job_id"], {"completed"})
            assert j2["status"] == "completed"
            assert j2["detection_count"] == 5
        finally:
            gate.set()
            logger.remove()


@pytest.mark.asyncio
async def test_failure_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unopenable capture fails cleanly; process_frame error keeps partial rows & closes timeline."""
    box = Box(40, 20, 140, 180, 0.9)
    frame = frame_with_people(320, 240, [(box, 7, 0)])
    call_num = 0

    def _cap_factory(_src: int | str) -> FakeCapture:
        nonlocal call_num
        call_num += 1
        # Probe succeeds (1), job open fails (2)
        if call_num == 2:
            return FakeCapture(frames=[], opened=False)
        return FakeCapture(frames=[frame] * 4, fps=25.0)

    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(10)]),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r1 = await ac.post("/api/v1/upload/video", files={"file": ("fail.mp4", b"v", "video/mp4")})
            j1 = await _poll_job(ac, r1.json()["job_id"], {"failed"})
            assert j1["status"] == "failed"
            assert j1["error"]

            async with app.state.session_factory() as session:
                p = Person(name="Alice", watchlist_status=WatchlistStatus.NONE)
                session.add(p)
                await session.flush()
                vec = app.state.face_engine.embed(make_face_image(identity=7, variant=0))
                p.embedding_path = str(save_embedding(settings, p.id, vec))
                await session.commit()

            orig_proc = FramePipeline.process_frame
            count = 0

            async def _boom_on_second(self, frm, ts):
                nonlocal count
                count += 1
                if count == 2:
                    raise RuntimeError("mid-job crash")
                return await orig_proc(self, frm, ts)

            monkeypatch.setattr(FramePipeline, "process_frame", _boom_on_second)
            r2 = await ac.post("/api/v1/upload/video", files={"file": ("mid.mp4", b"v", "video/mp4")})
            j2 = await _poll_job(ac, r2.json()["job_id"], {"failed"})
            assert "mid-job crash" in (j2["error"] or "")
            cid2 = r2.json()["camera_id"]
            async with app.state.session_factory() as session:
                dets = (await session.execute(select(Detection).where(Detection.camera_id == cid2))).scalars().all()
                tl = (await session.execute(select(TimelineEvent).where(TimelineEvent.camera_id == cid2))).scalars().all()
            assert len(dets) == 1
            assert len(tl) == 1 and tl[0].exited_at is not None
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_upload_alerts_and_switch(tmp_path: Path) -> None:
    """Historical alerts use video-time cooldown and never broadcast WS; UPLOAD_ALERTS=false skips them."""
    box = Box(40, 20, 140, 180, 0.9)
    frame = frame_with_people(320, 240, [(box, 7, 10)])
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=1,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
        ALERT_COOLDOWN_SECONDS=2,
        UPLOAD_ALERTS=True,
    )
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(20)]),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[frame] * 4, fps=1.0),  # 0,1,2,3s
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            ws = FakeWebSocket()
            await app.state.ws_manager.connect(ws)
            ws.sent.clear()

            async with app.state.session_factory() as session:
                p = Person(name="Victor", watchlist_status=WatchlistStatus.SUSPECT)
                session.add(p)
                await session.flush()
                vec = app.state.face_engine.embed(make_face_image(identity=7, variant=0))
                p.embedding_path = str(save_embedding(settings, p.id, vec))
                await session.commit()

            r1 = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("alr.mp4", b"v", "video/mp4")},
                data={"recorded_at": BASE_TS.isoformat()},
            )
            await _poll_job(ac, r1.json()["job_id"], {"completed"})

            async with app.state.session_factory() as session:
                alerts = (await session.execute(select(Alert).order_by(Alert.triggered_at))).scalars().all()
            assert len(alerts) == 2  # at t=0s and t=2s (cooldown=2s in video time)
            assert alerts[0].triggered_at == BASE_TS
            assert alerts[1].triggered_at == BASE_TS + timedelta(seconds=2)
            assert [json.loads(m) for m in ws.sent] == []

            # Disable UPLOAD_ALERTS -> no alert rows, timeline still written
            app.state.settings = settings.model_copy(update={"UPLOAD_ALERTS": False})
            r2 = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("noalr.mp4", b"v", "video/mp4")},
                data={"recorded_at": BASE_TS.isoformat()},
            )
            await _poll_job(ac, r2.json()["job_id"], {"completed"})
            async with app.state.session_factory() as session:
                c2_alerts = (
                    await session.execute(select(Alert).where(Alert.camera_id == r2.json()["camera_id"]))
                ).scalars().all()
                c2_tl = (
                    await session.execute(
                        select(TimelineEvent).where(TimelineEvent.camera_id == r2.json()["camera_id"])
                    )
                ).scalars().all()
            assert c2_alerts == []
            assert len(c2_tl) == 1
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_shutdown_with_running_job_and_camera_delete(tmp_path: Path) -> None:
    """Shutdown marks running job failed without hanging; deleting virtual camera removes video & job."""
    entered = threading.Event()
    gate = threading.Event()
    call_num = 0

    def _cap_factory(_src: int | str) -> FakeCapture:
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            return _BlockingCapture([_blank_frame()], entered, gate)
        return FakeCapture(frames=[_blank_frame()], fps=25.0)

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        r = await ac.post("/api/v1/upload/video", files={"file": ("shut.mp4", b"v", "video/mp4")})
        jid = r.json()["job_id"]
        cid = r.json()["camera_id"]
        await asyncio.to_thread(entered.wait, 2.0)

    gate.set()
    logger.remove()

    # Re-open app on same data dir to verify DB state
    app2 = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[_blank_frame()], fps=25.0),
    )
    async with (
        app2.router.lifespan_context(app2),
        AsyncClient(transport=ASGITransport(app=app2), base_url="http://testserver") as ac,
    ):
        try:
            job = (await ac.get(f"/api/v1/upload/jobs/{jid}")).json()
            assert job["status"] == JobStatus.FAILED.value
            assert job["error"] == "server shutting down"

            vid_path = settings.uploads_dir / f"upload_{jid}.mp4"
            assert vid_path.is_file()
            assert (await ac.delete(f"/api/v1/cameras/{cid}")).status_code == 204
            assert not vid_path.exists()
            assert (await ac.get(f"/api/v1/upload/jobs/{jid}")).status_code == 404
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_job_does_not_block_live_streams(tmp_path: Path) -> None:
    """A blocked video job never blocks a concurrent LiveStreamProcessor in the same app."""
    entered = threading.Event()
    gate = threading.Event()
    call_num = 0

    def _cap_factory(_src: int | str) -> FakeCapture:
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            return _BlockingCapture([_blank_frame()], entered, gate)
        return FakeCapture(frames=[_blank_frame()], fps=25.0)

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=_cap_factory,
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r = await ac.post("/api/v1/upload/video", files={"file": ("block.mp4", b"v", "video/mp4")})
            jid = r.json()["job_id"]
            await asyncio.to_thread(entered.wait, 2.0)

            async with app.state.session_factory() as session:
                live_cam = Camera(name="Live", stream_url="0")
                session.add(live_cam)
                await session.commit()
                live_id = live_cam.id

            live_proc = LiveStreamProcessor(
                camera=CameraContext(id=live_id, name="Live"),
                stream_url="0",
                settings=settings,
                session_factory=app.state.session_factory,
                detector=app.state.detector,
                face_engine=app.state.face_engine,
                gallery=app.state.gallery,
                ws_manager=app.state.ws_manager,
                manager=None,
                capture_factory=lambda _s: FakeCapture(frames=[_blank_frame()] * 20, fps=60.0),
                sleep=lambda _d: asyncio.sleep(0),
            )
            await live_proc.start()
            await _wait_until(lambda: live_proc.stats()["frame_count"] >= 5)
            await live_proc.stop()

            gate.set()
            assert (await _poll_job(ac, jid, {"completed"}))["status"] == "completed"
        finally:
            gate.set()
            logger.remove()
