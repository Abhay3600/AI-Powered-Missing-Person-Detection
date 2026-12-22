"""End-to-end core-loop tests through LiveStreamProcessor and build_observers."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    Detection,
    HeatmapCell,
    Person,
    TimelineEvent,
    WatchlistStatus,
)
from app.services.alerts import AlertObserver
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery
from app.services.heatmap import HeatmapObserver
from app.services.interfaces import Box
from app.services.observers import build_observers
from app.services.recorder import CameraContext
from app.services.stream_processor import LiveStreamProcessor
from app.services.timeline import TimelineObserver
from app.services.ws_manager import ConnectionManager
from sqlalchemy import select

from tests.stubs import (
    FakeCapture,
    FakeWebSocket,
    StubDetector,
    StubFaceEngine,
    frame_with_people,
    make_face_image,
)


def test_build_observers_composition_for_live_and_upload_modes(tmp_path: Path) -> None:
    """build_observers returns fresh [Heatmap, Timeline, Alert] configured for live vs upload."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    state = SimpleNamespace(settings=settings, session_factory=None, ws_manager=ConnectionManager())
    cam = CameraContext(id=1, name="Cam 1")

    live_obs = build_observers(state, cam, live=True, alerts_enabled=True)
    assert [type(o) for o in live_obs] == [HeatmapObserver, TimelineObserver, AlertObserver]
    assert live_obs[2]._broadcast is True  # type: ignore[attr-defined]
    assert live_obs[2]._enabled is True  # type: ignore[attr-defined]

    upload_obs = build_observers(state, cam, live=False, alerts_enabled=False)
    assert [type(o) for o in upload_obs] == [HeatmapObserver, TimelineObserver, AlertObserver]
    assert upload_obs[2]._broadcast is False  # type: ignore[attr-defined]
    assert upload_obs[2]._enabled is False  # type: ignore[attr-defined]

    # Each call creates independent instances
    live_obs2 = build_observers(state, cam, live=True, alerts_enabled=True)
    assert all(a is not b for a, b in zip(live_obs, live_obs2, strict=True))


async def _run_core_loop(
    tmp_path: Path,
    *,
    enrolled_identity: int | None,
    status: WatchlistStatus = WatchlistStatus.SUSPECT,
):
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=1,
        TRACK_MIN_HITS=2,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
        ALERT_COOLDOWN_SECONDS=60,
        CRITICAL_SIMILARITY=0.75,
    )
    for d in (settings.db_dir, settings.snapshots_dir, settings.embeddings_dir, settings.uploads_dir):
        d.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    face_engine = StubFaceEngine()

    person_id = None
    async with sf() as session:
        cam = Camera(name="Main Gate", location="Front", zone="Entry")
        session.add(cam)
        if enrolled_identity is not None:
            person = Person(name="Victor", watchlist_status=status)
            session.add(person)
            await session.flush()
            vec = face_engine.embed(make_face_image(identity=enrolled_identity, variant=0))
            assert vec is not None
            person.embedding_path = str(save_embedding(settings, person.id, vec))
            person_id = person.id
        await session.commit()
        cam_id = cam.id

    gallery = Gallery(settings)
    await gallery.refresh(sf)
    ws_mgr = ConnectionManager()
    fake_ws = FakeWebSocket()
    await ws_mgr.connect(fake_ws)
    fake_ws.sent.clear()

    box = Box(40, 20, 140, 180, 0.92)
    paint_id = enrolled_identity if enrolled_identity is not None else 99
    frame = frame_with_people(320, 240, [(box, paint_id, 50)])
    video_file = tmp_path / "loop.mp4"
    video_file.write_bytes(b"vid")

    cam_ctx = CameraContext(id=cam_id, name="Main Gate", location="Front", zone="Entry")
    state = SimpleNamespace(settings=settings, session_factory=sf, ws_manager=ws_mgr)
    observers = build_observers(state, cam_ctx, live=True, alerts_enabled=True)

    eof = asyncio.Event()

    async def _sleep(delay: float) -> None:
        if delay == 2.0:
            eof.set()
            await asyncio.sleep(60)
        await asyncio.sleep(0)

    proc = LiveStreamProcessor(
        camera=cam_ctx,
        stream_url=str(video_file),
        settings=settings,
        session_factory=sf,
        detector=StubDetector(script=[[box] for _ in range(5)]),
        face_engine=face_engine,
        gallery=gallery,
        ws_manager=ws_mgr,
        manager=None,
        observers=observers,
        capture_factory=lambda _s: FakeCapture(frames=[frame] * 5, fps=100.0),
        sleep=_sleep,
    )
    await proc.start()
    await asyncio.wait_for(eof.wait(), timeout=3.0)

    async with sf() as session:
        tl_while_running = (await session.execute(select(TimelineEvent))).scalars().all()

    await proc.stop()

    async with sf() as session:
        dets = (await session.execute(select(Detection))).scalars().all()
        alerts = (await session.execute(select(Alert))).scalars().all()
        tl_after_stop = (await session.execute(select(TimelineEvent))).scalars().all()
        cells = (await session.execute(select(HeatmapCell))).scalars().all()

    await engine.dispose()
    ws_messages = [json.loads(m) for m in fake_ws.sent]
    return person_id, dets, alerts, tl_while_running, tl_after_stop, cells, ws_messages


@pytest.mark.asyncio
async def test_enrolled_watchlisted_person_produces_detection_alert_timeline_and_heatmap(
    tmp_path: Path,
) -> None:
    """Full live loop records detections, 1 critical alert + WS msg, heatmap, and open->closed timeline."""
    pid, dets, alerts, tl_open, tl_closed, cells, ws_msgs = await _run_core_loop(
        tmp_path,
        enrolled_identity=7,
        status=WatchlistStatus.SUSPECT,
    )
    assert pid is not None
    assert len(dets) == 4  # confirmed on frames 2..5
    assert all(d.person_id == pid and d.is_watchlist_hit for d in dets)

    assert len(alerts) == 1
    assert alerts[0].severity == AlertSeverity.CRITICAL
    assert alerts[0].message == "SUSPECT — Victor detected at Main Gate (Entry)"

    ws_alerts = [m for m in ws_msgs if m["type"] == "alert"]
    assert len(ws_alerts) == 1
    assert ws_alerts[0]["data"]["alert_id"] == alerts[0].id
    assert ws_alerts[0]["data"]["severity"] == "critical"

    assert len(cells) >= 1
    assert sum(c.count for c in cells) == 4

    assert len(tl_open) == 1 and tl_open[0].exited_at is None
    assert len(tl_closed) == 1
    assert tl_closed[0].exited_at is not None
    assert tl_closed[0].duration_seconds is not None and tl_closed[0].duration_seconds >= 0.0


@pytest.mark.asyncio
async def test_unknown_person_produces_detections_and_heatmap_but_no_alert_or_timeline(
    tmp_path: Path,
) -> None:
    """Unknown tracks create detections and heatmap counts, never alerts or timeline events."""
    _pid, dets, alerts, tl_open, tl_closed, cells, ws_msgs = await _run_core_loop(
        tmp_path,
        enrolled_identity=None,
    )
    assert len(dets) == 4
    assert all(d.person_id is None and not d.is_watchlist_hit for d in dets)
    assert alerts == []
    assert [m for m in ws_msgs if m["type"] == "alert"] == []
    assert tl_open == [] and tl_closed == []
    assert sum(c.count for c in cells) == 4
