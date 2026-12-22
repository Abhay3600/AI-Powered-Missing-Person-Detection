"""Tests for AlertObserver (FR-ALR-01..04, T-24, T-25)."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Alert, AlertSeverity, Camera, Detection, Person, WatchlistStatus
from app.services.alerts import AlertObserver
from app.services.gallery import Gallery, GalleryMatch
from app.services.interfaces import Box
from app.services.pipeline import FrameAnalysis, FramePipeline, TrackObservation
from app.services.recorder import CameraContext, DetectionRecorder, RecordedDetection
from app.services.ws_manager import ConnectionManager
from sqlalchemy import select

from tests.stubs import FakeWebSocket, StubDetector, StubFaceEngine, expected_similarity

BASE_TS = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017


def _rec(
    det_id: int,
    track_id: int,
    ts: datetime,
    person: tuple[int, str, WatchlistStatus, float] | None,
    snap: str | None = "cam1_deadbeef.jpg",
) -> RecordedDetection:
    match = (
        GalleryMatch(person[0], person[1], person[2], person[3]) if person is not None else None
    )
    obs = TrackObservation(
        track_id=track_id,
        box=Box(10, 10, 60, 120, 0.9),
        detector_confidence=0.9,
        match=match,
        match_similarity=person[3] if person is not None else 0.0,
        embedded_this_frame=False,
        identity_changed=False,
        is_first_emission=False,
        person_crop=np.zeros((20, 20, 3), dtype=np.uint8),
    )
    return RecordedDetection(
        detection_id=det_id,
        track_id=track_id,
        timestamp=ts,
        observation=obs,
        snapshot_path=snap,
    )


def _analysis() -> FrameAnalysis:
    return FrameAnalysis(
        frame_width=640,
        frame_height=360,
        observations=[],
        raw_detection_count=0,
        skipped_degenerate=0,
        detect_ms=0.0,
        embed_ms=0.0,
    )


async def _seed_db(tmp_path: Path, **overrides):
    overrides.setdefault("ALERT_COOLDOWN_SECONDS", 60)
    overrides.setdefault("CRITICAL_SIMILARITY", 0.75)
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        **overrides,
    )
    settings.db_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    async with sf() as session:
        c1 = Camera(name="Gate 1", zone="Entry")
        c2 = Camera(name="Gate 2", zone=None)
        p_miss = Person(name="Maya", watchlist_status=WatchlistStatus.MISSING)
        p_poi = Person(name="Omar", watchlist_status=WatchlistStatus.PERSON_OF_INTEREST)
        p_susp = Person(name="Victor", watchlist_status=WatchlistStatus.SUSPECT)
        p_none = Person(name="Nora", watchlist_status=WatchlistStatus.NONE)
        session.add_all([c1, c2, p_miss, p_poi, p_susp, p_none])
        await session.commit()
        ids = (c1.id, c2.id, p_miss.id, p_poi.id, p_susp.id, p_none.id)
    return settings, engine, sf, ids


@pytest.mark.asyncio
async def test_T24_severity_rules(tmp_path: Path) -> None:
    """Verify exact severity mapping including CRITICAL_SIMILARITY boundary."""
    settings, engine, sf, (c1, c2, p_miss, p_poi, p_susp, p_none) = await _seed_db(tmp_path)
    try:
        cam1 = CameraContext(id=c1, name="Gate 1", zone="Entry")
        cam2 = CameraContext(id=c2, name="Gate 2", zone=None)
        obs = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)

        async with sf() as session:
            await obs.on_recorded(
                session,
                cam1,
                [
                    _rec(1, 1, BASE_TS, None),
                    _rec(2, 2, BASE_TS, (p_none, "Nora", WatchlistStatus.NONE, 0.99)),
                    _rec(3, 3, BASE_TS, (p_miss, "Maya", WatchlistStatus.MISSING, 0.95)),
                    _rec(4, 4, BASE_TS, (p_poi, "Omar", WatchlistStatus.PERSON_OF_INTEREST, 0.95)),
                    _rec(5, 5, BASE_TS, (p_susp, "Victor", WatchlistStatus.SUSPECT, expected_similarity(50))),
                ],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(Alert).order_by(Alert.id))).scalars().all()
        assert [(r.person_id, r.severity) for r in rows] == [
            (p_miss, AlertSeverity.HIGH),
            (p_poi, AlertSeverity.HIGH),
            (p_susp, AlertSeverity.CRITICAL),
        ]

        # Suspect at ~0.707 < 0.75 -> high
        obs2 = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        async with sf() as session:
            await obs2.on_recorded(
                session,
                cam2,
                [_rec(6, 1, BASE_TS, (p_susp, "Victor", WatchlistStatus.SUSPECT, expected_similarity(100)))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()

        # Override CRITICAL_SIMILARITY=0.70 -> same 0.707 becomes critical
        low_thresh = settings.model_copy(update={"CRITICAL_SIMILARITY": 0.70})
        obs3 = AlertObserver(low_thresh, ws_manager=None, broadcast=False, enabled=True)
        async with sf() as session:
            await obs3.on_recorded(
                session,
                cam2,
                [
                    _rec(
                        7,
                        1,
                        BASE_TS + timedelta(seconds=120),
                        (p_susp, "Victor", WatchlistStatus.SUSPECT, expected_similarity(100)),
                    )
                ],
                _analysis(),
                BASE_TS + timedelta(seconds=120),
            )
            await session.commit()

        async with sf() as session:
            cam2_rows = (
                await session.execute(select(Alert).where(Alert.camera_id == c2).order_by(Alert.id))
            ).scalars().all()
        assert [r.severity for r in cam2_rows] == [AlertSeverity.HIGH, AlertSeverity.CRITICAL]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_title_message_and_snapshot_format(tmp_path: Path) -> None:
    """Verify title, message (with PERSON OF INTEREST and missing zone), and triggered_at."""
    settings, engine, sf, (c1, c2, _pm, p_poi, _ps, _pn) = await _seed_db(tmp_path)
    try:
        obs1 = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        obs2 = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        async with sf() as session:
            await obs1.on_recorded(
                session,
                CameraContext(id=c1, name="Gate 1", zone="Entry"),
                [_rec(1, 1, BASE_TS, (p_poi, "Omar", WatchlistStatus.PERSON_OF_INTEREST, 0.8), "snap1.jpg")],
                _analysis(),
                BASE_TS,
            )
            await obs2.on_recorded(
                session,
                CameraContext(id=c2, name="Gate 2", zone=None),
                [
                    _rec(
                        2,
                        1,
                        BASE_TS + timedelta(seconds=5),
                        (p_poi, "Omar", WatchlistStatus.PERSON_OF_INTEREST, 0.8),
                        "snap2.jpg",
                    )
                ],
                _analysis(),
                BASE_TS + timedelta(seconds=5),
            )
            await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(Alert).order_by(Alert.id))).scalars().all()
        assert rows[0].title == "Watchlist Match: Omar"
        assert rows[0].message == "PERSON OF INTEREST — Omar detected at Gate 1 (Entry)"
        assert rows[0].snapshot_path == "snap1.jpg"
        assert rows[0].triggered_at == BASE_TS
        assert rows[0].is_acknowledged is False

        assert rows[1].message == "PERSON OF INTEREST — Omar detected at Gate 2"
        assert "(" not in rows[1].message
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_T25_cooldown_and_two_tracks_same_frame(tmp_path: Path) -> None:
    """100 hits inside cooldown -> 1 alert; after cooldown -> 2nd; independent per person/camera."""
    settings, engine, sf, (c1, c2, p_miss, p_poi, _ps, _pn) = await _seed_db(
        tmp_path,
        ALERT_COOLDOWN_SECONDS=60,
    )
    try:
        obs1 = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        obs2 = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        cam1 = CameraContext(id=c1, name="Gate 1", zone="Entry")
        cam2 = CameraContext(id=c2, name="Gate 2")

        async with sf() as session:
            # Two tracks for same person in frame 0 -> 1 alert
            await obs1.on_recorded(
                session,
                cam1,
                [
                    _rec(1, 1, BASE_TS, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8)),
                    _rec(2, 2, BASE_TS, (p_miss, "Maya", WatchlistStatus.MISSING, 0.9)),
                ],
                _analysis(),
                BASE_TS,
            )
            for i in range(1, 100):
                ts = BASE_TS + timedelta(seconds=i * 0.5)  # 0.5s..49.5s < 60s
                await obs1.on_recorded(
                    session,
                    cam1,
                    [_rec(10 + i, 1, ts, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                    _analysis(),
                    ts,
                )
            # Different person on same camera alerts independently
            await obs1.on_recorded(
                session,
                cam1,
                [_rec(200, 3, BASE_TS + timedelta(seconds=10), (p_poi, "Omar", WatchlistStatus.PERSON_OF_INTEREST, 0.8))],
                _analysis(),
                BASE_TS + timedelta(seconds=10),
            )
            # Same person on another camera alerts independently
            await obs2.on_recorded(
                session,
                cam2,
                [_rec(201, 1, BASE_TS + timedelta(seconds=10), (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS + timedelta(seconds=10),
            )
            # After cooldown expires on cam1 -> 2nd alert for Maya
            await obs1.on_recorded(
                session,
                cam1,
                [_rec(202, 1, BASE_TS + timedelta(seconds=60), (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS + timedelta(seconds=60),
            )
            await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(Alert))).scalars().all()
        assert len(rows) == 4
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_cooldown_seeded_from_existing_db_alert(tmp_path: Path) -> None:
    """Fresh AlertObserver seeds cooldown from max(triggered_at) in DB per (person, camera)."""
    settings, engine, sf, (c1, _c2, p_miss, _pp, _ps, _pn) = await _seed_db(tmp_path)
    try:
        async with sf() as session:
            session.add(
                Alert(
                    person_id=p_miss,
                    camera_id=c1,
                    severity=AlertSeverity.HIGH,
                    title="Watchlist Match: Maya",
                    message="prev",
                    triggered_at=BASE_TS,
                )
            )
            await session.commit()

        cam = CameraContext(id=c1, name="Gate 1")
        obs = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        async with sf() as session:
            await obs.on_recorded(
                session,
                cam,
                [_rec(1, 1, BASE_TS + timedelta(seconds=30), (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS + timedelta(seconds=30),
            )
            await obs.on_recorded(
                session,
                cam,
                [_rec(2, 1, BASE_TS + timedelta(seconds=65), (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS + timedelta(seconds=65),
            )
            await session.commit()

        async with sf() as session:
            rows = (await session.execute(select(Alert).order_by(Alert.id))).scalars().all()
        assert len(rows) == 2
        assert rows[1].triggered_at == BASE_TS + timedelta(seconds=65)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_broadcast_commit_rollback_failure_and_disabled(tmp_path: Path) -> None:
    """Broadcast fires only post-commit; failure keeps DB row; rollback suppresses both; disabled no-ops."""
    settings, engine, sf, (c1, _c2, p_miss, _pp, _ps, _pn) = await _seed_db(tmp_path)
    try:
        ws_mgr = ConnectionManager()
        ws = FakeWebSocket()
        await ws_mgr.connect(ws)
        ws.sent.clear()

        cam = CameraContext(id=c1, name="Gate 1", zone="Entry")

        # 1) Disabled writes nothing and broadcasts nothing
        disabled = AlertObserver(settings, ws_mgr, broadcast=True, enabled=False)
        async with sf() as session:
            actions = await disabled.on_recorded(
                session,
                cam,
                [_rec(1, 1, BASE_TS, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()
        assert actions == []
        assert ws.sent == []

        # 2) broadcast=False stores row without WS actions
        silent = AlertObserver(settings, ws_mgr, broadcast=False, enabled=True)
        async with sf() as session:
            actions = await silent.on_recorded(
                session,
                cam,
                [_rec(2, 1, BASE_TS, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                BASE_TS,
            )
            await session.commit()
        assert actions == []
        assert ws.sent == []

        # 3) Live broadcast succeeds with exact SRS 8.2 shape
        live_obs = AlertObserver(settings, ws_mgr, broadcast=True, enabled=True)
        ts_ok = BASE_TS + timedelta(seconds=120)
        async with sf() as session:
            actions = await live_obs.on_recorded(
                session,
                cam,
                [_rec(3, 1, ts_ok, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8), "hit.jpg")],
                _analysis(),
                ts_ok,
            )
            await session.commit()
        for act in actions:
            await act()

        assert len(ws.sent) == 1
        msg = json.loads(ws.sent[0])
        assert set(msg.keys()) == {"type", "data"}
        assert msg["type"] == "alert"
        assert set(msg["data"].keys()) == {
            "alert_id",
            "person_id",
            "person_name",
            "camera_id",
            "severity",
            "message",
            "snapshot_path",
        }
        assert msg["data"]["snapshot_path"] == "hit.jpg"

        # 4) Failing WS broadcast does not remove the committed DB alert
        ws.raise_on_send = RuntimeError("ws dead")
        ts_fail_ws = BASE_TS + timedelta(seconds=240)
        async with sf() as session:
            actions = await live_obs.on_recorded(
                session,
                cam,
                [_rec(4, 1, ts_fail_ws, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                _analysis(),
                ts_fail_ws,
            )
            await session.commit()
        for act in actions:
            await act()
        async with sf() as session:
            assert len((await session.execute(select(Alert))).scalars().all()) == 3

        # 5) Rollback via later observer raising suppresses both DB alert and WS broadcast
        ws_ok = FakeWebSocket()
        await ws_mgr.connect(ws_ok)
        ws_ok.sent.clear()

        class _BoomObserver:
            async def on_recorded(self, _s, _c, _r, _a, _t):
                raise RuntimeError("later observer boom")

        pipeline = FramePipeline(
            settings=settings,
            detector=StubDetector(script=[[Box(10, 10, 60, 120, 0.9)]]),
            face_engine=StubFaceEngine(),
            gallery=Gallery(settings),
            session_factory=sf,
            recorder=DetectionRecorder(settings, observers=[live_obs, _BoomObserver()]),
            camera=cam,
        )
        # Seed a direct rollback check using the same AlertObserver + BoomObserver flow
        ts_rb = BASE_TS + timedelta(seconds=360)
        with pytest.raises(RuntimeError, match="later observer boom"):
            async with sf() as session:
                try:
                    await live_obs.on_recorded(
                        session,
                        cam,
                        [_rec(5, 1, ts_rb, (p_miss, "Maya", WatchlistStatus.MISSING, 0.8))],
                        _analysis(),
                        ts_rb,
                    )
                    await _BoomObserver().on_recorded(session, cam, [], _analysis(), ts_rb)
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise

        async with sf() as session:
            assert len((await session.execute(select(Alert))).scalars().all()) == 3
        assert ws_ok.sent == []
        _ = pipeline
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_hits_are_flagged_on_detections_even_during_cooldown(tmp_path: Path) -> None:
    """Detection.is_watchlist_hit stays True on subsequent hits suppressed by alert cooldown."""
    settings, engine, sf, (c1, _c2, p_miss, _pp, _ps, _pn) = await _seed_db(
        tmp_path,
        ALERT_COOLDOWN_SECONDS=60,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    try:
        cam = CameraContext(id=c1, name="Gate 1")
        alert_obs = AlertObserver(settings, ws_manager=None, broadcast=False, enabled=True)
        recorder = DetectionRecorder(settings, observers=[alert_obs])

        obs = TrackObservation(
            track_id=1,
            box=Box(10, 10, 60, 120, 0.9),
            detector_confidence=0.9,
            match=GalleryMatch(p_miss, "Maya", WatchlistStatus.MISSING, 0.85),
            match_similarity=0.85,
            embedded_this_frame=False,
            identity_changed=False,
            is_first_emission=False,
            person_crop=np.zeros((20, 20, 3), dtype=np.uint8),
        )
        analysis = FrameAnalysis(
            frame_width=640,
            frame_height=360,
            observations=[obs],
            raw_detection_count=1,
            skipped_degenerate=0,
            detect_ms=0.0,
            embed_ms=0.0,
        )
        for i in range(3):
            ts = BASE_TS + timedelta(seconds=i)
            async with sf() as session:
                recorded = await recorder.record(session, cam, analysis, ts)
                await alert_obs.on_recorded(session, cam, recorded, analysis, ts)
                await session.commit()

        async with sf() as session:
            dets = (await session.execute(select(Detection))).scalars().all()
            alerts = (await session.execute(select(Alert))).scalars().all()
        assert len(dets) == 3
        assert all(d.is_watchlist_hit for d in dets)
        assert len(alerts) == 1
    finally:
        await engine.dispose()
