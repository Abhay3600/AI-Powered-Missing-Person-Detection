"""Integration tests for Step 15 Analytics API endpoints."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from app.api.deps import get_now
from app.config import Settings
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    CameraStatus,
    Detection,
    Person,
    WatchlistStatus,
)
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery
from app.services.interfaces import Box
from app.services.observers import build_observers
from app.services.recorder import CameraContext
from app.services.stream_processor import LiveStreamProcessor
from app.services.ws_manager import ConnectionManager
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import event

from tests.stubs import (
    FakeCapture,
    FakeWebSocket,
    StubDetector,
    StubFaceEngine,
    frame_with_people,
    make_face_image,
)

FIXED_NOW = datetime(2026, 12, 22, 12, 34, 56, tzinfo=timezone.utc)  # noqa: UP017


def _set_now(app: FastAPI, dt: datetime) -> None:
    app.dependency_overrides[get_now] = lambda: dt


def _det(
    camera_id: int,
    timestamp: datetime,
    *,
    person_id: int | None = None,
    track_id: int = 1,
    is_watchlist_hit: bool = False,
) -> Detection:
    return Detection(
        camera_id=camera_id,
        person_id=person_id,
        track_id=track_id,
        timestamp=timestamp,
        bbox_x1=0.0,
        bbox_y1=0.0,
        bbox_x2=50.0,
        bbox_y2=100.0,
        detector_confidence=0.9,
        match_similarity=0.85 if person_id is not None else 0.0,
        is_watchlist_hit=is_watchlist_hit,
    )


@pytest.mark.asyncio
async def test_T28_dashboard_counts(app: FastAPI, client: AsyncClient) -> None:
    """Assert exact 11 FR-AN-01 counts excluding inactive persons and virtual cameras."""
    _set_now(app, FIXED_NOW)
    today_midnight = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    async with app.state.session_factory() as session:
        p_none = Person(name="A", watchlist_status=WatchlistStatus.NONE, is_active=True)
        p_miss = Person(name="B", watchlist_status=WatchlistStatus.MISSING, is_active=True)
        p_susp = Person(name="C", watchlist_status=WatchlistStatus.SUSPECT, is_active=True)
        p_poi = Person(name="D", watchlist_status=WatchlistStatus.PERSON_OF_INTEREST, is_active=True)
        p_inact = Person(name="Old", watchlist_status=WatchlistStatus.SUSPECT, is_active=False)
        session.add_all([p_none, p_miss, p_susp, p_poi, p_inact])

        c_active = Camera(name="Active", status=CameraStatus.ACTIVE, is_virtual=False)
        c_inactive = Camera(name="Inactive", status=CameraStatus.INACTIVE, is_virtual=False)
        c_error = Camera(name="Err", status=CameraStatus.ERROR, is_virtual=False)
        c_virtual = Camera(name="Upload", status=CameraStatus.INACTIVE, is_virtual=True)
        session.add_all([c_active, c_inactive, c_error, c_virtual])
        await session.flush()

        session.add_all(
            [
                Alert(
                    person_id=p_miss.id,
                    camera_id=c_active.id,
                    severity=AlertSeverity.HIGH,
                    title="t1",
                    message="m1",
                    triggered_at=today_midnight + timedelta(hours=2),
                    is_acknowledged=False,
                ),
                Alert(
                    person_id=p_susp.id,
                    camera_id=c_virtual.id,
                    severity=AlertSeverity.CRITICAL,
                    title="t2",
                    message="m2",
                    triggered_at=today_midnight + timedelta(hours=5),
                    is_acknowledged=True,
                ),
                Alert(
                    person_id=p_poi.id,
                    camera_id=c_active.id,
                    severity=AlertSeverity.HIGH,
                    title="t3",
                    message="m3",
                    triggered_at=today_midnight - timedelta(days=1),
                    is_acknowledged=False,
                ),
                _det(c_active.id, FIXED_NOW - timedelta(minutes=15), person_id=p_miss.id, is_watchlist_hit=True),
                _det(c_virtual.id, FIXED_NOW - timedelta(minutes=30), person_id=p_susp.id, is_watchlist_hit=True),
                _det(c_active.id, today_midnight + timedelta(hours=1)),
                _det(c_active.id, today_midnight - timedelta(hours=2)),
            ]
        )
        await session.commit()

    resp = await client.get("/api/v1/analytics/dashboard")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {
        "total_persons",
        "watchlisted_persons",
        "missing_persons",
        "suspects",
        "persons_of_interest",
        "active_cameras",
        "total_cameras",
        "alerts_today",
        "unacknowledged_alerts",
        "detections_today",
        "detections_last_hour",
    }
    assert body == {
        "total_persons": 4,
        "watchlisted_persons": 3,
        "missing_persons": 1,
        "suspects": 1,
        "persons_of_interest": 1,
        "active_cameras": 1,
        "total_cameras": 3,
        "alerts_today": 2,
        "unacknowledged_alerts": 2,
        "detections_today": 3,
        "detections_last_hour": 2,
    }


@pytest.mark.asyncio
async def test_dashboard_boundaries_and_tz_offset(app: FastAPI, client: AsyncClient) -> None:
    """Verify exact midnight/last-hour boundaries and tz_offset_minutes handling."""
    _set_now(app, FIXED_NOW)
    midnight = datetime(2026, 12, 22, 0, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    ist_midnight_utc = datetime(2026, 12, 21, 18, 30, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        cam = Camera(name="B", status=CameraStatus.ACTIVE)
        session.add(cam)
        await session.flush()
        session.add_all(
            [
                _det(cam.id, midnight),
                _det(cam.id, midnight - timedelta(seconds=1)),
                _det(cam.id, FIXED_NOW - timedelta(hours=1)),
                _det(cam.id, FIXED_NOW - timedelta(hours=1, seconds=1)),
                _det(cam.id, ist_midnight_utc),
                _det(cam.id, ist_midnight_utc - timedelta(seconds=1)),
            ]
        )
        await session.commit()

    utc_body = (await client.get("/api/v1/analytics/dashboard")).json()
    assert utc_body["detections_today"] == 3  # midnight, now-1h, now-1h-1s
    assert utc_body["detections_last_hour"] == 1  # exactly now-1h

    ist_body = (await client.get("/api/v1/analytics/dashboard", params={"tz_offset_minutes": 330})).json()
    assert ist_body["detections_today"] == 5  # everything >= 18:30Z prev day

    assert (await client.get("/api/v1/analytics/dashboard", params={"tz_offset_minutes": 841})).status_code == 422
    assert (await client.get("/api/v1/analytics/dashboard", params={"tz_offset_minutes": -841})).status_code == 422


@pytest.mark.asyncio
async def test_dashboard_empty_and_query_count_bounded(app: FastAPI, client: AsyncClient) -> None:
    """Empty DB returns all zeros; dashboard executes <= 4 SQL statements."""
    _set_now(app, FIXED_NOW)
    queries = 0

    def _count(_conn, _cur, _stmt, _params, _ctx, _many):
        nonlocal queries
        queries += 1

    event.listen(app.state.engine.sync_engine, "before_cursor_execute", _count)
    try:
        resp = await client.get("/api/v1/analytics/dashboard")
    finally:
        event.remove(app.state.engine.sync_engine, "before_cursor_execute", _count)

    assert resp.status_code == 200
    assert all(val == 0 for val in resp.json().values())
    assert queries <= 4


@pytest.mark.asyncio
async def test_detection_timeline_hour_day_offset_and_validation(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """Hour/day buckets are zero-filled, ascending, Z-suffixed, offset-aware, and validated."""
    _set_now(app, FIXED_NOW)
    async with app.state.session_factory() as session:
        cam = Camera(name="TL")
        session.add(cam)
        await session.flush()
        session.add_all(
            [
                _det(cam.id, datetime(2026, 12, 22, 12, 10, 0, tzinfo=timezone.utc)),  # noqa: UP017
                _det(cam.id, datetime(2026, 12, 22, 12, 30, 0, tzinfo=timezone.utc)),  # noqa: UP017
                _det(cam.id, datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)),  # noqa: UP017
                _det(cam.id, datetime(2026, 12, 21, 18, 30, 0, tzinfo=timezone.utc)),  # noqa: UP017
            ]
        )
        await session.commit()

    hr_resp = await client.get("/api/v1/analytics/detections/timeline", params={"hours": 4, "granularity": "hour"})
    assert hr_resp.status_code == 200
    hr = hr_resp.json()
    assert len(hr) == 4
    assert [b["bucket"] for b in hr] == [
        "2026-12-22T09:00:00Z",
        "2026-12-22T10:00:00Z",
        "2026-12-22T11:00:00Z",
        "2026-12-22T12:00:00Z",
    ]
    assert [b["count"] for b in hr] == [0, 1, 0, 2]

    day_utc = (
        await client.get("/api/v1/analytics/detections/timeline", params={"hours": 24, "granularity": "day"})
    ).json()
    assert [b["bucket"] for b in day_utc] == ["2026-12-21T00:00:00Z", "2026-12-22T00:00:00Z"]
    assert [b["count"] for b in day_utc] == [1, 3]

    day_ist = (
        await client.get(
            "/api/v1/analytics/detections/timeline",
            params={"hours": 24, "granularity": "day", "tz_offset_minutes": 330},
        )
    ).json()
    assert day_ist[-1]["bucket"] == "2026-12-21T18:30:00Z"
    assert day_ist[-1]["count"] == 4

    assert (await client.get("/api/v1/analytics/detections/timeline", params={"hours": 0})).status_code == 422
    assert (await client.get("/api/v1/analytics/detections/timeline", params={"hours": 169})).status_code == 422
    assert (await client.get("/api/v1/analytics/detections/timeline", params={"granularity": "week"})).status_code == 422


@pytest.mark.asyncio
async def test_watchlist_activity_and_query_count(app: FastAPI, client: AsyncClient) -> None:
    """Only active watchlisted returned; window limits count only; last_seen all-time; <= 3 queries."""
    _set_now(app, FIXED_NOW)
    async with app.state.session_factory() as session:
        c1 = Camera(name="East Gate")
        c2 = Camera(name="West Gate")
        p_recent = Person(name="Zoe", watchlist_status=WatchlistStatus.MISSING)
        p_old = Person(name="Ben", watchlist_status=WatchlistStatus.SUSPECT)
        p_zero = Person(name="Amy", watchlist_status=WatchlistStatus.PERSON_OF_INTEREST)
        p_none = Person(name="NoneGuy", watchlist_status=WatchlistStatus.NONE)
        p_del = Person(name="Deleted", watchlist_status=WatchlistStatus.SUSPECT, is_active=False)
        session.add_all([c1, c2, p_recent, p_old, p_zero, p_none, p_del])
        await session.flush()

        session.add_all(
            [
                _det(c1.id, FIXED_NOW - timedelta(days=1), person_id=p_recent.id, is_watchlist_hit=True),
                _det(c2.id, FIXED_NOW - timedelta(hours=2), person_id=p_recent.id, is_watchlist_hit=True),
                _det(c1.id, FIXED_NOW - timedelta(days=20), person_id=p_old.id, is_watchlist_hit=True),
                _det(c1.id, FIXED_NOW - timedelta(hours=1), person_id=p_del.id, is_watchlist_hit=True),
            ]
        )
        await session.commit()

    queries = 0

    def _count(_conn, _cur, _stmt, _params, _ctx, _many):
        nonlocal queries
        queries += 1

    event.listen(app.state.engine.sync_engine, "before_cursor_execute", _count)
    try:
        resp = await client.get("/api/v1/analytics/watchlist/activity", params={"days": 7})
    finally:
        event.remove(app.state.engine.sync_engine, "before_cursor_execute", _count)

    assert resp.status_code == 200
    assert queries <= 3
    rows = resp.json()
    assert [r["name"] for r in rows] == ["Zoe", "Ben", "Amy"]
    assert rows[0]["detection_count"] == 2
    assert rows[0]["last_camera"] == "West Gate"
    assert rows[1]["detection_count"] == 0
    assert rows[1]["last_camera"] == "East Gate"
    assert rows[1]["last_seen"] is not None
    assert rows[2]["detection_count"] == 0
    assert rows[2]["last_seen"] is None
    assert rows[2]["last_camera"] is None

    assert (await client.get("/api/v1/analytics/watchlist/activity", params={"days": 0})).status_code == 422
    assert (await client.get("/api/v1/analytics/watchlist/activity", params={"days": 31})).status_code == 422


@pytest.mark.asyncio
async def test_alerts_recent_and_acknowledge(app: FastAPI, client: AsyncClient) -> None:
    """Verify alert filtering, deleted camera/person joins, idempotent & concurrent acknowledge."""
    t1 = FIXED_NOW - timedelta(minutes=10)
    t2 = FIXED_NOW - timedelta(minutes=5)
    t3 = FIXED_NOW - timedelta(minutes=1)
    _set_now(app, t2)

    async with app.state.session_factory() as session:
        cam = Camera(name="Lobby")
        p_del = Person(name="Ghost", watchlist_status=WatchlistStatus.SUSPECT, is_active=False)
        session.add_all([cam, p_del])
        await session.flush()
        a1 = Alert(
            person_id=p_del.id,
            camera_id=cam.id,
            severity=AlertSeverity.HIGH,
            title="T1",
            message="M1",
            triggered_at=t1,
            is_acknowledged=True,
            acknowledged_at=t1,
        )
        a2 = Alert(
            person_id=p_del.id,
            camera_id=None,
            severity=AlertSeverity.CRITICAL,
            title="T2",
            message="M2",
            triggered_at=t3,
            is_acknowledged=False,
        )
        session.add_all([a1, a2])
        await session.commit()
        a2_id = a2.id

    all_alerts = (await client.get("/api/v1/analytics/alerts/recent")).json()
    assert [a["id"] for a in all_alerts] == [a2_id, a1.id]
    assert all_alerts[0]["person_name"] == "Ghost"
    assert all_alerts[0]["camera_name"] is None
    assert all_alerts[1]["camera_name"] == "Lobby"

    crit = (
        await client.get(
            "/api/v1/analytics/alerts/recent",
            params={"severity": "critical", "unacknowledged_only": "true"},
        )
    ).json()
    assert [a["id"] for a in crit] == [a2_id]

    assert (await client.get("/api/v1/analytics/alerts/recent", params={"limit": 0})).status_code == 422
    assert (await client.get("/api/v1/analytics/alerts/recent", params={"limit": 101})).status_code == 422
    assert (await client.get("/api/v1/analytics/alerts/recent", params={"severity": "bogus"})).status_code == 422

    assert (await client.post("/api/v1/analytics/alerts/99999/acknowledge")).status_code == 404
    assert (await client.post("/api/v1/analytics/alerts/abc/acknowledge")).status_code == 422

    # Concurrent acknowledges keep one timestamp
    acks = await asyncio.gather(
        *[client.post(f"/api/v1/analytics/alerts/{a2_id}/acknowledge") for _ in range(5)]
    )
    assert all(r.status_code == 200 for r in acks)
    first_ts = acks[0].json()["acknowledged_at"]
    assert first_ts.endswith("Z")
    assert all(r.json()["acknowledged_at"] == first_ts for r in acks)

    # Repeat acknowledge later does not overwrite first acknowledged_at
    _set_now(app, FIXED_NOW + timedelta(hours=2))
    again = await client.post(f"/api/v1/analytics/alerts/{a2_id}/acknowledge")
    assert again.status_code == 200
    assert again.json()["acknowledged_at"] == first_ts

    dash = (await client.get("/api/v1/analytics/dashboard")).json()
    assert dash["unacknowledged_alerts"] == 0


@pytest.mark.asyncio
async def test_camera_activity_summary(app: FastAPI, client: AsyncClient) -> None:
    """Includes zero-activity cameras, respects window/hits/virtual flag, sorts correctly."""
    _set_now(app, FIXED_NOW)
    async with app.state.session_factory() as session:
        c1 = Camera(name="Beta", status=CameraStatus.ACTIVE, zone="Z1", location="L1")
        c2 = Camera(name="Alpha", status=CameraStatus.INACTIVE, zone="Z2", location="L2")
        c3 = Camera(name="Zero", status=CameraStatus.ERROR, zone="Z3", location="L3")
        cv = Camera(name="Virt", status=CameraStatus.INACTIVE, is_virtual=True)
        session.add_all([c1, c2, c3, cv])
        await session.flush()

        session.add_all(
            [
                _det(c1.id, FIXED_NOW - timedelta(hours=1), is_watchlist_hit=True),
                _det(c1.id, FIXED_NOW - timedelta(hours=2), is_watchlist_hit=False),
                _det(c1.id, FIXED_NOW - timedelta(hours=30), is_watchlist_hit=True),  # outside 24h
                _det(c2.id, FIXED_NOW - timedelta(hours=1), is_watchlist_hit=False),
                _det(cv.id, FIXED_NOW - timedelta(hours=1), is_watchlist_hit=True),
            ]
        )
        await session.commit()

    rows = (await client.get("/api/v1/analytics/cameras/activity-summary", params={"hours": 24})).json()
    assert [r["name"] for r in rows] == ["Beta", "Alpha", "Zero"]
    assert rows[0]["detections"] == 2 and rows[0]["watchlist_hits"] == 1
    assert rows[0]["status"] == "active" and rows[0]["zone"] == "Z1" and rows[0]["location"] == "L1"
    assert rows[2]["detections"] == 0 and rows[2]["watchlist_hits"] == 0

    with_virt = (
        await client.get(
            "/api/v1/analytics/cameras/activity-summary",
            params={"hours": 24, "include_virtual": "true"},
        )
    ).json()
    assert len(with_virt) == 4
    assert any(r["name"] == "Virt" and r["detections"] == 1 for r in with_virt)

    assert (await client.get("/api/v1/analytics/cameras/activity-summary", params={"hours": 0})).status_code == 422
    assert (await client.get("/api/v1/analytics/cameras/activity-summary", params={"hours": 169})).status_code == 422


@pytest.mark.asyncio
async def test_all_endpoints_valid_empty_shapes(app: FastAPI, client: AsyncClient) -> None:
    """All analytics GET routes return valid empty shapes on an empty database."""
    _set_now(app, FIXED_NOW)
    assert all(v == 0 for v in (await client.get("/api/v1/analytics/dashboard")).json().values())
    assert len((await client.get("/api/v1/analytics/detections/timeline")).json()) == 24
    assert (await client.get("/api/v1/analytics/watchlist/activity")).json() == []
    assert (await client.get("/api/v1/analytics/alerts/recent")).json() == []
    assert (await client.get("/api/v1/analytics/cameras/activity-summary")).json() == []


@pytest.mark.asyncio
async def test_core_loop_data_is_visible_through_analytics(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    tmp_path: Path,
) -> None:
    """Data written by the live processor + observers surfaces cleanly across analytics APIs."""
    sf = app.state.session_factory
    face_engine = StubFaceEngine()
    async with sf() as session:
        cam = Camera(name="CoreGate", location="Main", zone="Entry", status=CameraStatus.ACTIVE)
        person = Person(name="Victor", watchlist_status=WatchlistStatus.SUSPECT)
        session.add_all([cam, person])
        await session.flush()
        vec = face_engine.embed(make_face_image(identity=7, variant=0))
        assert vec is not None
        person.embedding_path = str(save_embedding(settings, person.id, vec))
        await session.commit()
        cam_id = cam.id

    gallery = Gallery(settings)
    await gallery.refresh(sf)
    ws_mgr = ConnectionManager()
    await ws_mgr.connect(FakeWebSocket())

    box = Box(40, 20, 140, 180, 0.92)
    frame = frame_with_people(320, 240, [(box, 7, 50)])
    video_file = tmp_path / "core_analytics.mp4"
    video_file.write_bytes(b"vid")
    ctx = CameraContext(id=cam_id, name="CoreGate", location="Main", zone="Entry")
    state = SimpleNamespace(settings=settings, session_factory=sf, ws_manager=ws_mgr)
    eof = asyncio.Event()

    async def _sleep(d: float) -> None:
        if d == 2.0:
            eof.set()
            await asyncio.sleep(60)
        await asyncio.sleep(0)

    local_settings = settings.model_copy(
        update={
            "FRAME_SKIP": 1,
            "TRACK_MIN_HITS": 2,
            "DETECTION_MIN_INTERVAL_SECONDS": 0.0,
            "ALERT_COOLDOWN_SECONDS": 60,
            "CRITICAL_SIMILARITY": 0.75,
        }
    )
    state.settings = local_settings
    proc = LiveStreamProcessor(
        camera=ctx,
        stream_url=str(video_file),
        settings=local_settings,
        session_factory=sf,
        detector=StubDetector(script=[[box] for _ in range(4)]),
        face_engine=face_engine,
        gallery=gallery,
        ws_manager=ws_mgr,
        manager=None,
        observers=build_observers(state, ctx, live=True, alerts_enabled=True),
        capture_factory=lambda _s: FakeCapture(frames=[frame] * 4, fps=100.0),
        sleep=_sleep,
    )
    await proc.start()
    await asyncio.wait_for(eof.wait(), timeout=3.0)
    await proc.stop()

    dash = (await client.get("/api/v1/analytics/dashboard")).json()
    assert dash["suspects"] == 1
    assert dash["alerts_today"] == 1
    assert dash["unacknowledged_alerts"] == 1
    assert dash["detections_today"] == 3

    alerts = (await client.get("/api/v1/analytics/alerts/recent")).json()
    assert len(alerts) == 1 and alerts[0]["severity"] == "critical"

    wl = (await client.get("/api/v1/analytics/watchlist/activity")).json()
    assert len(wl) == 1 and wl[0]["name"] == "Victor" and wl[0]["detection_count"] == 3

    cs = (await client.get("/api/v1/analytics/cameras/activity-summary")).json()
    assert len(cs) == 1 and cs[0]["detections"] == 3 and cs[0]["watchlist_hits"] == 3
