"""Integration tests for Step 8 Cameras API endpoints."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    Detection,
    HeatmapCell,
    JobStatus,
    Person,
    TimelineEvent,
    VideoJob,
)
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import select

from tests.stubs import FakeCapture, FakeProcessor, StubDetector, StubFaceEngine


def _make_app_with_fakes(
    tmp_path: Path,
    *,
    max_streams: int = 16,
    detector: StubDetector | None = None,
    fps: float = 12.5,
    frame_count: int = 99,
) -> tuple[FastAPI, list[FakeProcessor], Settings]:
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", MAX_STREAMS=max_streams)
    created: list[FakeProcessor] = []

    def _factory(_cam: Camera, _state: object, _mgr: object) -> FakeProcessor:
        proc = FakeProcessor(fps=fps, frame_count=frame_count, start_delay=0.01)
        created.append(proc)
        return proc

    application = create_app(
        settings=settings,
        detector=detector if detector is not None else StubDetector(),
        face_engine=StubFaceEngine(),
        processor_factory=_factory,
    )
    return application, created, settings


@pytest.mark.asyncio
async def test_T11_create_defaults_and_status_not_writable(client: AsyncClient) -> None:
    """New cameras default inactive; status in PUT is ignored; geometry/fps/res editable."""
    resp = await client.post("/api/v1/cameras/", json={"name": "Lobby", "stream_url": "   "})
    assert resp.status_code == 201
    cam = resp.json()
    assert cam["status"] == "inactive"
    assert cam["is_virtual"] is False
    assert cam["stream_url"] is None
    assert cam["fps"] == 25.0
    assert cam["resolution"] == "1920x1080"

    cid = cam["id"]
    upd = await client.put(
        f"/api/v1/cameras/{cid}",
        json={
            "status": "active",
            "latitude": 19.076,
            "longitude": 72.877,
            "fps": 30.0,
            "resolution": "1280x720",
            "zone": "Entry",
        },
    )
    assert upd.status_code == 200
    body = upd.json()
    assert body["status"] == "inactive"
    assert body["latitude"] == 19.076
    assert body["longitude"] == 72.877
    assert body["fps"] == 30.0
    assert body["resolution"] == "1280x720"
    assert body["zone"] == "Entry"

    assert (await client.put(f"/api/v1/cameras/{cid}", json={"latitude": 91})).status_code == 422
    assert (await client.get("/api/v1/cameras/99999")).status_code == 404
    assert (await client.put("/api/v1/cameras/99999", json={"name": "X"})).status_code == 404


@pytest.mark.asyncio
async def test_list_hides_virtual_unless_requested(app: FastAPI, client: AsyncClient) -> None:
    """GET /cameras excludes virtual cameras by default and sorts by ascending ID."""
    c1 = (await client.post("/api/v1/cameras/", json={"name": "Cam 1"})).json()
    async with app.state.session_factory() as session:
        vcam = Camera(name="Uploaded Video", is_virtual=True)
        session.add(vcam)
        await session.commit()
        vcam_id = vcam.id
    c2 = (await client.post("/api/v1/cameras/", json={"name": "Cam 2"})).json()

    default_list = (await client.get("/api/v1/cameras/")).json()
    assert [row["id"] for row in default_list] == [c1["id"], c2["id"]]

    full_list = (await client.get("/api/v1/cameras/", params={"include_virtual": "true"})).json()
    assert [row["id"] for row in full_list] == [c1["id"], vcam_id, c2["id"]]


@pytest.mark.asyncio
async def test_T12_start_rules_and_check_order(tmp_path: Path) -> None:
    """Start enforces exact check order: 404 -> 400 -> 503 -> 409 already -> 409 MAX_STREAMS."""
    down_app, _, _ = _make_app_with_fakes(
        tmp_path / "down",
        detector=StubDetector(raise_on_load=True),
    )
    async with down_app.router.lifespan_context(down_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=down_app),
                base_url="http://testserver",
            ) as ac:
                assert (await ac.post("/api/v1/cameras/999/start")).status_code == 404

                empty_url = (await ac.post("/api/v1/cameras/", json={"name": "NoURL"})).json()
                resp_empty = await ac.post(f"/api/v1/cameras/{empty_url['id']}/start")
                assert resp_empty.status_code == 400
                assert (await ac.get(f"/api/v1/cameras/{empty_url['id']}")).json()["status"] == (
                    "inactive"
                )

                with_url = (
                    await ac.post("/api/v1/cameras/", json={"name": "HasURL", "stream_url": "0"})
                ).json()
                assert (await ac.post(f"/api/v1/cameras/{with_url['id']}/start")).status_code == 503
        finally:
            logger.remove()

    lim_app, _, _ = _make_app_with_fakes(tmp_path / "lim", max_streams=2)
    async with lim_app.router.lifespan_context(lim_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=lim_app),
                base_url="http://testserver",
            ) as ac:
                c1 = (await ac.post("/api/v1/cameras/", json={"name": "C1", "stream_url": "0"})).json()
                c2 = (await ac.post("/api/v1/cameras/", json={"name": "C2", "stream_url": "1"})).json()
                c3 = (await ac.post("/api/v1/cameras/", json={"name": "C3", "stream_url": "2"})).json()

                assert (await ac.post(f"/api/v1/cameras/{c1['id']}/start")).status_code == 200
                assert (await ac.post(f"/api/v1/cameras/{c1['id']}/start")).status_code == 409
                assert (await ac.post(f"/api/v1/cameras/{c2['id']}/start")).status_code == 200

                over = await ac.post(f"/api/v1/cameras/{c3['id']}/start")
                assert over.status_code == 409
                assert "2" in over.json()["detail"]
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_start_stop_idempotent_and_restart(tmp_path: Path) -> None:
    """Start sets active, stop is idempotent setting inactive, and restart works."""
    app, procs, _ = _make_app_with_fakes(tmp_path)
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "Cam", "stream_url": "0"})
                ).json()["id"]

                stopped_first = await ac.post(f"/api/v1/cameras/{cid}/stop")
                assert stopped_first.status_code == 200
                assert stopped_first.json()["status"] == "inactive"

                started = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert started.status_code == 200
                assert started.json()["status"] == "active"

                stopped = await ac.post(f"/api/v1/cameras/{cid}/stop")
                assert stopped.status_code == 200
                assert stopped.json()["status"] == "inactive"
                assert procs[0].stop_calls == 1

                restarted = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert restarted.status_code == 200
                assert restarted.json()["status"] == "active"
                assert len(procs) == 2
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_concurrent_start_requests_only_one_succeeds(tmp_path: Path) -> None:
    """Concurrent starts for one camera or beyond MAX_STREAMS are serialized safely."""
    app, _, _ = _make_app_with_fakes(tmp_path, max_streams=2)
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                c1 = (await ac.post("/api/v1/cameras/", json={"name": "C1", "stream_url": "0"})).json()
                same_results = await asyncio.gather(
                    *[ac.post(f"/api/v1/cameras/{c1['id']}/start") for _ in range(5)]
                )
                codes = sorted(r.status_code for r in same_results)
                assert codes == [200, 409, 409, 409, 409]

                others = [
                    (
                        await ac.post(
                            "/api/v1/cameras/",
                            json={"name": f"C{i}", "stream_url": str(i)},
                        )
                    ).json()["id"]
                    for i in range(2, 5)
                ]
                limit_results = await asyncio.gather(
                    *[ac.post(f"/api/v1/cameras/{cid}/start") for cid in others]
                )
                limit_codes = sorted(r.status_code for r in limit_results)
                assert limit_codes == [200, 409, 409]
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_default_factory_unopenable_returns_502_and_sets_error(tmp_path: Path) -> None:
    """With the default live factory, an unopenable source returns 502 and marks camera error."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    application = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(opened=False),
    )
    async with application.router.lifespan_context(application):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=application),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "Default", "stream_url": "0"})
                ).json()["id"]
                resp = await ac.post(f"/api/v1/cameras/{cid}/start")
                assert resp.status_code == 502
                assert (await ac.get(f"/api/v1/cameras/{cid}")).json()["status"] == "error"
                assert application.state.stream_manager.running_count() == 0
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_put_stream_url_while_running_is_409_but_name_change_is_allowed(
    tmp_path: Path,
) -> None:
    """Changing stream_url while running fails 409; changing name succeeds."""
    app, _, _ = _make_app_with_fakes(tmp_path)
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "Old", "stream_url": "0"})
                ).json()["id"]
                assert (await ac.post(f"/api/v1/cameras/{cid}/start")).status_code == 200

                bad = await ac.put(f"/api/v1/cameras/{cid}", json={"stream_url": "1"})
                assert bad.status_code == 409

                ok = await ac.put(f"/api/v1/cameras/{cid}", json={"name": "Renamed"})
                assert ok.status_code == 200
                assert ok.json()["name"] == "Renamed"
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_stats_running_and_not_running(tmp_path: Path) -> None:
    """GET /stats returns zeros when stopped and live metrics when running."""
    app, _, _ = _make_app_with_fakes(tmp_path, fps=14.5, frame_count=123)
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                assert (await ac.get("/api/v1/cameras/999/stats")).status_code == 404
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "Stats", "stream_url": "0"})
                ).json()["id"]

                stopped = (await ac.get(f"/api/v1/cameras/{cid}/stats")).json()
                assert stopped == {"camera_id": cid, "running": False, "fps": 0.0, "frame_count": 0}

                await ac.post(f"/api/v1/cameras/{cid}/start")
                running = (await ac.get(f"/api/v1/cameras/{cid}/stats")).json()
                assert running == {
                    "camera_id": cid,
                    "running": True,
                    "fps": 14.5,
                    "frame_count": 123,
                }
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_T13_delete_cascades_children(app: FastAPI, client: AsyncClient) -> None:
    """DELETE removes cascaded children while preserving alerts with camera_id NULL."""
    cid = (await client.post("/api/v1/cameras/", json={"name": "DelCam"})).json()["id"]
    async with app.state.session_factory() as session:
        person = Person(name="Alice")
        session.add(person)
        await session.flush()
        alert = Alert(
            person_id=person.id,
            camera_id=cid,
            severity=AlertSeverity.HIGH,
            title="Watchlist Match",
            message="Match",
        )
        session.add_all(
            [
                Detection(
                    person_id=person.id,
                    camera_id=cid,
                    track_id=1,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=10.0,
                    bbox_y2=20.0,
                    detector_confidence=0.9,
                ),
                TimelineEvent(person_id=person.id, camera_id=cid, mean_similarity=0.8),
                HeatmapCell(camera_id=cid, grid_x=1, grid_y=2, date_bucket="2026-12-22", count=3),
                VideoJob(job_id="1234567890", camera_id=cid, status=JobStatus.COMPLETED),
                alert,
            ]
        )
        await session.commit()
        alert_id = alert.id

    assert (await client.delete(f"/api/v1/cameras/{cid}")).status_code == 204
    assert (await client.delete(f"/api/v1/cameras/{cid}")).status_code == 404

    async with app.state.session_factory() as session:
        assert (await session.execute(select(Detection))).scalars().all() == []
        assert (await session.execute(select(TimelineEvent))).scalars().all() == []
        assert (await session.execute(select(HeatmapCell))).scalars().all() == []
        assert (await session.execute(select(VideoJob))).scalars().all() == []
        kept_alert = await session.get(Alert, alert_id)
        assert kept_alert is not None
        assert kept_alert.camera_id is None


@pytest.mark.asyncio
async def test_delete_running_camera_stops_it_first(tmp_path: Path) -> None:
    """Deleting a running camera stops its processor first."""
    app, procs, _ = _make_app_with_fakes(tmp_path)
    async with app.router.lifespan_context(app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=app),
                base_url="http://testserver",
            ) as ac:
                cid = (
                    await ac.post("/api/v1/cameras/", json={"name": "RunDel", "stream_url": "0"})
                ).json()["id"]
                await ac.post(f"/api/v1/cameras/{cid}/start")
                assert (await ac.delete(f"/api/v1/cameras/{cid}")).status_code == 204
                assert procs[0].stop_calls == 1
                assert app.state.stream_manager.running_count() == 0
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_delete_file_cleanup_rules(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    tmp_path: Path,
) -> None:
    """Cleanup deletes unreferenced snapshots and virtual videos while protecting alerts/external."""
    snap_drop = settings.snapshots_dir / "cam1_drop.jpg"
    snap_keep = settings.snapshots_dir / "cam1_keep.jpg"
    upload_vid = settings.uploads_dir / "upload_abc1234567.mp4"
    outside_file = tmp_path / "outside.jpg"

    snap_drop.write_bytes(b"drop")
    snap_keep.write_bytes(b"keep")
    upload_vid.write_bytes(b"video")
    outside_file.write_bytes(b"external")

    async with app.state.session_factory() as session:
        vcam = Camera(
            name="Virtual",
            is_virtual=True,
            stream_url=f"data/uploads/{upload_vid.name}",
        )
        session.add(vcam)
        await session.flush()
        vcam_id = vcam.id

        session.add_all(
            [
                Detection(
                    camera_id=vcam_id,
                    track_id=1,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.8,
                    snapshot_path=snap_drop.name,
                ),
                Detection(
                    camera_id=vcam_id,
                    track_id=2,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.8,
                    snapshot_path=snap_keep.name,
                ),
                Detection(
                    camera_id=vcam_id,
                    track_id=3,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.8,
                    snapshot_path=str(outside_file),
                ),
                Alert(
                    camera_id=vcam_id,
                    severity=AlertSeverity.HIGH,
                    title="Keep Snapshot",
                    message="Keep",
                    snapshot_path=snap_keep.name,
                ),
            ]
        )
        await session.commit()

    assert (await client.delete(f"/api/v1/cameras/{vcam_id}")).status_code == 204
    assert not snap_drop.exists()
    assert snap_keep.exists()
    assert not upload_vid.exists()
    assert outside_file.exists()


@pytest.mark.asyncio
async def test_detections_window_order_limit_and_validation(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """Detections endpoint enforces window/limit bounds, sorts newest first, joins person_name."""
    cid = (await client.post("/api/v1/cameras/", json={"name": "DetCam"})).json()["id"]
    now = datetime.now(timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        person = Person(name="Named Person")
        session.add(person)
        await session.flush()
        session.add_all(
            [
                Detection(
                    camera_id=cid,
                    person_id=person.id,
                    track_id=1,
                    timestamp=now - timedelta(hours=30),
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.7,
                ),
                Detection(
                    camera_id=cid,
                    person_id=person.id,
                    track_id=2,
                    timestamp=now - timedelta(minutes=10),
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.8,
                ),
                Detection(
                    camera_id=cid,
                    person_id=None,
                    track_id=3,
                    timestamp=now - timedelta(minutes=1),
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=1.0,
                    bbox_y2=1.0,
                    detector_confidence=0.9,
                ),
            ]
        )
        await session.commit()

    rows = (await client.get(f"/api/v1/cameras/{cid}/detections")).json()
    assert [row["track_id"] for row in rows] == [3, 2]
    assert rows[0]["person_name"] is None
    assert rows[1]["person_name"] == "Named Person"

    assert (await client.get(f"/api/v1/cameras/{cid}/detections", params={"hours": 169})).status_code == 422
    assert (await client.get(f"/api/v1/cameras/{cid}/detections", params={"limit": 501})).status_code == 422
    assert (await client.get("/api/v1/cameras/999/detections")).status_code == 404


@pytest.mark.asyncio
async def test_heatmap_default_today_date_filter_and_bad_date(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """Heatmap defaults to UTC today, filters by YYYY-MM-DD, and rejects bad dates with 422."""
    cid = (await client.post("/api/v1/cameras/", json={"name": "HeatCam"})).json()["id"]
    today = datetime.now(timezone.utc).date().isoformat()  # noqa: UP017
    other_day = "2025-01-15"

    async with app.state.session_factory() as session:
        session.add_all(
            [
                HeatmapCell(camera_id=cid, grid_x=0, grid_y=0, date_bucket=today, count=4),
                HeatmapCell(camera_id=cid, grid_x=5, grid_y=3, date_bucket=other_day, count=9),
            ]
        )
        await session.commit()

    today_rows = (await client.get(f"/api/v1/cameras/{cid}/heatmap")).json()
    assert today_rows == [{"grid_x": 0, "grid_y": 0, "count": 4}]

    other_rows = (
        await client.get(f"/api/v1/cameras/{cid}/heatmap", params={"date": other_day})
    ).json()
    assert other_rows == [{"grid_x": 5, "grid_y": 3, "count": 9}]

    assert (
        await client.get(f"/api/v1/cameras/{cid}/heatmap", params={"date": "not-a-date"})
    ).status_code == 422
    assert (
        await client.get(f"/api/v1/cameras/{cid}/heatmap", params={"date": "2026-13-01"})
    ).status_code == 422
    assert (await client.get("/api/v1/cameras/999/heatmap")).status_code == 404
