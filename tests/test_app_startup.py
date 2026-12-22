"""Tests for Step 4 app factory, health endpoint, static mounts, recovery, and stubs."""

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.main import create_app
from app.models import (
    Camera,
    CameraStatus,
    JobStatus,
    Person,
    TimelineEvent,
    VideoJob,
)
from app.services.interfaces import Box
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import select, text

from tests.stubs import (
    StubDetector,
    StubFaceEngine,
    expected_similarity,
    make_face_image,
    png_bytes,
)


@pytest.mark.asyncio
async def test_T01_starts_on_empty_dir(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
) -> None:
    """App starts on an empty directory, creates data dirs/tables, and serves core routes."""
    for directory in (
        settings.data_dir,
        settings.db_dir,
        settings.uploads_dir,
        settings.embeddings_dir,
        settings.snapshots_dir,
        settings.models_dir,
        settings.logs_dir,
    ):
        assert directory.is_dir()

    async with app.state.session_factory() as session:
        rows = (
            await session.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
            )
        ).scalars().all()

    assert set(rows) == {
        "persons",
        "cameras",
        "detections",
        "timeline_events",
        "alerts",
        "heatmap_cells",
        "video_jobs",
    }

    health = await client.get("/api/health")
    assert health.status_code == 200

    docs = await client.get("/api/docs")
    assert docs.status_code == 200

    root = await client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers.get("content-type", "")
    assert "TraceAI" in root.text


@pytest.mark.asyncio
async def test_health_ok_with_stubs(client: AsyncClient) -> None:
    """Health reports status ok when DB, detector, and face engine are available."""
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["version"] == "2.0.0"
    assert body["db"] == "ok"
    assert body["detector"] == "ok"
    assert body["face_engine"] == "ok"
    assert body["streams_running"] == 0
    assert body["timestamp"].endswith("Z")


@pytest.mark.asyncio
async def test_T02_detector_load_failure(settings: Settings) -> None:
    """App still starts and reports degraded when detector or face engine load fails."""
    failing_detector = StubDetector(raise_on_load=True)
    ok_face = StubFaceEngine()
    det_app = create_app(settings=settings, detector=failing_detector, face_engine=ok_face)
    async with det_app.router.lifespan_context(det_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=det_app),
                base_url="http://testserver",
            ) as ac:
                resp = await ac.get("/api/health")
                assert resp.status_code == 200
                body = resp.json()
                assert body["detector"] == "unavailable"
                assert body["face_engine"] == "ok"
                assert body["status"] == "degraded"
        finally:
            logger.remove()

    ok_detector = StubDetector()
    failing_face = StubFaceEngine(raise_on_load=True)
    face_app = create_app(settings=settings, detector=ok_detector, face_engine=failing_face)
    async with face_app.router.lifespan_context(face_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=face_app),
                base_url="http://testserver",
            ) as ac:
                resp = await ac.get("/api/health")
                assert resp.status_code == 200
                body = resp.json()
                assert body["detector"] == "ok"
                assert body["face_engine"] == "unavailable"
                assert body["status"] == "degraded"
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_health_db_error_is_reported_not_raised(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """A broken DB engine produces HTTP 200 with db='error' and status='degraded'."""

    def _broken_session_factory() -> None:
        raise RuntimeError("database connection lost")

    original = app.state.session_factory
    app.state.session_factory = _broken_session_factory
    try:
        resp = await client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["db"] == "error"
        assert body["status"] == "degraded"
    finally:
        app.state.session_factory = original


@pytest.mark.asyncio
async def test_startup_recovery(settings: Settings) -> None:
    """Startup marks stale jobs failed, closes open timeline events, and resets active cameras."""
    db_path = settings.db_dir / "traceai.db"
    seed_engine = make_engine(db_path)
    await init_db(seed_engine)
    seed_factory = make_session_factory(seed_engine)
    entered = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with seed_factory() as session:
        person = Person(name="Recovery Person")
        camera = Camera(name="Active Cam", status=CameraStatus.ACTIVE)
        session.add_all([person, camera])
        await session.flush()

        job_proc = VideoJob(
            job_id="aaaaaaaaaa",
            camera_id=camera.id,
            status=JobStatus.PROCESSING,
        )
        job_queued = VideoJob(
            job_id="bbbbbbbbbb",
            camera_id=camera.id,
            status=JobStatus.QUEUED,
        )
        event = TimelineEvent(
            person_id=person.id,
            camera_id=camera.id,
            entered_at=entered,
            exited_at=None,
            duration_seconds=None,
            mean_similarity=0.8,
        )
        session.add_all([job_proc, job_queued, event])
        await session.commit()
        cam_id = camera.id
        event_id = event.id
    await seed_engine.dispose()

    recovered_app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    async with recovered_app.router.lifespan_context(recovered_app):
        try:
            async with recovered_app.state.session_factory() as check_session:
                jobs = (await check_session.execute(select(VideoJob))).scalars().all()
                assert len(jobs) == 2
                for job in jobs:
                    assert job.status == JobStatus.FAILED
                    assert job.error == "server restarted"
                    assert job.completed_at is not None

                loaded_event = await check_session.get(TimelineEvent, event_id)
                assert loaded_event is not None
                assert loaded_event.exited_at == entered
                assert loaded_event.duration_seconds == 0.0

                loaded_camera = await check_session.get(Camera, cam_id)
                assert loaded_camera is not None
                assert loaded_camera.status == CameraStatus.INACTIVE
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_spa_fallback_rules(client: AsyncClient) -> None:
    """UI routes fall back to index.html; unknown API/data routes return 404 JSON."""
    ui_resp = await client.get("/some/ui/path")
    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers.get("content-type", "")
    assert "TraceAI" in ui_resp.text

    api_resp = await client.get("/api/v1/nothing")
    assert api_resp.status_code == 404
    assert "application/json" in api_resp.headers.get("content-type", "")

    data_resp = await client.get("/data/snapshots/missing.jpg")
    assert data_resp.status_code == 404
    assert "text/html" not in data_resp.headers.get("content-type", "")


@pytest.mark.asyncio
async def test_static_data_mounts(
    client: AsyncClient,
    settings: Settings,
) -> None:
    """Snapshots are served cleanly while directory listings and path traversal are blocked."""
    snap = settings.snapshots_dir / "cam1_deadbeef.txt"
    snap.write_text("snapshot-ok", encoding="utf-8")

    secret = settings.data_dir / "secret.txt"
    secret.write_text("do-not-leak", encoding="utf-8")

    ok_resp = await client.get("/data/snapshots/cam1_deadbeef.txt")
    assert ok_resp.status_code == 200
    assert ok_resp.text == "snapshot-ok"

    dir_resp = await client.get("/data/snapshots/", follow_redirects=True)
    assert dir_resp.status_code == 404

    for traversal in (
        "/data/snapshots/../secret.txt",
        "/data/snapshots/%2e%2e/secret.txt",
        "/data/snapshots/..%2Fsecret.txt",
    ):
        resp = await client.get(traversal)
        assert resp.status_code in (400, 404)
        assert "do-not-leak" not in resp.text


@pytest.mark.asyncio
async def test_T38_cors_default_blocks_foreign_origin(tmp_path: Path) -> None:
    """Default empty CORS_ORIGINS blocks foreign origins; explicit list never emits '*'."""
    default_settings = Settings(_env_file=None, DATA_DIR=tmp_path / "default_data")
    default_app = create_app(
        settings=default_settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    async with default_app.router.lifespan_context(default_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=default_app),
                base_url="http://testserver",
            ) as ac:
                get_resp = await ac.get("/api/health", headers={"Origin": "https://evil.example"})
                assert "access-control-allow-origin" not in get_resp.headers

                preflight = await ac.options(
                    "/api/health",
                    headers={
                        "Origin": "https://evil.example",
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert "access-control-allow-origin" not in preflight.headers
        finally:
            logger.remove()

    cors_settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "cors_data",
        CORS_ORIGINS=["https://allowed.example", "*"],
    )
    cors_app = create_app(
        settings=cors_settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    async with cors_app.router.lifespan_context(cors_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=cors_app),
                base_url="http://testserver",
            ) as ac:
                allowed = await ac.get(
                    "/api/health",
                    headers={"Origin": "https://allowed.example"},
                )
                assert allowed.headers.get("access-control-allow-origin") == "https://allowed.example"
                assert allowed.headers.get("access-control-allow-origin") != "*"

                blocked = await ac.get(
                    "/api/health",
                    headers={"Origin": "https://other.example"},
                )
                assert "access-control-allow-origin" not in blocked.headers
        finally:
            logger.remove()


def test_stubs_behave() -> None:
    """StubDetector scripts/errors and StubFaceEngine produces exact deterministic similarities."""
    box = Box(x1=10.0, y1=20.0, x2=100.0, y2=200.0, conf=0.95)
    det = StubDetector(script=[[box], []], raise_on_call=4)
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    assert det.detect(dummy) == [box]
    assert det.detect(dummy) == []
    assert det.detect(dummy) == []
    with pytest.raises(RuntimeError):
        det.detect(dummy)
    assert det.call_count == 4

    fe = StubFaceEngine()
    assert fe.embed(make_face_image(identity=0)) is None

    v_base = fe.embed(make_face_image(identity=5, variant=0))
    assert v_base is not None
    assert v_base.shape == (512,)
    assert v_base.dtype == np.float32
    assert abs(float(np.linalg.norm(v_base)) - 1.0) < 1e-5

    for variant in (50, 100, 150):
        v_var = fe.embed(make_face_image(identity=5, variant=variant))
        assert v_var is not None
        sim = float(np.dot(v_base, v_var))
        assert abs(sim - expected_similarity(variant)) < 1e-4

    v_other = fe.embed(make_face_image(identity=6, variant=0))
    assert v_other is not None
    assert abs(float(np.dot(v_base, v_other))) < 0.2

    encoded = png_bytes(make_face_image(identity=7, variant=50))
    decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert int(decoded[0, 0, 0]) == 7
    assert int(decoded[0, 0, 1]) == 50
