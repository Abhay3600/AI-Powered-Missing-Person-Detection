"""Integration tests for Step 16 /api/v1/upload endpoints (T-29..T-32)."""

import asyncio
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from app.config import Settings
from app.main import create_app
from app.models import (
    Camera,
    Detection,
    HeatmapCell,
    JobStatus,
    Person,
    TimelineEvent,
    VideoJob,
    WatchlistStatus,
)
from app.services.embedding_store import save_embedding
from app.services.interfaces import Box
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import select

from tests.stubs import (
    FakeCapture,
    StubDetector,
    StubFaceEngine,
    frame_with_people,
    make_face_image,
)

HEX10 = re.compile(r"^[0-9a-f]{10}$")


def _blank_frame(w: int = 320, h: int = 240) -> np.ndarray:
    return np.full((h, w, 3), 40, dtype=np.uint8)


async def _poll_job(ac: AsyncClient, job_id: str, target: set[str], timeout: float = 5.0) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        resp = await ac.get(f"/api/v1/upload/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in target:
            return body
        await asyncio.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach {target} within {timeout}s")


@pytest.mark.asyncio
async def test_T29_upload_creates_job_camera_and_completes(tmp_path: Path) -> None:
    """202 with 10-hex job_id; completes with detections, snapshots, heatmap, closed timeline."""
    box = Box(40, 20, 140, 180, 0.92)
    frame = frame_with_people(320, 240, [(box, 7, 10)])
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=3,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(4)]),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[frame] * 10, fps=25.0),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            async with app.state.session_factory() as session:
                person = Person(name="Alice", watchlist_status=WatchlistStatus.NONE)
                session.add(person)
                await session.flush()
                vec = app.state.face_engine.embed(make_face_image(identity=7, variant=0))
                person.embedding_path = str(save_embedding(settings, person.id, vec))
                await session.commit()

            resp = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("clip.mp4", b"fake-video", "video/mp4")},
                data={"camera_name": "ClipCam"},
            )
            assert resp.status_code == 202
            data = resp.json()
            assert HEX10.fullmatch(data["job_id"])
            cam_id = data["camera_id"]

            job = await _poll_job(ac, data["job_id"], {"completed", "failed"})
            assert job["status"] == "completed"
            assert job["progress_percent"] == 100.0
            assert job["started_at"] is not None
            assert job["completed_at"] is not None
            assert job["processed_frames"] == 3
            assert job["detection_count"] == 3

            async with app.state.session_factory() as session:
                cam = await session.get(Camera, cam_id)
                dets = (await session.execute(select(Detection).where(Detection.camera_id == cam_id))).scalars().all()
                tl = (await session.execute(select(TimelineEvent).where(TimelineEvent.camera_id == cam_id))).scalars().all()
                cells = (await session.execute(select(HeatmapCell).where(HeatmapCell.camera_id == cam_id))).scalars().all()

            assert cam is not None and cam.is_virtual is True and cam.status.value == "inactive"
            assert len(dets) == 3
            assert all(d.snapshot_path and (settings.snapshots_dir / d.snapshot_path).is_file() for d in dets)
            assert sum(c.count for c in cells) == 3
            assert len(tl) == 1
            assert tl[0].exited_at is not None
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_T30_timestamps_are_recorded_at_plus_frame_index_over_fps(tmp_path: Path) -> None:
    """Frame timestamps follow recorded_at + zero_based_frame_index / fps (default 25 if fps<=0)."""
    box = Box(40, 20, 140, 180, 0.9)
    frame = _blank_frame()
    cap_fps = 25.0
    settings = Settings(
        _env_file=None,
        DATA_DIR=tmp_path / "data",
        FRAME_SKIP=3,
        TRACK_MIN_HITS=1,
        DETECTION_MIN_INTERVAL_SECONDS=0.0,
    )
    app = create_app(
        settings=settings,
        detector=StubDetector(script=[[box] for _ in range(10)]),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[frame] * 9, fps=cap_fps),
    )
    base = datetime(2026, 12, 20, 3, 30, 0, tzinfo=timezone.utc)  # noqa: UP017
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            r1 = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("v1.mp4", b"vid", "video/mp4")},
                data={"recorded_at": "2026-12-20T09:00:00+05:30"},
            )
            assert r1.status_code == 202
            await _poll_job(ac, r1.json()["job_id"], {"completed"})
            async with app.state.session_factory() as session:
                ts1 = (
                    await session.execute(
                        select(Detection.timestamp)
                        .where(Detection.camera_id == r1.json()["camera_id"])
                        .order_by(Detection.timestamp.asc())
                    )
                ).scalars().all()
            expected = [base + timedelta(seconds=i / 25.0) for i in (2, 5, 8)]
            assert [round((a - b).total_seconds(), 4) for a, b in zip(ts1, expected, strict=True)] == [
                0.0,
                0.0,
                0.0,
            ]

            # fps=0 -> default 25 fps, no recorded_at -> near upload time
            cap_fps = 0.0
            before = datetime.now(timezone.utc) - timedelta(seconds=1)  # noqa: UP017
            r2 = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("v2.mp4", b"vid", "video/mp4")},
            )
            await _poll_job(ac, r2.json()["job_id"], {"completed"})
            async with app.state.session_factory() as session:
                ts2 = (
                    await session.execute(
                        select(Detection.timestamp)
                        .where(Detection.camera_id == r2.json()["camera_id"])
                        .order_by(Detection.timestamp.asc())
                    )
                ).scalars().all()
            assert len(ts2) == 3
            assert ts2[0] >= before
            assert (ts2[1] - ts2[0]).total_seconds() == pytest.approx(0.12, abs=0.001)
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_T31_jobs_listing_includes_job_id_and_survives_restart(tmp_path: Path) -> None:
    """Jobs survive app restart; a job left processing becomes failed 'server restarted'."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=3, TRACK_MIN_HITS=1)
    app1 = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[_blank_frame()] * 3, fps=25.0),
    )
    async with (
        app1.router.lifespan_context(app1),
        AsyncClient(transport=ASGITransport(app=app1), base_url="http://testserver") as ac,
    ):
        r = await ac.post(
            "/api/v1/upload/video",
            files={"file": ("survive.mp4", b"vid", "video/mp4")},
        )
        job_id = r.json()["job_id"]
        cam_id = r.json()["camera_id"]
        await _poll_job(ac, job_id, {"completed"})

        # Seed a stuck processing job directly
        async with app1.state.session_factory() as session:
            session.add(VideoJob(job_id="deadbeef00", camera_id=cam_id, status=JobStatus.PROCESSING))
            await session.commit()
    logger.remove()

    app2 = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[_blank_frame()] * 3, fps=25.0),
    )
    async with (
        app2.router.lifespan_context(app2),
        AsyncClient(transport=ASGITransport(app=app2), base_url="http://testserver") as ac,
    ):
        try:
            listing = (await ac.get("/api/v1/upload/jobs")).json()["jobs"]
            by_id = {row["job_id"]: row for row in listing}
            assert by_id[job_id]["status"] == "completed"
            assert by_id["deadbeef00"]["status"] == "failed"
            assert by_id["deadbeef00"]["error"] == "server restarted"
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_T32_rejections(tmp_path: Path) -> None:
    """Reject bad content-type (415), unreadable probe (415), oversize (413), detector down (503)."""
    probe_ok = True
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", MAX_UPLOAD_MB=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[_blank_frame()], opened=probe_ok),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            # 1) Wrong content type
            r_mime = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("notes.txt", b"hello", "text/plain")},
            )
            assert r_mime.status_code == 415

            # 2) Probe fails -> 415 and file deleted
            probe_ok = False
            r_probe = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("bad.mp4", b"not-a-video", "video/mp4")},
            )
            assert r_probe.status_code == 415

            # 3) Oversize -> 413 and no partial file left
            probe_ok = True
            big = b"0" * (2 * 1024 * 1024)
            r_big = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("big.mp4", big, "video/mp4")},
            )
            assert r_big.status_code == 413

            # 4) Detector unavailable -> 503
            app.state.detector.available = False
            r_det = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("ok.mp4", b"vid", "video/mp4")},
            )
            assert r_det.status_code == 503

            assert list(settings.uploads_dir.iterdir()) == []
            async with app.state.session_factory() as session:
                assert (await session.execute(select(Camera))).scalars().all() == []
                assert (await session.execute(select(VideoJob))).scalars().all() == []
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_form_validation_and_filename_sanitization_and_job_lookup(tmp_path: Path) -> None:
    """Validate form fields, strip traversal from client filename, and return 404 for bad job IDs."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        capture_factory=lambda _src: FakeCapture(frames=[_blank_frame()], fps=25.0),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            assert (
                await ac.post(
                    "/api/v1/upload/video",
                    files={"file": ("a.mp4", b"v", "video/mp4")},
                    data={"recorded_at": "2026-12-20T09:00:00"},
                )
            ).status_code == 422
            assert (
                await ac.post(
                    "/api/v1/upload/video",
                    files={"file": ("a.mp4", b"v", "video/mp4")},
                    data={"recorded_at": "not-a-date"},
                )
            ).status_code == 422
            assert (
                await ac.post(
                    "/api/v1/upload/video",
                    files={"file": ("a.mp4", b"v", "video/mp4")},
                    data={"camera_name": "x" * 201},
                )
            ).status_code == 422

            resp = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("../../evil.mp4", b"v", "video/mp4")},
                data={"camera_name": "   "},
            )
            assert resp.status_code == 202
            job_id = resp.json()["job_id"]
            cam_id = resp.json()["camera_id"]
            job = await _poll_job(ac, job_id, {"completed"})
            assert job["original_name"] == "evil.mp4"

            async with app.state.session_factory() as session:
                cam = await session.get(Camera, cam_id)
            assert cam is not None
            assert cam.name == "Uploaded Video"
            assert cam.location == "Unknown"
            assert cam.zone == "General"
            assert Path(cam.stream_url or "").name == f"upload_{job_id}.mp4"
            assert Path(cam.stream_url or "").resolve().is_relative_to(settings.uploads_dir.resolve())

            assert (await ac.get("/api/v1/upload/jobs/not-hex")).status_code == 404
            assert (await ac.get("/api/v1/upload/jobs/0123456789")).status_code == 404

            # Seed 55 jobs and verify list limit is 50 newest-first
            async with app.state.session_factory() as session:
                for i in range(55):
                    session.add(VideoJob(job_id=f"{i:010x}", camera_id=cam_id, status=JobStatus.COMPLETED))
                await session.commit()
            listed = (await ac.get("/api/v1/upload/jobs")).json()["jobs"]
            assert len(listed) == 50
            assert listed[0]["job_id"] == f"{54:010x}"
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_real_probe_with_a_generated_avi(tmp_path: Path) -> None:
    """Real OpenCV probe accepts a generated MJPG .avi and rejects random bytes with 415."""
    avi_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((120, 160, 3), 80, dtype=np.uint8))
    writer.release()
    avi_bytes = avi_path.read_bytes()

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", FRAME_SKIP=1)
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        try:
            ok = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("tiny.avi", avi_bytes, "video/x-msvideo")},
            )
            assert ok.status_code == 202
            job = await _poll_job(ac, ok.json()["job_id"], {"completed", "failed"})
            assert job["status"] == "completed"

            bad = await ac.post(
                "/api/v1/upload/video",
                files={"file": ("random.mp4", b"not a real video stream at all", "video/mp4")},
            )
            assert bad.status_code == 415
        finally:
            logger.remove()
