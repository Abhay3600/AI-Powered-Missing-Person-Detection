"""Step 18 tests: T-37 API token protection, log redaction, snapshot retention, and T-40 imports."""

import ast
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.security import RedactTokenLogFilter, is_token_valid, redact_secrets
from app.services.retention import cleanup_old_snapshots
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.websockets import WebSocketDisconnect

from tests.stubs import StubDetector, StubFaceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_APP = REPO_ROOT / "backend" / "app"
REQ_FILE = REPO_ROOT / "backend" / "requirements.txt"

SECRET = "super-secret-token-xyz"


def test_T37_api_token_protection_http_data_ws_and_redaction(tmp_path: Path) -> None:
    """With API_TOKEN set: /api/health open; /api/v1, /data, and /ws require valid token."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", API_TOKEN=SECRET)
    settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
    snap = settings.snapshots_dir / "sample.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")

    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    with TestClient(app) as client:
        # Health stays open
        assert client.get("/api/health").status_code == 200

        # /api/v1/* requires Authorization: Bearer
        assert client.get("/api/v1/persons/").status_code == 401
        assert client.get("/api/v1/persons/", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/api/v1/persons/", params={"token": SECRET}).status_code == 401
        assert client.get("/api/v1/persons/", headers={"Authorization": f"Bearer {SECRET}"}).status_code == 200

        # /data/* accepts header or ?token=
        assert client.get("/data/snapshots/sample.jpg").status_code == 401
        assert client.get("/data/snapshots/sample.jpg", params={"token": "wrong"}).status_code == 401
        assert client.get("/data/snapshots/sample.jpg", params={"token": SECRET}).status_code == 200
        assert (
            client.get(
                "/data/snapshots/sample.jpg",
                headers={"Authorization": f"Bearer {SECRET}"},
            ).status_code
            == 200
        )

        # /ws rejects missing/wrong token with 4401, accepts valid ?token=
        with pytest.raises(WebSocketDisconnect) as exc_missing, client.websocket_connect("/ws") as ws:
            ws.receive_json()
        assert exc_missing.value.code == 4401

        with (
            pytest.raises(WebSocketDisconnect) as exc_wrong,
            client.websocket_connect("/ws?token=wrong") as ws,
        ):
            ws.receive_json()
        assert exc_wrong.value.code == 4401

        with client.websocket_connect(f"/ws?token={SECRET}") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "connected"

    # Log file must never contain the raw token
    log_text = settings.log_file.read_text(encoding="utf-8") if settings.log_file.exists() else ""
    assert SECRET not in log_text

    # Uvicorn log filter redacts both ?token= and Bearer headers
    flt = RedactTokenLogFilter()
    rec = logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg='%s - "GET %s HTTP/1.1" %d',
        args=("127.0.0.1:1234", f"/ws?token={SECRET}", 200),
        exc_info=None,
    )
    assert flt.filter(rec) is True
    formatted = rec.getMessage()
    assert SECRET not in formatted
    assert "token=***" in formatted
    assert SECRET not in redact_secrets(f"Authorization: Bearer {SECRET}")
    assert is_token_valid(SECRET, SECRET) is True
    assert is_token_valid("nope", SECRET) is False
    assert is_token_valid(None, "") is True


@pytest.mark.asyncio
async def test_api_token_empty_disables_auth(tmp_path: Path) -> None:
    """Empty API_TOKEN leaves endpoints open without requiring Authorization headers."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", API_TOKEN="")
    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        assert (await ac.get("/api/v1/persons/")).status_code == 200


@pytest.mark.asyncio
async def test_face_image_requires_bearer_header_rejects_query_token(tmp_path: Path) -> None:
    """GET /api/v1/persons/{id}/face-image requires Authorization: Bearer and rejects ?token=."""
    from app.models import Person

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", API_TOKEN=SECRET)
    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        img_path = settings.uploads_dir / "person_1_face.png"
        png_data = b"\x89PNG\r\n\x1a\n"
        img_path.write_bytes(png_data)
        async with app.state.session_factory() as s:
            person = Person(name="FaceOwner", face_image_path=str(img_path))
            s.add(person)
            await s.commit()
            pid = person.id

        url = f"/api/v1/persons/{pid}/face-image"
        assert (await ac.get(url)).status_code == 401
        assert (await ac.get(url, params={"token": SECRET})).status_code == 401
        assert (await ac.get(url, headers={"Authorization": "Bearer wrong"})).status_code == 401
        ok_resp = await ac.get(url, headers={"Authorization": f"Bearer {SECRET}"})
        assert ok_resp.status_code == 200
        assert ok_resp.content == png_data


def test_snapshot_retention_cleanup(tmp_path: Path) -> None:
    """Retention deletes only expired files in data/snapshots and does nothing when 0."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", SNAPSHOT_RETENTION_DAYS=0)
    settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)

    old_snap = settings.snapshots_dir / "old.jpg"
    new_snap = settings.snapshots_dir / "new.jpg"
    old_upload = settings.uploads_dir / "old_video.mp4"
    old_snap.write_bytes(b"old")
    new_snap.write_bytes(b"new")
    old_upload.write_bytes(b"vid")

    now = time.time()
    ten_days_ago = now - (10 * 86400.0)
    os.utime(old_snap, (ten_days_ago, ten_days_ago))
    os.utime(old_upload, (ten_days_ago, ten_days_ago))
    now_dt = datetime.fromtimestamp(now, tz=timezone.utc)  # noqa: UP017

    # Disabled (0)
    assert cleanup_old_snapshots(settings, now=now_dt) == 0
    assert old_snap.exists()

    # Enabled (7 days)
    enabled = settings.model_copy(update={"SNAPSHOT_RETENTION_DAYS": 7})
    removed = cleanup_old_snapshots(enabled, now=now_dt)
    assert removed == 1
    assert not old_snap.exists()
    assert new_snap.exists()
    assert old_upload.exists()


def test_T40_runtime_requirements_are_imported_in_backend() -> None:
    """Every runtime dependency in requirements.txt is imported in backend/ or documented indirect."""
    # Map pip package names to Python import module names.
    pkg_to_import = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "sqlalchemy": "sqlalchemy",
        "aiosqlite": None,  # SQLAlchemy async SQLite driver (loaded via sqlite+aiosqlite:// URL)
        "pydantic-settings": "pydantic_settings",
        "python-multipart": None,  # Required internally by FastAPI Form/UploadFile routes
        "ultralytics": "ultralytics",
        "insightface": "insightface",
        "onnxruntime": None,  # ONNX Runtime execution provider loaded dynamically by InsightFace
        "opencv-python-headless": "cv2",
        "numpy": "numpy",
        "loguru": "loguru",
    }

    imported: set[str] = set()
    for py_file in (REPO_ROOT / "backend").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".", 1)[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])

    lines = REQ_FILE.read_text(encoding="utf-8").splitlines()
    for raw in lines:
        line = raw.strip()
        if line.startswith("# Dev"):
            break
        if not line or line.startswith("#"):
            continue
        pkg = re.split(r"[\[<>=!~]", line, maxsplit=1)[0].strip().lower()
        assert pkg in pkg_to_import, f"Unexpected runtime dependency {pkg!r} in requirements.txt"
        mod = pkg_to_import[pkg]
        if mod is not None:
            assert mod in imported, f"Runtime package {pkg!r} (import {mod!r}) is not imported in backend/"


def test_T37_live_tcp_ws_rejects_missing_token_with_4401(tmp_path: Path) -> None:
    """Over real TCP (uvicorn + websockets), missing/invalid token closes with code 4401."""
    import asyncio
    import socket
    import threading

    import uvicorn
    import websockets

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data", API_TOKEN=SECRET)
    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not server.started:
        time.sleep(0.05)
    assert server.started

    try:
        async def _probe_no_token() -> int:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws") as ws:
                try:
                    await ws.recv()
                except websockets.exceptions.ConnectionClosed as exc:
                    return int(exc.rcvd.code) if exc.rcvd else int(exc.code)
            return -1

        async def _probe_valid_token() -> str:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws?token={SECRET}") as ws:
                return str(await ws.recv())

        assert asyncio.run(_probe_no_token()) == 4401
        assert '"type":"connected"' in asyncio.run(_probe_valid_token())
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


@pytest.mark.asyncio
async def test_FR_SEC_06_audit_logs_include_client_ip(tmp_path: Path) -> None:
    """Person delete, alert acknowledge, and camera delete log client_ip at INFO."""
    from app.models import Alert, AlertSeverity, Camera, Person, WatchlistStatus
    from loguru import logger

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    messages: list[str] = []
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        sink_id = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
        try:
            async with app.state.session_factory() as s:
                cam = Camera(name="AuditCam")
                person = Person(name="AuditPerson", watchlist_status=WatchlistStatus.MISSING)
                s.add_all([cam, person])
                await s.flush()
                alert = Alert(
                    person_id=person.id,
                    camera_id=cam.id,
                    severity=AlertSeverity.HIGH,
                    title="Watchlist Match: AuditPerson",
                    message="MISSING — AuditPerson detected at AuditCam",
                )
                s.add(alert)
                await s.commit()
                pid, cid, aid = person.id, cam.id, alert.id

            assert (await ac.post(f"/api/v1/analytics/alerts/{aid}/acknowledge")).status_code == 200
            assert (await ac.delete(f"/api/v1/persons/{pid}")).status_code == 204
            assert (await ac.delete(f"/api/v1/cameras/{cid}")).status_code == 204
        finally:
            logger.remove(sink_id)

    assert any(f"Alert {aid} acknowledged" in m and "client_ip=" in m for m in messages)
    assert any(f"Person {pid} soft-deleted" in m and "client_ip=" in m for m in messages)
    assert any(f"Camera {cid} deleted" in m and "client_ip=" in m for m in messages)


@pytest.mark.asyncio
async def test_NFR_07_request_logging_skips_data_and_ws_and_logs_fields(tmp_path: Path) -> None:
    """Request logging records method/path/status/ms and skips /data, /static, and /ws."""
    from loguru import logger

    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    settings.snapshots_dir.mkdir(parents=True, exist_ok=True)
    (settings.snapshots_dir / "s.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    messages: list[str] = []
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        sink_id = logger.add(lambda msg: messages.append(str(msg)), level="INFO")
        try:
            assert (await ac.get("/api/health")).status_code == 200
            assert (await ac.get("/data/snapshots/s.jpg")).status_code == 200
            await ac.get("/static/missing.js")
        finally:
            logger.remove(sink_id)

    assert any("GET /api/health 200" in m and "ms" in m for m in messages)
    assert not any("/data/snapshots/s.jpg" in m for m in messages)
    assert not any("/static/missing.js" in m for m in messages)


@pytest.mark.asyncio
async def test_FR_HM_02_manual_heatmap_update_endpoint_removed(tmp_path: Path) -> None:
    """The removed prototype endpoint POST /api/v1/cameras/{id}/heatmap/update returns 404/405."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    app = create_app(settings=settings, detector=StubDetector(), face_engine=StubFaceEngine())
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as ac,
    ):
        resp = await ac.post("/api/v1/cameras/1/heatmap/update", json={})
        assert resp.status_code in {404, 405}
