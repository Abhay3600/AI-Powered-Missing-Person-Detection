"""Integration tests for Step 6 Persons API endpoints."""

import hashlib
import threading
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.api import persons as persons_module
from app.config import Settings
from app.main import create_app
from app.models import Person, WatchlistStatus
from app.services.embedding_store import load_embedding
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import select

from tests.stubs import StubDetector, StubFaceEngine, make_face_image, png_bytes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jpg_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.mark.asyncio
async def test_T04_create_name_only_201(client: AsyncClient) -> None:
    """Name-only creation returns 201 with defaults; invalid fields return 422."""
    resp = await client.post("/api/v1/persons/", data={"name": "  Alice  "})
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == "Alice"
    assert body["watchlist_status"] == "none"
    assert body["is_active"] is True
    assert body["has_embedding"] is False
    assert body["face_image_path"] is None
    assert body["warning"] is None
    assert "embedding_path" not in body

    for bad_data in (
        {"name": ""},
        {"name": "   "},
        {"name": "Bad Status", "watchlist_status": "wanted"},
        {"name": "Bad Age", "age": "121"},
    ):
        bad_resp = await client.post("/api/v1/persons/", data=bad_data)
        assert bad_resp.status_code == 422


@pytest.mark.asyncio
async def test_T05_create_with_face(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    stub_face_engine: StubFaceEngine,
) -> None:
    """Creating a person with a face stores image + unit float32[512] .npy and updates gallery."""
    img = make_face_image(identity=11, variant=0)
    resp = await client.post(
        "/api/v1/persons/",
        data={"name": "Bob", "watchlist_status": "missing"},
        files={"face_photo": ("misnamed.jpg", png_bytes(img), "image/jpeg")},
    )
    assert resp.status_code == 201
    body = resp.json()
    pid = body["id"]
    assert body["has_embedding"] is True
    assert body["warning"] is None
    assert body["face_image_path"] == f"data/uploads/person_{pid}_face.png"
    assert "embedding_path" not in body

    img_file = settings.uploads_dir / f"person_{pid}_face.png"
    emb_file = settings.embeddings_dir / f"person_{pid}.npy"
    assert img_file.is_file()
    assert emb_file.is_file()

    vec = load_embedding(emb_file)
    assert vec is not None
    assert vec.dtype == np.float32
    assert vec.shape == (512,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5

    async with app.state.session_factory() as session:
        row = await session.get(Person, pid)
        assert row is not None
        assert row.embedding_path == f"data/embeddings/person_{pid}.npy"
        assert row.face_image_path == f"data/uploads/person_{pid}_face.png"

    gallery = app.state.gallery
    assert await gallery.ensure_fresh(app.state.session_factory) is True
    probe = stub_face_engine.embed(make_face_image(identity=11, variant=20))
    assert probe is not None
    hit = gallery.match(probe, threshold=0.60)
    assert hit is not None
    assert hit.person_id == pid
    assert hit.name == "Bob"
    assert hit.watchlist_status == WatchlistStatus.MISSING


@pytest.mark.asyncio
async def test_T06_no_face_photo(client: AsyncClient, settings: Settings) -> None:
    """A valid photo with no face creates the person with warning='no_face_detected' and no files."""
    resp = await client.post(
        "/api/v1/persons/",
        data={"name": "NoFace"},
        files={"face_photo": ("empty.png", png_bytes(make_face_image(identity=0)), "image/png")},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["warning"] == "no_face_detected"
    assert body["face_image_path"] is None
    assert body["has_embedding"] is False
    assert list(settings.uploads_dir.iterdir()) == []
    assert list(settings.embeddings_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_engine_unavailable_with_photo_returns_503_and_creates_nothing(
    tmp_path: Path,
) -> None:
    """When face engine is unavailable, photo creation fails 503 with zero DB/file side effects."""
    cfg = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    down_engine = StubFaceEngine(raise_on_load=True)
    test_app = create_app(settings=cfg, detector=StubDetector(), face_engine=down_engine)
    async with test_app.router.lifespan_context(test_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=test_app),
                base_url="http://testserver",
            ) as ac:
                resp = await ac.post(
                    "/api/v1/persons/",
                    data={"name": "Blocked"},
                    files={
                        "face_photo": (
                            "face.png",
                            png_bytes(make_face_image(identity=3)),
                            "image/png",
                        )
                    },
                )
                assert resp.status_code == 503
                async with test_app.state.session_factory() as session:
                    assert (await session.execute(select(Person))).scalars().all() == []
                assert list(cfg.uploads_dir.iterdir()) == []
                assert list(cfg.embeddings_dir.iterdir()) == []
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_engine_unavailable_without_photo_still_201(tmp_path: Path) -> None:
    """Name-only creation still succeeds when the face engine is unavailable."""
    cfg = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    down_engine = StubFaceEngine(raise_on_load=True)
    test_app = create_app(settings=cfg, detector=StubDetector(), face_engine=down_engine)
    async with test_app.router.lifespan_context(test_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=test_app),
                base_url="http://testserver",
            ) as ac:
                resp = await ac.post("/api/v1/persons/", data={"name": "NoPhotoOK"})
                assert resp.status_code == 201
                assert resp.json()["has_embedding"] is False
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_T07_enroll_no_face_422_no_side_effects(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
) -> None:
    """Enroll with no-face photo returns 422 leaving files, paths, and updated_at untouched."""
    create_resp = await client.post(
        "/api/v1/persons/",
        data={"name": "Carol"},
        files={"face_photo": ("orig.png", png_bytes(make_face_image(identity=4)), "image/png")},
    )
    assert create_resp.status_code == 201
    pid = create_resp.json()["id"]

    img_file = settings.uploads_dir / f"person_{pid}_face.png"
    emb_file = settings.embeddings_dir / f"person_{pid}.npy"
    img_hash_before = _sha256(img_file)
    emb_hash_before = _sha256(emb_file)

    async with app.state.session_factory() as session:
        before_row = await session.get(Person, pid)
        assert before_row is not None
        updated_at_before = before_row.updated_at

    enroll_resp = await client.post(
        f"/api/v1/persons/{pid}/enroll-face",
        files={"face_photo": ("blank.png", png_bytes(make_face_image(identity=0)), "image/png")},
    )
    assert enroll_resp.status_code == 422
    assert _sha256(img_file) == img_hash_before
    assert _sha256(emb_file) == emb_hash_before

    async with app.state.session_factory() as session:
        after_row = await session.get(Person, pid)
        assert after_row is not None
        assert after_row.updated_at == updated_at_before
        assert after_row.face_image_path == f"data/uploads/person_{pid}_face.png"
        assert after_row.embedding_path == f"data/embeddings/person_{pid}.npy"


@pytest.mark.asyncio
async def test_enroll_replaces_image_and_embedding_and_removes_old_extension_file(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    stub_face_engine: StubFaceEngine,
) -> None:
    """Re-enrolling with a different format replaces paths and deletes the old image file."""
    orig_img = make_face_image(identity=12, variant=0)
    create_resp = await client.post(
        "/api/v1/persons/",
        data={"name": "Dave"},
        files={"face_photo": ("first.jpg", _jpg_bytes(orig_img), "image/jpeg")},
    )
    assert create_resp.status_code == 201
    pid = create_resp.json()["id"]
    old_jpg = settings.uploads_dir / f"person_{pid}_face.jpg"
    assert old_jpg.is_file()

    new_img = make_face_image(identity=25, variant=0)
    enroll_resp = await client.post(
        f"/api/v1/persons/{pid}/enroll-face",
        files={"face_photo": ("second.png", png_bytes(new_img), "image/png")},
    )
    assert enroll_resp.status_code == 200
    assert enroll_resp.json()["face_image_path"] == f"data/uploads/person_{pid}_face.png"
    assert not old_jpg.exists()
    assert (settings.uploads_dir / f"person_{pid}_face.png").is_file()

    await app.state.gallery.ensure_fresh(app.state.session_factory)
    new_probe = stub_face_engine.embed(make_face_image(identity=25, variant=0))
    assert new_probe is not None
    hit = app.state.gallery.match(new_probe, threshold=0.60)
    assert hit is not None
    assert hit.person_id == pid


@pytest.mark.asyncio
async def test_T08_soft_delete(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    stub_face_engine: StubFaceEngine,
) -> None:
    """Soft delete hides the person, deletes .npy, keeps image, and removes gallery match."""
    create_resp = await client.post(
        "/api/v1/persons/",
        data={"name": "Eve", "watchlist_status": "suspect"},
        files={"face_photo": ("eve.png", png_bytes(make_face_image(identity=18)), "image/png")},
    )
    assert create_resp.status_code == 201
    pid = create_resp.json()["id"]
    img_file = settings.uploads_dir / f"person_{pid}_face.png"
    emb_file = settings.embeddings_dir / f"person_{pid}.npy"

    await app.state.gallery.ensure_fresh(app.state.session_factory)
    probe = stub_face_engine.embed(make_face_image(identity=18))
    assert probe is not None
    assert app.state.gallery.match(probe, threshold=0.60) is not None

    del_resp = await client.delete(f"/api/v1/persons/{pid}")
    assert del_resp.status_code == 204
    assert not emb_file.exists()
    assert img_file.is_file()

    assert (await client.get(f"/api/v1/persons/{pid}")).status_code == 404
    assert (await client.get("/api/v1/persons/")).json() == []
    assert (await client.delete(f"/api/v1/persons/{pid}")).status_code == 404

    async with app.state.session_factory() as session:
        row = await session.get(Person, pid)
        assert row is not None
        assert row.is_active is False
        assert row.embedding_path is None

    await app.state.gallery.ensure_fresh(app.state.session_factory)
    assert app.state.gallery.match(probe, threshold=0.60) is None


@pytest.mark.asyncio
async def test_T10_invalid_uploads_create_nothing(tmp_path: Path) -> None:
    """Non-image bytes return 422 and oversize images return 413 with zero side effects."""
    cfg = Settings(_env_file=None, DATA_DIR=tmp_path / "data", MAX_IMAGE_MB=1)
    test_app = create_app(
        settings=cfg,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    async with test_app.router.lifespan_context(test_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=test_app),
                base_url="http://testserver",
            ) as ac:
                text_resp = await ac.post(
                    "/api/v1/persons/",
                    data={"name": "BadText"},
                    files={"face_photo": ("fake.png", b"not actually a png", "image/png")},
                )
                assert text_resp.status_code == 422

                oversize_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (2 * 1024 * 1024))
                big_resp = await ac.post(
                    "/api/v1/persons/",
                    data={"name": "TooBig"},
                    files={"face_photo": ("big.png", oversize_payload, "image/png")},
                )
                assert big_resp.status_code == 413

                async with test_app.state.session_factory() as session:
                    assert (await session.execute(select(Person))).scalars().all() == []
                assert list(cfg.uploads_dir.iterdir()) == []
                assert list(cfg.embeddings_dir.iterdir()) == []
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_list_filters_search_pagination_and_ordering(client: AsyncClient) -> None:
    """List supports watchlist filter, literal case-insensitive search, pagination, and order."""
    p1 = (
        await client.post(
            "/api/v1/persons/",
            data={"name": "Alpha One", "alias": "Shadow", "watchlist_status": "missing"},
        )
    ).json()
    p2 = (
        await client.post(
            "/api/v1/persons/",
            data={"name": "Beta Two", "alias": "100% Real", "watchlist_status": "suspect"},
        )
    ).json()
    p3 = (
        await client.post(
            "/api/v1/persons/",
            data={"name": "Gamma Three", "watchlist_status": "none"},
        )
    ).json()

    all_rows = (await client.get("/api/v1/persons/")).json()
    assert [row["id"] for row in all_rows] == [p3["id"], p2["id"], p1["id"]]

    missing = (await client.get("/api/v1/persons/", params={"watchlist": "missing"})).json()
    assert [row["id"] for row in missing] == [p1["id"]]

    alias_hit = (await client.get("/api/v1/persons/", params={"search": "sHaDoW"})).json()
    assert [row["id"] for row in alias_hit] == [p1["id"]]

    percent_hit = (await client.get("/api/v1/persons/", params={"search": "%"})).json()
    assert [row["id"] for row in percent_hit] == [p2["id"]]

    paged = (await client.get("/api/v1/persons/", params={"limit": 1, "offset": 1})).json()
    assert [row["id"] for row in paged] == [p2["id"]]

    assert (await client.get("/api/v1/persons/", params={"limit": 201})).status_code == 422


@pytest.mark.asyncio
async def test_put_partial_update_stamps_updated_at_and_validates(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """PUT updates supplied fields, validates input, and stamps updated_at."""
    created = (await client.post("/api/v1/persons/", data={"name": "Frank", "age": 30})).json()
    pid = created["id"]

    old_ts = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    async with app.state.session_factory() as session:
        row = await session.get(Person, pid)
        assert row is not None
        row.updated_at = old_ts
        await session.commit()

    resp = await client.put(f"/api/v1/persons/{pid}", json={"age": 31})
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "Frank"
    assert body["age"] == 31
    assert body["updated_at"] != "2025-01-01T00:00:00Z"

    assert (await client.put(f"/api/v1/persons/{pid}", json={"age": 121})).status_code == 422
    assert (await client.put("/api/v1/persons/9999", json={"age": 20})).status_code == 404


@pytest.mark.asyncio
async def test_put_status_change_invalidates_gallery(
    app: FastAPI,
    client: AsyncClient,
    stub_face_engine: StubFaceEngine,
) -> None:
    """Updating watchlist_status invalidates the gallery so cached status updates."""
    resp = await client.post(
        "/api/v1/persons/",
        data={"name": "Grace", "watchlist_status": "none"},
        files={"face_photo": ("grace.png", png_bytes(make_face_image(identity=31)), "image/png")},
    )
    assert resp.status_code == 201
    pid = resp.json()["id"]
    await app.state.gallery.ensure_fresh(app.state.session_factory)

    put_resp = await client.put(
        f"/api/v1/persons/{pid}",
        json={"watchlist_status": "person_of_interest"},
    )
    assert put_resp.status_code == 200
    assert await app.state.gallery.ensure_fresh(app.state.session_factory) is True

    probe = stub_face_engine.embed(make_face_image(identity=31))
    assert probe is not None
    hit = app.state.gallery.match(probe, threshold=0.60)
    assert hit is not None
    assert hit.watchlist_status == WatchlistStatus.PERSON_OF_INTEREST


@pytest.mark.asyncio
async def test_put_empty_body_is_noop(app: FastAPI, client: AsyncClient) -> None:
    """Empty PUT body leaves updated_at unchanged and does not invalidate the gallery."""
    created = (await client.post("/api/v1/persons/", data={"name": "Hank"})).json()
    pid = created["id"]
    await app.state.gallery.ensure_fresh(app.state.session_factory)

    old_ts = datetime(2025, 2, 1, 0, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    async with app.state.session_factory() as session:
        row = await session.get(Person, pid)
        assert row is not None
        row.updated_at = old_ts
        await session.commit()

    resp = await client.put(f"/api/v1/persons/{pid}", json={})
    assert resp.status_code == 200
    assert resp.json()["updated_at"] == "2025-02-01T00:00:00Z"
    assert await app.state.gallery.ensure_fresh(app.state.session_factory) is False


@pytest.mark.asyncio
async def test_face_image_served_with_correct_media_type(
    client: AsyncClient,
    settings: Settings,
) -> None:
    """GET /persons/{id}/face-image serves stored image with proper content-type or 404."""
    no_img = (await client.post("/api/v1/persons/", data={"name": "NoImg"})).json()
    assert (await client.get(f"/api/v1/persons/{no_img['id']}/face-image")).status_code == 404
    assert (await client.get("/api/v1/persons/99999/face-image")).status_code == 404

    with_img = (
        await client.post(
            "/api/v1/persons/",
            data={"name": "HasImg"},
            files={"face_photo": ("photo.png", png_bytes(make_face_image(identity=7)), "image/png")},
        )
    ).json()
    pid = with_img["id"]

    img_resp = await client.get(f"/api/v1/persons/{pid}/face-image")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert len(img_resp.content) > 0

    await client.delete(f"/api/v1/persons/{pid}")
    assert (await client.get(f"/api/v1/persons/{pid}/face-image")).status_code == 404
    assert (settings.uploads_dir / f"person_{pid}_face.png").is_file()


@pytest.mark.asyncio
async def test_responses_never_expose_embedding_path(client: AsyncClient) -> None:
    """No persons API response exposes embedding_path."""
    created = await client.post(
        "/api/v1/persons/",
        data={"name": "Iris"},
        files={"face_photo": ("iris.png", png_bytes(make_face_image(identity=15)), "image/png")},
    )
    assert "embedding_path" not in created.json()
    pid = created.json()["id"]

    assert "embedding_path" not in (await client.get(f"/api/v1/persons/{pid}")).json()
    assert all("embedding_path" not in row for row in (await client.get("/api/v1/persons/")).json())
    assert "embedding_path" not in (
        await client.put(f"/api/v1/persons/{pid}", json={"alias": "I"})
    ).json()
    enrolled = await client.post(
        f"/api/v1/persons/{pid}/enroll-face",
        files={"face_photo": ("iris2.png", png_bytes(make_face_image(identity=16)), "image/png")},
    )
    assert "embedding_path" not in enrolled.json()


@pytest.mark.asyncio
async def test_embedding_runs_off_event_loop_thread(
    client: AsyncClient,
    stub_face_engine: StubFaceEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Face embedding runs inside an executor worker thread, not the event loop thread."""
    loop_thread_id = threading.get_ident()
    recorded_threads: list[int] = []
    orig_embed = stub_face_engine.embed

    def _tracking_embed(img: np.ndarray) -> np.ndarray | None:
        recorded_threads.append(threading.get_ident())
        return orig_embed(img)

    monkeypatch.setattr(stub_face_engine, "embed", _tracking_embed)

    resp = await client.post(
        "/api/v1/persons/",
        data={"name": "WorkerThread"},
        files={"face_photo": ("wt.png", png_bytes(make_face_image(identity=21)), "image/png")},
    )
    assert resp.status_code == 201
    assert recorded_threads
    assert all(tid != loop_thread_id for tid in recorded_threads)


@pytest.mark.asyncio
async def test_create_cleans_up_on_failure_after_flush(
    app: FastAPI,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure saving embedding after flush rolls back DB row and deletes written image."""

    def _boom(_settings: Settings, _person_id: int, _vec: np.ndarray) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(persons_module, "save_embedding", _boom)

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as ac:
        resp = await ac.post(
            "/api/v1/persons/",
            data={"name": "FailAfterFlush"},
            files={"face_photo": ("fail.png", png_bytes(make_face_image(identity=22)), "image/png")},
        )
        assert resp.status_code == 500

    async with app.state.session_factory() as session:
        assert (await session.execute(select(Person))).scalars().all() == []
    assert list(settings.uploads_dir.iterdir()) == []
    assert list(settings.embeddings_dir.iterdir()) == []
