"""Integration tests for POST /api/v1/persons/search/by-image."""

import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from app.config import Settings
from app.main import create_app
from app.models import Camera, Detection
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy import event

from tests.stubs import (
    StubDetector,
    StubFaceEngine,
    expected_similarity,
    make_face_image,
    png_bytes,
)


async def _enroll_person(
    client: AsyncClient,
    *,
    name: str,
    identity: int,
    watchlist_status: str = "none",
) -> dict[str, object]:
    resp = await client.post(
        "/api/v1/persons/",
        data={"name": name, "watchlist_status": watchlist_status},
        files={
            "face_photo": (
                f"{name}.png",
                png_bytes(make_face_image(identity=identity, variant=0)),
                "image/png",
            )
        },
    )
    assert resp.status_code == 201
    return resp.json()


@pytest.mark.asyncio
async def test_T09_results_sorted_and_is_match_consistent(client: AsyncClient) -> None:
    """Search returns results sorted descending with is_match aligned to threshold (unfiltered)."""
    alice = await _enroll_person(client, name="Alice", identity=10, watchlist_status="missing")
    bob = await _enroll_person(client, name="Bob", identity=20, watchlist_status="none")

    close_resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={
            "file": ("probe.png", png_bytes(make_face_image(identity=10, variant=50)), "image/png")
        },
    )
    assert close_resp.status_code == 200
    close_results = close_resp.json()
    assert len(close_results) == 2
    assert close_results[0]["person_id"] == alice["id"]
    assert abs(close_results[0]["similarity"] - round(expected_similarity(50), 4)) < 1e-4
    assert close_results[0]["is_match"] is True
    assert close_results[0]["watchlist_status"] == "missing"
    assert close_results[1]["person_id"] == bob["id"]
    assert abs(close_results[1]["similarity"]) < 0.2
    assert close_results[1]["is_match"] is False

    far_resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={
            "file": ("far.png", png_bytes(make_face_image(identity=10, variant=150)), "image/png")
        },
    )
    assert far_resp.status_code == 200
    far_results = far_resp.json()
    assert len(far_results) == 2
    assert far_results[0]["person_id"] == alice["id"]
    assert abs(far_results[0]["similarity"] - round(expected_similarity(150), 4)) < 1e-4
    assert far_results[0]["is_match"] is False


@pytest.mark.asyncio
async def test_top_k_default_5_truncation_and_validation(client: AsyncClient) -> None:
    """top_k defaults to 5, truncates as requested, and rejects 0 or 21 with 422."""
    for idx in range(1, 8):
        await _enroll_person(client, name=f"P{idx}", identity=idx)

    probe_file = {"file": ("p.png", png_bytes(make_face_image(identity=3)), "image/png")}
    default_resp = await client.post("/api/v1/persons/search/by-image", files=probe_file)
    assert default_resp.status_code == 200
    assert len(default_resp.json()) == 5

    top3_resp = await client.post(
        "/api/v1/persons/search/by-image",
        params={"top_k": 3},
        files=probe_file,
    )
    assert top3_resp.status_code == 200
    assert len(top3_resp.json()) == 3

    for bad_k in (0, 21):
        bad_resp = await client.post(
            "/api/v1/persons/search/by-image",
            params={"top_k": bad_k},
            files=probe_file,
        )
        assert bad_resp.status_code == 422


@pytest.mark.asyncio
async def test_empty_gallery_returns_empty_list(client: AsyncClient) -> None:
    """Searching against an empty gallery returns HTTP 200 with []."""
    resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={"file": ("probe.png", png_bytes(make_face_image(identity=9)), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_search_error_cases(tmp_path: Path) -> None:
    """No-face -> 422, undecodable -> 422, oversize -> 413, engine unavailable -> 503."""
    cfg = Settings(_env_file=None, DATA_DIR=tmp_path / "data", MAX_IMAGE_MB=1)
    ok_app = create_app(settings=cfg, detector=StubDetector(), face_engine=StubFaceEngine())
    async with ok_app.router.lifespan_context(ok_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=ok_app),
                base_url="http://testserver",
            ) as ac:
                no_face = await ac.post(
                    "/api/v1/persons/search/by-image",
                    files={
                        "file": (
                            "blank.png",
                            png_bytes(make_face_image(identity=0)),
                            "image/png",
                        )
                    },
                )
                assert no_face.status_code == 422

                bad_bytes = await ac.post(
                    "/api/v1/persons/search/by-image",
                    files={"file": ("bad.png", b"not an image", "image/png")},
                )
                assert bad_bytes.status_code == 422

                big_payload = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (2 * 1024 * 1024))
                too_big = await ac.post(
                    "/api/v1/persons/search/by-image",
                    files={"file": ("big.png", big_payload, "image/png")},
                )
                assert too_big.status_code == 413
        finally:
            logger.remove()

    down_cfg = Settings(_env_file=None, DATA_DIR=tmp_path / "down_data")
    down_app = create_app(
        settings=down_cfg,
        detector=StubDetector(),
        face_engine=StubFaceEngine(raise_on_load=True),
    )
    async with down_app.router.lifespan_context(down_app):
        try:
            async with AsyncClient(
                transport=ASGITransport(app=down_app),
                base_url="http://testserver",
            ) as ac:
                unavail = await ac.post(
                    "/api/v1/persons/search/by-image",
                    files={
                        "file": (
                            "probe.png",
                            png_bytes(make_face_image(identity=5)),
                            "image/png",
                        )
                    },
                )
                assert unavail.status_code == 503
        finally:
            logger.remove()


@pytest.mark.asyncio
async def test_last_seen_fields(app: FastAPI, client: AsyncClient) -> None:
    """Latest detection wins for camera/time; latest non-null snapshot wins; none -> nulls."""
    p_with_det = await _enroll_person(client, name="Seen", identity=30)
    p_no_det = await _enroll_person(client, name="Unseen", identity=31)
    t1 = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    t2 = t1 + timedelta(minutes=10)
    t3 = t2 + timedelta(minutes=5)

    async with app.state.session_factory() as session:
        cam_a = Camera(name="Cam A")
        cam_b = Camera(name="Cam B")
        session.add_all([cam_a, cam_b])
        await session.flush()

        session.add_all(
            [
                Detection(
                    person_id=p_with_det["id"],
                    camera_id=cam_a.id,
                    track_id=1,
                    timestamp=t1,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=10.0,
                    bbox_y2=20.0,
                    detector_confidence=0.9,
                    match_similarity=0.8,
                    snapshot_path="cam1_old.jpg",
                ),
                Detection(
                    person_id=p_with_det["id"],
                    camera_id=cam_a.id,
                    track_id=1,
                    timestamp=t2,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=10.0,
                    bbox_y2=20.0,
                    detector_confidence=0.9,
                    match_similarity=0.85,
                    snapshot_path="cam1_latest.jpg",
                ),
                Detection(
                    person_id=p_with_det["id"],
                    camera_id=cam_b.id,
                    track_id=2,
                    timestamp=t3,
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=10.0,
                    bbox_y2=20.0,
                    detector_confidence=0.95,
                    match_similarity=0.9,
                    snapshot_path=None,
                ),
            ]
        )
        await session.commit()

    resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={"file": ("probe.png", png_bytes(make_face_image(identity=30)), "image/png")},
    )
    assert resp.status_code == 200
    by_id = {row["person_id"]: row for row in resp.json()}

    seen = by_id[p_with_det["id"]]
    assert seen["last_camera_name"] == "Cam B"
    assert seen["last_seen"] == "2026-12-22T08:15:00Z"
    assert seen["last_snapshot_path"] == "cam1_latest.jpg"
    assert seen["face_image_path"] == p_with_det["face_image_path"]

    unseen = by_id[p_no_det["id"]]
    assert unseen["last_camera_name"] is None
    assert unseen["last_seen"] is None
    assert unseen["last_snapshot_path"] is None


@pytest.mark.asyncio
async def test_soft_deleted_person_not_in_results(client: AsyncClient) -> None:
    """Soft-deleted persons disappear from search results."""
    alice = await _enroll_person(client, name="ToDelete", identity=40)
    await client.delete(f"/api/v1/persons/{alice['id']}")

    resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={"file": ("probe.png", png_bytes(make_face_image(identity=40)), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json() == []


@pytest.mark.asyncio
async def test_search_query_count_is_bounded(app: FastAPI, client: AsyncClient) -> None:
    """With 10 enrolled persons and a warm gallery, search executes <= 6 SQL statements."""
    for idx in range(1, 11):
        await _enroll_person(client, name=f"Person{idx}", identity=idx)

    await app.state.gallery.ensure_fresh(app.state.session_factory, max_age_seconds=30)

    count = 0

    def _count_sql(*_args: object) -> None:
        nonlocal count
        count += 1

    sync_engine = app.state.engine.sync_engine
    event.listen(sync_engine, "before_cursor_execute", _count_sql)
    try:
        resp = await client.post(
            "/api/v1/persons/search/by-image",
            params={"top_k": 10},
            files={"file": ("probe.png", png_bytes(make_face_image(identity=5)), "image/png")},
        )
    finally:
        event.remove(sync_engine, "before_cursor_execute", _count_sql)

    assert resp.status_code == 200
    assert len(resp.json()) == 10
    assert count <= 6


@pytest.mark.asyncio
async def test_search_embedding_runs_off_event_loop_thread(
    client: AsyncClient,
    stub_face_engine: StubFaceEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Search embedding runs in an executor thread, not the event loop thread."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    orig_embed = stub_face_engine.embed

    def _spy(img: np.ndarray) -> np.ndarray | None:
        seen_tids.append(threading.get_ident())
        return orig_embed(img)

    monkeypatch.setattr(stub_face_engine, "embed", _spy)
    resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={"file": ("probe.png", png_bytes(make_face_image(identity=1)), "image/png")},
    )
    assert resp.status_code == 200
    assert seen_tids
    assert all(tid != loop_tid for tid in seen_tids)


@pytest.mark.asyncio
async def test_search_route_not_shadowed_by_id_route(client: AsyncClient) -> None:
    """POST /api/v1/persons/search/by-image reaches the search handler, not /{person_id}."""
    resp = await client.post(
        "/api/v1/persons/search/by-image",
        files={"file": ("probe.png", png_bytes(make_face_image(identity=1)), "image/png")},
    )
    assert resp.status_code == 200
    assert resp.json() == []
