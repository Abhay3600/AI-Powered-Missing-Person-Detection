"""Integration tests for GET /api/v1/persons/{person_id}/timeline."""

from datetime import datetime, timedelta, timezone

import pytest
from app.api import persons as persons_module
from app.models import Camera, TimelineEvent
from fastapi import FastAPI
from httpx import AsyncClient


async def _create_person(client: AsyncClient, name: str = "Alice") -> int:
    resp = await client.post("/api/v1/persons/", data={"name": name})
    assert resp.status_code == 201
    return int(resp.json()["id"])


@pytest.mark.asyncio
async def test_timeline_404_for_unknown_and_inactive(client: AsyncClient) -> None:
    """Timeline returns 404 for missing or soft-deleted persons."""
    assert (await client.get("/api/v1/persons/99999/timeline")).status_code == 404

    pid = await _create_person(client, "Inactive")
    await client.delete(f"/api/v1/persons/{pid}")
    assert (await client.get(f"/api/v1/persons/{pid}/timeline")).status_code == 404


@pytest.mark.asyncio
async def test_events_ascending_with_camera_fields(app: FastAPI, client: AsyncClient) -> None:
    """Events are returned ascending by entered_at with joined camera metadata."""
    pid = await _create_person(client, "Bob")
    t1 = datetime(2026, 12, 22, 8, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    t2 = t1 + timedelta(minutes=15)

    async with app.state.session_factory() as session:
        cam1 = Camera(name="Gate 1", location="Main Building", zone="North")
        cam2 = Camera(name="Lobby", location="Main Building", zone="Center")
        session.add_all([cam1, cam2])
        await session.flush()

        session.add_all(
            [
                TimelineEvent(
                    person_id=pid,
                    camera_id=cam2.id,
                    entered_at=t2,
                    exited_at=t2 + timedelta(seconds=30),
                    duration_seconds=30.0,
                    mean_similarity=0.82,
                    snapshot_path="cam2_snap.jpg",
                ),
                TimelineEvent(
                    person_id=pid,
                    camera_id=cam1.id,
                    entered_at=t1,
                    exited_at=t1 + timedelta(seconds=45),
                    duration_seconds=45.0,
                    mean_similarity=0.88,
                    snapshot_path="cam1_snap.jpg",
                ),
            ]
        )
        await session.commit()

    resp = await client.get(f"/api/v1/persons/{pid}/timeline")
    assert resp.status_code == 200
    events = resp.json()["events"]
    assert len(events) == 2
    assert events[0]["camera_name"] == "Gate 1"
    assert events[0]["location"] == "Main Building"
    assert events[0]["zone"] == "North"
    assert events[1]["camera_name"] == "Lobby"
    assert events[1]["zone"] == "Center"


@pytest.mark.asyncio
async def test_aggregates(app: FastAPI, client: AsyncClient) -> None:
    """3 events across 2 cameras produce accurate distinct count, sum duration, first/last seen."""
    pid = await _create_person(client, "Carol")
    t1 = datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    t2 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    t3 = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        c1 = Camera(name="C1")
        c2 = Camera(name="C2")
        session.add_all([c1, c2])
        await session.flush()

        session.add_all(
            [
                TimelineEvent(
                    person_id=pid,
                    camera_id=c1.id,
                    entered_at=t1,
                    exited_at=t1 + timedelta(seconds=20),
                    duration_seconds=20.0,
                    mean_similarity=0.7,
                ),
                TimelineEvent(
                    person_id=pid,
                    camera_id=c2.id,
                    entered_at=t2,
                    exited_at=t2 + timedelta(seconds=35),
                    duration_seconds=35.0,
                    mean_similarity=0.8,
                ),
                TimelineEvent(
                    person_id=pid,
                    camera_id=c1.id,
                    entered_at=t3,
                    exited_at=t3 + timedelta(seconds=15),
                    duration_seconds=15.0,
                    mean_similarity=0.9,
                ),
            ]
        )
        await session.commit()

    body = (await client.get(f"/api/v1/persons/{pid}/timeline")).json()
    assert body["total_cameras"] == 2
    assert body["total_duration_seconds"] == 70.0
    assert body["first_seen"] == "2026-12-20T10:00:00Z"
    assert body["last_seen"] == "2026-12-22T10:00:15Z"


@pytest.mark.asyncio
async def test_open_interval(app: FastAPI, client: AsyncClient) -> None:
    """Open interval contributes 0 duration and sets last_seen equal to entered_at."""
    pid = await _create_person(client, "Dave")
    entered = datetime(2026, 12, 22, 9, 30, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        cam = Camera(name="Open Cam")
        session.add(cam)
        await session.flush()
        session.add(
            TimelineEvent(
                person_id=pid,
                camera_id=cam.id,
                entered_at=entered,
                exited_at=None,
                duration_seconds=None,
                mean_similarity=0.85,
            )
        )
        await session.commit()

    body = (await client.get(f"/api/v1/persons/{pid}/timeline")).json()
    assert body["total_cameras"] == 1
    assert body["total_duration_seconds"] == 0.0
    assert body["first_seen"] == "2026-12-22T09:30:00Z"
    assert body["last_seen"] == "2026-12-22T09:30:00Z"
    assert body["events"][0]["exited_at"] is None


@pytest.mark.asyncio
async def test_days_filter_uses_overlap(app: FastAPI, client: AsyncClient) -> None:
    """days filter excludes old closed events and keeps old open and recent events."""
    pid = await _create_person(client, "Eve")
    now = datetime.now(timezone.utc)  # noqa: UP017
    old_entered = now - timedelta(days=30)
    old_exited = now - timedelta(days=29)
    recent_entered = now - timedelta(hours=2)

    async with app.state.session_factory() as session:
        cam = Camera(name="Filter Cam")
        session.add(cam)
        await session.flush()

        old_closed = TimelineEvent(
            person_id=pid,
            camera_id=cam.id,
            entered_at=old_entered,
            exited_at=old_exited,
            duration_seconds=86400.0,
            mean_similarity=0.7,
        )
        old_open = TimelineEvent(
            person_id=pid,
            camera_id=cam.id,
            entered_at=old_entered + timedelta(hours=1),
            exited_at=None,
            duration_seconds=None,
            mean_similarity=0.75,
        )
        recent = TimelineEvent(
            person_id=pid,
            camera_id=cam.id,
            entered_at=recent_entered,
            exited_at=recent_entered + timedelta(seconds=60),
            duration_seconds=60.0,
            mean_similarity=0.9,
        )
        session.add_all([old_closed, old_open, recent])
        await session.commit()
        keep_ids = {old_open.id, recent.id}

    resp = await client.get(f"/api/v1/persons/{pid}/timeline", params={"days": 7})
    assert resp.status_code == 200
    body = resp.json()
    assert {event["id"] for event in body["events"]} == keep_ids
    assert body["total_duration_seconds"] == 60.0

    assert (await client.get(f"/api/v1/persons/{pid}/timeline", params={"days": 0})).status_code == 422
    assert (
        await client.get(f"/api/v1/persons/{pid}/timeline", params={"days": 366})
    ).status_code == 422


@pytest.mark.asyncio
async def test_empty_timeline_shape(client: AsyncClient) -> None:
    """Empty timeline returns zeroed aggregates and null first/last seen."""
    pid = await _create_person(client, "Zero")
    resp = await client.get(f"/api/v1/persons/{pid}/timeline")
    assert resp.status_code == 200
    body = resp.json()
    assert body["events"] == []
    assert body["total_cameras"] == 0
    assert body["total_duration_seconds"] == 0.0
    assert body["first_seen"] is None
    assert body["last_seen"] is None
    assert body["person"]["id"] == pid


@pytest.mark.asyncio
async def test_event_cap_keeps_latest_but_aggregates_cover_all(
    app: FastAPI,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Capping returned events keeps the latest N ascending while aggregates cover all rows."""
    monkeypatch.setattr(persons_module, "TIMELINE_EVENT_LIMIT", 3)
    pid = await _create_person(client, "Capped")
    base = datetime(2026, 12, 22, 1, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        cam1 = Camera(name="Cap Cam 1")
        cam2 = Camera(name="Cap Cam 2")
        session.add_all([cam1, cam2])
        await session.flush()

        for idx in range(5):
            cam_id = cam1.id if idx == 0 else cam2.id
            entered = base + timedelta(hours=idx)
            session.add(
                TimelineEvent(
                    person_id=pid,
                    camera_id=cam_id,
                    entered_at=entered,
                    exited_at=entered + timedelta(seconds=10),
                    duration_seconds=10.0,
                    mean_similarity=0.8,
                )
            )
        await session.commit()

    body = (await client.get(f"/api/v1/persons/{pid}/timeline")).json()
    assert len(body["events"]) == 3
    assert [e["entered_at"] for e in body["events"]] == [
        "2026-12-22T03:00:00Z",
        "2026-12-22T04:00:00Z",
        "2026-12-22T05:00:00Z",
    ]
    assert body["total_cameras"] == 2
    assert body["total_duration_seconds"] == 50.0
    assert body["first_seen"] == "2026-12-22T01:00:00Z"
    assert body["last_seen"] == "2026-12-22T05:00:10Z"


@pytest.mark.asyncio
async def test_datetimes_end_with_z(app: FastAPI, client: AsyncClient) -> None:
    """All timestamps in timeline responses end with 'Z' and never '+00:00'."""
    pid = await _create_person(client, "ZCheck")
    entered = datetime(2026, 12, 22, 6, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    async with app.state.session_factory() as session:
        cam = Camera(name="Z Cam")
        session.add(cam)
        await session.flush()
        session.add(
            TimelineEvent(
                person_id=pid,
                camera_id=cam.id,
                entered_at=entered,
                exited_at=entered + timedelta(seconds=5),
                duration_seconds=5.0,
                mean_similarity=0.85,
            )
        )
        await session.commit()

    resp = await client.get(f"/api/v1/persons/{pid}/timeline")
    assert resp.status_code == 200
    assert "+00:00" not in resp.text
    body = resp.json()
    assert body["first_seen"].endswith("Z")
    assert body["last_seen"].endswith("Z")
    assert body["events"][0]["entered_at"].endswith("Z")
    assert body["events"][0]["exited_at"].endswith("Z")
    assert body["person"]["created_at"].endswith("Z")
