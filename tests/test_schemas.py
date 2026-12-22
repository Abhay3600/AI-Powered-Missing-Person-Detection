"""Tests for Step 3 Pydantic v2 schemas and WebSocket message contracts."""

import json
from datetime import datetime, timedelta, timezone

import pytest
from app import models
from app.models import AlertSeverity, WatchlistStatus
from app.schemas import (
    CameraCreate,
    CameraUpdate,
    DashboardStatsOut,
    DetectionOut,
    HealthOut,
    PersonCreateOut,
    PersonFields,
    PersonOut,
    PersonTimelineOut,
    PersonUpdate,
    SearchResultOut,
    TimelineBucketOut,
    TimelineEventOut,
    WSAlert,
    WSAlertData,
    WSConnected,
    WSFrame,
    WSPong,
)
from pydantic import ValidationError


def test_person_name_trimmed_and_required() -> None:
    """Person names are trimmed; blank and empty names raise ValidationError."""
    person = PersonFields(name="  Ann  ")
    assert person.name == "Ann"

    updated = PersonUpdate(name="  Bob  ")
    assert updated.name == "Bob"

    for bad_name in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError):
            PersonFields(name=bad_name)
        with pytest.raises(ValidationError):
            PersonUpdate(name=bad_name)


def test_person_age_range() -> None:
    """Person age accepts 0..120 and rejects -1 and 121."""
    assert PersonFields(name="Infant", age=0).age == 0
    assert PersonFields(name="Elder", age=120).age == 120
    assert PersonFields(name="Unknown").age is None

    for bad_age in (-1, 121):
        with pytest.raises(ValidationError):
            PersonFields(name="Bad", age=bad_age)
        with pytest.raises(ValidationError):
            PersonUpdate(age=bad_age)


def test_watchlist_status_validation() -> None:
    """Invalid watchlist_status values are rejected."""
    assert PersonFields(name="Clean").watchlist_status == WatchlistStatus.NONE
    assert PersonFields(name="POI", watchlist_status="person_of_interest").watchlist_status == (
        WatchlistStatus.PERSON_OF_INTEREST
    )

    with pytest.raises(ValidationError):
        PersonFields(name="Bad", watchlist_status="wanted")

    with pytest.raises(ValidationError):
        PersonUpdate(watchlist_status="invalid_status")


def test_camera_update_ignores_status() -> None:
    """CameraUpdate silently ignores an incoming status key and exposes no status field."""
    payload = CameraUpdate(name="Lobby", status="active")
    assert payload.name == "Lobby"
    assert not hasattr(payload, "status")
    assert "status" not in CameraUpdate.model_fields
    assert "status" not in payload.model_dump()


def test_camera_ranges() -> None:
    """CameraCreate and CameraUpdate validate lat, lon, fps, and resolution."""
    cam = CameraCreate(name="Main Gate")
    assert cam.fps == 25.0
    assert cam.resolution == "1920x1080"

    with pytest.raises(ValidationError):
        CameraCreate(name="Bad Lat", latitude=91.0)

    with pytest.raises(ValidationError):
        CameraCreate(name="Bad Lon", longitude=-181.0)

    with pytest.raises(ValidationError):
        CameraCreate(name="Bad FPS", fps=0)

    with pytest.raises(ValidationError):
        CameraCreate(name="Bad Res", resolution="big")

    with pytest.raises(ValidationError):
        CameraUpdate(latitude=91.0)

    with pytest.raises(ValidationError):
        CameraUpdate(longitude=-181.0)

    with pytest.raises(ValidationError):
        CameraUpdate(fps=0)

    with pytest.raises(ValidationError):
        CameraUpdate(resolution="big")


def test_datetime_serializes_with_z() -> None:
    """All datetime fields serialize as ISO-8601 UTC ending with 'Z', never '+00:00'."""
    ist = timezone(timedelta(hours=5, minutes=30))
    aware_dt = datetime(2026, 12, 22, 14, 30, 0, tzinfo=ist)

    health = HealthOut(
        status="ok",
        version="2.0.0",
        timestamp=aware_dt,
        db="ok",
        detector="ok",
        face_engine="ok",
        streams_running=0,
    )
    raw = health.model_dump_json()
    assert "+00:00" not in raw
    parsed = json.loads(raw)
    assert parsed["timestamp"] == "2026-12-22T09:00:00Z"

    person_out = PersonOut(
        id=1,
        name="Alice",
        watchlist_status=WatchlistStatus.NONE,
        has_embedding=False,
        is_active=True,
        created_at=aware_dt,
        updated_at=aware_dt,
    )
    timeline = PersonTimelineOut(
        person=person_out,
        events=[
            TimelineEventOut(
                id=10,
                camera_id=1,
                camera_name="Gate",
                entered_at=aware_dt,
                exited_at=aware_dt,
                duration_seconds=0.0,
                mean_similarity=0.8,
            )
        ],
        total_cameras=1,
        total_duration_seconds=0.0,
        first_seen=aware_dt,
        last_seen=aware_dt,
    )
    tl_raw = timeline.model_dump_json()
    assert "+00:00" not in tl_raw
    tl_parsed = json.loads(tl_raw)
    assert tl_parsed["first_seen"].endswith("Z")
    assert tl_parsed["person"]["created_at"].endswith("Z")
    assert tl_parsed["events"][0]["entered_at"].endswith("Z")


def test_naive_datetime_rejected() -> None:
    """Naive datetimes (objects or ISO strings) are rejected on input and WS models."""
    naive_dt = datetime(2026, 12, 22, 12, 0, 0)

    with pytest.raises(ValidationError):
        WSConnected(timestamp=naive_dt)

    with pytest.raises(ValidationError):
        WSPong(timestamp="2026-12-22T12:00:00")

    with pytest.raises(ValidationError):
        TimelineBucketOut(bucket=naive_dt, count=3)

    with pytest.raises(ValidationError):
        DetectionOut(
            id=1,
            camera_id=1,
            track_id=1,
            timestamp=naive_dt,
            bbox_x1=0.0,
            bbox_y1=0.0,
            bbox_x2=10.0,
            bbox_y2=20.0,
            detector_confidence=0.9,
            match_similarity=0.0,
            is_watchlist_hit=False,
        )


def test_person_out_from_orm_hides_embedding_path() -> None:
    """PersonOut maps ORM embedding_path to has_embedding without exposing embedding_path."""
    now = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017
    orm_with_emb = models.Person(
        id=1,
        name="With Face",
        alias="WF",
        age=30,
        description="Enrolled",
        watchlist_status=WatchlistStatus.MISSING,
        embedding_path="data/embeddings/person_1.npy",
        face_image_path="data/uploads/person_1_face.jpg",
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    out = PersonOut.model_validate(orm_with_emb)
    dumped = out.model_dump()
    assert out.has_embedding is True
    assert "embedding_path" not in dumped
    assert "embedding_path" not in PersonOut.model_fields

    orm_no_emb = models.Person(
        id=2,
        name="No Face",
        watchlist_status=WatchlistStatus.NONE,
        embedding_path=None,
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    created = PersonCreateOut.model_validate(orm_no_emb)
    assert created.has_embedding is False
    assert created.warning is None
    assert "embedding_path" not in created.model_dump()


def test_search_result_similarity_rounded() -> None:
    """SearchResultOut rounds similarity to 4 decimal places."""
    res = SearchResultOut(
        person_id=1,
        name="Alice",
        watchlist_status=WatchlistStatus.SUSPECT,
        similarity=0.123456,
        is_match=False,
    )
    assert res.similarity == 0.1235


def test_dashboard_fields_exact() -> None:
    """DashboardStatsOut contains exactly the 11 fields required by FR-AN-01."""
    expected_fields = {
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
    assert set(DashboardStatsOut.model_fields.keys()) == expected_fields


def test_ws_messages_shape() -> None:
    """WebSocket messages serialize to the exact keys specified in SRS 8.1 and 8.2."""
    now = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017

    connected = json.loads(WSConnected(timestamp=now).model_dump_json())
    assert set(connected.keys()) == {"type", "timestamp"}
    assert connected["type"] == "connected"
    assert connected["timestamp"].endswith("Z")

    pong = json.loads(WSPong(timestamp=now).model_dump_json())
    assert set(pong.keys()) == {"type", "timestamp"}
    assert pong["type"] == "pong"
    assert pong["timestamp"].endswith("Z")

    frame = json.loads(
        WSFrame(camera_id=1, fps=8.2, detections=2, frame_b64="abc").model_dump_json()
    )
    assert set(frame.keys()) == {"type", "camera_id", "fps", "detections", "frame_b64"}
    assert frame["type"] == "frame"

    alert = json.loads(
        WSAlert(
            data=WSAlertData(
                alert_id=12,
                person_id=3,
                person_name="Example",
                camera_id=1,
                severity=AlertSeverity.HIGH,
                message="MISSING — Example detected at Camera 1 (Entry)",
                snapshot_path="cam1_ab12cd34.jpg",
            )
        ).model_dump_json()
    )
    assert set(alert.keys()) == {"type", "data"}
    assert alert["type"] == "alert"
    assert set(alert["data"].keys()) == {
        "alert_id",
        "person_id",
        "person_name",
        "camera_id",
        "severity",
        "message",
        "snapshot_path",
    }
    assert alert["data"]["severity"] == "high"

    with pytest.raises(ValidationError):
        WSFrame(camera_id=1, fps=8.2, detections=2)


def test_detection_out_has_renamed_fields() -> None:
    """DetectionOut exposes detector_confidence and match_similarity, not prototype names."""
    fields = set(DetectionOut.model_fields.keys())
    assert "detector_confidence" in fields
    assert "match_similarity" in fields
    assert "face_confidence" not in fields
    assert "reid_confidence" not in fields
