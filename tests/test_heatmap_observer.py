"""Tests for HeatmapObserver (FR-HM-01, T-27)."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Camera, HeatmapCell
from app.services.heatmap import HeatmapObserver
from app.services.interfaces import Box
from app.services.pipeline import FrameAnalysis, TrackObservation
from app.services.recorder import CameraContext, RecordedDetection
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import event, select

BASE_TS = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)  # noqa: UP017


def _rec(det_id: int, box: Box, ts: datetime = BASE_TS) -> RecordedDetection:
    obs = TrackObservation(
        track_id=det_id,
        box=box,
        detector_confidence=0.9,
        match=None,
        match_similarity=0.0,
        embedded_this_frame=False,
        identity_changed=False,
        is_first_emission=False,
        person_crop=np.zeros((20, 20, 3), dtype=np.uint8),
    )
    return RecordedDetection(
        detection_id=det_id,
        track_id=det_id,
        timestamp=ts,
        observation=obs,
        snapshot_path=None,
    )


def _analysis(width: int = 200, height: int = 100) -> FrameAnalysis:
    return FrameAnalysis(
        frame_width=width,
        frame_height=height,
        observations=[],
        raw_detection_count=0,
        skipped_degenerate=0,
        detect_ms=0.0,
        embed_ms=0.0,
    )


@pytest.mark.asyncio
async def test_T27_grid_mapping_boundaries_and_non_square_frame(tmp_path: Path) -> None:
    """Verify (0,0), clamped (19,9), exact boundary cx=w/20 -> cell 1, and non-square mapping."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    settings.db_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="HeatCam")
            session.add(cam)
            await session.commit()
            cid = cam.id

        obs = HeatmapObserver()
        ctx = CameraContext(id=cid, name="HeatCam")
        # Non-square 1000x500 frame -> cell width = 50, cell height = 50
        analysis = _analysis(width=1000, height=500)
        recs = [
            _rec(1, Box(0, 0, 10, 10, 0.9)),  # centre (5,5) -> (0, 0)
            _rec(2, Box(995, 495, 1010, 510, 0.9)),  # centre (1002.5, 502.5) -> clamped (19, 9)
            _rec(3, Box(40, 20, 60, 40, 0.9)),  # centre (50, 30) = w/20 -> (1, 0)
            _rec(4, Box(240, 140, 260, 160, 0.9)),  # centre (250, 150) -> (5, 3)
        ]
        async with sf() as session:
            await obs.on_recorded(session, ctx, recs, analysis, BASE_TS)
            await session.commit()

        async with sf() as session:
            rows = (
                await session.execute(
                    select(HeatmapCell).order_by(HeatmapCell.grid_y, HeatmapCell.grid_x)
                )
            ).scalars().all()
        assert [(r.grid_x, r.grid_y, r.count) for r in rows] == [
            (0, 0, 1),
            (1, 0, 1),
            (5, 3, 1),
            (19, 9, 1),
        ]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_same_cell_aggregated_one_statement_and_repeated_frames_increment(
    tmp_path: Path,
) -> None:
    """Multiple unmatched detections in one cell execute 1 upsert; repeat frames increment count."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    settings.db_dir.mkdir(parents=True, exist_ok=True)
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="AggCam")
            session.add(cam)
            await session.commit()
            cid = cam.id

        obs = HeatmapObserver()
        ctx = CameraContext(id=cid, name="AggCam")
        analysis = _analysis(width=200, height=100)
        recs = [
            _rec(1, Box(0, 0, 8, 8, 0.9)),
            _rec(2, Box(2, 2, 6, 6, 0.9)),
            _rec(3, Box(1, 1, 7, 7, 0.9)),
        ]

        executed_sql: list[str] = []

        def _capture_sql(_conn, _cursor, statement, _params, _ctx, _many):
            if "heatmap_cells" in statement.lower():
                executed_sql.append(statement)

        event.listen(engine.sync_engine, "before_cursor_execute", _capture_sql)
        try:
            async with sf() as session:
                await obs.on_recorded(session, ctx, recs, analysis, BASE_TS)
                await session.commit()
            assert len(executed_sql) == 1

            async with sf() as session:
                await obs.on_recorded(session, ctx, recs[:2], analysis, BASE_TS)
                await session.commit()
            assert len(executed_sql) == 2
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", _capture_sql)

        async with sf() as session:
            row = (await session.execute(select(HeatmapCell))).scalar_one()
        assert row.grid_x == 0 and row.grid_y == 0
        assert row.count == 5
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_date_bucket_uses_event_timestamp_date_and_api_returns_cells(
    app: FastAPI,
    client: AsyncClient,
) -> None:
    """date_bucket follows event UTC date (not today), and GET /cameras/{id}/heatmap reads it."""
    sf = app.state.session_factory
    async with sf() as session:
        cam = Camera(name="DateCam")
        session.add(cam)
        await session.commit()
        cid = cam.id

    obs = HeatmapObserver()
    ctx = CameraContext(id=cid, name="DateCam")
    past_ts = BASE_TS - timedelta(days=3)
    async with sf() as session:
        await obs.on_recorded(
            session,
            ctx,
            [_rec(1, Box(10, 10, 30, 30, 0.9), past_ts)],
            _analysis(200, 100),
            past_ts,
        )
        await session.commit()

    resp = await client.get(f"/api/v1/cameras/{cid}/heatmap", params={"date": "2026-12-19"})
    assert resp.status_code == 200
    assert resp.json() == [{"grid_x": 2, "grid_y": 2, "count": 1}]
