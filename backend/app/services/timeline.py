"""TimelineObserver maintaining per-person appearance intervals in event time."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models import TimelineEvent
from app.services.recorder import CameraContext, PostCommitAction, RecordedDetection


@dataclass
class _OpenInterval:
    """In-memory tracking state for one open TimelineEvent row."""

    event_id: int
    entered_at: datetime
    last_seen: datetime
    similarity_sum: float
    similarity_count: int
    snapshot_path: str | None


class TimelineObserver:
    """Tracks continuous per-person intervals on a single camera run (FR-TL-01..06)."""

    def __init__(
        self,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._open: dict[int, _OpenInterval] = {}

    async def _close_in_session(self, session: AsyncSession, interval: _OpenInterval) -> None:
        """Persist exited_at, duration_seconds, and running mean similarity for an interval."""
        duration = max(0.0, (interval.last_seen - interval.entered_at).total_seconds())
        mean_sim = interval.similarity_sum / interval.similarity_count
        await session.execute(
            update(TimelineEvent)
            .where(TimelineEvent.id == interval.event_id)
            .values(
                exited_at=interval.last_seen,
                duration_seconds=duration,
                mean_similarity=mean_sim,
                snapshot_path=interval.snapshot_path,
            )
        )

    async def on_recorded(
        self,
        session: AsyncSession,
        camera: CameraContext,
        recorded: list[RecordedDetection],
        analysis: Any,
        timestamp: datetime,
    ) -> list[PostCommitAction]:
        """Open or extend intervals for matched detections inside the frame transaction."""
        _ = (analysis, timestamp)
        matched = [item for item in recorded if item.observation.match is not None]
        if not matched:
            return []

        matched.sort(key=lambda item: (item.timestamp, item.detection_id))
        gap_seconds = float(self._settings.TIMELINE_GAP_SECONDS)

        for item in matched:
            match = item.observation.match
            assert match is not None
            person_id = match.person_id
            sim = float(item.observation.match_similarity)
            ts = item.timestamp
            snap = item.snapshot_path

            interval = self._open.get(person_id)
            if interval is not None and (ts - interval.last_seen).total_seconds() >= gap_seconds:
                await self._close_in_session(session, interval)
                self._open.pop(person_id, None)
                interval = None

            if interval is None:
                event = TimelineEvent(
                    person_id=person_id,
                    camera_id=camera.id,
                    entered_at=ts,
                    exited_at=None,
                    duration_seconds=None,
                    mean_similarity=sim,
                    snapshot_path=snap,
                )
                session.add(event)
                await session.flush()
                self._open[person_id] = _OpenInterval(
                    event_id=int(event.id),
                    entered_at=ts,
                    last_seen=ts,
                    similarity_sum=sim,
                    similarity_count=1,
                    snapshot_path=snap,
                )
            else:
                interval.last_seen = max(interval.last_seen, ts)
                interval.similarity_sum += sim
                interval.similarity_count += 1
                if snap is not None:
                    interval.snapshot_path = snap
                mean_sim = interval.similarity_sum / interval.similarity_count
                await session.execute(
                    update(TimelineEvent)
                    .where(TimelineEvent.id == interval.event_id)
                    .values(
                        mean_similarity=mean_sim,
                        snapshot_path=interval.snapshot_path,
                    )
                )

        return []

    async def on_tick(
        self,
        camera: CameraContext,
        session_factory: async_sessionmaker[AsyncSession],
        timestamp: datetime,
    ) -> None:
        """Close intervals whose gap has reached TIMELINE_GAP_SECONDS (opens DB only if due)."""
        _ = camera
        if not self._open:
            return
        gap_seconds = float(self._settings.TIMELINE_GAP_SECONDS)
        due = [
            (person_id, interval)
            for person_id, interval in self._open.items()
            if (timestamp - interval.last_seen).total_seconds() >= gap_seconds
        ]
        if not due:
            return

        sf = session_factory or self._session_factory
        async with sf() as session:
            for _person_id, interval in due:
                await self._close_in_session(session, interval)
            await session.commit()

        for person_id, _interval in due:
            self._open.pop(person_id, None)

    async def on_stream_stop(
        self,
        camera: CameraContext,
        session_factory: async_sessionmaker[AsyncSession],
        timestamp: datetime,
    ) -> None:
        """Close all open intervals when a run ends (idempotent)."""
        _ = (camera, timestamp)
        if not self._open:
            return

        items = list(self._open.items())
        sf = session_factory or self._session_factory
        async with sf() as session:
            for _person_id, interval in items:
                await self._close_in_session(session, interval)
            await session.commit()

        self._open.clear()
