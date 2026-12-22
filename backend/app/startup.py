"""Startup recovery tasks restoring consistent DB state after a restart."""

from loguru import logger
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import utcnow
from app.models import Camera, CameraStatus, JobStatus, TimelineEvent, VideoJob


async def startup_recovery(
    session_factory: async_sessionmaker[AsyncSession],
) -> dict[str, int]:
    """Fail stale jobs, close open timeline intervals, and reset active cameras."""
    now = utcnow()
    async with session_factory() as session:
        jobs_result = await session.execute(
            update(VideoJob)
            .where(VideoJob.status.in_((JobStatus.QUEUED, JobStatus.PROCESSING)))
            .values(
                status=JobStatus.FAILED,
                error="server restarted",
                completed_at=now,
            )
        )
        timelines_result = await session.execute(
            update(TimelineEvent)
            .where(TimelineEvent.exited_at.is_(None))
            .values(
                exited_at=TimelineEvent.entered_at,
                duration_seconds=0.0,
            )
        )
        cameras_result = await session.execute(
            update(Camera)
            .where(Camera.status == CameraStatus.ACTIVE)
            .values(status=CameraStatus.INACTIVE)
        )
        await session.commit()

    counts = {
        "jobs_failed": int(jobs_result.rowcount or 0),
        "timelines_closed": int(timelines_result.rowcount or 0),
        "cameras_reset": int(cameras_result.rowcount or 0),
    }
    logger.info(
        "Startup recovery complete: jobs_failed={}, timelines_closed={}, cameras_reset={}",
        counts["jobs_failed"],
        counts["timelines_closed"],
        counts["cameras_reset"],
    )
    return counts
