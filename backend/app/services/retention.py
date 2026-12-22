"""Periodic snapshot retention cleanup for data/snapshots only (NFR-08)."""

import asyncio
from datetime import datetime

from loguru import logger

from app.config import Settings
from app.db import utcnow

RETENTION_INTERVAL_SECONDS = 86400.0  # 24 hours


def cleanup_old_snapshots(settings: Settings, now: datetime | None = None) -> int:
    """Delete files in data/snapshots older than SNAPSHOT_RETENTION_DAYS (0 disables)."""
    days = int(settings.SNAPSHOT_RETENTION_DAYS)
    if days <= 0:
        return 0

    root = settings.snapshots_dir.resolve()
    if not root.is_dir():
        return 0

    cutoff_ts = (now or utcnow()).timestamp() - (days * 86400.0)
    removed = 0
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_file():
            continue
        try:
            resolved = entry.resolve()
            if resolved.parent != root:
                continue
            if entry.stat().st_mtime < cutoff_ts:
                entry.unlink(missing_ok=True)
                removed += 1
        except OSError as exc:
            logger.warning("Failed to remove expired snapshot {}: {}", entry.name, exc)

    if removed > 0:
        logger.info("Snapshot retention removed {} expired file(s) (> {} days)", removed, days)
    return removed


async def retention_loop(
    settings: Settings,
    interval_seconds: float = RETENTION_INTERVAL_SECONDS,
) -> None:
    """Run snapshot cleanup immediately, then once every interval_seconds until cancelled."""
    loop = asyncio.get_running_loop()
    while True:
        await loop.run_in_executor(None, cleanup_old_snapshots, settings)
        await asyncio.sleep(interval_seconds)
