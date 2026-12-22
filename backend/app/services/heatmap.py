"""HeatmapObserver batch-upserting 20x10 spatial detection counts per frame."""

import math
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import HeatmapCell
from app.services.recorder import CameraContext, PostCommitAction, RecordedDetection

HEATMAP_GRID_WIDTH = 20
HEATMAP_GRID_HEIGHT = 10


class HeatmapObserver:
    """Upserts per-frame aggregated 20x10 heatmap cell counts using event UTC date."""

    async def on_recorded(
        self,
        session: AsyncSession,
        camera: CameraContext,
        recorded: list[RecordedDetection],
        analysis: Any,
        timestamp: datetime,
    ) -> list[PostCommitAction]:
        """Aggregate bbox centres per distinct grid cell and issue one upsert per cell."""
        frame_w = float(analysis.frame_width)
        frame_h = float(analysis.frame_height)
        if not recorded or frame_w <= 0.0 or frame_h <= 0.0:
            return []

        counts: Counter[tuple[int, int]] = Counter()
        for item in recorded:
            box = item.observation.box
            cx = (box.x1 + box.x2) / 2.0
            cy = (box.y1 + box.y2) / 2.0
            gx = max(0, min(HEATMAP_GRID_WIDTH - 1, math.floor(cx / frame_w * HEATMAP_GRID_WIDTH)))
            gy = max(0, min(HEATMAP_GRID_HEIGHT - 1, math.floor(cy / frame_h * HEATMAP_GRID_HEIGHT)))
            counts[(gx, gy)] += 1

        date_bucket = timestamp.astimezone(timezone.utc).date().isoformat()  # noqa: UP017
        for (gx, gy), delta in counts.items():
            stmt = (
                sqlite_insert(HeatmapCell)
                .values(
                    camera_id=camera.id,
                    grid_x=gx,
                    grid_y=gy,
                    date_bucket=date_bucket,
                    count=delta,
                )
                .on_conflict_do_update(
                    index_elements=["camera_id", "grid_x", "grid_y", "date_bucket"],
                    set_={"count": HeatmapCell.count + delta},
                )
            )
            await session.execute(stmt)

        return []
