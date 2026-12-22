"""Observer factory and optional stream-stop lifecycle protocol."""

from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.services.alerts import AlertObserver
from app.services.heatmap import HeatmapObserver
from app.services.recorder import CameraContext, DetectionObserver
from app.services.timeline import TimelineObserver


@runtime_checkable
class StopAwareObserver(Protocol):
    """Optional observer hook invoked once when a camera stream run terminates."""

    async def on_stream_stop(
        self,
        camera: CameraContext,
        session_factory: async_sessionmaker[AsyncSession],
        timestamp: datetime,
    ) -> None:
        """Finalize any open per-stream observer state (e.g., timeline intervals)."""
        ...


def build_observers(
    app_state: Any,
    camera: CameraContext,
    *,
    live: bool = True,
    alerts_enabled: bool = True,
) -> list[DetectionObserver]:
    """Build fresh per-run observers: [HeatmapObserver, TimelineObserver, AlertObserver]."""
    _ = camera
    settings = app_state.settings
    session_factory = app_state.session_factory
    ws_manager = getattr(app_state, "ws_manager", None)
    return [
        HeatmapObserver(),
        TimelineObserver(settings, session_factory),
        AlertObserver(settings, ws_manager, broadcast=live, enabled=alerts_enabled),
    ]
