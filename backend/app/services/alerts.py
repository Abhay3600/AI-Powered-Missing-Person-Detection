"""AlertObserver creating cooldown-guarded watchlist alerts and post-commit WS broadcasts."""

from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.models import Alert, AlertSeverity, WatchlistStatus
from app.services.recorder import CameraContext, PostCommitAction, RecordedDetection
from app.services.ws_manager import ConnectionManager


def _format_alert_message(status: WatchlistStatus, name: str, camera: CameraContext) -> str:
    """Format SRS FR-ALR-02 alert message, omitting zone parentheses when empty."""
    status_text = status.value.replace("_", " ").upper()
    base = f"{status_text} — {name} detected at {camera.name}"
    if camera.zone and camera.zone.strip():
        return f"{base} ({camera.zone.strip()})"
    return base


class AlertObserver:
    """Creates watchlist Alert rows with per-(person, camera) event-time cooldowns."""

    def __init__(
        self,
        settings: Settings,
        ws_manager: ConnectionManager | None = None,
        *,
        broadcast: bool = True,
        enabled: bool = True,
    ) -> None:
        self._settings = settings
        self._ws_manager = ws_manager
        self._broadcast = broadcast
        self._enabled = enabled
        self._last_alert_at: dict[int, datetime | None] = {}

    async def on_recorded(
        self,
        session: AsyncSession,
        camera: CameraContext,
        recorded: list[RecordedDetection],
        analysis: Any,
        timestamp: datetime,
    ) -> list[PostCommitAction]:
        """Insert alerts for eligible watchlist hits and return post-commit WS actions."""
        _ = (analysis, timestamp)
        if not self._enabled:
            return []

        actions: list[PostCommitAction] = []
        alerted_this_frame: set[int] = set()
        cooldown = float(self._settings.ALERT_COOLDOWN_SECONDS)
        critical_sim = float(self._settings.CRITICAL_SIMILARITY)

        for item in recorded:
            match = item.observation.match
            if match is None or match.watchlist_status == WatchlistStatus.NONE:
                continue

            person_id = match.person_id
            if person_id in alerted_this_frame:
                continue

            if person_id not in self._last_alert_at:
                last_db = (
                    await session.execute(
                        select(func.max(Alert.triggered_at)).where(
                            Alert.person_id == person_id,
                            Alert.camera_id == camera.id,
                        )
                    )
                ).scalar_one_or_none()
                self._last_alert_at[person_id] = last_db

            last_ts = self._last_alert_at[person_id]
            if last_ts is not None and (item.timestamp - last_ts).total_seconds() < cooldown:
                continue

            if (
                match.watchlist_status == WatchlistStatus.SUSPECT
                and item.observation.match_similarity >= critical_sim
            ):
                severity = AlertSeverity.CRITICAL
            else:
                severity = AlertSeverity.HIGH

            title = f"Watchlist Match: {match.name}"
            message = _format_alert_message(match.watchlist_status, match.name, camera)
            snapshot_path = item.snapshot_path

            alert = Alert(
                person_id=person_id,
                camera_id=camera.id,
                severity=severity,
                title=title,
                message=message,
                snapshot_path=snapshot_path,
                is_acknowledged=False,
                triggered_at=item.timestamp,
            )
            session.add(alert)
            await session.flush()

            self._last_alert_at[person_id] = item.timestamp
            alerted_this_frame.add(person_id)

            if self._broadcast and self._ws_manager is not None:
                ws_mgr = self._ws_manager
                alert_id = int(alert.id)
                person_name = match.name
                camera_id = camera.id
                sev = severity
                msg = message
                snap = snapshot_path

                async def _send_ws(
                    _ws: ConnectionManager = ws_mgr,
                    _aid: int = alert_id,
                    _pid: int = person_id,
                    _pname: str = person_name,
                    _cid: int = camera_id,
                    _sev: AlertSeverity = sev,
                    _msg: str = msg,
                    _snap: str | None = snap,
                ) -> None:
                    await _ws.broadcast_alert(
                        alert_id=_aid,
                        person_id=_pid,
                        person_name=_pname,
                        camera_id=_cid,
                        severity=_sev,
                        message=_msg,
                        snapshot_path=_snap,
                    )

                actions.append(_send_ws)

        return actions
