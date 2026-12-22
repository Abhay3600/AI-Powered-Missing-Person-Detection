"""WebSocket connection registry and non-blocking broadcast manager."""

import asyncio
from typing import Any

from fastapi import WebSocket
from loguru import logger
from pydantic import BaseModel

from app.db import utcnow
from app.models import AlertSeverity
from app.schemas import WSAlert, WSAlertData, WSConnected, WSFrame


class ConnectionManager:
    """Manages active WebSocket clients with serialized per-client sends and timeouts."""

    def __init__(self, send_timeout: float = 1.0) -> None:
        self._send_timeout = send_timeout
        self._connections: dict[Any, asyncio.Lock] = {}

    @property
    def client_count(self) -> int:
        """Return the number of currently registered WebSocket clients."""
        return len(self._connections)

    @property
    def has_clients(self) -> bool:
        """Return True when at least one WebSocket client is connected."""
        return bool(self._connections)

    async def connect(self, ws: WebSocket) -> None:
        """Accept a WebSocket, register it, and send the initial connected message."""
        await ws.accept()
        self._connections[ws] = asyncio.Lock()
        await self.send_to(ws, WSConnected(timestamp=utcnow()))

    def disconnect(self, ws: Any) -> None:
        """Remove a WebSocket client from the registry (idempotent)."""
        self._connections.pop(ws, None)

    async def _safe_close(self, ws: Any, code: int = 1000) -> None:
        """Close a WebSocket best-effort without raising or stalling."""
        try:
            await asyncio.wait_for(ws.close(code=code), timeout=min(self._send_timeout, 0.5))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ignoring error closing dropped WebSocket: {}", exc)

    async def _send_payload(self, ws: Any, lock: asyncio.Lock, payload: str) -> None:
        """Send a pre-serialized JSON payload to one client under its lock and timeout."""
        failed = False
        async with lock:
            if self._connections.get(ws) is not lock:
                return
            try:
                await asyncio.wait_for(ws.send_text(payload), timeout=self._send_timeout)
            except asyncio.TimeoutError:  # noqa: UP041
                logger.warning("Dropping slow WebSocket client (send timeout {:.2f}s)", self._send_timeout)
                failed = True
            except Exception as exc:  # noqa: BLE001
                logger.debug("Dropping failed WebSocket client: {}", exc)
                failed = True
        if failed:
            self.disconnect(ws)
            await self._safe_close(ws, code=1001)

    async def send_to(self, ws: Any, message: BaseModel) -> None:
        """Send a single Pydantic WS message to one connected client."""
        lock = self._connections.get(ws)
        if lock is None:
            return
        payload = message.model_dump_json()
        await self._send_payload(ws, lock, payload)

    async def broadcast(self, message: BaseModel) -> None:
        """Serialize a WS message once and broadcast concurrently to all connected clients."""
        if not self._connections:
            return
        payload = message.model_dump_json()
        snapshot = list(self._connections.items())
        await asyncio.gather(*(self._send_payload(ws, lock, payload) for ws, lock in snapshot))

    async def broadcast_frame(
        self,
        camera_id: int,
        fps: float,
        detections: int,
        frame_b64: str,
    ) -> None:
        """Construct and broadcast a WSFrame preview message."""
        if not self._connections:
            return
        message = WSFrame(
            camera_id=camera_id,
            fps=fps,
            detections=detections,
            frame_b64=frame_b64,
        )
        await self.broadcast(message)

    async def broadcast_alert(
        self,
        alert_id: int,
        person_id: int | None,
        person_name: str | None,
        camera_id: int | None,
        severity: AlertSeverity,
        message: str,
        snapshot_path: str | None,
    ) -> None:
        """Construct and broadcast a WSAlert notification message."""
        if not self._connections:
            return
        alert_msg = WSAlert(
            data=WSAlertData(
                alert_id=alert_id,
                person_id=person_id,
                person_name=person_name,
                camera_id=camera_id,
                severity=severity,
                message=message,
                snapshot_path=snapshot_path,
            )
        )
        await self.broadcast(alert_msg)

    async def close_all(self, code: int = 1001) -> None:
        """Close all connected WebSockets and clear the registry without raising."""
        clients = list(self._connections.keys())
        self._connections.clear()
        if not clients:
            return

        async def _close_one(ws: Any) -> None:
            try:
                await ws.close(code=code)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Ignoring error closing WebSocket during shutdown: {}", exc)

        await asyncio.gather(*(_close_one(ws) for ws in clients))
