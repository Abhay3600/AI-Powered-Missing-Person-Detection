"""WebSocket endpoint mounted at /ws (outside the /api/v1 prefix)."""

import json
from urllib.parse import urlsplit

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

from app.config import Settings
from app.db import utcnow
from app.schemas import WSPong
from app.security import is_token_valid
from app.services.ws_manager import ConnectionManager

router = APIRouter(tags=["websocket"])

MAX_MESSAGE_BYTES = 4096
CLOSE_UNAUTHORIZED = 4401
CLOSE_ORIGIN_FORBIDDEN = 4403
CLOSE_MESSAGE_TOO_BIG = 1009


def _is_origin_allowed(origin: str | None, host: str | None, settings: Settings) -> bool:
    """Validate an optional Origin header against the Host header or CORS_ORIGINS."""
    if origin is None:
        return True
    cleaned = origin.strip().rstrip("/").lower()
    if not cleaned or cleaned == "null":
        return False

    allowed_cors = {entry.strip().rstrip("/").lower() for entry in settings.CORS_ORIGINS if entry != "*"}
    if cleaned in allowed_cors:
        return True

    parsed = urlsplit(cleaned)
    if parsed.scheme not in {"http", "https", "ws", "wss"} or not parsed.netloc:
        return False

    request_host = (host or "").strip().lower()
    return bool(request_host) and parsed.netloc == request_host


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Handle real-time WebSocket connections with origin validation and ping/pong keepalive."""
    settings: Settings = websocket.app.state.settings
    ws_manager: ConnectionManager = websocket.app.state.ws_manager

    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    if not _is_origin_allowed(origin, host, settings):
        logger.warning("Rejected WebSocket connection from disallowed origin: {}", origin)
        await websocket.close(code=CLOSE_ORIGIN_FORBIDDEN)
        return

    if settings.API_TOKEN:
        candidate = websocket.query_params.get("token")
        if not is_token_valid(candidate, settings.API_TOKEN):
            logger.warning("Rejected WebSocket connection: missing or invalid API token")
            await websocket.accept()
            await websocket.close(code=CLOSE_UNAUTHORIZED)
            return

    await ws_manager.connect(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            if len(raw.encode("utf-8")) > MAX_MESSAGE_BYTES:
                await websocket.close(code=CLOSE_MESSAGE_TOO_BIG)
                break

            try:
                payload = json.loads(raw)
            except (ValueError, TypeError):
                continue

            if not isinstance(payload, dict):
                continue

            if payload.get("type") == "ping":
                await ws_manager.send_to(websocket, WSPong(timestamp=utcnow()))
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.debug("WebSocket session terminated with error: {}", exc)
    finally:
        ws_manager.disconnect(websocket)
