"""System endpoints (health check)."""

from typing import Literal

from fastapi import APIRouter, Request
from loguru import logger
from sqlalchemy import text

from app.db import utcnow
from app.schemas import HealthOut

router = APIRouter(tags=["system"])


@router.get("/api/health", response_model=HealthOut)
async def health_check(request: Request) -> HealthOut:
    """Report database, detector, face engine, and active stream health."""
    settings = request.app.state.settings
    session_factory = getattr(request.app.state, "session_factory", None)

    db_status: Literal["ok", "error"] = "error"
    if session_factory is not None:
        try:
            async with session_factory() as session:
                await session.execute(text("SELECT 1"))
            db_status = "ok"
        except Exception as exc:  # noqa: BLE001
            logger.error("Health DB check failed: {}", exc)

    detector = getattr(request.app.state, "detector", None)
    detector_status: Literal["ok", "unavailable"] = (
        "ok" if detector is not None and bool(getattr(detector, "available", False)) else "unavailable"
    )

    face_engine = getattr(request.app.state, "face_engine", None)
    face_status: Literal["ok", "unavailable"] = (
        "ok"
        if face_engine is not None and bool(getattr(face_engine, "available", False))
        else "unavailable"
    )

    stream_manager = getattr(request.app.state, "stream_manager", None)
    streams_running = int(stream_manager.running_count()) if stream_manager is not None else 0

    overall: Literal["ok", "degraded"] = (
        "ok"
        if db_status == "ok" and detector_status == "ok" and face_status == "ok"
        else "degraded"
    )

    return HealthOut(
        status=overall,
        version=settings.APP_VERSION,
        timestamp=utcnow(),
        db=db_status,
        detector=detector_status,
        face_engine=face_status,
        streams_running=streams_running,
    )
