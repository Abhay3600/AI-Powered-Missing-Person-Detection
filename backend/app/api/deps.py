"""Shared FastAPI dependencies reading runtime services from app.state."""

from datetime import datetime

from fastapi import Request

from app.config import Settings
from app.db import get_session, utcnow
from app.services.gallery import Gallery
from app.services.interfaces import Detector, FaceEngine
from app.services.stream_manager import StreamManager

__all__ = [
    "get_app_settings",
    "get_detector",
    "get_face_engine",
    "get_gallery",
    "get_now",
    "get_session",
    "get_stream_manager",
]


def get_now() -> datetime:
    """Return the current UTC timestamp (overridable in tests via dependency_overrides)."""
    return utcnow()


def get_app_settings(request: Request) -> Settings:
    """Return the Settings instance attached to app.state."""
    return request.app.state.settings


def get_detector(request: Request) -> Detector:
    """Return the Detector instance attached to app.state."""
    return request.app.state.detector


def get_face_engine(request: Request) -> FaceEngine:
    """Return the FaceEngine instance attached to app.state."""
    return request.app.state.face_engine


def get_gallery(request: Request) -> Gallery:
    """Return the Gallery instance attached to app.state."""
    return request.app.state.gallery


def get_stream_manager(request: Request) -> StreamManager:
    """Return the StreamManager instance attached to app.state."""
    return request.app.state.stream_manager
