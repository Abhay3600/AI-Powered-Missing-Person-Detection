"""Shared pytest fixtures for database, app lifespan, and HTTP client tests."""

import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from loguru import logger
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.main import create_app

from tests.stubs import StubDetector, StubFaceEngine


@pytest_asyncio.fixture
async def db_engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    """Provide an initialized temporary SQLite async engine per test."""
    engine = make_engine(tmp_path / "test_traceai.db")
    await init_db(engine)
    try:
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Provide an async database session bound to the temporary engine."""
    session_factory = make_session_factory(db_engine)
    async with session_factory() as session:
        yield session


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Provide isolated Settings rooted under tmp_path/data."""
    return Settings(_env_file=None, DATA_DIR=tmp_path / "data")


@pytest.fixture
def stub_detector() -> StubDetector:
    """Provide a fresh StubDetector instance."""
    return StubDetector()


@pytest.fixture
def stub_face_engine() -> StubFaceEngine:
    """Provide a fresh StubFaceEngine instance."""
    return StubFaceEngine()


@pytest_asyncio.fixture
async def app(
    settings: Settings,
    stub_detector: StubDetector,
    stub_face_engine: StubFaceEngine,
) -> AsyncIterator[FastAPI]:
    """Create a FastAPI app with stubs and tmp settings, running its full lifespan."""
    application = create_app(
        settings=settings,
        detector=stub_detector,
        face_engine=stub_face_engine,
    )
    async with application.router.lifespan_context(application):
        try:
            yield application
        finally:
            logger.remove()


@pytest_asyncio.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    """Provide an httpx AsyncClient wired directly to the ASGI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client
