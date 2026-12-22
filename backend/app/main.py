"""FastAPI application factory, lifespan management, static mounts, and SPA fallback."""

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.api.analytics import router as analytics_router
from app.api.cameras import router as cameras_router
from app.api.persons import router as persons_router
from app.api.system import router as system_router
from app.api.upload import router as upload_router
from app.api.ws import router as ws_router
from app.config import (
    BACKEND_DIR,
    Settings,
    ensure_data_dirs,
    get_settings,
    setup_logging,
)
from app.db import init_db, make_engine, make_session_factory
from app.security import extract_token, install_log_redaction, is_token_valid
from app.services.factories import build_detector, build_face_engine
from app.services.gallery import Gallery
from app.services.interfaces import Detector, FaceEngine
from app.services.retention import retention_loop
from app.services.stream_manager import ProcessorFactory, StreamManager
from app.services.video_job import JobRunner
from app.services.ws_manager import ConnectionManager
from app.startup import startup_recovery

FRONTEND_DIR: Path = BACKEND_DIR.parent / "frontend"
LOG_SKIP_PREFIXES: tuple[str, ...] = ("/static", "/data", "/ws")
RESERVED_PREFIXES: frozenset[str] = frozenset({"api", "data", "ws", "src", "assets", "public"})


def _safe_load_component(name: str, component: Detector | FaceEngine) -> None:
    """Attempt to load an AI component; log failures and mark unavailable without crashing."""
    try:
        component.load()
    except Exception as exc:  # noqa: BLE001
        logger.warning("{} failed to load: {}", name, exc)
        try:
            component.available = False
        except AttributeError:
            pass


def create_app(
    settings: Settings | None = None,
    detector: Detector | None = None,
    face_engine: FaceEngine | None = None,
    processor_factory: ProcessorFactory | None = None,
    capture_factory: Callable[[int | str], Any] | None = None,
) -> FastAPI:
    """Build and configure the TraceAI FastAPI application without import-time side effects."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ensure_data_dirs(cfg)
        setup_logging(cfg)
        install_log_redaction()

        engine = make_engine(cfg.db_dir / "traceai.db")
        session_factory = make_session_factory(engine)
        app.state.engine = engine
        app.state.session_factory = session_factory

        await init_db(engine)
        await startup_recovery(session_factory)
        await app.state.gallery.refresh(session_factory)

        active_detector = detector if detector is not None else build_detector(cfg)
        _safe_load_component("Detector", active_detector)
        app.state.detector = active_detector

        active_face_engine = face_engine if face_engine is not None else build_face_engine(cfg)
        _safe_load_component("FaceEngine", active_face_engine)
        app.state.face_engine = active_face_engine

        app.state.stream_manager = StreamManager(
            settings=cfg,
            session_factory=session_factory,
            detector_getter=lambda: app.state.detector,
            processor_factory=processor_factory,
            app_state=app.state,
        )

        retention_task: asyncio.Task[None] | None = None
        if cfg.SNAPSHOT_RETENTION_DAYS > 0:
            retention_task = asyncio.create_task(retention_loop(cfg), name="snapshot_retention")

        yield

        if retention_task is not None and not retention_task.done():
            retention_task.cancel()
            try:
                await retention_task
            except asyncio.CancelledError:
                pass

        stream_manager = app.state.stream_manager
        if stream_manager is not None:
            result = stream_manager.stop_all()
            if inspect.isawaitable(result):
                await result

        job_runner = app.state.job_runner
        if job_runner is not None:
            await job_runner.shutdown()

        ws_manager = app.state.ws_manager
        if ws_manager is not None:
            close_result = ws_manager.close_all()
            if inspect.isawaitable(close_result):
                await close_result

        await engine.dispose()

    app = FastAPI(
        title="TraceAI",
        version=cfg.APP_VERSION,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.engine = None
    app.state.session_factory = None
    app.state.detector = detector
    app.state.face_engine = face_engine
    app.state.gallery = Gallery(cfg)
    app.state.stream_manager = None
    app.state.ws_manager = ConnectionManager()
    app.state.capture_factory = capture_factory
    app.state.job_runner = JobRunner(app.state)

    @app.middleware("http")
    async def auth_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        expected = cfg.API_TOKEN
        if not expected or request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path
        if path.startswith("/api/v1/"):
            candidate = extract_token(
                request.headers.get("authorization"),
                None,
                allow_query=False,
            )
            if not is_token_valid(candidate, expected):
                return JSONResponse(
                    {"detail": "Unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        elif path.startswith("/data/"):
            candidate = extract_token(
                request.headers.get("authorization"),
                request.query_params.get("token"),
                allow_query=True,
            )
            if not is_token_valid(candidate, expected):
                return JSONResponse(
                    {"detail": "Unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
        return await call_next(request)

    @app.middleware("http")
    async def log_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        if path.startswith(LOG_SKIP_PREFIXES):
            return await call_next(request)
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info("{} {} {} {:.1f}ms", request.method, path, response.status_code, elapsed_ms)
        return response

    if cfg.CORS_ORIGINS:
        explicit_origins = [origin for origin in cfg.CORS_ORIGINS if origin != "*"]
        if len(explicit_origins) != len(cfg.CORS_ORIGINS):
            logger.warning("Wildcard '*' in CORS_ORIGINS ignored (FR-SEC-02)")
        if explicit_origins:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=explicit_origins,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )

    app.include_router(system_router)
    app.include_router(ws_router)
    app.include_router(persons_router, prefix="/api/v1")
    app.include_router(cameras_router, prefix="/api/v1")
    app.include_router(analytics_router, prefix="/api/v1")
    app.include_router(upload_router, prefix="/api/v1")

    for subdir in ("src", "assets", "public"):
        subdir_path = FRONTEND_DIR / subdir
        if subdir_path.is_dir():
            app.mount(f"/{subdir}", StaticFiles(directory=subdir_path), name=f"frontend_{subdir}")

    app.mount(
        "/data/snapshots",
        StaticFiles(directory=cfg.snapshots_dir, check_dir=False),
        name="data_snapshots",
    )
    app.mount(
        "/data/uploads",
        StaticFiles(directory=cfg.uploads_dir, check_dir=False),
        name="data_uploads",
    )

    index_path = FRONTEND_DIR / "index.html"

    @app.get("/", include_in_schema=False)
    async def serve_index() -> Response:
        if index_path.is_file():
            return FileResponse(index_path)
        return JSONResponse({"detail": "Frontend not found"}, status_code=404)

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa_fallback(full_path: str) -> Response:
        first_segment = full_path.lstrip("/").split("/", 1)[0]
        if first_segment in RESERVED_PREFIXES:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        if index_path.is_file():
            return FileResponse(index_path)
        return JSONResponse({"detail": "Frontend not found"}, status_code=404)

    return app
