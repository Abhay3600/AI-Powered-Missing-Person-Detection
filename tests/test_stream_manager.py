"""Unit tests for StreamManager lifecycle, notify_exit, error handling, and shutdown."""

from pathlib import Path

import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.main import create_app
from app.models import Camera, CameraStatus
from app.services.stream_manager import StreamManager
from loguru import logger

from tests.stubs import FakeProcessor, StubDetector, StubFaceEngine


@pytest.mark.asyncio
async def test_notify_exit_error_and_clean(tmp_path: Path) -> None:
    """notify_exit(errored=True) sets status error and allows restart; clean exit sets inactive."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="ExitCam", stream_url="0")
            session.add(cam)
            await session.commit()
            cid = cam.id

        mgr = StreamManager(
            settings=settings,
            session_factory=sf,
            detector_getter=StubDetector,
            processor_factory=lambda _c, _s, _m: FakeProcessor(),
        )
        await mgr.start(cid)
        assert mgr.is_running(cid) is True

        await mgr.notify_exit(cid, errored=True)
        assert mgr.is_running(cid) is False
        async with sf() as session:
            assert (await session.get(Camera, cid)).status == CameraStatus.ERROR  # type: ignore[union-attr]

        await mgr.start(cid)
        await mgr.notify_exit(cid, errored=False)
        assert mgr.is_running(cid) is False
        async with sf() as session:
            assert (await session.get(Camera, cid)).status == CameraStatus.INACTIVE  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_stop_all_continues_past_a_failing_processor(tmp_path: Path) -> None:
    """stop_all stops every processor even when one raises during stop()."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    procs: list[FakeProcessor] = []
    try:
        async with sf() as session:
            c1 = Camera(name="C1", stream_url="0")
            c2 = Camera(name="C2", stream_url="1")
            session.add_all([c1, c2])
            await session.commit()
            ids = [c1.id, c2.id]

        def _factory(cam: Camera, _s: object, _m: object) -> FakeProcessor:
            err = RuntimeError("stop boom") if cam.id == ids[0] else None
            proc = FakeProcessor(raise_on_stop=err)
            procs.append(proc)
            return proc

        mgr = StreamManager(
            settings=settings,
            session_factory=sf,
            detector_getter=StubDetector,
            processor_factory=_factory,
        )
        await mgr.start(ids[0])
        await mgr.start(ids[1])
        await mgr.stop_all()

        assert mgr.running_count() == 0
        assert all(p.stop_calls == 1 for p in procs)
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_failed_processor_start_registers_nothing_and_keeps_status(tmp_path: Path) -> None:
    """If processor.start() raises, nothing is registered and camera stays inactive."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        async with sf() as session:
            cam = Camera(name="FailStart", stream_url="0")
            session.add(cam)
            await session.commit()
            cid = cam.id

        mgr = StreamManager(
            settings=settings,
            session_factory=sf,
            detector_getter=StubDetector,
            processor_factory=lambda _c, _s, _m: FakeProcessor(
                raise_on_start=RuntimeError("open failed")
            ),
        )
        with pytest.raises(RuntimeError, match="open failed"):
            await mgr.start(cid)

        assert mgr.running_count() == 0
        assert mgr.is_running(cid) is False
        async with sf() as session:
            assert (await session.get(Camera, cid)).status == CameraStatus.INACTIVE  # type: ignore[union-attr]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_lifespan_shutdown_calls_stop_all(tmp_path: Path) -> None:
    """App shutdown awaits stop() on every active stream processor."""
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    procs: list[FakeProcessor] = []

    def _factory(_cam: Camera, _state: object, _mgr: object) -> FakeProcessor:
        proc = FakeProcessor()
        procs.append(proc)
        return proc

    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
        processor_factory=_factory,
    )
    async with app.router.lifespan_context(app):
        try:
            async with app.state.session_factory() as session:
                cam = Camera(name="ShutdownCam", stream_url="0")
                session.add(cam)
                await session.commit()
                cid = cam.id
            await app.state.stream_manager.start(cid)
            assert procs[0].started is True
        finally:
            pass

    logger.remove()
    assert procs[0].stop_calls == 1
    assert procs[0].started is False
