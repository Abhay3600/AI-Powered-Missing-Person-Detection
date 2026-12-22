"""Tests for the DB-backed in-memory face embedding Gallery."""

import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Person, WatchlistStatus
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.stubs import StubFaceEngine, make_face_image


async def _make_db(settings: Settings) -> tuple[object, async_sessionmaker[AsyncSession]]:
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    return engine, make_session_factory(engine)


async def _seed_person(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    face_engine: StubFaceEngine,
    *,
    name: str,
    identity: int | None,
    status: WatchlistStatus = WatchlistStatus.NONE,
    is_active: bool = True,
) -> tuple[int, np.ndarray | None]:
    async with session_factory() as session:
        person = Person(name=name, watchlist_status=status, is_active=is_active)
        session.add(person)
        await session.flush()

        vec: np.ndarray | None = None
        if identity is not None:
            vec = face_engine.embed(make_face_image(identity=identity, variant=0))
            assert vec is not None
            saved = save_embedding(settings, person.id, vec)
            person.embedding_path = f"data/embeddings/{saved.name}"

        await session.commit()
        return person.id, vec


@pytest.mark.asyncio
async def test_gallery_is_built_from_db_not_directory(settings: Settings) -> None:
    """Stray files, inactive persons, and persons without embedding_path are excluded."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        active_id, active_vec = await _seed_person(sf, settings, fe, name="Active", identity=1)
        await _seed_person(sf, settings, fe, name="Inactive", identity=2, is_active=False)
        await _seed_person(sf, settings, fe, name="NoEmb", identity=None)

        stray_vec = fe.embed(make_face_image(identity=99, variant=0))
        assert stray_vec is not None
        save_embedding(settings, 99, stray_vec)

        gallery = Gallery(settings)
        loaded = await gallery.refresh(sf)
        assert loaded == 1
        assert gallery.size == 1
        assert gallery.snapshot.person_ids == (active_id,)
        assert gallery.match(active_vec, threshold=0.60) is not None  # type: ignore[arg-type]
        assert gallery.match(stray_vec, threshold=0.60) is None
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_match_threshold_behaviour(settings: Settings) -> None:
    """Variant g=50 matches at 0.60; g=150 and another identity do not."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        person_id, _ = await _seed_person(
            sf, settings, fe, name="Alice", identity=10, status=WatchlistStatus.MISSING
        )
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        probe_close = fe.embed(make_face_image(identity=10, variant=50))
        probe_far = fe.embed(make_face_image(identity=10, variant=150))
        probe_other = fe.embed(make_face_image(identity=11, variant=0))
        assert probe_close is not None and probe_far is not None and probe_other is not None

        hit = gallery.match(probe_close, threshold=0.60)
        assert hit is not None
        assert hit.person_id == person_id
        assert hit.name == "Alice"
        assert hit.watchlist_status == WatchlistStatus.MISSING
        assert hit.similarity > 0.89

        assert gallery.match(probe_far, threshold=0.60) is None
        assert gallery.match(probe_other, threshold=0.60) is None
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_match_returns_highest_of_several(settings: Settings) -> None:
    """When multiple identities exist, match returns the closest identity."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        await _seed_person(sf, settings, fe, name="One", identity=1)
        id_two, _ = await _seed_person(sf, settings, fe, name="Two", identity=2)
        await _seed_person(sf, settings, fe, name="Three", identity=3)

        gallery = Gallery(settings)
        await gallery.refresh(sf)

        probe = fe.embed(make_face_image(identity=2, variant=50))
        assert probe is not None
        hit = gallery.match(probe, threshold=0.60)
        assert hit is not None
        assert hit.person_id == id_two
        assert hit.name == "Two"
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_rank_sorted_truncated_and_unfiltered(settings: Settings) -> None:
    """rank returns up to top_k sorted descending with no threshold filtering."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        await _seed_person(sf, settings, fe, name="P1", identity=1)
        id_two, _ = await _seed_person(sf, settings, fe, name="P2", identity=2)
        await _seed_person(sf, settings, fe, name="P3", identity=3)
        await _seed_person(sf, settings, fe, name="P4", identity=4)

        gallery = Gallery(settings)
        await gallery.refresh(sf)

        probe = fe.embed(make_face_image(identity=2, variant=150))
        assert probe is not None
        ranked = gallery.rank(probe, top_k=2)
        assert len(ranked) == 2
        assert ranked[0].person_id == id_two
        assert ranked[0].similarity >= ranked[1].similarity
        assert ranked[0].similarity < 0.60
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_empty_gallery(settings: Settings) -> None:
    """Empty gallery returns None for match and [] for rank."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        gallery = Gallery(settings)
        await gallery.refresh(sf)
        assert gallery.size == 0

        probe = fe.embed(make_face_image(identity=1))
        assert probe is not None
        assert gallery.match(probe, threshold=0.60) is None
        assert gallery.rank(probe, top_k=5) == []
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_corrupt_file_skipped_others_loaded(settings: Settings) -> None:
    """A corrupt .npy file is logged and skipped while healthy entries load."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        good_id, _ = await _seed_person(sf, settings, fe, name="Good", identity=1)
        async with sf() as session:
            bad_person = Person(name="Corrupt")
            session.add(bad_person)
            await session.flush()
            corrupt_path = settings.embeddings_dir / f"person_{bad_person.id}.npy"
            corrupt_path.parent.mkdir(parents=True, exist_ok=True)
            corrupt_path.write_bytes(b"corrupt")
            bad_person.embedding_path = f"data/embeddings/{corrupt_path.name}"
            await session.commit()

        gallery = Gallery(settings)
        loaded = await gallery.refresh(sf)
        assert loaded == 1
        assert gallery.snapshot.person_ids == (good_id,)
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_invalidate_forces_reload(settings: Settings) -> None:
    """New persons remain hidden until invalidate() triggers ensure_fresh reload."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        now = 100.0
        gallery = Gallery(settings, clock=lambda: now)
        await gallery.refresh(sf)
        assert gallery.size == 0

        await _seed_person(sf, settings, fe, name="Late", identity=5)
        assert await gallery.ensure_fresh(sf, max_age_seconds=30.0) is False
        assert gallery.size == 0

        gallery.invalidate()
        assert await gallery.ensure_fresh(sf, max_age_seconds=30.0) is True
        assert gallery.size == 1
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_max_age_refresh(settings: Settings) -> None:
    """ensure_fresh reloads once elapsed time reaches max_age_seconds."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        current = [10.0]
        gallery = Gallery(settings, clock=lambda: current[0])
        await gallery.refresh(sf)
        assert gallery.size == 0

        await _seed_person(sf, settings, fe, name="Delayed", identity=6)
        current[0] = 39.0
        assert await gallery.ensure_fresh(sf, max_age_seconds=30.0) is False
        assert gallery.size == 0

        current[0] = 40.0
        assert await gallery.ensure_fresh(sf, max_age_seconds=30.0) is True
        assert gallery.size == 1
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_snapshot_swap_is_atomic(settings: Settings) -> None:
    """A reader holding an old snapshot is unaffected when refresh swaps in a new one."""
    engine, sf = await _make_db(settings)
    fe = StubFaceEngine()
    try:
        await _seed_person(sf, settings, fe, name="First", identity=1)
        gallery = Gallery(settings)
        await gallery.refresh(sf)
        old_snap = gallery.snapshot

        await _seed_person(sf, settings, fe, name="Second", identity=2)
        await gallery.refresh(sf)
        new_snap = gallery.snapshot

        assert old_snap is not new_snap
        assert len(old_snap.person_ids) == 1
        assert old_snap.matrix.shape == (1, 512)
        assert len(new_snap.person_ids) == 2
        assert new_snap.matrix.shape == (2, 512)
    finally:
        await engine.dispose()  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_lifespan_creates_gallery(app: FastAPI) -> None:
    """App lifespan attaches and refreshes app.state.gallery."""
    gallery = getattr(app.state, "gallery", None)
    assert isinstance(gallery, Gallery)
    assert gallery.size == 0
    assert gallery.snapshot.loaded_at != float("-inf")
