"""DB-backed, atomically swapped in-memory face embedding gallery."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.models import Person, WatchlistStatus
from app.services.embedding_store import EMBEDDING_DIM, load_embedding


@dataclass(frozen=True)
class GalleryMatch:
    """Identity match or ranked gallery candidate."""

    person_id: int
    name: str
    watchlist_status: WatchlistStatus
    similarity: float


@dataclass(frozen=True)
class GallerySnapshot:
    """Immutable snapshot of active enrolled face embeddings."""

    matrix: np.ndarray
    person_ids: tuple[int, ...]
    names: tuple[str, ...]
    statuses: tuple[WatchlistStatus, ...]
    loaded_at: float


def _empty_snapshot(loaded_at: float = float("-inf")) -> GallerySnapshot:
    matrix = np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    matrix.setflags(write=False)
    return GallerySnapshot(
        matrix=matrix,
        person_ids=(),
        names=(),
        statuses=(),
        loaded_at=loaded_at,
    )


def _normalize_probe(vec: np.ndarray) -> np.ndarray | None:
    if not isinstance(vec, np.ndarray) or vec.shape != (EMBEDDING_DIM,):
        return None
    if vec.dtype.kind not in ("f", "i", "u"):
        return None
    probe = np.asarray(vec, dtype=np.float32)
    if not np.all(np.isfinite(probe)):
        return None
    norm = float(np.linalg.norm(probe))
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    return (probe / norm).astype(np.float32, copy=False)


class Gallery:
    """Thread-safe DB-backed embedding gallery with atomic snapshot swaps."""

    def __init__(
        self,
        settings: Settings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._snapshot: GallerySnapshot = _empty_snapshot()
        self._dirty: bool = True

    @property
    def snapshot(self) -> GallerySnapshot:
        """Return the current immutable gallery snapshot."""
        return self._snapshot

    @property
    def size(self) -> int:
        """Return the number of enrolled identities in the current snapshot."""
        return len(self._snapshot.person_ids)

    def invalidate(self) -> None:
        """Mark the gallery dirty so the next ensure_fresh reloads from the DB."""
        self._dirty = True

    def lookup(self, person_id: int) -> tuple[str, WatchlistStatus] | None:
        """Return (name, watchlist_status) for person_id from the current snapshot, or None."""
        snap = self._snapshot
        try:
            idx = snap.person_ids.index(person_id)
        except ValueError:
            return None
        return (snap.names[idx], snap.statuses[idx])

    def _resolve_embedding_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return self._settings.data_dir.parent / path

    async def refresh(self, session_factory: async_sessionmaker[AsyncSession]) -> int:
        """Rebuild the gallery strictly from active DB persons and swap atomically."""
        stmt = (
            select(Person.id, Person.name, Person.watchlist_status, Person.embedding_path)
            .where(Person.is_active.is_(True), Person.embedding_path.is_not(None))
            .order_by(Person.id.asc())
        )
        async with session_factory() as session:
            rows = (await session.execute(stmt)).all()

        vectors: list[np.ndarray] = []
        person_ids: list[int] = []
        names: list[str] = []
        statuses: list[WatchlistStatus] = []

        for person_id, name, watchlist_status, raw_emb_path in rows:
            resolved = self._resolve_embedding_path(raw_emb_path)
            vec = load_embedding(resolved)
            if vec is None:
                continue
            vectors.append(vec)
            person_ids.append(int(person_id))
            names.append(str(name))
            statuses.append(WatchlistStatus(watchlist_status))

        now = self._clock()
        if vectors:
            matrix = np.stack(vectors, axis=0).astype(np.float32, copy=False)
            matrix.setflags(write=False)
            new_snapshot = GallerySnapshot(
                matrix=matrix,
                person_ids=tuple(person_ids),
                names=tuple(names),
                statuses=tuple(statuses),
                loaded_at=now,
            )
        else:
            new_snapshot = _empty_snapshot(loaded_at=now)

        self._snapshot = new_snapshot
        self._dirty = False
        logger.debug("Gallery refreshed: {} identities loaded", len(person_ids))
        return len(person_ids)

    async def ensure_fresh(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        max_age_seconds: float | None = None,
    ) -> bool:
        """Refresh when invalidated or older than max_age_seconds; return True if reloaded."""
        max_age = (
            self._settings.GALLERY_REFRESH_SECONDS
            if max_age_seconds is None
            else max_age_seconds
        )
        age = self._clock() - self._snapshot.loaded_at
        if self._dirty or age >= max_age:
            await self.refresh(session_factory)
            return True
        return False

    def match(self, vec: np.ndarray, threshold: float | None = None) -> GalleryMatch | None:
        """Return the highest-similarity identity >= threshold, or None."""
        snap = self._snapshot
        if snap.matrix.shape[0] == 0:
            return None
        probe = _normalize_probe(vec)
        if probe is None:
            return None

        cutoff = self._settings.FACE_SIMILARITY_THRESHOLD if threshold is None else threshold
        scores = snap.matrix @ probe
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score < cutoff:
            return None

        return GalleryMatch(
            person_id=snap.person_ids[best_idx],
            name=snap.names[best_idx],
            watchlist_status=snap.statuses[best_idx],
            similarity=best_score,
        )

    def rank(self, vec: np.ndarray, top_k: int = 5) -> list[GalleryMatch]:
        """Return up to top_k identities sorted by descending similarity (no threshold)."""
        if top_k <= 0:
            return []
        snap = self._snapshot
        if snap.matrix.shape[0] == 0:
            return []
        probe = _normalize_probe(vec)
        if probe is None:
            return []

        scores = snap.matrix @ probe
        order = np.argsort(-scores)[:top_k]
        return [
            GalleryMatch(
                person_id=snap.person_ids[int(idx)],
                name=snap.names[int(idx)],
                watchlist_status=snap.statuses[int(idx)],
                similarity=float(scores[int(idx)]),
            )
            for idx in order
        ]
