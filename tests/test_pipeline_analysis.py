"""Tests for Step 11a FramePipeline analysis (no DB/snapshot writes)."""

import threading

import numpy as np
import pytest
from app.config import Settings
from app.db import init_db, make_engine, make_session_factory
from app.models import Person, WatchlistStatus
from app.services.embedding_store import save_embedding
from app.services.gallery import Gallery, GalleryMatch
from app.services.interfaces import Box
from app.services.pipeline import MAX_EMBEDS_PER_FRAME, FramePipeline
from app.services.tracker import Track, Tracker
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from tests.stubs import (
    StubDetector,
    StubFaceEngine,
    expected_similarity,
    frame_with_people,
    make_face_image,
)


def _box(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Box:
    return Box(x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)


async def _enroll(
    sf: async_sessionmaker[AsyncSession],
    settings: Settings,
    engine: StubFaceEngine,
    *,
    name: str,
    identity: int,
    status: WatchlistStatus = WatchlistStatus.NONE,
) -> int:
    vec = engine.embed(make_face_image(identity=identity, variant=0))
    assert vec is not None
    async with sf() as session:
        person = Person(name=name, watchlist_status=status)
        session.add(person)
        await session.flush()
        saved = save_embedding(settings, person.id, vec)
        person.embedding_path = f"data/embeddings/{saved.name}"
        await session.commit()
        return person.id


def test_tracker_gating_and_first_emission(settings: Settings) -> None:
    """Static box with min_hits=3 emits on frame 3 (is_first_emission=True), False afterwards."""
    box = _box(20, 20, 80, 120)
    det = StubDetector(script=[[box]] * 5)
    fe = StubFaceEngine()
    gallery = Gallery(settings)
    pipe = FramePipeline(settings, det, fe, gallery)
    frame = frame_with_people(200, 200, [(box, 0, 0)])

    assert pipe.analyze(frame).observations == []
    assert pipe.analyze(frame).observations == []
    a3 = pipe.analyze(frame)
    assert len(a3.observations) == 1
    assert a3.observations[0].is_first_emission is True
    a4 = pipe.analyze(frame)
    assert len(a4.observations) == 1
    assert a4.observations[0].is_first_emission is False


def test_person_crop_is_bgr_exact_copy(settings: Settings) -> None:
    """person_crop matches frame[y1:y2, x1:x2] and is detached from future frame mutations."""
    box = _box(10, 15, 70, 115)
    det = StubDetector(script=[[box]] * 3)
    pipe = FramePipeline(
        settings,
        det,
        StubFaceEngine(),
        Gallery(settings),
        tracker=Tracker(
            iou_threshold=0.3,
            max_age=5,
            min_hits=1,
            embed_every_unmatched=3,
            embed_every_matched=10,
        ),
    )
    frame = frame_with_people(200, 200, [(box, 5, 12)])
    expected = frame[15:115, 10:70].copy()

    analysis = pipe.analyze(frame)
    obs = analysis.observations[0]
    frame[:] = 255
    assert np.array_equal(obs.person_crop, expected)


def test_face_input_is_upper_60_percent(settings: Settings) -> None:
    """Upper 60% crop is fed to face engine unless that height would drop below MIN_CROP_SIDE."""
    tall = _box(10, 10, 60, 110)   # 100 px tall -> 60 rows
    short = _box(100, 10, 150, 22) # 12 px tall -> int(12*0.6)=7 < 10 -> full 12 rows

    recorded_heights: list[int] = []

    class _SpyEngine(StubFaceEngine):
        def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
            recorded_heights.append(int(image_bgr.shape[0]))
            return super().embed(image_bgr)

    det = StubDetector(script=[[tall, short]])
    pipe = FramePipeline(
        settings,
        det,
        _SpyEngine(),
        Gallery(settings),
        tracker=Tracker(
            iou_threshold=0.3,
            max_age=5,
            min_hits=1,
            embed_every_unmatched=3,
            embed_every_matched=10,
        ),
    )
    frame = frame_with_people(200, 200, [(tall, 0, 0), (short, 0, 0)])
    pipe.analyze(frame)
    assert recorded_heights == [60, 12]


@pytest.mark.asyncio
async def test_matching_thresholds(settings: Settings) -> None:
    """Variant 50 matches with expected similarity; variant 150 and unenrolled do not."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        pid = await _enroll(sf, settings, fe, name="Alice", identity=7, status=WatchlistStatus.MISSING)
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        box = _box(10, 10, 80, 120)
        tracker_cfg = {
            "iou_threshold": 0.3,
            "max_age": 5,
            "min_hits": 1,
            "embed_every_unmatched": 1,
            "embed_every_matched": 1,
        }

        # Match (variant 50)
        p1 = FramePipeline(settings, StubDetector(script=[[box]]), fe, gallery, Tracker(**tracker_cfg))
        obs1 = p1.analyze(frame_with_people(200, 200, [(box, 7, 50)])).observations[0]
        assert obs1.match is not None and obs1.match.person_id == pid
        assert abs(obs1.match_similarity - expected_similarity(50)) < 1e-4

        # Too far (variant 150)
        p2 = FramePipeline(settings, StubDetector(script=[[box]]), fe, gallery, Tracker(**tracker_cfg))
        obs2 = p2.analyze(frame_with_people(200, 200, [(box, 7, 150)])).observations[0]
        assert obs2.match is None
        assert obs2.match_similarity == 0.0

        # Unenrolled identity 9
        p3 = FramePipeline(settings, StubDetector(script=[[box]]), fe, gallery, Tracker(**tracker_cfg))
        obs3 = p3.analyze(frame_with_people(200, 200, [(box, 9, 0)])).observations[0]
        assert obs3.match is None
        assert obs3.match_similarity == 0.0
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_embed_schedule_is_respected(settings: Settings) -> None:
    """Unmatched track embeds on emitted frames 1, 4, 7; matched embeds again 10 frames later."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        spy_calls: list[int] = []

        class _SpyEngine(StubFaceEngine):
            def embed(self, image_bgr: np.ndarray) -> np.ndarray | None:
                spy_calls.append(self.call_count + 1)
                return super().embed(image_bgr)

        fe = _SpyEngine()
        await _enroll(sf, settings, fe, name="Bob", identity=3)
        spy_calls.clear()
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        box = _box(10, 10, 80, 120)
        unmatched_pipe = FramePipeline(settings, StubDetector(script=[[box]] * 12), fe, gallery)
        unmatched_embedded: list[int] = []
        emitted = 0
        for _ in range(12):
            obs_list = unmatched_pipe.analyze(frame_with_people(200, 200, [(box, 0, 0)])).observations
            if obs_list:
                emitted += 1
                if obs_list[0].embedded_this_frame:
                    unmatched_embedded.append(emitted)
        assert unmatched_embedded == [1, 4, 7, 10]

        matched_pipe = FramePipeline(settings, StubDetector(script=[[box]] * 16), fe, gallery)
        matched_embedded: list[int] = []
        emitted = 0
        for _ in range(16):
            obs_list = matched_pipe.analyze(frame_with_people(200, 200, [(box, 3, 0)])).observations
            if obs_list:
                emitted += 1
                if obs_list[0].embedded_this_frame:
                    matched_embedded.append(emitted)
        assert matched_embedded == [1, 11]
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_identity_is_cached_through_a_failed_face(settings: Settings) -> None:
    """A missed face (identity 0) on a later embed does not clear the cached identity."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        pid = await _enroll(sf, settings, fe, name="Carol", identity=4)
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        box = _box(10, 10, 80, 120)
        pipe = FramePipeline(
            settings,
            StubDetector(script=[[box]] * 3),
            fe,
            gallery,
            tracker=Tracker(
                iou_threshold=0.3,
                max_age=5,
                min_hits=1,
                embed_every_unmatched=1,
                embed_every_matched=1,
            ),
        )
        o1 = pipe.analyze(frame_with_people(200, 200, [(box, 4, 0)])).observations[0]
        assert o1.match is not None and o1.match.person_id == pid
        o2 = pipe.analyze(frame_with_people(200, 200, [(box, 0, 0)])).observations[0]
        assert o2.embedded_this_frame is True
        assert o2.match is not None and o2.match.person_id == pid
        assert o2.identity_changed is False
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_identity_changed_flag(settings: Settings) -> None:
    """identity_changed is True on initial match, False on repeat, True on different person."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        p1 = await _enroll(sf, settings, fe, name="One", identity=1)
        p2 = await _enroll(sf, settings, fe, name="Two", identity=2)
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        box = _box(10, 10, 80, 120)
        pipe = FramePipeline(
            settings,
            StubDetector(script=[[box]] * 3),
            fe,
            gallery,
            tracker=Tracker(
                iou_threshold=0.3,
                max_age=5,
                min_hits=1,
                embed_every_unmatched=1,
                embed_every_matched=1,
            ),
        )
        o1 = pipe.analyze(frame_with_people(200, 200, [(box, 1, 0)])).observations[0]
        assert o1.match is not None and o1.match.person_id == p1
        assert o1.identity_changed is True

        o2 = pipe.analyze(frame_with_people(200, 200, [(box, 1, 0)])).observations[0]
        assert o2.identity_changed is False

        o3 = pipe.analyze(frame_with_people(200, 200, [(box, 2, 0)])).observations[0]
        assert o3.match is not None and o3.match.person_id == p2
        assert o3.identity_changed is True
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_deleted_person_and_status_updates_reflected(settings: Settings) -> None:
    """Refreshing gallery clears soft-deleted cached identities and updates name/status."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        pid = await _enroll(sf, settings, fe, name="OldName", identity=8, status=WatchlistStatus.NONE)
        gallery = Gallery(settings)
        await gallery.refresh(sf)

        box = _box(10, 10, 80, 120)
        pipe = FramePipeline(
            settings,
            StubDetector(script=[[box]] * 3),
            fe,
            gallery,
            tracker=Tracker(
                iou_threshold=0.3,
                max_age=5,
                min_hits=1,
                embed_every_unmatched=10,
                embed_every_matched=10,
            ),
        )
        o1 = pipe.analyze(frame_with_people(200, 200, [(box, 8, 0)])).observations[0]
        assert o1.match is not None and o1.match.name == "OldName"
        assert o1.match.watchlist_status == WatchlistStatus.NONE

        async with sf() as session:
            person = await session.get(Person, pid)
            assert person is not None
            person.name = "NewName"
            person.watchlist_status = WatchlistStatus.SUSPECT
            await session.commit()
        gallery.invalidate()
        await gallery.refresh(sf)

        o2 = pipe.analyze(frame_with_people(200, 200, [(box, 0, 0)])).observations[0]
        assert o2.match is not None
        assert o2.match.name == "NewName"
        assert o2.match.watchlist_status == WatchlistStatus.SUSPECT

        async with sf() as session:
            person = await session.get(Person, pid)
            assert person is not None
            person.is_active = False
            await session.commit()
        gallery.invalidate()
        await gallery.refresh(sf)

        o3 = pipe.analyze(frame_with_people(200, 200, [(box, 0, 0)])).observations[0]
        assert o3.match is None
        assert o3.match_similarity == 0.0
    finally:
        await engine.dispose()


def test_face_engine_unavailable_and_detector_exception(settings: Settings) -> None:
    """Unavailable face engine skips embeds; detector exceptions yield empty analysis."""
    box = _box(10, 10, 80, 120)
    fe = StubFaceEngine()
    fe.available = False
    pipe = FramePipeline(
        settings,
        StubDetector(script=[[box]]),
        fe,
        Gallery(settings),
        tracker=Tracker(
            iou_threshold=0.3,
            max_age=5,
            min_hits=1,
            embed_every_unmatched=1,
            embed_every_matched=1,
        ),
    )
    analysis = pipe.analyze(frame_with_people(200, 200, [(box, 5, 0)]))
    assert len(analysis.observations) == 1
    assert analysis.observations[0].match is None
    assert analysis.observations[0].embedded_this_frame is False
    assert fe.call_count == 0

    failing_det = StubDetector(raise_on_call=1)
    pipe_err = FramePipeline(settings, failing_det, StubFaceEngine(), Gallery(settings))
    empty = pipe_err.analyze(frame_with_people(200, 200, []))
    assert empty.observations == []
    assert empty.raw_detection_count == 0


def test_degenerate_boxes_skipped_and_edge_boxes_clamped(settings: Settings) -> None:
    """Tiny boxes (<10 px side) are skipped and counted; edge boxes are clamped safely."""
    tiny = _box(10, 10, 18, 80)   # width 8 < 10 -> skipped
    edge = _box(-10, 10, 40, 250) # clamped to (0,10,40,200) -> 40x190 valid
    pipe = FramePipeline(
        settings,
        StubDetector(script=[[tiny, edge]]),
        StubFaceEngine(),
        Gallery(settings),
        tracker=Tracker(
            iou_threshold=0.3,
            max_age=5,
            min_hits=1,
            embed_every_unmatched=1,
            embed_every_matched=1,
        ),
    )
    analysis = pipe.analyze(frame_with_people(200, 200, [(edge, 0, 0)]))
    assert analysis.skipped_degenerate == 1
    assert len(analysis.observations) == 1
    assert analysis.observations[0].person_crop.shape == (190, 40, 3)


def test_embed_budget_per_frame(settings: Settings) -> None:
    """At most MAX_EMBEDS_PER_FRAME tracks are embedded per frame; deferred stay due."""
    boxes = [_box(i * 40, 10, i * 40 + 30, 110) for i in range(6)]
    det = StubDetector(script=[boxes, boxes])
    fe = StubFaceEngine()
    pipe = FramePipeline(
        settings,
        det,
        fe,
        Gallery(settings),
        tracker=Tracker(
            iou_threshold=0.3,
            max_age=5,
            min_hits=1,
            embed_every_unmatched=5,
            embed_every_matched=10,
        ),
    )
    frame = frame_with_people(300, 200, [(b, 0, 0) for b in boxes])

    a1 = pipe.analyze(frame)
    embedded_1 = [o.track_id for o in a1.observations if o.embedded_this_frame]
    assert len(embedded_1) == MAX_EMBEDS_PER_FRAME
    assert embedded_1 == [1, 2, 3, 4]

    a2 = pipe.analyze(frame)
    embedded_2 = [o.track_id for o in a2.observations if o.embedded_this_frame]
    assert embedded_2 == [5, 6]


def test_invalid_frames_return_empty_analysis(settings: Settings) -> None:
    """Invalid frames return empty FrameAnalysis without calling the detector."""
    det = StubDetector()
    pipe = FramePipeline(settings, det, StubFaceEngine(), Gallery(settings))
    for bad in (
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((50, 50), dtype=np.uint8),
        np.zeros((50, 50, 3), dtype=np.float32),
    ):
        res = pipe.analyze(bad)  # type: ignore[arg-type]
        assert res.observations == []
        assert res.frame_width == 0
    assert det.call_count == 0


@pytest.mark.asyncio
async def test_analyze_async_thread_and_refresh_interval(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """analyze_async runs off the event loop and refreshes gallery only when configured."""
    loop_tid = threading.get_ident()
    seen_tids: list[int] = []
    det = StubDetector()
    orig_detect = det.detect

    def _spy_detect(frame: np.ndarray) -> list[Box]:
        seen_tids.append(threading.get_ident())
        return orig_detect(frame)

    monkeypatch.setattr(det, "detect", _spy_detect)

    gallery = Gallery(settings)
    refresh_calls: list[float | None] = []

    async def _spy_ensure_fresh(_sf: object, max_age: float | None = None) -> bool:
        refresh_calls.append(max_age)
        return False

    monkeypatch.setattr(gallery, "ensure_fresh", _spy_ensure_fresh)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    live_pipe = FramePipeline(
        settings, det, StubFaceEngine(), gallery, refresh_interval=30.0, session_factory=object()
    )
    await live_pipe.analyze_async(frame)
    assert refresh_calls == [30.0]
    assert seen_tids and all(tid != loop_tid for tid in seen_tids)

    job_pipe = FramePipeline(
        settings, det, StubFaceEngine(), gallery, refresh_interval=None, session_factory=object()
    )
    await job_pipe.analyze_async(frame)
    assert refresh_calls == [30.0]


def test_pipelines_are_independent(settings: Settings) -> None:
    """Two FramePipeline instances keep separate trackers both starting at ID 1."""
    box = _box(10, 10, 70, 120)
    kwargs = {
        "iou_threshold": 0.3,
        "max_age": 5,
        "min_hits": 1,
        "embed_every_unmatched": 3,
        "embed_every_matched": 10,
    }
    p1 = FramePipeline(settings, StubDetector(script=[[box]]), StubFaceEngine(), Gallery(settings), Tracker(**kwargs))
    p2 = FramePipeline(settings, StubDetector(script=[[box]]), StubFaceEngine(), Gallery(settings), Tracker(**kwargs))
    frame = frame_with_people(200, 200, [(box, 0, 0)])
    assert p1.analyze(frame).observations[0].track_id == 1
    assert p2.analyze(frame).observations[0].track_id == 1


@pytest.mark.asyncio
async def test_gallery_lookup_and_track_clear_identity(settings: Settings) -> None:
    """Gallery.lookup reflects current snapshot and Track.clear_identity preserves counters."""
    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    fe = StubFaceEngine()
    try:
        gallery = Gallery(settings)
        assert gallery.lookup(1) is None

        pid = await _enroll(
            sf,
            settings,
            fe,
            name="LookupMe",
            identity=14,
            status=WatchlistStatus.MISSING,
        )
        await gallery.refresh(sf)
        assert gallery.lookup(pid) == ("LookupMe", WatchlistStatus.MISSING)
        assert gallery.lookup(9999) is None
    finally:
        await engine.dispose()

    track = Track(track_id=1, box=_box(0, 0, 50, 100), min_hits=1)
    track.record_embed_attempt(GalleryMatch(1, "A", WatchlistStatus.NONE, 0.9))
    track.updates_since_embed = 4
    track.clear_identity()
    assert track.match is None
    assert track.embed_attempts == 1
    assert track.updates_since_embed == 4
