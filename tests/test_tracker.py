"""Pure unit tests for the greedy IoU tracker with constant-velocity prediction."""

from pathlib import Path

from app.models import WatchlistStatus
from app.services.gallery import GalleryMatch
from app.services.interfaces import Box
from app.services.tracker import Tracker, iou, iou_matrix


def _box(x1: float, y1: float, x2: float, y2: float, conf: float = 0.9) -> Box:
    return Box(x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)


def _make_tracker(
    *,
    iou_threshold: float = 0.30,
    max_age: int = 5,
    min_hits: int = 3,
    embed_every_unmatched: int = 3,
    embed_every_matched: int = 10,
) -> Tracker:
    return Tracker(
        iou_threshold=iou_threshold,
        max_age=max_age,
        min_hits=min_hits,
        embed_every_unmatched=embed_every_unmatched,
        embed_every_matched=embed_every_matched,
    )


def test_iou_identical_disjoint_half_overlap_touching_and_degenerate() -> None:
    """IoU handles identical, disjoint, exact numeric overlap, touching, and degenerate boxes."""
    b = _box(0, 0, 10, 10)
    assert iou(b, b) == 1.0
    assert iou(b, _box(20, 20, 30, 30)) == 0.0
    # Hand calculation: [0,0,10,10] (area 100) and [5,0,15,10] (area 100)
    # intersection = 5*10 = 50, union = 100 + 100 - 50 = 150 -> 50/150 = 1/3
    assert abs(iou(b, _box(5, 0, 15, 10)) - (1.0 / 3.0)) < 1e-12
    # Edge-touching
    assert iou(b, _box(10, 0, 20, 10)) == 0.0
    # Degenerate zero / negative area
    assert iou(_box(5, 5, 5, 10), b) == 0.0
    assert iou(_box(10, 0, 0, 10), b) == 0.0
    assert iou(_box(0, 0, 0, 0), _box(0, 0, 0, 0)) == 0.0

    mat = iou_matrix([b, _box(20, 20, 30, 30)], [_box(5, 0, 15, 10), b])
    assert mat.shape == (2, 2)
    assert abs(mat[0, 0] - (1.0 / 3.0)) < 1e-12
    assert mat[0, 1] == 1.0
    assert mat[1, 0] == 0.0
    assert mat[1, 1] == 0.0


def test_T15_emits_only_after_min_hits() -> None:
    """Static box with min_hits=3 returns [] on updates 1 and 2, then track 1 from update 3."""
    tracker = _make_tracker(min_hits=3)
    det = _box(10, 10, 60, 110)

    assert tracker.update([det]) == []
    assert tracker.update([det]) == []
    out3 = tracker.update([det])
    assert [t.track_id for t in out3] == [1]
    out4 = tracker.update([det])
    assert [t.track_id for t in out4] == [1]


def test_ids_start_at_1_are_monotonic_and_never_reused() -> None:
    """Track IDs start at 1, increase monotonically, and are never reused after expiration."""
    tracker = _make_tracker(max_age=1, min_hits=1)
    assert [t.track_id for t in tracker.update([_box(0, 0, 20, 40)])] == [1]
    assert tracker.update([]) == []
    assert tracker.update([]) == []  # dropped (time_since_update == 2 > 1)
    assert tracker.active_count == 0
    assert [t.track_id for t in tracker.update([_box(0, 0, 20, 40)])] == [2]


def test_velocity_prediction_keeps_identity_across_a_gap() -> None:
    """Moving 60 px wide box keeps same ID across a 2-update gap via constant-velocity shift."""
    tracker = _make_tracker(iou_threshold=0.30, max_age=5, min_hits=1)
    for step in range(8):
        x1 = step * 20.0
        emitted = tracker.update([_box(x1, 0, x1 + 60.0, 120.0)])
        assert [t.track_id for t in emitted] == [1]

    # Gap of 2 missed updates (track at step 7 -> x1=140)
    assert tracker.update([]) == []
    assert tracker.update([]) == []

    # Reappears at step 10 -> x1=200 (predicted position matches closely)
    reappeared = tracker.update([_box(200.0, 0, 260.0, 120.0)])
    assert [t.track_id for t in reappeared] == [1]

    # Control: without velocity (forced to 0), gap causes a new track ID
    control = _make_tracker(iou_threshold=0.30, max_age=5, min_hits=1)
    control.update([_box(140.0, 0, 200.0, 120.0)])
    control.update([])
    control.update([])
    control_reappeared = control.update([_box(200.0, 0, 260.0, 120.0)])
    assert [t.track_id for t in control_reappeared] == [2]


def test_greedy_descending_iou_and_tiebreak() -> None:
    """Higher IoU wins contested detection; equal IoU breaks ties by lower track_id."""
    tracker = _make_tracker(iou_threshold=0.30, max_age=5, min_hits=1)
    tracker.update([_box(0, 0, 100, 100), _box(20, 0, 120, 100)])
    # Detection [22, 0, 122, 100] overlaps track 2 much more than track 1
    out = tracker.update([_box(22, 0, 122, 100)])
    assert [t.track_id for t in out] == [2]

    # Equal IoU tiebreak: lower track_id wins
    tie_tracker = _make_tracker(iou_threshold=0.30, max_age=5, min_hits=1)
    tie_tracker.update([_box(0, 0, 100, 100), _box(50, 0, 150, 100)])
    tie_out = tie_tracker.update([_box(25, 0, 125, 100)])
    assert [t.track_id for t in tie_out] == [1]


def test_track_dropped_after_max_age() -> None:
    """A track survives max_age missed updates and is dropped on update max_age + 1."""
    tracker = _make_tracker(max_age=3, min_hits=1)
    det = _box(0, 0, 50, 100)
    assert [t.track_id for t in tracker.update([det])] == [1]

    for _ in range(3):
        assert tracker.update([]) == []
        assert tracker.active_count == 1

    # 4th miss -> dropped
    assert tracker.update([]) == []
    assert tracker.active_count == 0
    assert [t.track_id for t in tracker.update([det])] == [2]


def test_coasting_track_not_emitted_but_returns_with_same_id() -> None:
    """Missed confirmed tracks are hidden during gaps and reappear with the same ID."""
    tracker = _make_tracker(max_age=5, min_hits=2)
    det = _box(10, 10, 60, 110)
    assert tracker.update([det]) == []
    assert [t.track_id for t in tracker.update([det])] == [1]
    assert tracker.update([]) == []
    assert tracker.active_count == 1
    assert [t.track_id for t in tracker.update([det])] == [1]


def test_confirmed_stays_confirmed_after_gap() -> None:
    """Once confirmed, a track stays confirmed immediately upon re-matching after a gap."""
    tracker = _make_tracker(max_age=5, min_hits=3)
    det = _box(10, 10, 60, 110)
    assert tracker.update([det]) == []
    assert tracker.update([det]) == []
    assert [t.track_id for t in tracker.update([det])] == [1]
    assert tracker.update([]) == []
    re_emitted = tracker.update([det])
    assert [t.track_id for t in re_emitted] == [1]
    assert re_emitted[0].confirmed is True


def test_new_tracker_restarts_ids_and_instances_are_independent() -> None:
    """Two Tracker instances keep completely separate ID counters and state."""
    t1 = _make_tracker(min_hits=1)
    t2 = _make_tracker(min_hits=1)
    assert [t.track_id for t in t1.update([_box(0, 0, 50, 50)])] == [1]
    assert [t.track_id for t in t1.update([_box(200, 0, 250, 50)])] == [2]
    assert [t.track_id for t in t2.update([_box(0, 0, 50, 50)])] == [1]


def test_embed_schedule_unmatched() -> None:
    """With embed_every_unmatched=3, an unmatched track is due on emitted frames 1, 4, 7."""
    tracker = _make_tracker(min_hits=3, embed_every_unmatched=3, embed_every_matched=10)
    det = _box(0, 0, 50, 100)
    emitted_idx = 0
    due_frames: list[int] = []

    for _ in range(12):
        tracks = tracker.update([det])
        if not tracks:
            continue
        emitted_idx += 1
        track = tracks[0]
        if tracker.should_embed(track):
            due_frames.append(emitted_idx)
            track.record_embed_attempt(None)

    assert due_frames == [1, 4, 7, 10]


def test_embed_schedule_matched() -> None:
    """After a confident match, embed cadence switches to embed_every_matched=10 (1, 11, 21)."""
    tracker = _make_tracker(min_hits=3, embed_every_unmatched=3, embed_every_matched=10)
    det = _box(0, 0, 50, 100)
    match = GalleryMatch(
        person_id=7,
        name="Alice",
        watchlist_status=WatchlistStatus.MISSING,
        similarity=0.89,
    )
    emitted_idx = 0
    due_frames: list[int] = []

    for _ in range(25):
        tracks = tracker.update([det])
        if not tracks:
            continue
        emitted_idx += 1
        track = tracks[0]
        if tracker.should_embed(track):
            due_frames.append(emitted_idx)
            track.record_embed_attempt(match)

    assert due_frames == [1, 11, 21]


def test_identity_cached_none_keeps_old_and_new_match_replaces() -> None:
    """Recording None preserves the cached match; a new match replaces it."""
    tracker = _make_tracker(min_hits=1)
    track = tracker.update([_box(0, 0, 50, 100)])[0]
    first = GalleryMatch(1, "Alice", WatchlistStatus.MISSING, 0.88)
    second = GalleryMatch(2, "Bob", WatchlistStatus.SUSPECT, 0.91)

    track.record_embed_attempt(first)
    assert track.match == first
    track.record_embed_attempt(None)
    assert track.match == first
    assert track.embed_attempts == 2
    track.record_embed_attempt(second)
    assert track.match == second
    assert track.embed_attempts == 3


def test_empty_detection_updates_are_safe() -> None:
    """Empty updates work cleanly with no tracks and while tracks are coasting."""
    tracker = _make_tracker(max_age=2, min_hits=1)
    assert tracker.update([]) == []
    assert tracker.active_count == 0
    assert [t.track_id for t in tracker.update([_box(0, 0, 50, 50)])] == [1]
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.active_count == 0


def test_deterministic_same_input_same_ids() -> None:
    """Identical detection sequences (including crowded overlaps) yield identical track IDs."""
    sequence = [
        [_box(0, 0, 60, 120), _box(30, 0, 90, 120), _box(200, 10, 260, 130)],
        [_box(5, 0, 65, 120), _box(35, 0, 95, 120), _box(198, 10, 258, 130)],
        [_box(32, 0, 92, 120), _box(8, 0, 68, 120)],
        [_box(10, 0, 70, 120), _box(36, 0, 96, 120), _box(196, 10, 256, 130)],
        [_box(12, 0, 72, 120), _box(40, 0, 100, 120), _box(194, 10, 254, 130)],
    ]

    def _run() -> list[list[int]]:
        tracker = _make_tracker(min_hits=2, max_age=3)
        return [[t.track_id for t in tracker.update(frame)] for frame in sequence]

    assert _run() == _run()


def test_source_does_not_mention_bytetrack() -> None:
    """tracker.py must describe the algorithm honestly without naming ByteTrack."""
    tracker_path = (
        Path(__file__).resolve().parent.parent
        / "backend"
        / "app"
        / "services"
        / "tracker.py"
    )
    content = tracker_path.read_text(encoding="utf-8").lower()
    assert "bytetrack" not in content
