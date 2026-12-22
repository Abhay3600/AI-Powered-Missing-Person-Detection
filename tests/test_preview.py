"""Unit tests for preview thumbnail rendering in backend/app/services/preview.py."""

import base64

import cv2
import numpy as np
import pytest
from app.models import WatchlistStatus
from app.services.gallery import GalleryMatch
from app.services.interfaces import Box
from app.services.pipeline import TrackObservation
from app.services.preview import (
    COLOUR_MATCHED,
    COLOUR_UNKNOWN,
    COLOUR_WATCHLIST,
    PREVIEW_HEIGHT,
    PREVIEW_WIDTH,
    box_colour,
    box_label,
    letterbox_params,
    render_preview,
    scale_box,
)


def _obs(
    track_id: int,
    box: Box,
    match: GalleryMatch | None = None,
) -> TrackObservation:
    crop = np.zeros((20, 20, 3), dtype=np.uint8)
    return TrackObservation(
        track_id=track_id,
        box=box,
        detector_confidence=0.9,
        match=match,
        match_similarity=match.similarity if match else 0.0,
        embedded_this_frame=False,
        identity_changed=False,
        is_first_emission=False,
        person_crop=crop,
    )


def _decode_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return img


def test_letterbox_params_and_scale_box_for_16x9_4x3_and_portrait_sources() -> None:
    """Verify hand-computed scale and padding for 16:9, 4:3, and portrait inputs."""
    p_16x9 = letterbox_params(1280, 720, 640, 360)
    assert p_16x9 == (pytest.approx(0.5), 0, 0)
    assert scale_box(Box(100, 200, 300, 500, 0.9), p_16x9) == (50, 100, 150, 250)

    # 800x600 -> scale = min(0.8, 0.6) = 0.6 -> 480x360, pad_x = 80, pad_y = 0
    p_4x3 = letterbox_params(800, 600, 640, 360)
    assert p_4x3 == (pytest.approx(0.6), 80, 0)
    assert scale_box(Box(100, 100, 500, 400, 0.9), p_4x3) == (140, 60, 380, 240)

    # 360x720 -> scale = min(640/360, 360/720) = 0.5 -> 180x360, pad_x = 230, pad_y = 0
    p_port = letterbox_params(360, 720, 640, 360)
    assert p_port == (pytest.approx(0.5), 230, 0)
    assert scale_box(Box(0, 0, 360, 720, 0.9), p_port) == (230, 0, 410, 360)


def test_render_preview_is_640x360_jpeg_and_valid_base64() -> None:
    """render_preview produces a valid ASCII base64 JPEG decoding to exactly 640x360."""
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    b64 = render_preview(frame, [])
    assert isinstance(b64, str)
    b64.encode("ascii")

    raw = base64.b64decode(b64)
    assert raw.startswith(b"\xff\xd8\xff")
    img = _decode_b64(b64)
    assert img.shape == (PREVIEW_HEIGHT, PREVIEW_WIDTH, 3)


def test_box_colours_green_amber_grey() -> None:
    """Matched=green, watchlisted=amber, unknown=grey verified on decoded mid-edge pixels."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    matched = _obs(
        1,
        Box(40, 80, 160, 240, 0.9),
        GalleryMatch(1, "Alice", WatchlistStatus.NONE, 0.85),
    )
    watchlisted = _obs(
        2,
        Box(240, 80, 360, 240, 0.9),
        GalleryMatch(2, "Bob", WatchlistStatus.MISSING, 0.88),
    )
    unknown = _obs(3, Box(440, 80, 560, 240, 0.9), None)

    assert box_colour(matched) == COLOUR_MATCHED
    assert box_colour(watchlisted) == COLOUR_WATCHLIST
    assert box_colour(unknown) == COLOUR_UNKNOWN

    decoded = _decode_b64(render_preview(frame, [matched, watchlisted, unknown]))

    # Green mid-bottom edge: B low, G high, R low
    gb, gg, gr = [int(c) for c in decoded[240, 100]]
    assert gg > 150 and gb < 60 and gr < 60

    # Amber mid-bottom edge: B low, G high, R high
    ab, ag, ar = [int(c) for c in decoded[240, 300]]
    assert ar > 180 and ag > 130 and ab < 70

    # Grey mid-bottom edge: all channels roughly equal and mid-bright
    ub, ug, ur = [int(c) for c in decoded[240, 500]]
    assert 120 < ub < 200 and 120 < ug < 200 and 120 < ur < 200
    assert max(abs(ub - ug), abs(ug - ur), abs(ub - ur)) < 25


def test_label_falls_back_to_track_id_for_non_ascii_names() -> None:
    """Plain ASCII names are kept; non-ASCII, empty, or unmatched labels use #track_id."""
    ascii_obs = _obs(
        7,
        Box(0, 0, 50, 50, 0.9),
        GalleryMatch(1, "Alice Smith", WatchlistStatus.NONE, 0.9),
    )
    non_ascii_obs = _obs(
        8,
        Box(0, 0, 50, 50, 0.9),
        GalleryMatch(2, "José María", WatchlistStatus.SUSPECT, 0.9),
    )
    cjk_obs = _obs(
        9,
        Box(0, 0, 50, 50, 0.9),
        GalleryMatch(3, "田中", WatchlistStatus.NONE, 0.9),
    )
    unmatched_obs = _obs(10, Box(0, 0, 50, 50, 0.9), None)

    assert box_label(ascii_obs) == "Alice Smith"
    assert box_label(non_ascii_obs) == "#8"
    assert box_label(cjk_obs) == "#9"
    assert box_label(unmatched_obs) == "#10"


def test_render_preview_does_not_modify_the_source_frame() -> None:
    """render_preview never mutates the caller's source BGR frame."""
    frame = np.full((360, 640, 3), 25, dtype=np.uint8)
    original = frame.copy()
    obs = _obs(
        1,
        Box(50, 50, 200, 250, 0.9),
        GalleryMatch(1, "Alice", WatchlistStatus.SUSPECT, 0.8),
    )
    _ = render_preview(frame, [obs])
    assert np.array_equal(frame, original)
