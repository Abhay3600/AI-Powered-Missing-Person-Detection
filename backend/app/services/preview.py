"""Pure preview thumbnail rendering (letterbox 640x360, boxes, labels, JPEG q60)."""

import base64
from collections.abc import Sequence

import cv2
import numpy as np

from app.models import WatchlistStatus
from app.services.interfaces import Box
from app.services.pipeline import TrackObservation

PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 360
PREVIEW_JPEG_QUALITY = 60

# BGR colour tuples (FR-IMG-01 / FR-PRV-01)
COLOUR_MATCHED: tuple[int, int, int] = (0, 200, 0)  # Green
COLOUR_WATCHLIST: tuple[int, int, int] = (0, 191, 255)  # Amber
COLOUR_UNKNOWN: tuple[int, int, int] = (160, 160, 160)  # Grey


def letterbox_params(
    src_w: int,
    src_h: int,
    out_w: int = PREVIEW_WIDTH,
    out_h: int = PREVIEW_HEIGHT,
) -> tuple[float, int, int]:
    """Compute (scale, pad_x, pad_y) to fit src inside out preserving aspect ratio."""
    if src_w <= 0 or src_h <= 0:
        return (1.0, 0, 0)
    scale = min(out_w / src_w, out_h / src_h)
    new_w = round(src_w * scale)
    new_h = round(src_h * scale)
    pad_x = (out_w - new_w) // 2
    pad_y = (out_h - new_h) // 2
    return (scale, pad_x, pad_y)


def scale_box(box: Box, params: tuple[float, int, int]) -> tuple[int, int, int, int]:
    """Map a source-frame Box into integer thumbnail pixel coordinates."""
    scale, pad_x, pad_y = params
    return (
        round(box.x1 * scale + pad_x),
        round(box.y1 * scale + pad_y),
        round(box.x2 * scale + pad_x),
        round(box.y2 * scale + pad_y),
    )


def box_colour(observation: TrackObservation) -> tuple[int, int, int]:
    """Return BGR box colour: green matched, amber watchlisted, grey unknown."""
    if observation.match is None:
        return COLOUR_UNKNOWN
    if observation.match.watchlist_status != WatchlistStatus.NONE:
        return COLOUR_WATCHLIST
    return COLOUR_MATCHED


def box_label(observation: TrackObservation) -> str:
    """Return printable ASCII person name, else #track_id (cv2.putText limitation)."""
    if observation.match is not None:
        name = observation.match.name
        if name and all(32 <= ord(ch) <= 126 for ch in name):
            return name
    return f"#{observation.track_id}"


def render_preview(frame_bgr: np.ndarray, observations: Sequence[TrackObservation]) -> str:
    """Render a letterboxed 640x360 BGR JPEG q60 preview and return base64 ASCII string."""
    src_h, src_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    canvas = np.zeros((PREVIEW_HEIGHT, PREVIEW_WIDTH, 3), dtype=np.uint8)

    params = letterbox_params(src_w, src_h, PREVIEW_WIDTH, PREVIEW_HEIGHT)
    scale, pad_x, pad_y = params
    new_w = max(1, min(PREVIEW_WIDTH - pad_x, round(src_w * scale)))
    new_h = max(1, min(PREVIEW_HEIGHT - pad_y, round(src_h * scale)))

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

    for obs in observations:
        x1, y1, x2, y2 = scale_box(obs.box, params)
        x1 = max(0, min(PREVIEW_WIDTH - 1, x1))
        y1 = max(0, min(PREVIEW_HEIGHT - 1, y1))
        x2 = max(0, min(PREVIEW_WIDTH - 1, x2))
        y2 = max(0, min(PREVIEW_HEIGHT - 1, y2))

        colour = box_colour(obs)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, 2)

        label = box_label(obs)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        pill_top = max(0, y1 - th - baseline - 6) if y1 >= th + baseline + 8 else y1
        pill_bottom = min(PREVIEW_HEIGHT - 1, pill_top + th + baseline + 6)
        pill_right = min(PREVIEW_WIDTH - 1, x1 + tw + 8)
        cv2.rectangle(canvas, (x1, pill_top), (pill_right, pill_bottom), colour, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, pill_bottom - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (10, 14, 18),
            1,
            cv2.LINE_AA,
        )

    ok, encoded = cv2.imencode(
        ".jpg",
        canvas,
        [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY],
    )
    if not ok:
        raise RuntimeError("Failed to encode preview frame as JPEG")
    return base64.b64encode(encoded.tobytes()).decode("ascii")
