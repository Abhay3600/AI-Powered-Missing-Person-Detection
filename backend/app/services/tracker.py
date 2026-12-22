"""Greedy IoU association tracker with constant-velocity prediction."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.services.gallery import GalleryMatch
from app.services.interfaces import Box

VELOCITY_EMA_ALPHA = 0.5


def _as_xyxy(box: Box | Sequence[float]) -> tuple[float, float, float, float]:
    if isinstance(box, Box):
        return (box.x1, box.y1, box.x2, box.y2)
    return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))


def iou(a: Box | Sequence[float], b: Box | Sequence[float]) -> float:
    """Compute Intersection-over-Union of two axis-aligned boxes."""
    ax1, ay1, ax2, ay2 = _as_xyxy(a)
    bx1, by1, bx2, by2 = _as_xyxy(b)

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1 or area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def iou_matrix(
    boxes_a: Sequence[Box | Sequence[float]],
    boxes_b: Sequence[Box | Sequence[float]],
) -> np.ndarray:
    """Compute a vectorized (M, N) float64 IoU matrix between two box sequences."""
    count_a = len(boxes_a)
    count_b = len(boxes_b)
    if count_a == 0 or count_b == 0:
        return np.zeros((count_a, count_b), dtype=np.float64)

    arr_a = np.asarray([_as_xyxy(b) for b in boxes_a], dtype=np.float64)
    arr_b = np.asarray([_as_xyxy(b) for b in boxes_b], dtype=np.float64)

    valid_a = (arr_a[:, 2] > arr_a[:, 0]) & (arr_a[:, 3] > arr_a[:, 1])
    valid_b = (arr_b[:, 2] > arr_b[:, 0]) & (arr_b[:, 3] > arr_b[:, 1])

    area_a = np.where(valid_a, (arr_a[:, 2] - arr_a[:, 0]) * (arr_a[:, 3] - arr_a[:, 1]), 0.0)
    area_b = np.where(valid_b, (arr_b[:, 2] - arr_b[:, 0]) * (arr_b[:, 3] - arr_b[:, 1]), 0.0)

    ix1 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    iy1 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    ix2 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    iy2 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    union = area_a[:, None] + area_b[None, :] - inter
    valid_pair = valid_a[:, None] & valid_b[None, :] & (union > 0.0)
    return np.where(valid_pair, inter / np.where(valid_pair, union, 1.0), 0.0)


@dataclass
class Track:
    """Mutable person track owned by a single Tracker instance."""

    track_id: int
    box: Box
    min_hits: int
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    time_since_update: int = 0
    match: GalleryMatch | None = None
    embed_attempts: int = 0
    updates_since_embed: int = 0

    @property
    def confirmed(self) -> bool:
        """True once cumulative matched hits reach min_hits."""
        return self.hits >= self.min_hits

    def record_embed_attempt(self, match: GalleryMatch | None) -> None:
        """Record an embedding pass; replace cached identity only on a confident match."""
        self.embed_attempts += 1
        self.updates_since_embed = 0
        if match is not None:
            self.match = match

    def clear_identity(self) -> None:
        """Clear the cached match without altering embedding cadence counters."""
        self.match = None


class Tracker:
    """Per-run tracker using greedy IoU association with constant-velocity prediction.

    Not thread-safe by design: drive each instance from a single processing task.
    """

    def __init__(
        self,
        *,
        iou_threshold: float,
        max_age: int,
        min_hits: int,
        embed_every_unmatched: int,
        embed_every_matched: int,
    ) -> None:
        self._iou_threshold = float(iou_threshold)
        self._max_age = int(max_age)
        self._min_hits = int(min_hits)
        self._embed_every_unmatched = int(embed_every_unmatched)
        self._embed_every_matched = int(embed_every_matched)
        self._next_id: int = 1
        self._tracks: list[Track] = []

    @classmethod
    def from_settings(cls, settings: Settings) -> "Tracker":
        """Construct a fresh tracker configured from application Settings."""
        return cls(
            iou_threshold=settings.TRACK_IOU_THRESHOLD,
            max_age=settings.TRACK_MAX_AGE,
            min_hits=settings.TRACK_MIN_HITS,
            embed_every_unmatched=settings.TRACK_EMBED_EVERY_UNMATCHED,
            embed_every_matched=settings.TRACK_EMBED_EVERY_MATCHED,
        )

    @property
    def active_count(self) -> int:
        """Total number of live tracks including tentative and coasting ones."""
        return len(self._tracks)

    def should_embed(self, track: Track) -> bool:
        """Return True when a confirmed track is due for a face embedding attempt."""
        if track.embed_attempts == 0:
            return True
        interval = (
            self._embed_every_matched if track.match is not None else self._embed_every_unmatched
        )
        return track.updates_since_embed >= interval

    def update(self, detections: list[Box]) -> list[Track]:
        """Advance track state for one processed frame and return matched confirmed tracks."""
        predicted: list[tuple[float, float, float, float]] = []
        for track in self._tracks:
            shift = float(track.time_since_update + 1)
            vx, vy = track.velocity
            b = track.box
            predicted.append((b.x1 + vx * shift, b.y1 + vy * shift, b.x2 + vx * shift, b.y2 + vy * shift))

        scores = iou_matrix(predicted, detections)
        candidates: list[tuple[float, int, int, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            for d_idx in range(len(detections)):
                val = float(scores[t_idx, d_idx])
                if val >= self._iou_threshold:
                    candidates.append((val, track.track_id, d_idx, t_idx, d_idx))

        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for _, _, _, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)
            pairs.append((t_idx, d_idx))

        for t_idx, d_idx in pairs:
            track = self._tracks[t_idx]
            det = detections[d_idx]
            dt = float(track.time_since_update + 1)

            old_cx = (track.box.x1 + track.box.x2) * 0.5
            old_cy = (track.box.y1 + track.box.y2) * 0.5
            new_cx = (det.x1 + det.x2) * 0.5
            new_cy = (det.y1 + det.y2) * 0.5
            measured_vx = (new_cx - old_cx) / dt
            measured_vy = (new_cy - old_cy) / dt

            old_vx, old_vy = track.velocity
            track.velocity = (
                VELOCITY_EMA_ALPHA * old_vx + (1.0 - VELOCITY_EMA_ALPHA) * measured_vx,
                VELOCITY_EMA_ALPHA * old_vy + (1.0 - VELOCITY_EMA_ALPHA) * measured_vy,
            )
            track.box = det
            track.hits += 1
            track.time_since_update = 0
            track.updates_since_embed += 1

        surviving: list[Track] = []
        for t_idx, track in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                track.time_since_update += 1
            if track.time_since_update <= self._max_age:
                surviving.append(track)
        self._tracks = surviving

        for d_idx, det in enumerate(detections):
            if d_idx in matched_dets:
                continue
            self._tracks.append(
                Track(
                    track_id=self._next_id,
                    box=det,
                    min_hits=self._min_hits,
                )
            )
            self._next_id += 1

        emitted = [
            track
            for track in self._tracks
            if track.confirmed and track.time_since_update == 0
        ]
        emitted.sort(key=lambda track: track.track_id)
        return emitted
