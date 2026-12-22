"""Shared frame analysis pipeline (detect -> track -> crop -> embed -> match).

Step 11a implements pure frame analysis only; Step 11b adds DB/snapshot recording.
"""

import asyncio
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any

import numpy as np
from loguru import logger

from app.config import Settings
from app.services.gallery import Gallery, GalleryMatch
from app.services.interfaces import Box, Detector, FaceEngine
from app.services.recorder import (
    CameraContext,
    DetectionRecorder,
    PostCommitAction,
    RecordedDetection,
    cleanup_snapshot_files,
)
from app.services.tracker import Track, Tracker

FACE_CROP_UPPER_FRACTION = 0.6
MIN_CROP_SIDE = 10
MAX_EMBEDS_PER_FRAME = 4


@dataclass(frozen=True)
class TrackObservation:
    """Analyzed observation for a single confirmed track emitted on a frame."""

    track_id: int
    box: Box
    detector_confidence: float
    match: GalleryMatch | None
    match_similarity: float
    embedded_this_frame: bool
    identity_changed: bool
    is_first_emission: bool
    person_crop: np.ndarray


@dataclass(frozen=True)
class FrameAnalysis:
    """Structured result of analyzing one BGR video frame."""

    frame_width: int
    frame_height: int
    observations: list[TrackObservation]
    raw_detection_count: int
    skipped_degenerate: int
    detect_ms: float
    embed_ms: float


@dataclass(frozen=True)
class FrameResult:
    """Result of running full frame analysis and recording."""

    analysis: FrameAnalysis
    recorded: list[RecordedDetection]


def _is_valid_frame(frame_bgr: Any) -> bool:
    return (
        isinstance(frame_bgr, np.ndarray)
        and frame_bgr.size > 0
        and frame_bgr.ndim == 3
        and frame_bgr.shape[2] == 3
        and frame_bgr.dtype == np.uint8
        and frame_bgr.shape[0] > 0
        and frame_bgr.shape[1] > 0
    )


def _clamp_box(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(int(box.x1), width))
    y1 = max(0, min(int(box.y1), height))
    x2 = max(0, min(int(box.x2), width))
    y2 = max(0, min(int(box.y2), height))
    return (x1, y1, x2, y2)


class FramePipeline:
    """Per-run frame analysis pipeline owning an isolated Tracker instance."""

    def __init__(
        self,
        settings: Settings,
        detector: Detector,
        face_engine: FaceEngine,
        gallery: Gallery,
        tracker: Tracker | None = None,
        refresh_interval: float | None = None,
        session_factory: Any = None,
        recorder: DetectionRecorder | None = None,
        camera: CameraContext | None = None,
    ) -> None:
        self._settings = settings
        self._detector = detector
        self._face_engine = face_engine
        self._gallery = gallery
        self._tracker = tracker if tracker is not None else Tracker.from_settings(settings)
        self._refresh_interval = refresh_interval
        self._session_factory = session_factory
        self._recorder = recorder
        self._camera = camera

    @property
    def tracker(self) -> Tracker:
        """Return the pipeline's owned Tracker instance."""
        return self._tracker

    def analyze(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        """Analyze one BGR frame synchronously (designed for executor execution)."""
        if not _is_valid_frame(frame_bgr):
            return FrameAnalysis(
                frame_width=0,
                frame_height=0,
                observations=[],
                raw_detection_count=0,
                skipped_degenerate=0,
                detect_ms=0.0,
                embed_ms=0.0,
            )

        height, width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])

        det_start = time.perf_counter()
        try:
            boxes = self._detector.detect(frame_bgr)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pipeline detector call failed: {}", exc)
            boxes = []
        detect_ms = (time.perf_counter() - det_start) * 1000.0

        emitted_tracks = self._tracker.update(boxes)

        prepared: list[tuple[Track, int | None, np.ndarray]] = []
        skipped_degenerate = 0

        for track in emitted_tracks:
            if track.match is not None:
                refreshed = self._gallery.lookup(track.match.person_id)
                if refreshed is None:
                    track.clear_identity()
                else:
                    name, status = refreshed
                    track.match = replace(track.match, name=name, watchlist_status=status)

            prev_person_id = track.match.person_id if track.match is not None else None

            x1, y1, x2, y2 = _clamp_box(track.box, width, height)
            if (x2 - x1) < MIN_CROP_SIDE or (y2 - y1) < MIN_CROP_SIDE:
                skipped_degenerate += 1
                continue

            person_crop = frame_bgr[y1:y2, x1:x2].copy()
            prepared.append((track, prev_person_id, person_crop))

        embedded_ids: set[int] = set()
        embed_ms = 0.0
        if self._face_engine.available and prepared:
            due = [
                (track, crop)
                for track, _prev_id, crop in prepared
                if self._tracker.should_embed(track)
            ]
            due.sort(
                key=lambda item: (
                    0 if item[0].match is None else 1,
                    -item[0].updates_since_embed,
                    item[0].track_id,
                )
            )
            selected = due[:MAX_EMBEDS_PER_FRAME]

            if selected:
                embed_start = time.perf_counter()
                threshold = float(self._settings.FACE_SIMILARITY_THRESHOLD)
                for track, person_crop in selected:
                    crop_h = int(person_crop.shape[0])
                    upper_h = max(1, int(crop_h * FACE_CROP_UPPER_FRACTION))
                    face_crop = person_crop[:upper_h, :] if upper_h >= MIN_CROP_SIDE else person_crop

                    try:
                        vec = self._face_engine.embed(face_crop)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Pipeline face embedding failed: {}", exc)
                        vec = None

                    if vec is None:
                        track.record_embed_attempt(None)
                    else:
                        found = self._gallery.match(vec, threshold)
                        track.record_embed_attempt(found)
                    embedded_ids.add(track.track_id)
                embed_ms = (time.perf_counter() - embed_start) * 1000.0

        observations: list[TrackObservation] = []
        for track, prev_person_id, person_crop in prepared:
            current_match = track.match
            new_person_id = current_match.person_id if current_match is not None else None
            observations.append(
                TrackObservation(
                    track_id=track.track_id,
                    box=track.box,
                    detector_confidence=float(track.box.conf),
                    match=current_match,
                    match_similarity=float(current_match.similarity) if current_match else 0.0,
                    embedded_this_frame=track.track_id in embedded_ids,
                    identity_changed=new_person_id != prev_person_id,
                    is_first_emission=track.hits == track.min_hits,
                    person_crop=person_crop,
                )
            )

        return FrameAnalysis(
            frame_width=width,
            frame_height=height,
            observations=observations,
            raw_detection_count=len(boxes),
            skipped_degenerate=skipped_degenerate,
            detect_ms=detect_ms,
            embed_ms=embed_ms,
        )

    async def analyze_async(self, frame_bgr: np.ndarray) -> FrameAnalysis:
        """Optionally refresh gallery (live mode) and execute analyze() off the event loop."""
        if self._refresh_interval is not None and self._session_factory is not None:
            await self._gallery.ensure_fresh(self._session_factory, self._refresh_interval)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.analyze, frame_bgr)

    async def process_frame(self, frame_bgr: np.ndarray, timestamp: datetime) -> FrameResult:
        """Analyze a frame, record detections/snapshots, notify observers, and commit once."""
        if self._recorder is None or self._camera is None or self._session_factory is None:
            raise RuntimeError("FramePipeline requires recorder, camera, and session_factory")

        analysis = await self.analyze_async(frame_bgr)
        if not analysis.observations:
            await self._recorder.tick(self._camera, self._session_factory, timestamp)
            return FrameResult(analysis=analysis, recorded=[])

        written_snapshots: list[str] = []
        post_commit_actions: list[PostCommitAction] = []
        async with self._session_factory() as session:
            try:
                recorded = await self._recorder.record(session, self._camera, analysis, timestamp)
                written_snapshots = [
                    item.snapshot_path for item in recorded if item.snapshot_path is not None
                ]
                if recorded:
                    for observer in self._recorder.observers:
                        actions = await observer.on_recorded(
                            session,
                            self._camera,
                            recorded,
                            analysis,
                            timestamp,
                        )
                        if actions:
                            post_commit_actions.extend(actions)
                await session.commit()
            except Exception:
                await session.rollback()
                cleanup_snapshot_files(self._settings, written_snapshots)
                raise

        for action in post_commit_actions:
            try:
                await action()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Post-commit observer action failed: {}", exc)

        await self._recorder.tick(self._camera, self._session_factory, timestamp)
        return FrameResult(analysis=analysis, recorded=recorded)
