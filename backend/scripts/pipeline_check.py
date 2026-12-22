"""Manual end-to-end smoke check running the real detector, face engine, and pipeline on a video.

First run downloads YOLOv8n and InsightFace buffalo_l weights into the temporary data dir
unless already present (or set DATA_DIR to reuse cached weights).
"""

import argparse
import asyncio
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import cv2

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, ensure_data_dirs
from app.db import init_db, make_engine, make_session_factory, utcnow
from app.models import Camera, Person, WatchlistStatus
from app.services.embedding_store import save_embedding
from app.services.factories import build_detector, build_face_engine
from app.services.gallery import Gallery
from app.services.pipeline import FramePipeline
from app.services.recorder import CameraContext, DetectionRecorder


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for pipeline_check."""
    parser = argparse.ArgumentParser(
        description="Run TraceAI's real FramePipeline on a short video using a temporary data dir."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file")
    parser.add_argument("--frames", type=int, default=150, help="Max frames to read (default: 150)")
    parser.add_argument("--enroll", type=Path, default=None, help="Optional face photo to enroll")
    parser.add_argument("--name", type=str, default="Enrolled Person", help="Name for --enroll")
    parser.add_argument(
        "--status",
        type=str,
        default=WatchlistStatus.NONE.value,
        choices=[s.value for s in WatchlistStatus],
        help="Watchlist status for --enroll",
    )
    return parser.parse_args()


async def run_check(args: argparse.Namespace) -> None:
    """Execute the full pipeline smoke test against a temporary data directory."""
    if not args.video_path.is_file():
        print(f"Video file not found: {args.video_path}")
        sys.exit(1)

    temp_root = Path(tempfile.mkdtemp(prefix="traceai_pipeline_check_"))
    settings = Settings(_env_file=None, DATA_DIR=temp_root / "data")
    ensure_data_dirs(settings)
    print(f"Using temporary data dir: {settings.data_dir}")

    detector = build_detector(settings)
    face_engine = build_face_engine(settings)
    detector.load()
    face_engine.load()

    engine = make_engine(settings.db_dir / "traceai.db")
    await init_db(engine)
    sf = make_session_factory(engine)
    try:
        enrolled_name: str | None = None
        if args.enroll is not None:
            photo = cv2.imread(str(args.enroll), cv2.IMREAD_COLOR)
            if photo is None:
                print(f"Could not decode enrollment photo: {args.enroll}")
                sys.exit(1)
            vec = face_engine.embed(photo)
            if vec is None:
                print(f"No face detected in enrollment photo: {args.enroll}")
                sys.exit(1)
            async with sf() as session:
                person = Person(
                    name=args.name,
                    watchlist_status=WatchlistStatus(args.status),
                )
                session.add(person)
                await session.flush()
                saved = save_embedding(settings, person.id, vec)
                person.embedding_path = f"data/embeddings/{saved.name}"
                await session.commit()
                enrolled_name = person.name
            print(f"Enrolled '{enrolled_name}' ({args.status})")

        async with sf() as session:
            cam = Camera(name="Smoke Check Camera", stream_url=str(args.video_path))
            session.add(cam)
            await session.commit()
            cam_ctx = CameraContext.from_camera(cam)

        gallery = Gallery(settings)
        await gallery.refresh(sf)

        recorder = DetectionRecorder(settings)
        pipeline = FramePipeline(
            settings=settings,
            detector=detector,
            face_engine=face_engine,
            gallery=gallery,
            refresh_interval=None,
            session_factory=sf,
            recorder=recorder,
            camera=cam_ctx,
        )

        cap = cv2.VideoCapture(str(args.video_path))
        if not cap.isOpened():
            print(f"Failed to open video: {args.video_path}")
            sys.exit(1)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 25.0

        start_ts = utcnow()
        frames_read = 0
        frames_processed = 0
        detections_written = 0
        snapshots_written = 0
        matched_sims: list[float] = []
        matched_names: dict[str, int] = {}
        seen_tracks: set[int] = set()
        total_ms = 0.0

        try:
            while frames_read < args.frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frames_read % settings.FRAME_SKIP == 0:
                    ts = start_ts + timedelta(seconds=frames_read / fps)
                    t0 = time.perf_counter()
                    result = await pipeline.process_frame(frame, ts)
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    frames_processed += 1

                    for obs in result.analysis.observations:
                        seen_tracks.add(obs.track_id)
                    for rec in result.recorded:
                        detections_written += 1
                        if rec.snapshot_path is not None:
                            snapshots_written += 1
                        if rec.observation.match is not None:
                            matched_sims.append(rec.observation.match_similarity)
                            name = rec.observation.match.name
                            matched_names[name] = matched_names.get(name, 0) + 1
                frames_read += 1
        finally:
            cap.release()

        avg_ms = (total_ms / frames_processed) if frames_processed else 0.0
        print("\n=== pipeline_check summary ===")
        print(f"Frames read:         {frames_read}")
        print(f"Frames processed:    {frames_processed}")
        print(f"Tracks emitted:      {len(seen_tracks)}")
        print(f"Detections written:  {detections_written}")
        print(f"Snapshots written:   {snapshots_written}")
        print(f"Matched detections:  {len(matched_sims)}")
        if matched_sims:
            names_str = ", ".join(f"{k} ({v})" for k, v in matched_names.items())
            mean_sim = sum(matched_sims) / len(matched_sims)
            print(f"Matched persons:     {names_str}")
            print(
                f"Similarity min/mean/max: "
                f"{min(matched_sims):.4f} / {mean_sim:.4f} / {max(matched_sims):.4f}"
            )
        print(f"Avg ms/proc frame:   {avg_ms:.1f}")
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    asyncio.run(run_check(args))


if __name__ == "__main__":
    main()
