# TraceAI — Build Specification (SRS v2.0)

**Product:** TraceAI — Intelligent Missing Person and Suspect Tracking System
**License:** MIT · **Copyright:** 2026 Abhay Shinde


---

## 0. How to use this document (read first)

### 0.1 Instructions to the implementing agent

1. Treat this document as the single source of truth. If it is silent, choose the simplest option consistent with Section 2, and record the choice in `DECISIONS.md`.
2. Build in the order given in Section 12. Do not start a milestone until the previous milestone's acceptance tests (Section 13) pass.
3. Do not add features listed in Section 1.3 (Non-goals).
4. Every requirement has an ID. Reference IDs in commit messages and test names (e.g. `test_FR_ALR_02_cooldown`).
5. Where a requirement is marked **[DECISION]**, it is a deliberate departure from the prototype or an open choice; implement as written, but make it easy to change (config flag or single function).
6. Never fake AI output. If a model fails to load, the affected feature must fail loudly (Section 6.7), not substitute mock data.

### 0.2 Conventions

- **MUST / MUST NOT**: mandatory. **SHOULD**: expected unless there is a documented reason. **MAY**: optional.
- Priority tags: **P0** = needed for the core loop (enroll → detect → match → alert → timeline). **P1** = needed for a complete product. **P2** = nice to have.
- All timestamps are timezone-aware UTC, serialized as ISO-8601 with `Z` suffix.
- All IDs are integers unless stated.
- "Gallery" = the set of enrolled face embeddings of *active* persons.

---

## 1. Product overview

### 1.1 Purpose

TraceAI is a self-hosted forensic workstation. It ingests camera feeds and recorded video, detects people, matches faces against enrolled identities, and records where and when enrolled people were seen. Watchlisted matches raise alerts.

### 1.2 Users

| User | Goals |
|---|---|
| Operator / investigator | Enroll people, run cameras, watch live detections, acknowledge alerts, reconstruct movement |
| Analyst | Search by face photo, review per-camera activity and detection history |
| System operator | Start/stop the server, manage sources and stored files |

### 1.3 Scope

**In scope (v2.0):**
- Person enrollment with one face photo and a watchlist category
- Camera registration (webcam index, RTSP URL, or video file) and start/stop control
- Live pipeline: person detection → tracking → face embedding → identity match → snapshot → detection log → timeline → watchlist alert
- Offline video upload processed by the **same pipeline code** as live
- Browser dashboard (8 pages) and a WebSocket channel for previews and alerts
- Optional single shared-token API protection (P1)

**Non-goals (MUST NOT be built in v2.0):**
- Multi-user accounts, roles, OAuth
- GPU/TensorRT selection, multiple templates per person, zone/geofence rules
- PDF/CSV export, Docker packaging, Redis/Celery/FAISS, horizontal scaling
- Map rendering of latitude/longitude (fields are stored only)
- Anything not listed in Section 1.3 "In scope"

---

## 2. Technology decisions (fixed)

| Area | Decision |
|---|---|
| Language | Python 3.10+ (target 3.12) |
| Web framework | FastAPI + Uvicorn, single process |
| DB | SQLite via SQLAlchemy 2.x async + aiosqlite; schema created by `create_all` at startup (no Alembic in v2.0) |
| Person detector | Ultralytics YOLOv8n, COCO class 0 only |
| Tracker | Own IoU tracker (Section 6.3). Do **not** call it ByteTrack |
| Face engine | InsightFace `buffalo_l` on CPU (`CPUExecutionProvider`). DeepFace fallback is **removed** (single engine, fewer failure modes) **[DECISION]** |
| Video I/O | OpenCV |
| Logging | Loguru: stderr INFO, file DEBUG at `data/logs/traceai.log`, rotate 10 MB, keep 7 days |
| Frontend | Vanilla HTML/CSS/JS, no build step, served by the same server |
| Config | `pydantic-settings`, env vars and `.env` |

**Dependency rule:** `requirements.txt` MUST list only packages required by the application (`aiosqlite`, `python-multipart`, and `onnxruntime` are indirect runtime drivers loaded by SQLAlchemy, FastAPI, and InsightFace), plus a clearly separated `# Dev / testing dependencies` section. Pin `numpy` to a version compatible with the chosen InsightFace/onnxruntime wheels.

### 2.1 Default network binding

Host `127.0.0.1`, port `8000`, overridable by `--host/--port` or `TRACEAI_HOST/TRACEAI_PORT`. Optional `--reload` / `TRACEAI_RELOAD=true`.

---

## 3. Configuration (all values MUST be enforced where stated)

| Name | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `backend/data` | Root directory for runtime data (resolved relative to `backend/`) |
| `CONFIDENCE_THRESHOLD` | 0.50 | Min YOLO person confidence |
| `FACE_SIMILARITY_THRESHOLD` | 0.60 | Min cosine similarity to accept an identity match |
| `CRITICAL_SIMILARITY` | 0.75 | Min similarity for a `suspect` match to raise a `critical` alert |
| `FRAME_SKIP` | 3 | Process every Nth frame |
| `MAX_STREAMS` | 16 | Max concurrently running streams. **Enforced**: start returns 409 when reached |
| `DETECTION_MIN_INTERVAL_SECONDS` | 1.0 | Min event-time seconds between saved detections per track |
| `ALERT_COOLDOWN_SECONDS` | 60 | Min gap between alerts for the same (person, camera) |
| `TIMELINE_GAP_SECONDS` | 30 | Gap that closes a timeline interval |
| `TRACK_IOU_THRESHOLD` | 0.30 | Tracker association threshold |
| `TRACK_MAX_AGE` | 30 | Processed updates before a lost track is dropped |
| `TRACK_MIN_HITS` | 3 | Hits before a track is emitted |
| `TRACK_EMBED_EVERY_UNMATCHED` | 3 | Re-embed cadence (processed frames) while a track is unmatched |
| `TRACK_EMBED_EVERY_MATCHED` | 10 | Re-embed cadence (processed frames) once a track is matched |
| `GALLERY_REFRESH_SECONDS` | 30 | Max age of gallery cache in live mode |
| `SNAPSHOT_RETENTION_DAYS` | 0 | 0 = keep forever; >0 enables a daily cleanup of old snapshots (P2) |
| `MAX_UPLOAD_MB` | 2048 | Max uploaded video size in MB |
| `MAX_IMAGE_MB` | 10 | Max uploaded image size in MB |
| `UPLOAD_ALERTS` | true | Create alert rows (without WS broadcast) for uploaded videos |
| `API_TOKEN` | empty | If set, all `/api/v1/*`, `/ws`, and `/data/*` require it (`FR-SEC-01`) |
| `CORS_ORIGINS` | empty (same-origin only) | Comma-separated list. No wildcard with credentials |
| `DEBUG` | false | |

Removed from prototype: `REID_THRESHOLD`, `SECRET_KEY`, token expiry/algorithm settings (unused).

---

## 4. Repository layout (suggested; deviations allowed if documented)

```
backend/
  run.py                      # creates data dirs, starts uvicorn
  app/
    main.py                   # app factory, lifespan, static mounts
    config.py
    db.py                     # engine, session
    models.py                 # ORM
    schemas.py                # Pydantic
    api/{persons,cameras,analytics,upload,ws}.py
    services/
      detector.py             # YOLO wrapper
      tracker.py
      face_engine.py          # InsightFace wrapper
      gallery.py              # embedding gallery cache + match
      pipeline.py             # shared frame→detections logic (live + upload)
      stream_manager.py
      stream_processor.py
      video_job.py
      ws_manager.py
frontend/
  index.html  src/api.js  src/app.js  (+ css)
data/ (created at runtime) db/ uploads/ embeddings/ snapshots/ models/ logs/
tests/
DECISIONS.md
README.md
```

**FR-ARCH-01 (P0).** Live and upload processing MUST share one `pipeline.process_frame(...)` function so behavior cannot diverge. Differences (timestamp source, snapshot/alert policy) are passed as parameters.

---

## 5. Data model

All tables have integer PK `id`. Foreign keys are enforced (`PRAGMA foreign_keys=ON` on every connection).

### 5.1 `persons`
| Column | Type | Notes |
|---|---|---|
| name | str(200) | required, non-empty after trim |
| alias | str(200) | optional |
| age | int | optional, validated 0–120 |
| description | text | optional |
| watchlist_status | enum | `none` (default), `missing`, `suspect`, `person_of_interest` |
| embedding_path | str(500) | optional, `data/embeddings/person_{id}.npy` |
| face_image_path | str(500) | optional |
| is_active | bool | default true |
| created_at / updated_at | datetime | |

### 5.2 `cameras`
| Column | Type | Notes |
|---|---|---|
| name | str(200) | required |
| location | str(300) | optional |
| stream_url | str(500) | optional; required to start |
| latitude, longitude | float | optional, stored only; validated −90..90 / −180..180 |
| zone | str(100) | optional free text |
| status | enum | `active`, `inactive` (default), `error` |
| fps | float | default 25; metadata only |
| resolution | str(20) | default `1920x1080`; metadata only |
| is_virtual | bool | true for cameras created by video upload **[DECISION]** |
| created_at | datetime | |

### 5.3 `detections`
`person_id` (FK, nullable, `ON DELETE SET NULL`), `camera_id` (FK, required, `ON DELETE CASCADE`), `track_id`, `timestamp`, `bbox_x1..y2` (float, source-frame pixels), `detector_confidence` (float), `match_similarity` (float, 0 if unmatched), `snapshot_path` (filename only relative to `data/snapshots/`), `is_watchlist_hit` (bool).
Indexes: `timestamp`; `(person_id, camera_id)`.

**[DECISION]** Do **not** store the per-detection embedding vector in the DB (prototype did; it bloats SQLite). Columns are renamed from `face_confidence`/`reid_confidence` because the old names were misleading (see Appendix A).

### 5.4 `timeline_events`
`person_id` (FK, `CASCADE`), `camera_id` (FK, `CASCADE`), `entered_at`, `exited_at` (nullable), `duration_seconds` (nullable), `mean_similarity` (float), `snapshot_path`.
Indexes: `person_id`; `entered_at`.

### 5.5 `alerts`
`person_id` (FK nullable, `SET NULL`), `camera_id` (FK nullable, `SET NULL`), `severity` enum (`low|medium|high|critical`, default `medium`), `title`, `message`, `snapshot_path`, `is_acknowledged` (default false), `acknowledged_at`, `triggered_at`.
Indexes: `triggered_at`; `severity`.

### 5.6 `heatmap_cells`
`camera_id` (FK, `CASCADE`), `grid_x` (0..19), `grid_y` (0..9), `date_bucket` (`YYYY-MM-DD`, UTC), `count`. Unique on `(camera_id, grid_x, grid_y, date_bucket)`. (Hour bucket dropped: it was never correctly maintained.)

### 5.7 `video_jobs` **[DECISION: persisted; prototype kept jobs in memory]**
`job_id` (str, 10 hex, unique), `camera_id` (FK, `CASCADE`), `status` (`queued|processing|completed|failed`), `total_frames`, `processed_frames`, `detection_count`, `progress_percent`, `error`, `recorded_at` (`UTCDateTime`, NOT NULL), `original_name` (str(255), nullable, display-only), `started_at`, `completed_at`. On startup, any job left in `queued|processing` MUST be set to `failed` with error `"server restarted"`.

Dropped tables: `system_logs` (unused).

### 5.8 Files
| Path | Content |
|---|---|
| `data/db/traceai.db` | SQLite |
| `data/embeddings/person_{id}.npy` | float32[512], L2-normalized |
| `data/uploads/person_{id}_face{ext}` | reference face |
| `data/uploads/upload_{job_id}{ext}` | uploaded video |
| `data/snapshots/cam{camera_id}_{8hex}.jpg` | detection crop |
| `data/models/` | downloaded `yolov8n.pt` and `insightface/models/buffalo_l/` weights |

---

## 6. Processing requirements

### 6.1 Image color convention (P0)

**FR-IMG-01.** All frames are decoded by OpenCV as **BGR** and MUST stay BGR for: face embedding, snapshot writing, and cropping. Convert to RGB **only** at the moment of passing to a component that documents RGB input (check Ultralytics: it accepts BGR numpy arrays natively, so no conversion is needed). The prototype mixed conventions and produced swapped-channel snapshots and degraded embeddings.
**FR-IMG-02.** Encoding JPEGs (snapshots, previews) uses `cv2.imwrite/imencode` on BGR directly, with no extra conversion.
**Test:** a synthetic pure-red BGR image written as a snapshot MUST read back as red.

### 6.2 Detection

**FR-DET-01 (P0).** Run YOLOv8n with `conf=CONFIDENCE_THRESHOLD`, `classes=[0]`, `verbose=False`. Return boxes `(x1,y1,x2,y2,conf)` in source-frame pixels.
**FR-DET-02 (P0).** If detector inference throws on a frame, log and return no boxes for that frame.
**FR-DET-03 (P0).** If the model cannot be loaded at startup, the app MUST start but `/api/health` MUST report `detector: "unavailable"` and starting any stream MUST fail with HTTP 503. A mock detector MUST NOT exist in production code paths. (A fake detector MAY exist under `tests/` only.)

### 6.3 Tracking

**FR-TRK-01 (P0).** One tracker instance per *stream run* (live start or video job). Stopping and restarting a camera MUST create a fresh tracker with ids restarting at 1. **[DECISION]** (prototype kept a process-global tracker per camera.)
**FR-TRK-02 (P0).** Algorithm: constant-velocity prediction; greedy association by descending IoU with threshold `TRACK_IOU_THRESHOLD`; unmatched detections spawn tracks; tracks unmatched for more than `TRACK_MAX_AGE` updates are dropped; a track is emitted only after `TRACK_MIN_HITS` hits.
**FR-TRK-03 (P1).** Tracks SHOULD cache a successful identity so a track that has already been matched is not re-embedded on every frame (embed every Nth processed frame or until matched; configurable, default every 3rd processed frame while unmatched, every 10th once matched).

### 6.4 Face embedding

**FR-FACE-01 (P0).** Load InsightFace `buffalo_l`, `CPUExecutionProvider`, `ctx_id=-1`, `det_size=(640,640)`.
**FR-FACE-02 (P0).** For an image, detect faces; if several, keep the highest detection score; return an L2-normalized float32 vector of length 512, or `None`.
**FR-FACE-03 (P0).** Crops with any side < 50 px MUST be upscaled (bicubic) so the shorter side is ≥ 112 px before detection.
**FR-FACE-04 (P0).** Embedding errors are logged and treated as "no face".
**FR-FACE-05 (P1).** For live tracks, to improve face recall the person crop MAY be restricted to the upper 60% of the box before embedding. Make this a single constant.

### 6.5 Gallery and matching

**FR-GAL-01 (P0).** The gallery is built from the **database**: all persons with `is_active=true` and an existing `embedding_path` file. It MUST NOT glob the embeddings directory. This guarantees soft-deleted people are never matched.
**FR-GAL-02 (P0).** The gallery is cached in memory as a single matrix `[N,512]`; matching is one matrix-vector product (cosine = dot, since vectors are normalized).
**FR-GAL-03 (P0).** Gallery cache is invalidated immediately on person create-with-face, enroll-face, update of watchlist status, and soft delete. Live processors additionally refresh when older than `GALLERY_REFRESH_SECONDS`. Video jobs load the gallery once at start.
**FR-GAL-04 (P0).** A match is the highest-similarity member, accepted only if `similarity >= FACE_SIMILARITY_THRESHOLD`. Otherwise `person_id=null`, `match_similarity=0`.
**FR-GAL-05 (P0).** Corrupt or wrongly-shaped `.npy` files are logged and skipped.

### 6.6 Live pipeline (per running camera)

**FR-LIVE-01 (P0).** Open the source: digit-only `stream_url` → device index; otherwise pass to OpenCV as URL/path.
**FR-LIVE-02 (P0).** Frame reads and inference run off the event loop (executor).
**FR-LIVE-03 (P0).** Count every frame; run the pipeline only when `frame_index % FRAME_SKIP == 0`.
**FR-LIVE-04 (P0).** For file sources, on end-of-stream wait 2 s, seek to frame 0, continue (loop). For device/RTSP sources, on read failure retry with backoff (1 s, 2 s, 4 s, 8 s, 10 s); after 5 consecutive failures set camera status `error` and stop.
**FR-LIVE-05 (P0).** If the source cannot be opened: status `error`, stop, log.
**FR-LIVE-06 (P0).** For each confirmed track on a processed frame:
  1. crop (BGR) with box clamped to frame bounds; skip degenerate boxes (< 10 px side);
  2. embed and match (subject to FR-TRK-03);
  3. save a snapshot (failure → log, null path);
  4. insert a `detections` row, with `is_watchlist_hit = (matched person's status != none)`;
  5. update the timeline (Section 6.8) if matched;
  6. raise an alert if applicable (Section 6.9);
  7. update heatmap (Section 6.10).
**FR-LIVE-07 (P0).** Estimate processing FPS as `FRAME_SKIP / seconds since previous processed frame` (smoothed, e.g. EMA).
**FR-LIVE-08 (P0).** After each processed frame, broadcast a `frame` preview (Section 8.2).
**FR-LIVE-09 (P0).** Unidentified tracks are recorded too (null person), so analytics reflect total foot traffic.
**FR-LIVE-10 (P1).** To limit DB growth, a track SHOULD be written at most once per `DETECTION_MIN_INTERVAL_SECONDS` (config, default 1.0) per track id. Previews are still sent every processed frame.

### 6.7 Failure behavior

| Condition | Required behavior |
|---|---|
| Detector throws on a frame | Log, no boxes for that frame |
| Detector failed to load | Health `detector: unavailable`; stream start → 503 |
| Face engine failed to load | Health `face_engine: unavailable`; stream start still allowed, detections stored unmatched; enrollment with photo → 503 |
| Embedding throws | Log, treat as no face |
| Snapshot write fails | Log, store detection with null snapshot |
| Preview encode/broadcast fails | Log at debug, continue |
| Stream cannot open | Camera status `error`, processor stops |
| Video job throws | Job `failed`, `error` = exception text |
| Enroll finds no face | HTTP 422, **no state change** (see FR-PER-04) |
| Missing resource | HTTP 404 (including unknown alert id) |
| Streams at `MAX_STREAMS` | HTTP 409 |

### 6.8 Timeline

**FR-TL-01 (P0).** Open an interval only for a matched track, keyed by `(person_id, camera_id)`.
**FR-TL-02 (P0).** While matches continue, advance the interval's last-seen and replace its snapshot path with the newest snapshot.
**FR-TL-03 (P0).** If `TIMELINE_GAP_SECONDS` pass without a match, close the interval: `exited_at = last_seen`, `duration_seconds = exited_at − entered_at`, `mean_similarity` = running mean of matched similarities (replaces the prototype's constant 0.85).
**FR-TL-04 (P0).** On stream stop or server shutdown, close all open intervals for that stream.
**FR-TL-05 (P0).** A server crash may leave an interval open; on startup, intervals with `exited_at IS NULL` MUST be closed with `exited_at = entered_at` and duration 0 **[DECISION]**.
**FR-TL-06 (P1).** Video jobs MUST also write timeline events, using video-derived timestamps (Section 6.11) **[DECISION]**.

### 6.9 Alerts

**FR-ALR-01 (P0).** When a matched person's status is not `none`, create an alert: severity `high` for `missing`/`suspect`/`person_of_interest`; **`critical`** if the person is `suspect` **and** `match_similarity >= 0.75` **[DECISION: gives severities meaning; make the 0.75 a config value `CRITICAL_SIMILARITY`]**.
**FR-ALR-02 (P0).** Title: `Watchlist Match: {name}`. Message: `{STATUS_UPPERCASE} — {name} detected at {camera name} ({zone})`. Snapshot path copied from the detection.
**FR-ALR-03 (P0).** **Cooldown:** do not create a new alert for the same `(person_id, camera_id)` within `ALERT_COOLDOWN_SECONDS` of the previous one. Detections are still recorded and flagged as hits.
**FR-ALR-04 (P0).** Broadcast the alert over WebSocket after the DB commit succeeds.
**FR-ALR-05 (P0).** Acknowledge sets `is_acknowledged=true` and `acknowledged_at`; idempotent (acknowledging twice returns success and keeps the first timestamp). Unknown id → HTTP 404.
**FR-ALR-06 (P1).** Video jobs MUST NOT broadcast alerts (the footage is historical) but MUST create alert rows flagged with severity as above and `triggered_at` equal to the video-derived timestamp, subject to the same cooldown **[DECISION]**. If this proves noisy, setting `UPLOAD_ALERTS=false` (default `true`) disables it.

### 6.10 Heatmap

**FR-HM-01 (P1).** For each recorded detection, compute the bbox center, map it to the 20×10 grid by `grid_x = floor(cx / frame_w * 20)`, `grid_y = floor(cy / frame_h * 10)` (clamped), and increment the cell for the event timestamp's UTC date. Batch increments per processed frame (one upsert per distinct cell).
**FR-HM-02 (P1).** The manual `POST /cameras/{id}/heatmap/update` endpoint is **removed**; heatmap is system-generated only.

### 6.11 Video upload pipeline

**FR-UP-01 (P0).** Accept a video, stream it to disk in 1 MB chunks; reject non-video content types and files over `MAX_UPLOAD_MB` (default 2048) with 413/415.
**FR-UP-02 (P0).** Create a virtual camera (`is_virtual=true`, status `inactive`) from form fields (`camera_name` default "Uploaded Video", `location` default "Unknown", `zone` default "General") with `stream_url` = saved path. Create a `video_jobs` row. Return `{job_id, camera_id}`.
**FR-UP-03 (P0).** Process in a background task using the shared pipeline (FR-ARCH-01): same detector, tracker (fresh instance), embedder, matcher, snapshots, timeline, heatmap.
**FR-UP-04 (P0).** Timestamps: optional form field `recorded_at` (ISO). Default = upload time. Frame timestamp = `recorded_at + frame_index / video_fps` (use 25 if fps ≤ 0) **[DECISION: prototype estimated backward from "now"]**.
**FR-UP-05 (P0).** Update the job row at least every 25 processed frames. A video job MUST NOT block live streams (run in executor).
**FR-UP-06 (P1).** `GET /upload/jobs` returns each job **including `job_id`**.

### 6.12 Preview frames
**FR-PRV-01 (P0).** Preview is a 640×360 JPEG, quality 60, with tracked boxes drawn (scale boxes to the thumbnail; green for matched, amber for watchlisted, grey for unknown), label = printable ASCII name or `#track_id` (non-ASCII names fall back to `#track_id`).

---

## 7. REST API

Base path `/api/v1`. OpenAPI at `/api/docs`. Errors use FastAPI's `{"detail": ...}` shape. List endpoints return JSON arrays unless noted.

### 7.1 System
| Method | Path | Behavior |
|---|---|---|
| GET | `/api/health` | `{status, version, timestamp, db: ok\|error, detector: ok\|unavailable, face_engine: ok\|unavailable, streams_running}`. `status` = `ok` only if all are ok, else `degraded`. Always HTTP 200 |

### 7.2 Persons — `/persons`
| Method | Path | Behavior |
|---|---|---|
| GET | `/` | Active persons. Query: `watchlist`, `search` (name/alias, case-insensitive contains), `limit` (50, max 200), `offset`. Newest first |
| POST | `/` | Multipart: `name` (req), `alias`, `age`, `description`, `watchlist_status`, `face_photo` (optional). 201 |
| GET | `/{id}` | Person or 404. **Inactive persons return 404** **[DECISION]** |
| PUT | `/{id}` | Partial JSON update; stamps `updated_at`; invalidates gallery |
| DELETE | `/{id}` | Soft delete: `is_active=false`, **delete the `.npy` embedding file**, invalidate gallery, 204. Face image file MAY be kept |
| POST | `/{id}/enroll-face` | Replace face. See FR-PER-04 |
| GET | `/{id}/face-image` | Stored image or 404 (media type from file extension) |
| GET | `/{id}/timeline` | `{person, events[], total_cameras, total_duration_seconds, first_seen, last_seen}`; events ascending by `entered_at` (capped at latest 500; aggregates cover all events in window). Optional `days` filter |
| POST | `/search/by-image` | See FR-SRCH |

### 7.3 Cameras — `/cameras`
| Method | Path | Behavior |
|---|---|---|
| GET | `/` | All non-virtual cameras by default; `?include_virtual=true` includes upload cameras. Ascending id |
| POST | `/` | JSON create (name req.). 201, status `inactive` |
| GET | `/{id}` | Detail or 404 |
| PUT | `/{id}` | Partial update of name, location, stream_url, zone, **latitude, longitude, fps, resolution** (prototype omitted these). `status` is **not** client-writable **[DECISION]** |
| DELETE | `/{id}` | Stop stream if running; cascade-delete detections, timeline events, heatmap cells, jobs; 204 |
| POST | `/{id}/start` | 400 if no `stream_url`; 404; 409 if already running or at `MAX_STREAMS`; 502 if source cannot be opened; 503 if detector unavailable. Sets `active` |
| POST | `/{id}/stop` | Idempotent. Sets `inactive` |
| GET | `/{id}/stats` | `{camera_id, running, fps, frame_count}` (zeros when not running) |
| GET | `/{id}/detections` | `hours` (24, max 168), `limit` (100, max 500), newest first |
| GET | `/{id}/heatmap` | Optional `date`; list of `{grid_x, grid_y, count}` |

### 7.4 Analytics — `/analytics`
| Method | Path | Behavior |
|---|---|---|
| GET | `/dashboard` | Fields in FR-AN-01. Optional `tz_offset_minutes` (`-840..840`, default `0`) |
| GET | `/detections/timeline` | `hours` (24, max 168), `granularity` = `hour`\|`day`, optional `tz_offset_minutes` (`-840..840`, default `0` for `day`); **zero-filled** buckets, ascending |
| GET | `/watchlist/activity` | `days` (7, max 30); one row per active watchlisted person: `person_id, name, status, detection_count, last_seen, last_camera` (`detection_count` limited to `days`; `last_seen`/`last_camera` are most recent detection ever, null if none); sorted by count desc |
| GET | `/alerts/recent` | `limit` (20, max 100), `severity`, `unacknowledged_only`; includes `person_name`, `camera_name` (use SQL joins) |
| POST | `/alerts/{id}/acknowledge` | FR-ALR-05 |
| GET | `/cameras/activity-summary` | `hours` (24, max 168); per camera: detections, watchlist hits, status, zone, location; sorted by detections desc |

**FR-AN-01 dashboard fields:** `total_persons`, `watchlisted_persons`, `missing_persons`, `suspects`, `persons_of_interest` (**new**, replaces the missing counter the prototype lacked), `active_cameras`, `total_cameras`, `alerts_today`, `unacknowledged_alerts`, `detections_today`, `detections_last_hour`. "Today" = since local midnight for `tz_offset_minutes` (default `0` = UTC midnight). Counts of persons are for active persons only; camera counts exclude virtual cameras, while alert and detection counts include all cameras.

### 7.5 Upload — `/upload`
| Method | Path | Behavior |
|---|---|---|
| POST | `/video` | FR-UP-01/02 (`202 Accepted`; optional `recorded_at` must include a timezone offset or 422) |
| GET | `/jobs/{job_id}` | Job record or 404 |
| GET | `/jobs` | `{jobs: [...]}` including `job_id`, newest first, limit 50 |

### 7.6 Search (FR-SRCH)
**FR-SRCH-01 (P0).** Embed the probe; if undecodable or no face → 422.
**FR-SRCH-02 (P0).** Score against the gallery; sort descending; return `top_k` (default 5, max 20).
**FR-SRCH-03 (P0).** Each result: `person_id, name, watchlist_status, similarity (4 dp), is_match (similarity >= FACE_SIMILARITY_THRESHOLD), last_camera_name, last_seen, face_image_path, last_snapshot_path` **[DECISION: add `is_match` so the UI can distinguish real matches from nearest neighbors; results are still not filtered]**.
**FR-SRCH-04 (P0).** Empty gallery → `[]`.

### 7.7 Person registry rules
**FR-PER-01 (P0).** `name` required, trimmed, non-empty. Invalid `watchlist_status` → 422.
**FR-PER-02 (P0).** Create with photo: store the image, extract one embedding, save the `.npy`, set both paths. If no face is found, create the person **without** an embedding and return the person plus header/field `warning: "no_face_detected"` **[DECISION]**; do not store the image path in that case.
**FR-PER-03 (P0).** If the face engine is unavailable and a photo is supplied → 503 and no person is created.
**FR-PER-04 (P0).** Enroll-face: validate decode and face **before** writing any file or DB state. No face → 422 with no side effects. Success overwrites the image and `.npy`, then invalidates the gallery.
**FR-PER-05 (P0).** Uploaded images MUST be validated: decodable by OpenCV, ≤ 10 MB, otherwise 422/413. File extension is derived from the decoded format, never trusted from the filename.

---

## 8. WebSocket (`/ws`)

### 8.1 Session
**FR-WS-01 (P0).** On accept (after optional `Origin` check against `Host`/`CORS_ORIGINS`, closing disallowed origins with `4403` before accept; missing `Origin` allowed) send `{"type":"connected","timestamp":...}`.
**FR-WS-02 (P0).** Client sends `{"type":"ping","timestamp":...}` every 20 s; server replies `{"type":"pong","timestamp":...}`. Messages over 4096 bytes close with `1009`; any other client message is ignored. **Never** build JSON by string interpolation; always use Pydantic `model_dump_json` / `json.dumps` **[fixes injection issue]**.
**FR-WS-03 (P0).** Broadcast drops any connection whose send fails.
**FR-WS-04 (P0).** Server broadcasts must not block the pipeline: send with a per-connection timeout (1 s) and drop slow clients.

### 8.2 Server → client messages (exactly these two types)
```json
{"type":"frame","camera_id":1,"fps":8.2,"detections":2,"frame_b64":"<base64 JPEG>"}
```
```json
{"type":"alert","data":{"alert_id":12,"person_id":3,"person_name":"Example","camera_id":1,"severity":"high","message":"MISSING — Example detected at Camera 1 (Entry)","snapshot_path":"cam1_ab12cd34.jpg"}}
```
The prototype's client handled `detection` and `stats` types that the server never sent; v2 drops them.

---

## 9. Security

**FR-SEC-01 (P1).** If `API_TOKEN` is set, all `/api/v1/*` requests require `Authorization: Bearer <token>`; `/ws` requires `?token=<token>`; `/data/*` requires the same (header or `?token=`). Missing/invalid → 401 (WS close code 4401). `/api/health` stays open, and tokens are redacted from logs.
**FR-SEC-02 (P0).** CORS: no wildcard together with credentials. Default same-origin only.
**FR-SEC-03 (P0).** Uploaded filenames are never used in paths; generate server-side names.
**FR-SEC-04 (P0).** Serve `/data/snapshots` and `/data/uploads` as static mounts, but `data/uploads` MUST NOT be browsable as a directory listing and SHOULD only expose face images and videos via explicit filenames.
**FR-SEC-05.** The README MUST state plainly: no per-user accounts, face data is stored unencrypted on disk, deploy on a trusted network only.
**FR-SEC-06 (P1).** Log (INFO) who/what: alert acknowledgement and person delete log the client IP.

---

## 10. Frontend

Single-page app, vanilla JS, no build step, served at `/`; unknown non-API paths return `index.html`. Light "operations console" theme (warm off-white `#f7f4ef`, deep navy `#0d212c`, amber `#f5b544` accent; self-hosted `Manrope`, `JetBrains Mono`, and `Inter` `.woff2` fonts in `frontend/assets/fonts/` with system fallbacks).

**FR-UI-01 (P0).** API base is **relative** (`/api/v1`); WebSocket URL derived from `location` (`ws(s)://host/ws`). Optional override via `window.TRACEAI_API_ORIGIN` for file:// use. This removes the prototype's hardcoded `localhost:8000`.
**FR-UI-02 (P0).** Pages:

| Page | Content |
|---|---|
| Dashboard | 6 stat cards (tracked profiles, watchlisted, missing, suspects, cameras active/total, detections today), 24 h chart, camera previews, recent alerts, watchlist activity |
| Live Cameras | Add/start/stop/delete (confirm modal stating that **all detections, timeline events and heatmap data of that camera are deleted**), live preview, stats, latest 12 detections, 20×10 heatmap |
| Persons | Search + watchlist filter, register, profile (face image with monogram fallback, description, badge, last 5 timeline events), edit, enroll/replace face. **Add a Delete action with confirm modal** **[DECISION: prototype had an API route with no UI]** |
| Search | Upload probe, top-k of 3/5/10, results show similarity and a "Match / Weak" badge from `is_match` |
| Timeline | Select person; show cameras visited, first/last seen, total duration, events |
| Alerts | List, acknowledge, snapshot thumbnail, severity styling, filter "unacknowledged only" |
| Upload | Form (file, camera name, location, zone, optional recording start), job list that survives page refresh, poll every 2 s |
| Analytics | Detection timeline chart, camera activity table, watchlist ranking |

**FR-UI-03 (P0).** Chrome: sidebar with active-camera and unacknowledged-alert counts; header with page title, 1 s clock, alert bell, static "Operator" chip (not "Admin"; there are no roles); footer WebSocket state (connecting/connected/disconnected/error). Toasts ~4.5 s.
**FR-UI-04 (P0).** Reconnect WebSocket 3 s after close. Full data refresh every 60 s and ~1.5 s after an alert.
**FR-UI-05 (P0).** Every list has an empty state. On API failure keep previous data and show an error toast.
**FR-UI-06 (P1).** Required-field validation before submit: person name, camera name, search file, enrollment file, upload file.
**FR-UI-07 (P1).** If `API_TOKEN` is enabled, the UI prompts once for the token and stores it in `localStorage`.
**FR-UI-08 (P1).** Person list filtering by name is server-side (use `search` param), not client-side on the first 200 rows.
**FR-UI-09 (P1).** Layout works at ≥ 1024 px width. Mobile is not required.

---

## 11. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | `FRAME_SKIP` sampling keeps CPU inference tractable. The README may state ~8–15 FPS as a **target on a capable CPU**, not a guarantee |
| NFR-02 | YOLO, InsightFace, video reads and image writes run in an executor; one camera must not block the event loop |
| NFR-03 | Previews: 640×360, JPEG q60. Skip preview encoding when no WebSocket clients are connected **[DECISION]** |
| NFR-04 | Caps: persons 200/page, detections 500/query, 168 h window |
| NFR-05 | Graceful shutdown: stop all streams, close open timeline intervals, close DB |
| NFR-06 | Startup: create `data/{db,uploads,embeddings,snapshots,models,logs}`, create tables, enable SQLite foreign keys and WAL mode, load models, mark stale jobs failed, close stale timelines, reset camera `status=active` rows to `inactive` (no streams survive a restart) |
| NFR-07 | Request logging: method, path, status, ms. Skip `/static`, `/data`, and `/ws` frame traffic |
| NFR-08 | Retention: none by default. Document growth of the DB, snapshots, uploads. Optional `SNAPSHOT_RETENTION_DAYS` (P2) |
| NFR-09 | Run: `python backend/run.py` after `setup` script. Provide **both** `setup.sh` (POSIX) and `setup.ps1` (Windows); the prototype's script mixed `py -3.12` with a Windows activate path |
| NFR-10 | Test suite (pytest) with a stubbed detector/face engine so tests run without model downloads (Section 13) |
| NFR-11 | Code quality: type hints on public functions, `ruff` clean, no unused dependencies |

---

## 12. Build order (milestones)

| # | Milestone | Contents | Gate |
|---|---|---|---|
| M0 | Skeleton | Layout, config, DB models, `run.py`, health endpoint, data dirs, static serving, setup scripts | T-01..T-03 |
| M1 | Registry | Persons CRUD, face validation, embeddings, gallery (DB-backed), image search | T-04..T-10 |
| M2 | Cameras | Camera CRUD, start/stop skeleton, stream manager with `MAX_STREAMS` | T-11..T-13 |
| M3 | Core pipeline | Detector, tracker, shared `pipeline.process_frame`, live processor, detections, snapshots, preview + WS manager | T-14..T-20 |
| M4 | Intelligence | Timeline, alerts (cooldown, severities), heatmap, analytics endpoints | T-21..T-28 |
| M5 | Upload | Video jobs (persisted), shared pipeline, job APIs | T-29..T-32 |
| M6 | Frontend | All 8 pages, WS client, empty states, token prompt | T-33..T-36 |
| M7 | Hardening | Security items, startup recovery, README, DECISIONS.md | T-37..T-40 |

---

## 13. Acceptance tests

Automated tests use a **stub detector** (returns scripted boxes) and a **stub face engine** (maps test images to fixed vectors) so no model downloads are needed. A small number of marked `@pytest.mark.models` tests MAY use real models.

| ID | Test |
|---|---|
| T-01 | App starts on an empty dir; data dirs and tables exist; `/api/health` 200; `/api/docs` 200; `/` serves HTML |
| T-02 | Health reports `detector: unavailable` when the model loader is forced to fail; app still starts |
| T-03 | Foreign keys are ON (inserting a detection with a bad camera id fails) |
| T-04 | Create person with name only → 201; blank name → 422 |
| T-05 | Create with face photo → `.npy` (512 floats, unit norm) and image saved; paths in DB |
| T-06 | Create with a no-face photo → person created, `warning: no_face_detected`, no image/embedding stored |
| T-07 | Enroll-face with no-face image → 422 and no file or DB change (FR-PER-04) |
| T-08 | Soft delete → person absent from list, GET returns 404, `.npy` removed, **not matched** afterwards (FR-GAL-01) |
| T-09 | Search by image returns results sorted by similarity, with `is_match` consistent with the threshold; empty gallery → `[]` |
| T-10 | Non-image upload → 422; oversize image → 413 |
| T-11 | Camera create → inactive; `status` in PUT body is ignored |
| T-12 | Start with empty URL → 400; start twice → 409; start beyond `MAX_STREAMS` → 409 |
| T-13 | Delete camera that has detections/timeline/heatmap rows → 204 and children gone |
| T-14 | Red BGR image saved as snapshot reads back red (FR-IMG-01) |
| T-15 | Tracker: emits a track only after `TRACK_MIN_HITS`; drops after `TRACK_MAX_AGE`; ids restart at 1 on a new run |
| T-16 | Stub detector with 2 boxes over 6 processed frames → detections stored for confirmed tracks only |
| T-17 | Enrolled stub face matches at ≥ threshold → `person_id` set, `match_similarity` > 0; unknown face → null, 0 |
| T-18 | Unopenable source → camera status `error` |
| T-19 | File source loops at end-of-stream |
| T-20 | WS client receives `connected`, then `frame` messages with the specified fields; ping returns pong; a malicious text payload does not break JSON |
| T-21 | Timeline interval opens on first match, extends on subsequent matches, closes after `TIMELINE_GAP_SECONDS` (use injected clock), duration correct |
| T-22 | Stopping a stream closes open intervals |
| T-23 | Startup closes stale open intervals and resets stale `active` cameras |
| T-24 | Watchlisted match → alert `high`; suspect with similarity ≥ 0.75 → `critical`; person with status `none` → no alert |
| T-25 | 100 consecutive hits within the cooldown create exactly 1 alert; after the cooldown, a second |
| T-26 | Acknowledge twice → both 200, timestamp unchanged; unknown id → 404 |
| T-27 | Heatmap: a box centered in the top-left cell increments `(0,0)`; clamped at edges |
| T-28 | Analytics: dashboard counts match fixtures incl. `persons_of_interest`; detection timeline is zero-filled; virtual cameras excluded from camera counts |
| T-29 | Upload → 202/200 with `job_id`; job reaches `completed`; detections exist on the virtual camera, with snapshots and timeline events |
| T-30 | Video frame timestamps = `recorded_at + idx/fps` |
| T-31 | `GET /upload/jobs` includes `job_id`; jobs survive an app restart; stale `processing` job becomes `failed` |
| T-32 | Non-video upload → 415 |
| T-33 | Frontend loads with no console errors against an empty DB; each page shows its empty state |
| T-34 | Frontend uses relative API URLs and works when served on a non-default port |
| T-35 | Alert received over WS appears with toast and increments the bell/sidebar count |
| T-36 | Persons page can register, edit, enroll, and delete (with confirm) |
| T-37 | With `API_TOKEN` set: requests without a token → 401; with → 200; health open; WS without token rejected |
| T-38 | CORS preflight from a foreign origin is not allowed by default |
| T-39 | Clean install on a fresh machine using only the README steps reaches T-01 |
| T-40 | `pip check` passes and every runtime package in `requirements.txt` is imported somewhere in `backend/` (with indirect drivers `aiosqlite`, `python-multipart`, `onnxruntime` documented) |

**Definition of done:** all P0 and P1 tests pass; `DECISIONS.md` lists every choice made where this spec was silent; README documents setup, run, configuration, known limits and Section 9 / FR-SEC-05 warnings.

---

## 14. Known limits accepted in v2.0

- No per-user accounts or audit trail beyond logs (FR-SEC-06)
- CPU-only inference; accuracy on small/occluded faces is limited
- One embedding per person
- Person-box face crops depend on camera angle and resolution
- No data-retention automation beyond the optional snapshot cleanup
- Face data is unencrypted at rest
- Preview box labels fall back to `#track_id` for non-ASCII names (OpenCV `putText` limitation); DB and API retain real names
- No automatic DB migrations across schema changes (back up/remove `backend/data/db/traceai.db` before restarting)

---

## Appendix A — Prototype behaviors intentionally NOT carried over

These existed in v1.0.0. They are listed so the agent does **not** reproduce them if it consults the old code.

| Prototype behavior | v2 handling |
|---|---|
| Syntax error in WebSocket manager prevented startup | Section 8; T-20 |
| BGR/RGB mixed across detect, embed, snapshot; upload and live disagreed | FR-IMG-01/02, FR-ARCH-01 |
| `MAX_STREAMS` unenforced | Enforced, 409 |
| `REID_THRESHOLD`, auth settings, unused libraries | Removed; T-40 |
| Heatmap table never populated | FR-HM-01 |
| Alert on every frame | Cooldown FR-ALR-03 |
| Gallery read all `.npy` files, so soft-deleted people still matched | DB-backed gallery FR-GAL-01 |
| Search returned non-matches with no indication | `is_match` flag |
| Video jobs: no snapshots, timeline, hit flags, alerts; in-memory jobs; `job_id` missing in list | FR-UP-*, FR-TL-06, FR-ALR-06 |
| Camera delete failed on foreign keys while UI claimed data was preserved | Cascade + honest confirm text |
| Frontend hardcoded `localhost:8000` | Relative URLs |
| Acknowledge unknown alert returned 200 with error body | 404 |
| WebSocket echo built JSON by string interpolation | `json.dumps` only |
| `face_confidence` held detector confidence; `reid_confidence` held face similarity | Renamed `detector_confidence`, `match_similarity` |
| Embedding vector stored on every detection row | Not stored |
| Constant timeline confidence 0.85 | Running mean similarity |
| Mock detector box generator used when YOLO failed | Removed; fail loudly (FR-DET-03) |
| Tracker named ByteTrack; process-global per camera | Honest naming; per-run instance |
| Client handled `detection`/`stats` messages never sent | Dropped |
| "Admin" chip with no auth | "Operator" |
| Person-of-interest had no dashboard counter | `persons_of_interest` |
| `PUT /cameras` could not edit lat/lon/fps/resolution; status client-writable | Editable fields extended; status server-controlled |
| Mixed Windows/POSIX setup script | `setup.sh` + `setup.ps1` |
