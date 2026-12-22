# TraceAI

TraceAI is a local person-detection, face-recognition, watchlist-alerting, and analytics web application built with **FastAPI**, **OpenCV**, **Ultralytics YOLOv8n**, **InsightFace (`buffalo_l`)**, **SQLite**, and a zero-build vanilla JavaScript frontend.

> **Security Warning (Read First — FR-SEC-05)**
> - **No per-user accounts:** TraceAI has no user login or roles. Everyone using the app acts as an `Operator`.
> - **Unencrypted face data on disk:** Reference photos, 512-d face embeddings (`.npy`), snapshots, uploaded videos, and the SQLite database are stored **unencrypted** inside `backend/data/`.
> - **Trusted networks only:** Deploy TraceAI only on localhost or a private, trusted network. If exposing it beyond localhost, set `API_TOKEN` in `.env` and place it behind HTTPS.

---

## Requirements

- **Python 3.10, 3.11, or 3.12** (the setup scripts accept any Python `>= 3.10`)
- About **1 GB free disk space** (for Python packages plus downloaded AI models)
- Internet access **once** on first startup (or first model test) so YOLOv8n and InsightFace can download their weights
- Optional: **Chromium via Playwright** only if you want to run the browser UI tests

---

## Quick Start — Windows (Command Prompt / `cmd.exe`)

Open **Command Prompt** in the project folder:

```bat
python -m venv venv
venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
python backend\run.py
```

*(Shortcut: you can also run `setup.ps1` from PowerShell.)*

## Quick Start — Linux / macOS

Open a terminal in the project folder:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
python backend/run.py
```

*(Shortcut: you can also run `chmod +x setup.sh && ./setup.sh`.)*

---

## Opening & Using TraceAI

Once the server prints `Uvicorn running on http://127.0.0.1:8000`, open:

- **Web App:** http://127.0.0.1:8000/
- **API Docs (Swagger):** http://127.0.0.1:8000/api/docs
- **Health Check:** http://127.0.0.1:8000/api/health

You can also override host, port, or auto-reload on the command line:

```bat
python backend\run.py --host 127.0.0.1 --port 8000 --reload
```

The 8 pages in the sidebar:
1. **Dashboard** — live summary cards, 24-hour detection chart, camera preview grid, recent alerts, and watchlist activity.
2. **Live Cameras** — add, edit, start, stop, and delete cameras (use `0` for your default webcam, an `rtsp://` URL, or a full video file path). Shows live previews, stats, latest 12 detections, and a 20×10 heatmap.
3. **Persons** — search, filter, register people (with optional face photo), edit profiles, replace face photos, view last 5 timeline events, and delete profiles.
4. **Search** — upload a probe face photo and rank matches (top 3, 5, or 10) with `Match` / `Weak` badges.
5. **Timeline** — pick a person to view cameras visited, total duration, first/last seen, and sighting intervals.
6. **Alerts** — filter alerts by severity or unacknowledged state and acknowledge them (idempotent).
7. **Upload** — upload recorded videos with optional recording start time, track progress, and view persisted jobs (polls every 2 seconds while open). Because videos are sampled using `FRAME_SKIP` (default `3`), a 300-frame video completes at 100% with **100 sampled (of 300 total)** frames processed.
8. **Analytics** — hourly or daily detection charts, camera activity summary, and watchlist ranking using your browser's timezone.

---

## First-Run Model Downloads

On first startup, TraceAI downloads two CPU models into `backend/data/models/`:

1. **YOLOv8n** (`backend/data/models/yolov8n.pt`, ~6 MB) — person detector.
2. **InsightFace `buffalo_l`** (`backend/data/models/insightface/`, ~300 MB) — face detection and embedding model.

If you are offline before these files exist, the server still starts cleanly, `/api/health` reports `detector: "unavailable"` and/or `face_engine: "unavailable"`, and stream/photo actions that need the missing model return HTTP `503`.

---

## Configuration (`.env` / Environment Variables)

Copy `.env.example` to `.env` in the project root (or set environment variables directly) to override defaults:

| Variable | Default | Meaning |
|---|---|---|
| `TRACEAI_HOST` | `127.0.0.1` | Host address to bind |
| `TRACEAI_PORT` | `8000` | Port to bind |
| `TRACEAI_RELOAD` | `false` | Auto-reload `backend/app` during development |
| `DATA_DIR` | `backend/data` | Root folder for DB, uploads, embeddings, snapshots, models, logs (relative paths resolve against `backend/`, e.g. `DATA_DIR=data` in `.env.example`) |
| `CONFIDENCE_THRESHOLD` | `0.50` | Minimum YOLO confidence to keep a person box |
| `FACE_SIMILARITY_THRESHOLD` | `0.60` | Minimum cosine similarity for a face match |
| `CRITICAL_SIMILARITY` | `0.75` | Similarity threshold for `suspect` matches to become `critical` alerts |
| `FRAME_SKIP` | `3` | Process every Nth frame (`3` = process 1 out of 3 frames) |
| `MAX_STREAMS` | `16` | Maximum simultaneous live camera streams |
| `DETECTION_MIN_INTERVAL_SECONDS` | `1.0` | Minimum event-time seconds between saved detections per track |
| `ALERT_COOLDOWN_SECONDS` | `60` | Minimum event-time seconds between alerts per person and camera |
| `TIMELINE_GAP_SECONDS` | `30` | Silence gap before closing an active timeline interval |
| `TRACK_IOU_THRESHOLD` | `0.30` | Minimum IoU to match a detection to an existing track |
| `TRACK_MAX_AGE` | `30` | Missed processed frames before dropping a track |
| `TRACK_MIN_HITS` | `3` | Hits required before emitting a track downstream |
| `TRACK_EMBED_EVERY_UNMATCHED` | `3` | Re-embed cadence (processed frames) while a track is unmatched |
| `TRACK_EMBED_EVERY_MATCHED` | `10` | Re-embed cadence (processed frames) once a track is matched |
| `GALLERY_REFRESH_SECONDS` | `30` | Max age before live streams reload the DB-backed face gallery |
| `SNAPSHOT_RETENTION_DAYS` | `0` | Delete files in `data/snapshots` older than N days (`0` = disabled) |
| `MAX_UPLOAD_MB` | `2048` | Maximum uploaded video size in MB |
| `MAX_IMAGE_MB` | `10` | Maximum uploaded image size in MB |
| `UPLOAD_ALERTS` | `true` | Create alert rows (without WebSocket broadcast) for uploaded videos |
| `API_TOKEN` | *(empty)* | Optional shared bearer token protecting `/api/v1/*`, `/data/*`, and `/ws` (`/api/health` stays open) |
| `CORS_ORIGINS` | *(empty)* | Comma-separated allowed browser origins (empty = same-origin only) |
| `DEBUG` | `false` | Debug flag |

When `API_TOKEN` is set, the web UI automatically prompts for it on the first `401`, saves it in `localStorage`, reconnects WebSocket, and re-prompts if the token is rejected.

---

## Running Tests

### 1. Normal test suite (fast, no model downloads or browser needed)
- **Windows (Command Prompt):**
  ```bat
  venv\Scripts\activate.bat
  pytest tests\
  ```
- **Linux / macOS:**
  ```bash
  source venv/bin/activate
  pytest tests/
  ```

### 2. Browser UI tests (Playwright + Chromium)
Install Chromium once:
```bat
python -m playwright install chromium
```
- **Windows (Command Prompt):**
  ```bat
  set TRACEAI_RUN_BROWSER_TESTS=1
  pytest tests\test_frontend_browser.py -v
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:TRACEAI_RUN_BROWSER_TESTS = "1"
  pytest tests\test_frontend_browser.py -v
  ```
- **Linux / macOS:**
  ```bash
  TRACEAI_RUN_BROWSER_TESTS=1 pytest tests/test_frontend_browser.py -v
  ```

### 3. Real AI model tests (requires downloaded models)
- **Windows (Command Prompt):**
  ```bat
  set TRACEAI_RUN_MODEL_TESTS=1
  pytest -m models -v
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:TRACEAI_RUN_MODEL_TESTS = "1"
  pytest -m models -v
  ```
- **Linux / macOS:**
  ```bash
  TRACEAI_RUN_MODEL_TESTS=1 pytest -m models -v
  ```

### 4. Code lint check
```bat
ruff check backend tests
```

---

## Disk Growth

By default (`SNAPSHOT_RETENTION_DAYS=0`), TraceAI keeps all data indefinitely:
- `backend/data/snapshots/` — one JPEG per recorded detection (can grow quickly on busy cameras). Set `SNAPSHOT_RETENTION_DAYS=7` (or similar) to automatically delete old snapshot files daily.
- `backend/data/uploads/` — reference face photos and uploaded video files (deleting a virtual upload camera deletes its video file).
- `backend/data/db/traceai.db` — SQLite database of detections, alerts, timeline events, heatmaps, and jobs.
- `backend/data/logs/traceai.log` — rotates at 10 MB and keeps 7 days.

---

## Known Limits (v2.0)

- No per-user accounts or audit trail beyond INFO logs (`DELETE /persons` soft-delete, `DELETE /cameras`, alert acknowledge).
- CPU-only inference; accuracy on small, blurry, or occluded faces is limited.
- One face embedding per person.
- Person-box face crops depend on camera angle and resolution.
- Preview box labels fall back to `#track_id` for non-ASCII names (OpenCV `putText` limitation); the database and API preserve real names.
- No data-retention automation beyond the optional snapshot cleanup (`SNAPSHOT_RETENTION_DAYS`).
- Face data is stored unencrypted on disk.
- No automatic DB migrations — if upgrading across schema changes, back up or remove `backend/data/db/traceai.db` before restarting.

---

## License

TraceAI's source code is released under the **MIT License** — see [LICENSE](LICENSE).

**Important:** TraceAI depends on **Ultralytics YOLOv8 (`ultralytics`)**, which is licensed under **AGPL-3.0**. If you redistribute or operate a modified network service using YOLOv8, review the AGPL-3.0 requirements at https://github.com/ultralytics/ultralytics.
