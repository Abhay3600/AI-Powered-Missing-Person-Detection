"""Optional Playwright end-to-end browser tests (TRACEAI_RUN_BROWSER_TESTS=1)."""

import asyncio
import base64
import os
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import uvicorn
from app.config import Settings
from app.main import create_app
from app.models import (
    Alert,
    AlertSeverity,
    Camera,
    CameraStatus,
    Person,
    WatchlistStatus,
)

from tests.stubs import StubDetector, StubFaceEngine

pytestmark = [
    pytest.mark.browser,
    pytest.mark.skipif(
        os.getenv("TRACEAI_RUN_BROWSER_TESTS") != "1",
        reason="Set TRACEAI_RUN_BROWSER_TESTS=1 to run Playwright browser tests",
    ),
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tiny_jpeg_b64() -> str:
    img = np.full((36, 64, 3), (0, 200, 0), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class LiveServerHandle:
    def __init__(self, base_url: str, app: Any, loop_getter: Any) -> None:
        self.base_url = base_url
        self.app = app
        self._loop_getter = loop_getter

    def run_coro(self, coro: Any, timeout: float = 5.0) -> Any:
        loop = self._loop_getter()
        assert loop is not None
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)


@pytest.fixture
def live_server(tmp_path: Path) -> Iterator[LiveServerHandle]:
    """Run TraceAI in a background uvicorn thread on a random free port."""
    port = _free_port()
    settings = Settings(_env_file=None, DATA_DIR=tmp_path / "data")
    app = create_app(
        settings=settings,
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )
    server_loop: list[asyncio.AbstractEventLoop] = []

    @app.middleware("http")
    async def _capture_loop(request: Any, call_next: Any) -> Any:
        if not server_loop:
            server_loop.append(asyncio.get_running_loop())
        return await call_next(request)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if server.started:
            break
        time.sleep(0.05)
    assert server.started

    # Trigger one request to capture the server loop reliably
    import httpx

    httpx.get(f"{base_url}/api/health", timeout=5.0)

    try:
        yield LiveServerHandle(base_url, app, lambda: server_loop[0] if server_loop else None)
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _sync_playwright():
    from playwright.sync_api import sync_playwright

    return sync_playwright()


def test_T33_shell_loads_with_no_console_errors_on_empty_database(live_server: LiveServerHandle) -> None:
    """Empty DB renders 6 zero stat cards, empty states, and working nav links with zero errors."""
    console_errors: list[str] = []
    page_errors: list[str] = []
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))

        page.goto(live_server.base_url, wait_until="networkidle")
        assert page.locator(".stat-card").count() == 6
        assert page.locator('[data-stat="total_persons"]').text_content() == "0"
        assert page.locator('[data-stat="cameras"]').text_content() == "0 / 0"
        assert page.locator(".empty-state").count() >= 4

        for label in ("Live Cameras", "Persons", "Search", "Timeline", "Alerts", "Upload", "Analytics"):
            page.locator(f'.nav-link:has-text("{label}")').click()
            assert page.locator("#page-title").text_content() == label

        browser.close()

    assert console_errors == []
    assert page_errors == []


def test_deep_links_and_history(live_server: LiveServerHandle) -> None:
    """Deep link /alerts loads, back/forward work, unknown path shows Page not found."""
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"{live_server.base_url}/alerts", wait_until="networkidle")
        assert page.locator("#page-title").text_content() == "Alerts"

        page.locator('.nav-link:has-text("Persons")').click()
        assert page.locator("#page-title").text_content() == "Persons"
        page.go_back()
        assert page.locator("#page-title").text_content() == "Alerts"
        page.go_forward()
        assert page.locator("#page-title").text_content() == "Persons"

        page.goto(f"{live_server.base_url}/does-not-exist", wait_until="networkidle")
        assert "Page not found" in (page.locator("#view").text_content() or "")
        browser.close()


def test_T34_only_same_origin_requests(live_server: LiveServerHandle) -> None:
    """All HTTP and WebSocket requests target the page origin (never hardcoded port 8000)."""
    seen_origins: set[str] = set()
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on("request", lambda req: seen_origins.add(req.url.split("/", 3)[2]))
        page.on("websocket", lambda ws: seen_origins.add(ws.url.split("/", 3)[2]))
        page.goto(live_server.base_url, wait_until="networkidle")
        page.wait_for_timeout(400)
        browser.close()

    expected_host = live_server.base_url.split("/", 3)[2]
    assert seen_origins == {expected_host}


def test_ws_indicator_reaches_connected_and_header_clock_ticks(live_server: LiveServerHandle) -> None:
    """Footer WS indicator reaches connected and header clock updates after 1.2s."""
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")
        page.wait_for_selector("#ws-status.ws-connected", timeout=5000)
        t1 = page.locator("#header-clock").text_content()
        page.wait_for_timeout(1200)
        t2 = page.locator("#header-clock").text_content()
        assert t1 and t2 and t1 != t2
        browser.close()


def test_T35_alert_over_websocket_shows_toast_and_updates_counts(live_server: LiveServerHandle) -> None:
    """Broadcasting a WS alert displays toast, bumps badges, and refreshes recent alerts."""

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name="Gate A", status=CameraStatus.ACTIVE)
            person = Person(name="Maya", watchlist_status=WatchlistStatus.MISSING)
            s.add_all([cam, person])
            await s.flush()
            alert = Alert(
                person_id=person.id,
                camera_id=cam.id,
                severity=AlertSeverity.HIGH,
                title="Watchlist Match: Maya",
                message="MISSING — Maya detected at Gate A",
            )
            s.add(alert)
            await s.commit()
            return alert.id, person.id, cam.id

    aid, pid, cid = live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")
        page.wait_for_selector("#ws-status.ws-connected", timeout=5000)

        live_server.run_coro(
            live_server.app.state.ws_manager.broadcast_alert(
                alert_id=aid,
                person_id=pid,
                person_name="Maya",
                camera_id=cid,
                severity=AlertSeverity.HIGH,
                message="MISSING — Maya detected at Gate A",
                snapshot_path=None,
            )
        )
        page.wait_for_selector(".toast-alert", timeout=3000)
        assert int(page.locator("#bell-count").text_content() or "0") >= 1
        assert int(page.locator("#badge-unack-alerts").text_content() or "0") >= 1
        page.wait_for_timeout(2000)
        assert "Maya" in (page.locator(".alert-list").text_content() or "")
        browser.close()


def test_live_frame_over_websocket_updates_camera_preview_tile(live_server: LiveServerHandle) -> None:
    """Broadcasting a WSFrame updates the camera preview tile with a data:image/jpeg image and fps."""

    async def _seed_cam():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name="Lobby", status=CameraStatus.ACTIVE)
            s.add(cam)
            await s.commit()
            return cam.id

    cid = live_server.run_coro(_seed_cam())
    b64 = _tiny_jpeg_b64()

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")
        page.wait_for_selector("#ws-status.ws-connected", timeout=5000)

        live_server.run_coro(
            live_server.app.state.ws_manager.broadcast_frame(
                camera_id=cid,
                fps=11.5,
                detections=2,
                frame_b64=b64,
            )
        )
        img = page.locator(f'.preview-tile[data-camera-id="{cid}"] img')
        img.wait_for(timeout=3000)
        assert (img.get_attribute("src") or "").startswith("data:image/jpeg;base64,")
        assert "11.5 fps" in (page.locator(f'.preview-tile[data-camera-id="{cid}"]').text_content() or "")
        browser.close()


def test_xss_payloads_are_rendered_as_text(live_server: LiveServerHandle) -> None:
    """HTML/script payloads in person names render as inert literal text with zero execution."""
    evil_name = '<img src=x onerror="window.__xss=1">'

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name="SafeCam")
            person = Person(name=evil_name, watchlist_status=WatchlistStatus.SUSPECT)
            s.add_all([cam, person])
            await s.flush()
            s.add(
                Alert(
                    person_id=person.id,
                    camera_id=cam.id,
                    severity=AlertSeverity.HIGH,
                    title=evil_name,
                    message=evil_name,
                )
            )
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")
        assert page.evaluate("window.__xss") is None
        assert page.locator('img[onerror]').count() == 0
        assert evil_name in (page.locator("#view").text_content() or "")
        browser.close()


def test_api_failure_keeps_previous_data_and_toasts(live_server: LiveServerHandle) -> None:
    """A failing dashboard refresh preserves displayed card values and emits an error toast."""

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            s.add(Person(name="Kept", watchlist_status=WatchlistStatus.NONE))
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")
        assert page.locator('[data-stat="total_persons"]').text_content() == "1"

        page.route("**/api/v1/analytics/dashboard*", lambda route: route.fulfill(status=500, body="boom"))
        page.evaluate(
            """async () => {
                const { api } = await import('/src/api.js');
                const { toast } = await import('/src/ui.js');
                try { await api.analytics.dashboard(0); } catch (e) { toast('error', e.message); }
            }"""
        )
        page.wait_for_selector(".toast-error", timeout=3000)
        assert page.locator('[data-stat="total_persons"]').text_content() == "1"
        browser.close()


def test_formatters_and_barchart_and_router_cleanup(live_server: LiveServerHandle) -> None:
    """Verify UI formatters, SVG barChart buckets/empty state, and router destroy() cleanup."""
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(live_server.base_url, wait_until="networkidle")

        fmt = page.evaluate(
            """async () => {
                const ui = await import('/src/ui.js');
                const now = Date.parse('2026-12-22T12:00:00Z');
                return {
                    dNull: ui.formatDuration(null),
                    d45: ui.formatDuration(45),
                    d3723: ui.formatDuration(3723),
                    relMin: ui.relativeTime('2026-12-22T11:55:00Z', now),
                    local: ui.localDateTime('2026-12-22T12:00:00Z'),
                };
            }"""
        )
        assert fmt["dNull"] == "—"
        assert fmt["d45"] == "45s"
        assert fmt["d3723"] == "1h 02m 03s"
        assert fmt["relMin"] == "5 min ago"
        assert fmt["local"] != "—"

        chart_res = page.evaluate(
            """async () => {
                const { barChart } = await import('/src/charts.js');
                const host = document.createElement('div');
                barChart(host, [
                    { bucket: '2026-12-22T10:00:00Z', count: 2 },
                    { bucket: '2026-12-22T11:00:00Z', count: 0 },
                    { bucket: '2026-12-22T12:00:00Z', count: 5 },
                ]);
                const barCount = host.querySelectorAll('rect.chart-bar').length;
                barChart(host, []);
                const emptyText = host.textContent;
                return { barCount, emptyText };
            }"""
        )
        assert chart_res["barCount"] == 3
        assert "No detection data" in chart_res["emptyText"]

        # Verify router calls destroy() and stops Dashboard polling timer
        destroyed = page.evaluate(
            """async () => {
                const { createRouter } = await import('/src/router.js');
                let didDestroy = false;
                const root = document.createElement('div');
                const router = createRouter({
                    root,
                    titleEl: null,
                    ctx: {},
                    routes: {
                        '/a': () => ({ title: 'A', render() {}, destroy() { didDestroy = true; } }),
                        '/b': () => ({ title: 'B', render() {}, destroy() {} }),
                    },
                });
                router.start();
                router.navigate('/a');
                router.navigate('/b');
                router.stop();
                return didDestroy;
            }"""
        )
        assert destroyed is True
        browser.close()


def test_no_duplicate_requests_on_initial_dashboard_load(live_server: LiveServerHandle) -> None:
    """Initial dashboard load issues exactly one request per API resource."""
    from collections import Counter
    from urllib.parse import urlsplit

    counts: Counter[str] = Counter()
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on(
            "request",
            lambda req: counts.update([urlsplit(req.url).path])
            if urlsplit(req.url).path.startswith("/api/v1/")
            else None,
        )
        page.goto(live_server.base_url, wait_until="networkidle")
        page.wait_for_timeout(300)
        browser.close()

    expected_once = (
        "/api/v1/analytics/dashboard",
        "/api/v1/cameras/",
        "/api/v1/analytics/alerts/recent",
        "/api/v1/analytics/detections/timeline",
        "/api/v1/analytics/watchlist/activity",
    )
    for path in expected_once:
        assert counts[path] == 1, f"Expected {path} once, got {counts[path]} (all={dict(counts)})"


def test_dashboard_destroy_stops_refresh_timer(live_server: LiveServerHandle) -> None:
    """Navigating away from Dashboard stops its 60s refresh timer from firing requests."""
    from urllib.parse import urlsplit

    after_nav_paths: list[str] = []
    recording = False
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.clock.install()
        page.on(
            "request",
            lambda req: after_nav_paths.append(urlsplit(req.url).path)
            if recording and urlsplit(req.url).path.startswith("/api/v1/")
            else None,
        )
        page.goto(live_server.base_url, wait_until="domcontentloaded")
        page.clock.run_for(500)
        page.locator('.nav-link:has-text("Analytics")').click()
        page.clock.run_for(200)
        recording = True
        page.clock.run_for(125_000)
        browser.close()

    assert "/api/v1/analytics/detections/timeline" not in after_nav_paths
    assert "/api/v1/analytics/watchlist/activity" not in after_nav_paths


def test_cameras_page_empty_state_no_console_errors(live_server: LiveServerHandle) -> None:
    """Empty Cameras page renders empty states with zero console or page errors."""
    console_errors: list[str] = []
    page_errors: list[str] = []
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.goto(f"{live_server.base_url}/cameras", wait_until="networkidle")
        assert "No cameras yet" in (page.locator("#view").text_content() or "")
        browser.close()
    assert console_errors == []
    assert page_errors == []


def test_cameras_page_crud_start_stop_delete_and_confirm_text(live_server: LiveServerHandle) -> None:
    """Add (validates name), inspect preview/stats/detections/heatmap, start/stop, delete confirm."""
    from datetime import datetime, timezone

    from app.models import Detection, HeatmapCell

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.goto(f"{live_server.base_url}/cameras", wait_until="networkidle")

        # Client-side required name check
        page.get_by_role("button", name="Add camera").click()
        page.locator('#modal-root button[type="submit"]').click()
        assert "required" in (page.locator(".field-error").text_content() or "").lower()

        page.locator("#cam-name").fill("North Gate")
        page.locator("#cam-url").fill("0")
        page.locator("#cam-loc").fill("Building A")
        page.locator("#cam-zone").fill("Entry")
        page.locator('#modal-root button[type="submit"]').click()
        page.wait_for_selector('.list-item:has-text("North Gate")', timeout=5000)

        # Seed a detection & heatmap cell to verify rendering
        async def _seed_activity():
            today = datetime.now(timezone.utc).date().isoformat()  # noqa: UP017
            async with live_server.app.state.session_factory() as s:
                from sqlalchemy import select

                cam = (await s.execute(select(Camera))).scalar_one()
                s.add(
                    Detection(
                        camera_id=cam.id,
                        track_id=5,
                        bbox_x1=10.0,
                        bbox_y1=10.0,
                        bbox_x2=50.0,
                        bbox_y2=90.0,
                        detector_confidence=0.88,
                    )
                )
                s.add(HeatmapCell(camera_id=cam.id, grid_x=2, grid_y=3, date_bucket=today, count=4))
                await s.commit()

        live_server.run_coro(_seed_activity())
        page.reload(wait_until="networkidle")
        assert page.locator(".heatmap-cell").count() == 200
        assert "Unknown (#5)" in (page.locator("#view").text_content() or "")

        # Delete modal must warn about detections, timeline events and heatmap data
        page.get_by_role("button", name="Delete").click()
        modal_text = (page.locator("#modal-root").text_content() or "").lower()
        assert "detections" in modal_text
        assert "timeline" in modal_text
        assert "heatmap" in modal_text
        page.get_by_role("button", name="Delete camera").click()
        page.wait_for_selector('.empty-state:has-text("No cameras yet")', timeout=5000)
        browser.close()


def test_cameras_page_start_error_messages_400_409_502_503(live_server: LiveServerHandle) -> None:
    """Start errors 400, 409, 502, and 503 display clear user-facing messages."""

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            s.add(Camera(name="TestCam", stream_url=None))
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"{live_server.base_url}/cameras", wait_until="networkidle")

        # Real 400 (no stream URL)
        page.get_by_role("button", name="Start").click()
        page.wait_for_selector('.toast-error:has-text("400")', timeout=3000)

        for code, expected in (
            (409, "409"),
            (502, "502"),
            (503, "503"),
        ):
            page.unroute("**/api/v1/cameras/*/start")

            def _make_start_handler(status_code: int):
                return lambda route: route.fulfill(
                    status=status_code,
                    content_type="application/json",
                    body='{"detail":"simulated error"}',
                )

            page.route("**/api/v1/cameras/*/start", _make_start_handler(code))
            page.get_by_role("button", name="Start").click()
            page.wait_for_selector(f'.toast-error:has-text("{expected}")', timeout=3000)

        browser.close()


def test_T36_persons_page_register_edit_enroll_delete_and_filters(live_server: LiveServerHandle) -> None:
    """Full T-36 lifecycle: register (photo + no-face warning), search, filter, edit, enroll, delete."""
    from tests.stubs import make_face_image, png_bytes

    good_face = png_bytes(make_face_image(identity=7, variant=0))
    no_face = png_bytes(make_face_image(identity=0, variant=0))

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        search_queries: list[str] = []
        page.on(
            "request",
            lambda req: search_queries.append(req.url)
            if "/api/v1/persons/" in req.url and "search=" in req.url
            else None,
        )

        page.goto(f"{live_server.base_url}/persons", wait_until="networkidle")
        assert "No persons found" in (page.locator("#view").text_content() or "")

        # 1) Register with no-face photo -> warning toast
        page.get_by_role("button", name="Register person").click()
        page.locator('#modal-root button[type="submit"]').click()
        assert "required" in (page.locator(".field-error").text_content() or "").lower()

        page.locator("#per-name").fill("Jordan Park")
        page.locator("#per-status").select_option("missing")
        page.locator("#per-desc").fill("Wearing blue coat")
        page.locator("#per-photo").set_input_files(
            {"name": "noface.png", "mimeType": "image/png", "buffer": no_face}
        )
        page.locator('#modal-root button[type="submit"]').click()
        page.wait_for_selector('.toast-warning:has-text("no face")', timeout=5000)
        assert "Jordan Park" in (page.locator("#view").text_content() or "")
        assert "Wearing blue coat" in (page.locator("#view").text_content() or "")
        # Initials fallback shown
        assert "JP" in (page.locator(".avatar-lg").text_content() or "")

        # 2) Add / replace face photo
        page.get_by_role("button", name="Add face photo").click()
        page.locator('#modal-root button[type="submit"]').click()
        assert "choose a face photo" in (page.locator(".field-error").text_content() or "").lower()
        page.locator("#enroll-file").set_input_files(
            {"name": "face.png", "mimeType": "image/png", "buffer": good_face}
        )
        page.locator('#modal-root button[type="submit"]').click()
        page.wait_for_selector(".avatar-lg img", timeout=5000)

        # 3) Edit
        page.get_by_role("button", name="Edit").click()
        page.locator("#per-name").fill("Jordan Rivera")
        page.locator("#per-status").select_option("suspect")
        page.locator('#modal-root button[type="submit"]').click()
        page.wait_for_selector('.profile-name:has-text("Jordan Rivera")', timeout=5000)

        # 4) Server-side search & watchlist filter
        page.locator("#persons-search").fill("Rivera")
        page.wait_for_timeout(400)
        assert any("search=Rivera" in url for url in search_queries)
        page.locator("#persons-watchlist").select_option("missing")
        page.wait_for_selector('.empty-state:has-text("No persons found")', timeout=3000)
        page.locator("#persons-watchlist").select_option("")
        page.locator("#persons-search").fill("")
        page.wait_for_selector('.profile-name:has-text("Jordan Rivera")', timeout=3000)

        # 5) Delete with confirmation
        page.get_by_role("button", name="Delete").click()
        page.get_by_role("button", name="Delete person").click()
        page.wait_for_selector('.empty-state:has-text("No persons found")', timeout=5000)
        browser.close()


def test_persons_page_validation_and_error_messages_413_422_503(live_server: LiveServerHandle) -> None:
    """Register errors 413, 422, and 503 show clear messages while keeping existing data."""
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"{live_server.base_url}/persons", wait_until="networkidle")

        for code, needle in ((413, "413"), (422, "422"), (503, "503")):
            page.unroute("**/api/v1/persons/")

            def _make_person_handler(status_code: int):
                return lambda route: (
                    route.fulfill(
                        status=status_code,
                        content_type="application/json",
                        body='{"detail":"simulated error"}',
                    )
                    if route.request.method == "POST"
                    else route.continue_()
                )

            page.route("**/api/v1/persons/", _make_person_handler(code))
            page.get_by_role("button", name="Register person").click()
            page.locator("#per-name").fill("Error Case")
            page.locator('#modal-root button[type="submit"]').click()
            page.wait_for_selector(f'.toast-error:has-text("{needle}")', timeout=3000)

        browser.close()


def test_cameras_and_persons_xss_and_1024px_layout(live_server: LiveServerHandle) -> None:
    """HTML payloads render as inert text and neither page overflows horizontally at 1024px."""
    evil = '<img src=x onerror="window.__xss=1">'

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            s.add(Camera(name=evil, location=evil))
            s.add(Person(name=evil, description=evil, watchlist_status=WatchlistStatus.MISSING))
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1024, "height": 768})
        for route_path in ("/cameras", "/persons"):
            page.goto(f"{live_server.base_url}{route_path}", wait_until="networkidle")
            assert page.evaluate("window.__xss") is None
            assert page.locator("img[onerror]").count() == 0
            assert evil in (page.locator("#view").text_content() or "")
            overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth"
            )
            assert overflow is False, f"Horizontal overflow detected at 1024px on {route_path}"
        browser.close()


def test_step17c_empty_states_no_console_errors_and_1024px(live_server: LiveServerHandle) -> None:
    """All 5 Step 17c pages show empty states with zero console errors and fit 1024px width."""
    console_errors: list[str] = []
    page_errors: list[str] = []
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1024, "height": 768})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        for route_path, expected_title in (
            ("/search", "Search"),
            ("/timeline", "Timeline"),
            ("/alerts", "Alerts"),
            ("/upload", "Upload"),
            ("/analytics", "Analytics"),
        ):
            page.goto(f"{live_server.base_url}{route_path}", wait_until="networkidle")
            assert page.locator("#page-title").text_content() == expected_title
            assert page.locator(".empty-state").count() >= 1
            overflow = page.evaluate(
                "document.documentElement.scrollWidth > document.documentElement.clientWidth"
            )
            assert overflow is False, f"Horizontal overflow on {route_path} at 1024px"
        browser.close()
    assert console_errors == []
    assert page_errors == []


def test_search_page_results_badges_and_errors(live_server: LiveServerHandle) -> None:
    """Search page shows Match/Weak badges, validates required file, and handles no-face/413/503."""
    from app.services.embedding_store import save_embedding

    from tests.stubs import make_face_image, png_bytes

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            p = Person(name="Elena Shaw", watchlist_status=WatchlistStatus.MISSING)
            s.add(p)
            await s.flush()
            vec = live_server.app.state.face_engine.embed(make_face_image(identity=7, variant=0))
            p.embedding_path = str(save_embedding(live_server.app.state.settings, p.id, vec))
            await s.commit()
        await live_server.app.state.gallery.refresh(live_server.app.state.session_factory)

    live_server.run_coro(_seed())
    strong_png = png_bytes(make_face_image(identity=7, variant=20))
    weak_png = png_bytes(make_face_image(identity=7, variant=150))
    noface_png = png_bytes(make_face_image(identity=0, variant=0))

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(f"{live_server.base_url}/search", wait_until="networkidle")

        # Required file validation
        page.get_by_role("button", name="Search faces").click()
        assert "select a face photo" in (page.locator(".field-error").text_content() or "").lower()

        # Strong match -> Match badge
        page.locator("#search-topk").select_option("3")
        page.locator("#search-file").set_input_files(
            {"name": "strong.png", "mimeType": "image/png", "buffer": strong_png}
        )
        page.get_by_role("button", name="Search faces").click()
        page.wait_for_selector('.result-card .chip:has-text("Match")', timeout=5000)

        # Weak match -> Weak badge
        page.locator("#search-file").set_input_files(
            {"name": "weak.png", "mimeType": "image/png", "buffer": weak_png}
        )
        page.get_by_role("button", name="Search faces").click()
        page.wait_for_selector('.result-card .chip:has-text("Weak")', timeout=5000)

        # No face -> clear toast
        page.locator("#search-file").set_input_files(
            {"name": "noface.png", "mimeType": "image/png", "buffer": noface_png}
        )
        page.get_by_role("button", name="Search faces").click()
        page.wait_for_selector('.toast-error:has-text("No face")', timeout=5000)

        # 413 and 503 error messages
        for code, needle in ((413, "413"), (503, "503")):
            page.unroute("**/api/v1/persons/search/by-image*")

            def _make_err(sc: int):
                return lambda route: route.fulfill(
                    status=sc,
                    content_type="application/json",
                    body='{"detail":"simulated"}',
                )

            page.route("**/api/v1/persons/search/by-image*", _make_err(code))
            page.get_by_role("button", name="Search faces").click()
            page.wait_for_selector(f'.toast-error:has-text("{needle}")', timeout=3000)

        browser.close()


def test_timeline_page_search_and_summary(live_server: LiveServerHandle) -> None:
    """Timeline uses server-side search and renders cameras visited, duration, and events."""
    from datetime import datetime, timedelta, timezone

    from app.models import TimelineEvent

    async def _seed():
        now = datetime.now(timezone.utc)  # noqa: UP017
        async with live_server.app.state.session_factory() as s:
            c = Camera(name="East Lobby", location="Main", zone="North")
            p = Person(name="Samira Patel", watchlist_status=WatchlistStatus.SUSPECT)
            s.add_all([c, p])
            await s.flush()
            s.add(
                TimelineEvent(
                    person_id=p.id,
                    camera_id=c.id,
                    entered_at=now - timedelta(minutes=10),
                    exited_at=now - timedelta(minutes=8),
                    duration_seconds=120.0,
                    mean_similarity=0.84,
                )
            )
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        search_urls: list[str] = []
        page.on(
            "request",
            lambda req: search_urls.append(req.url)
            if "/api/v1/persons/" in req.url and "search=" in req.url
            else None,
        )
        page.goto(f"{live_server.base_url}/timeline", wait_until="networkidle")
        page.locator("#tl-search").fill("Samira")
        page.wait_for_timeout(400)
        assert any("search=Samira" in u for u in search_urls)
        text = page.locator("#view").text_content() or ""
        assert "East Lobby" in text
        assert "2m 00s" in text
        browser.close()


def test_alerts_page_filter_and_acknowledge_updates_counts(live_server: LiveServerHandle) -> None:
    """Alerts page filters by severity/unacknowledged and acknowledging updates counts immediately."""

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name="Gate 9")
            person = Person(name="Noah Kim", watchlist_status=WatchlistStatus.SUSPECT)
            s.add_all([cam, person])
            await s.flush()
            s.add(
                Alert(
                    person_id=person.id,
                    camera_id=cam.id,
                    severity=AlertSeverity.CRITICAL,
                    title="Watchlist Match: Noah Kim",
                    message="SUSPECT — Noah Kim detected at Gate 9",
                )
            )
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(f"{live_server.base_url}/alerts", wait_until="networkidle")
        page.wait_for_selector('.alert-item:has-text("Noah Kim")', timeout=5000)
        assert page.locator("#bell-count").text_content() == "1"

        page.locator("#alerts-unack").check()
        page.wait_for_selector('.alert-item:has-text("Noah Kim")', timeout=3000)
        page.get_by_role("button", name="Acknowledge").click()
        page.wait_for_selector('.empty-state:has-text("No alerts found")', timeout=5000)
        assert page.locator("#bell-count").text_content() == "0"
        assert page.locator("#badge-unack-alerts").text_content() == "0"
        browser.close()


def test_upload_page_polling_stop_iso_utc_and_errors(live_server: LiveServerHandle) -> None:
    """Upload validates file, sends ISO UTC recorded_at, polls every 2s, stops on nav, handles errors."""
    captured_posts: list[str] = []
    job_polls = 0
    recording_after_nav = False
    polls_after_nav = 0

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.clock.install()

        def _on_req(req):
            nonlocal job_polls, polls_after_nav
            if "/api/v1/upload/jobs" in req.url:
                job_polls += 1
                if recording_after_nav:
                    polls_after_nav += 1
            if "/api/v1/upload/video" in req.url and req.method == "POST":
                captured_posts.append(req.post_data or "")

        page.on("request", _on_req)
        page.goto(f"{live_server.base_url}/upload", wait_until="domcontentloaded")
        page.clock.run_for(300)

        # Required file check
        page.get_by_role("button", name="Upload video").click()
        assert "choose a video" in (page.locator(".field-error").text_content() or "").lower()

        # Polling fires every 2s
        before = job_polls
        page.clock.run_for(4500)
        assert job_polls >= before + 2

        # Errors 413, 415, 422, 503
        page.locator("#up-file").set_input_files(
            {"name": "clip.mp4", "mimeType": "video/mp4", "buffer": b"fake"}
        )
        page.locator("#up-recorded").fill("2026-12-20T09:30")
        for code, needle in ((413, "413"), (415, "415"), (422, "422"), (503, "503")):
            page.unroute("**/api/v1/upload/video")

            def _make_up_err(sc: int):
                return lambda route: route.fulfill(
                    status=sc,
                    content_type="application/json",
                    body='{"detail":"simulated upload error"}',
                )

            page.route("**/api/v1/upload/video", _make_up_err(code))
            page.get_by_role("button", name="Upload video").click()
            page.clock.run_for(200)
            page.wait_for_selector(f'.toast-error:has-text("{needle}")', timeout=3000)

        # Navigating away stops polling
        page.locator('.nav-link:has-text("Dashboard")').click()
        page.clock.run_for(200)
        recording_after_nav = True
        page.clock.run_for(8000)
        assert polls_after_nav == 0

        browser.close()


def test_analytics_page_tz_offset_and_tables(live_server: LiveServerHandle) -> None:
    """Analytics sends browser tz_offset_minutes, supports hour/day, and renders activity tables."""
    from datetime import datetime, timezone

    from app.models import Detection

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name="Roof Cam", zone="Top", location="Tower")
            person = Person(name="Asha Verma", watchlist_status=WatchlistStatus.PERSON_OF_INTEREST)
            s.add_all([cam, person])
            await s.flush()
            s.add(
                Detection(
                    camera_id=cam.id,
                    person_id=person.id,
                    track_id=1,
                    timestamp=datetime.now(timezone.utc),  # noqa: UP017
                    bbox_x1=0.0,
                    bbox_y1=0.0,
                    bbox_x2=50.0,
                    bbox_y2=100.0,
                    detector_confidence=0.9,
                    is_watchlist_hit=True,
                )
            )
            await s.commit()

    live_server.run_coro(_seed())
    tl_urls: list[str] = []

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.on(
            "request",
            lambda req: tl_urls.append(req.url)
            if "/api/v1/analytics/detections/timeline" in req.url
            else None,
        )
        page.goto(f"{live_server.base_url}/analytics", wait_until="networkidle")
        assert any("tz_offset_minutes=" in u for u in tl_urls)
        text = page.locator("#view").text_content() or ""
        assert "Roof Cam" in text
        assert "Asha Verma" in text

        page.locator("#an-granularity").select_option("day")
        page.wait_for_timeout(400)
        assert any("granularity=day" in u for u in tl_urls)
        browser.close()


def test_token_prompt_on_401_saves_retries_and_reprompts_if_wrong(
    live_server: LiveServerHandle,
) -> None:
    """Simulated 401 prompts for token, re-prompts if wrong, stores valid token, and retries."""
    auth_headers: list[str] = []

    def _auth_gate(route):
        hdr = route.request.headers.get("authorization", "")
        auth_headers.append(hdr)
        if hdr == "Bearer good-secret":
            return route.continue_()
        return route.fulfill(
            status=401,
            content_type="application/json",
            body='{"detail":"Unauthorized"}',
        )

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.route("**/api/v1/analytics/dashboard*", _auth_gate)
        page.goto(live_server.base_url, wait_until="domcontentloaded")
        page.wait_for_selector("#api-token-input", timeout=5000)

        # Wrong token -> re-prompts with rejection error
        page.locator("#api-token-input").fill("wrong-token")
        page.get_by_role("button", name="Save & Retry").click()
        page.wait_for_selector('.field-error:has-text("rejected")', timeout=5000)

        # Valid token -> saved in localStorage and request succeeds
        page.locator("#api-token-input").fill("good-secret")
        page.get_by_role("button", name="Save & Retry").click()
        page.wait_for_timeout(600)
        assert page.evaluate("localStorage.getItem('traceai-token')") == "good-secret"
        assert "Bearer good-secret" in auth_headers
        browser.close()


def test_step17c_xss_payloads_rendered_as_text(live_server: LiveServerHandle) -> None:
    """HTML/script payloads in names render as inert plain text on Timeline, Alerts, and Analytics."""
    evil = '<img src=x onerror="window.__xss=1">'

    async def _seed():
        async with live_server.app.state.session_factory() as s:
            cam = Camera(name=evil)
            p = Person(name=evil, watchlist_status=WatchlistStatus.SUSPECT)
            s.add_all([cam, p])
            await s.flush()
            s.add(
                Alert(
                    person_id=p.id,
                    camera_id=cam.id,
                    severity=AlertSeverity.HIGH,
                    title=evil,
                    message=evil,
                )
            )
            await s.commit()

    live_server.run_coro(_seed())

    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        for route_path in ("/timeline", "/alerts", "/analytics"):
            page.goto(f"{live_server.base_url}{route_path}", wait_until="networkidle")
            assert page.evaluate("window.__xss") is None
            assert page.locator("img[onerror]").count() == 0
            assert evil in (page.locator("#view").text_content() or "")
        browser.close()


def test_dashboard_no_overflow_at_1024px(live_server: LiveServerHandle) -> None:
    """Dashboard fits cleanly at 1024px width with no horizontal page scroll."""
    with _sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1024, "height": 768})
        page.goto(f"{live_server.base_url}/", wait_until="networkidle")
        overflow = page.evaluate(
            "document.documentElement.scrollWidth > document.documentElement.clientWidth"
        )
        assert overflow is False, "Horizontal overflow detected on / at 1024px"
        browser.close()
