"""Unit tests for ConnectionManager in backend/app/services/ws_manager.py."""

import asyncio
import json
import time
from pathlib import Path

import pytest
from app.db import utcnow
from app.models import AlertSeverity
from app.schemas import WSConnected, WSFrame
from app.services.ws_manager import ConnectionManager

from tests.stubs import FakeWebSocket

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_connect_sends_connected_message_and_counts_clients() -> None:
    """connect() accepts, registers, sends WSConnected with Z timestamp, and updates counts."""
    manager = ConnectionManager()
    assert manager.client_count == 0
    assert manager.has_clients is False

    ws1 = FakeWebSocket()
    ws2 = FakeWebSocket()
    await manager.connect(ws1)
    assert ws1.accepted is True
    assert manager.client_count == 1
    assert manager.has_clients is True

    await manager.connect(ws2)
    assert manager.client_count == 2

    payload = json.loads(ws1.sent[0])
    assert set(payload.keys()) == {"type", "timestamp"}
    assert payload["type"] == "connected"
    assert payload["timestamp"].endswith("Z")
    assert "+00:00" not in payload["timestamp"]


@pytest.mark.asyncio
async def test_broadcast_reaches_all_clients_with_exact_frame_and_alert_fields() -> None:
    """broadcast_frame and broadcast_alert deliver exact SRS 8.2 JSON shapes to every client."""
    manager = ConnectionManager()
    ws1 = FakeWebSocket()
    ws2 = FakeWebSocket()
    await manager.connect(ws1)
    await manager.connect(ws2)
    ws1.sent.clear()
    ws2.sent.clear()

    await manager.broadcast_frame(camera_id=1, fps=8.2, detections=2, frame_b64="YWJj")
    for ws in (ws1, ws2):
        frame = json.loads(ws.sent[-1])
        assert set(frame.keys()) == {"type", "camera_id", "fps", "detections", "frame_b64"}
        assert frame == {
            "type": "frame",
            "camera_id": 1,
            "fps": 8.2,
            "detections": 2,
            "frame_b64": "YWJj",
        }

    await manager.broadcast_alert(
        alert_id=12,
        person_id=3,
        person_name="Example",
        camera_id=1,
        severity=AlertSeverity.HIGH,
        message="MISSING — Example detected at Camera 1 (Entry)",
        snapshot_path="cam1_ab12cd34.jpg",
    )
    for ws in (ws1, ws2):
        alert = json.loads(ws.sent[-1])
        assert set(alert.keys()) == {"type", "data"}
        assert alert["type"] == "alert"
        assert set(alert["data"].keys()) == {
            "alert_id",
            "person_id",
            "person_name",
            "camera_id",
            "severity",
            "message",
            "snapshot_path",
        }
        assert alert["data"]["severity"] == "high"
        assert alert["data"]["snapshot_path"] == "cam1_ab12cd34.jpg"


@pytest.mark.asyncio
async def test_failing_client_is_dropped_and_others_still_receive() -> None:
    """A client raising on send is dropped and closed without blocking healthy clients."""
    manager = ConnectionManager()
    bad = FakeWebSocket(raise_on_send=RuntimeError("boom"))
    good = FakeWebSocket()

    await manager.connect(good)
    await manager.connect(bad)
    assert manager.client_count == 1
    assert bad.closed is True

    # Re-register a client that fails after connect
    flaky = FakeWebSocket()
    await manager.connect(flaky)
    flaky.raise_on_send = RuntimeError("dropped mid-session")
    good.sent.clear()

    await manager.broadcast_frame(camera_id=2, fps=5.0, detections=1, frame_b64="ZGF0YQ==")
    assert len(good.sent) == 1
    assert flaky.closed is True
    assert manager.client_count == 1


@pytest.mark.asyncio
async def test_slow_client_is_dropped_within_one_timeout() -> None:
    """Multiple stalled clients time out concurrently within roughly one send_timeout."""
    manager = ConnectionManager(send_timeout=0.1)
    fast = FakeWebSocket()
    await manager.connect(fast)
    fast.sent.clear()

    stalled = [FakeWebSocket() for _ in range(5)]
    for ws in stalled:
        await manager.connect(ws)
        ws.send_delay = 5.0

    start = time.monotonic()
    await manager.broadcast_frame(camera_id=1, fps=10.0, detections=0, frame_b64="AA==")
    elapsed = time.monotonic() - start

    assert elapsed < 0.5
    assert len(fast.sent) == 1
    assert manager.client_count == 1
    for ws in stalled:
        assert ws.closed is True


@pytest.mark.asyncio
async def test_per_client_sends_are_serialised() -> None:
    """Concurrent broadcasts never overlap send_text calls on the same client."""
    manager = ConnectionManager(send_timeout=1.0)
    ws = FakeWebSocket(send_delay=0.05)
    await manager.connect(ws)
    ws.sent.clear()

    msg1 = WSFrame(camera_id=1, fps=1.0, detections=1, frame_b64="MQ==")
    msg2 = WSFrame(camera_id=1, fps=2.0, detections=2, frame_b64="Mg==")
    await asyncio.gather(manager.broadcast(msg1), manager.broadcast(msg2))

    assert ws.max_in_flight == 1
    assert len(ws.sent) == 2


@pytest.mark.asyncio
async def test_no_clients_broadcast_is_a_cheap_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    """broadcast() returns immediately without serialising when no clients are connected."""
    manager = ConnectionManager()
    called = False

    def _spy(self: WSConnected, *args: object, **kwargs: object) -> str:
        nonlocal called
        called = True
        return "{}"

    monkeypatch.setattr(WSConnected, "model_dump_json", _spy)
    await manager.broadcast(WSConnected(timestamp=utcnow()))
    assert called is False


@pytest.mark.asyncio
async def test_registry_mutation_during_broadcast_is_safe() -> None:
    """Disconnecting a client during broadcast does not raise or break other deliveries."""
    manager = ConnectionManager()
    ws_b = FakeWebSocket()

    def _drop_b(_data: str) -> None:
        manager.disconnect(ws_b)

    ws_a = FakeWebSocket(on_send=_drop_b)
    await manager.connect(ws_a)
    await manager.connect(ws_b)
    ws_a.sent.clear()
    ws_b.sent.clear()

    await manager.broadcast_frame(camera_id=3, fps=4.0, detections=0, frame_b64="eA==")
    assert len(ws_a.sent) == 1
    assert manager.client_count == 1


@pytest.mark.asyncio
async def test_close_all_closes_with_1001_and_clears() -> None:
    """close_all() closes all clients with code 1001, swallows errors, and clears registry."""
    manager = ConnectionManager()
    ws1 = FakeWebSocket()
    ws2 = FakeWebSocket(raise_on_close=RuntimeError("close error"))
    await manager.connect(ws1)
    await manager.connect(ws2)

    await manager.close_all(code=1001)
    assert manager.client_count == 0
    assert manager.has_clients is False
    assert ws1.closed is True
    assert ws1.close_code == 1001
    assert ws2.closed is True
    assert ws2.close_code == 1001


@pytest.mark.asyncio
async def test_disconnect_is_idempotent() -> None:
    """Disconnecting an already-disconnected or unknown socket never raises."""
    manager = ConnectionManager()
    ws = FakeWebSocket()
    manager.disconnect(ws)
    await manager.connect(ws)
    manager.disconnect(ws)
    manager.disconnect(ws)
    assert manager.client_count == 0


def test_no_string_built_json() -> None:
    """ws_manager.py and api/ws.py must never build JSON via string interpolation."""
    needle = '{"type"'
    for rel in ("backend/app/services/ws_manager.py", "backend/app/api/ws.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert needle not in text
        assert "f'{" not in text
        assert 'f"{' not in text
