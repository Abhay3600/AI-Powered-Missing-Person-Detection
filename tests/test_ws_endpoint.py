"""Integration tests for the /ws endpoint using Starlette's sync TestClient."""

import json
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.stubs import StubDetector, StubFaceEngine


def _make_settings(tmp_path: Path, cors_origins: str = "") -> Settings:
    return Settings(
        _env_file=None,
        DATA_DIR=str(tmp_path / "data"),
        CORS_ORIGINS=cors_origins,
    )


def _make_app(tmp_path: Path, cors_origins: str = ""):
    return create_app(
        settings=_make_settings(tmp_path, cors_origins=cors_origins),
        detector=StubDetector(),
        face_engine=StubFaceEngine(),
    )


def test_T20_connected_then_ping_pong(tmp_path: Path) -> None:
    """First message is connected (Z timestamp), ping receives pong (Z timestamp)."""
    app = _make_app(tmp_path)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        connected = json.loads(ws.receive_text())
        assert set(connected.keys()) == {"type", "timestamp"}
        assert connected["type"] == "connected"
        assert connected["timestamp"].endswith("Z")
        assert "+00:00" not in connected["timestamp"]

        ws.send_text(json.dumps({"type": "ping", "timestamp": connected["timestamp"]}))
        pong = json.loads(ws.receive_text())
        assert set(pong.keys()) == {"type", "timestamp"}
        assert pong["type"] == "pong"
        assert pong["timestamp"].endswith("Z")
        assert "+00:00" not in pong["timestamp"]


def test_malicious_payload_cannot_break_json(tmp_path: Path) -> None:
    """Crafted injection fragments are ignored with no echo; subsequent ping still works."""
    app = _make_app(tmp_path)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_text()  # connected

        payloads = [
            '"}, {"type":"alert","data":{"severity":"critical"}} // \\ \n\r',
            json.dumps({"type": 'ping"}, {"type":"alert', "extra": 'quote"\\'}),
            json.dumps({"type": "other", "msg": '"}, {"type":"frame'}),
        ]
        for body in payloads:
            ws.send_text(body)

        ws.send_text(json.dumps({"type": "ping"}))
        reply = json.loads(ws.receive_text())
        assert reply["type"] == "pong"


def test_non_object_json_and_garbage_are_ignored(tmp_path: Path) -> None:
    """Arrays, primitives, invalid JSON, and empty strings are silently ignored."""
    app = _make_app(tmp_path)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_text()  # connected

        for bad in ("[1, 2, 3]", "42", '"hello"', "true", "null", "{invalid", ""):
            ws.send_text(bad)

        ws.send_text(json.dumps({"type": "ping"}))
        reply = json.loads(ws.receive_text())
        assert reply["type"] == "pong"


def test_oversized_message_closes_with_1009(tmp_path: Path) -> None:
    """Messages exceeding 4096 bytes cause close code 1009 and disconnect."""
    app = _make_app(tmp_path)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_text()  # connected
        ws.send_text("a" * 4097)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_text()
        assert exc_info.value.code == 1009


def test_foreign_origin_rejected_and_same_origin_missing_origin_accepted(tmp_path: Path) -> None:
    """Foreign Origin closes with 4403; same-origin, missing Origin, and CORS_ORIGINS connect."""
    app = _make_app(tmp_path, cors_origins="https://allowed.example")
    with TestClient(app) as client:
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws", headers={"origin": "https://evil.example"}),
        ):
            pass
        assert exc_info.value.code == 4403

        with (
            pytest.raises(WebSocketDisconnect) as exc_null,
            client.websocket_connect("/ws", headers={"origin": "null"}),
        ):
            pass
        assert exc_null.value.code == 4403

        with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
            assert json.loads(ws.receive_text())["type"] == "connected"

        with client.websocket_connect("/ws") as ws:
            assert json.loads(ws.receive_text())["type"] == "connected"

        with client.websocket_connect("/ws", headers={"origin": "https://allowed.example"}) as ws:
            assert json.loads(ws.receive_text())["type"] == "connected"


def test_manager_is_on_app_state_and_client_count_tracks_connections(tmp_path: Path) -> None:
    """app.state.ws_manager tracks live connections accurately across connect/disconnect."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        manager = app.state.ws_manager
        assert manager.client_count == 0

        with client.websocket_connect("/ws") as ws1:
            ws1.receive_text()
            assert manager.client_count == 1
            with client.websocket_connect("/ws") as ws2:
                ws2.receive_text()
                assert manager.client_count == 2
            # Wait briefly through context exit cleanup
            assert manager.client_count == 1

        assert manager.client_count == 0


def test_shutdown_stops_streams_before_closing_websockets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan shutdown calls stream_manager.stop_all() before ws_manager.close_all()."""
    app = _make_app(tmp_path)
    order: list[str] = []

    with TestClient(app):
        orig_stop_all = app.state.stream_manager.stop_all
        orig_close_all = app.state.ws_manager.close_all

        async def _spy_stop_all() -> None:
            order.append("stop_all")
            await orig_stop_all()

        async def _spy_close_all(code: int = 1001) -> None:
            order.append("close_all")
            await orig_close_all(code=code)

        monkeypatch.setattr(app.state.stream_manager, "stop_all", _spy_stop_all)
        monkeypatch.setattr(app.state.ws_manager, "close_all", _spy_close_all)

    assert order == ["stop_all", "close_all"]


def test_ws_route_is_not_under_api_prefix(tmp_path: Path) -> None:
    """/ws connects; /api/v1/ws is not registered."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            assert json.loads(ws.receive_text())["type"] == "connected"

        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/v1/ws"):
            pass
