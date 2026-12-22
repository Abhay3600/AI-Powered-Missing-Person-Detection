import { wsUrl } from "./api.js";
import { toast } from "./ui.js";

const PING_INTERVAL_MS = 20000;
const RECONNECT_DELAY_MS = 3000;
const ALERT_REFRESH_DEBOUNCE_MS = 1500;

export function createWsClient({ store, onAlertRefresh }) {
  let socket = null;
  let pingTimer = null;
  let reconnectTimer = null;
  let alertRefreshTimer = null;
  let stopped = false;

  function clearTimers() {
    if (pingTimer !== null) {
      window.clearInterval(pingTimer);
      pingTimer = null;
    }
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (alertRefreshTimer !== null) {
      window.clearTimeout(alertRefreshTimer);
      alertRefreshTimer = null;
    }
  }

  function scheduleAlertRefresh() {
    if (alertRefreshTimer !== null) return;
    alertRefreshTimer = window.setTimeout(() => {
      alertRefreshTimer = null;
      if (typeof onAlertRefresh === "function") {
        onAlertRefresh();
      }
    }, ALERT_REFRESH_DEBOUNCE_MS);
  }

  function handleMessage(raw) {
    let msg;
    try {
      msg = JSON.parse(raw);
    } catch {
      return;
    }
    if (!msg || typeof msg !== "object") return;

    if (msg.type === "frame" && msg.camera_id !== undefined && typeof msg.frame_b64 === "string") {
      const dataUrl = `data:image/jpeg;base64,${msg.frame_b64}`;
      store.update((prev) => ({
        ...prev,
        liveFrames: {
          ...prev.liveFrames,
          [msg.camera_id]: {
            dataUrl,
            fps: Number(msg.fps || 0),
            detections: Number(msg.detections || 0),
            running: true,
          },
        },
      }));
      return;
    }

    if (msg.type === "alert" && msg.data && typeof msg.data === "object") {
      const data = msg.data;
      const incoming = {
        id: data.alert_id,
        person_id: data.person_id ?? null,
        person_name: data.person_name ?? null,
        camera_id: data.camera_id ?? null,
        camera_name: data.camera_name ?? null,
        severity: data.severity || "high",
        title: data.person_name ? `Watchlist Match: ${data.person_name}` : "Watchlist Alert",
        message: data.message || "Watchlist alert triggered",
        snapshot_path: data.snapshot_path ?? null,
        is_acknowledged: false,
        acknowledged_at: null,
        triggered_at: new Date().toISOString(),
      };
      store.update((prev) => ({
        ...prev,
        alerts: [incoming, ...prev.alerts.filter((a) => a.id !== incoming.id)],
        dashboard: {
          ...prev.dashboard,
          unacknowledged_alerts: Number(prev.dashboard.unacknowledged_alerts || 0) + 1,
          alerts_today: Number(prev.dashboard.alerts_today || 0) + 1,
        },
      }));
      toast("alert", incoming.message);
      scheduleAlertRefresh();
    }
  }

  function scheduleReconnect() {
    if (stopped || reconnectTimer !== null) return;
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = null;
      connect();
    }, RECONNECT_DELAY_MS);
  }

  function connect() {
    if (stopped) return;
    store.set({ wsState: "connecting" });

    let ws;
    try {
      ws = new WebSocket(wsUrl());
    } catch {
      store.set({ wsState: "error" });
      scheduleReconnect();
      return;
    }
    socket = ws;

    ws.addEventListener("open", () => {
      if (socket !== ws || stopped) return;
      store.set({ wsState: "connected" });
      if (pingTimer !== null) window.clearInterval(pingTimer);
      pingTimer = window.setInterval(() => {
        if (ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "ping", timestamp: new Date().toISOString() }));
        }
      }, PING_INTERVAL_MS);
    });

    ws.addEventListener("message", (evt) => {
      if (socket !== ws || stopped) return;
      if (typeof evt.data === "string") {
        handleMessage(evt.data);
      }
    });

    ws.addEventListener("error", () => {
      if (socket !== ws || stopped) return;
      store.set({ wsState: "error" });
    });

    ws.addEventListener("close", () => {
      if (socket !== ws) return;
      socket = null;
      if (pingTimer !== null) {
        window.clearInterval(pingTimer);
        pingTimer = null;
      }
      if (!stopped) {
        store.set({ wsState: "disconnected" });
        scheduleReconnect();
      }
    });
  }

  function stop() {
    stopped = true;
    clearTimers();
    if (socket !== null) {
      const ws = socket;
      socket = null;
      try {
        ws.close(1000, "page unload");
      } catch {
        // ignore close error on unload
      }
    }
  }

  function reconnect() {
    stopped = false;
    clearTimers();
    if (socket !== null) {
      const prev = socket;
      socket = null;
      try {
        prev.close(1000, "reconnect");
      } catch {
        // ignore close error
      }
    }
    connect();
  }

  window.addEventListener("pagehide", stop);
  window.addEventListener("beforeunload", stop);

  return { connect, stop, reconnect };
}
