import { api, snapshotUrl } from "../api.js";
import { barChart } from "../charts.js";
import {
  clearNode,
  emptyState,
  h,
  relativeTime,
  severityChip,
  toast,
  watchlistBadge,
} from "../ui.js";

const REFRESH_INTERVAL_MS = 60000;

function formatHourLabel(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function createDashboardPage() {
  let unsubscribe = null;
  let refreshTimer = null;
  let onAuthUpdated = null;
  let destroyed = false;

  let statEls = null;
  let chartEl = null;
  let previewsEl = null;
  let alertsEl = null;
  let watchlistEl = null;

  function renderStats(stats) {
    if (!statEls) return;
    statEls.total.textContent = String(stats.total_persons ?? 0);
    statEls.watchlisted.textContent = String(stats.watchlisted_persons ?? 0);
    statEls.missing.textContent = String(stats.missing_persons ?? 0);
    statEls.suspects.textContent = String(stats.suspects ?? 0);
    statEls.cameras.textContent = `${stats.active_cameras ?? 0} / ${stats.total_cameras ?? 0}`;
    statEls.detections.textContent = String(stats.detections_today ?? 0);
  }

  function renderChart(buckets) {
    if (!chartEl) return;
    barChart(chartEl, buckets, {
      labelFormatter: formatHourLabel,
      height: 240,
      emptyMessage: "No detections in the last 24 hours",
    });
  }

  function renderPreviews(cameras, liveFrames) {
    if (!previewsEl) return;
    clearNode(previewsEl);
    const nonVirtual = (cameras || []).filter((c) => !c.is_virtual);
    if (nonVirtual.length === 0) {
      previewsEl.appendChild(emptyState("No cameras configured", "Add a camera to view live previews."));
      return;
    }

    const grid = h("div", { class: "preview-grid" });
    for (const cam of nonVirtual) {
      const live = liveFrames?.[cam.id] || null;
      const media = h(
        "div",
        { class: "preview-media" },
        live?.dataUrl
          ? h("img", { src: live.dataUrl, alt: `${cam.name} live preview` })
          : h("span", { text: "No live frame" }),
      );
      const status = live?.running ? "active" : cam.status || "inactive";
      const statusLabel = status.charAt(0).toUpperCase() + status.slice(1);
      const fpsText = live ? `${Number(live.fps || 0).toFixed(1)} fps` : "—";
      grid.appendChild(
        h(
          "article",
          { class: "preview-tile", dataset: { cameraId: cam.id } },
          media,
          h(
            "div",
            { class: "preview-meta" },
            h(
              "div",
              { class: "preview-title-row" },
              h("span", { class: "preview-name", text: cam.name }),
              h("span", { class: `chip chip-${status}`, text: statusLabel }),
            ),
            h(
              "div",
              { class: "preview-sub" },
              h("span", { text: cam.location || cam.zone || "Unspecified location" }),
              h("span", { text: fpsText }),
            ),
          ),
        ),
      );
    }
    previewsEl.appendChild(grid);
  }

  function renderAlerts(alerts) {
    if (!alertsEl) return;
    clearNode(alertsEl);
    const latest = (alerts || []).slice(0, 5);
    if (latest.length === 0) {
      alertsEl.appendChild(emptyState("No recent alerts", "Watchlist matches will appear here."));
      return;
    }
    const list = h("div", { class: "alert-list" });
    for (const alert of latest) {
      list.appendChild(
        h(
          "article",
          { class: "alert-item" },
          alert.snapshot_path
            ? h("img", {
                class: "alert-thumb",
                src: snapshotUrl(alert.snapshot_path),
                alt: alert.person_name ? `Snapshot of ${alert.person_name}` : "Alert snapshot",
              })
            : null,
          h(
            "div",
            { class: "alert-body" },
            h(
              "div",
              { class: "alert-top" },
              h("span", { class: "alert-person", text: alert.person_name || alert.title || "Watchlist match" }),
              severityChip(alert.severity),
            ),
            h("div", {
              class: "alert-meta",
              text: `${alert.camera_name || "Unknown camera"} · ${relativeTime(alert.triggered_at)}`,
            }),
          ),
        ),
      );
    }
    alertsEl.appendChild(list);
  }

  function renderWatchlist(rows) {
    if (!watchlistEl) return;
    clearNode(watchlistEl);
    if (!rows || rows.length === 0) {
      watchlistEl.appendChild(emptyState("No watchlisted persons", "Enroll a watchlisted profile to track activity."));
      return;
    }
    const tbody = h(
      "tbody",
      null,
      rows.slice(0, 8).map((row) =>
        h(
          "tr",
          null,
          h("td", { text: row.name }),
          h("td", null, watchlistBadge(row.status)),
          h("td", { text: String(row.detection_count ?? 0) }),
          h("td", { text: row.last_camera || "—" }),
          h("td", { text: relativeTime(row.last_seen) }),
        ),
      ),
    );
    watchlistEl.appendChild(
      h(
        "div",
        { class: "table-wrap" },
        h(
          "table",
          null,
          h(
            "thead",
            null,
            h(
              "tr",
              null,
              h("th", { text: "Person" }),
              h("th", { text: "Status" }),
              h("th", { text: "Detections" }),
              h("th", { text: "Last camera" }),
              h("th", { text: "Last seen" }),
            ),
          ),
          tbody,
        ),
      ),
    );
  }

  function syncFromState(state) {
    renderStats(state.dashboard);
    renderChart(state.detectionTimeline);
    renderPreviews(state.cameras, state.liveFrames);
    renderAlerts(state.alerts);
    renderWatchlist(state.watchlistActivity);
  }

  async function refreshDashboard(ctx, { includeShared = true } = {}) {
    if (destroyed) return;
    const tzOffset = -new Date().getTimezoneOffset();
    const keys = includeShared
      ? ["dashboard", "detectionTimeline", "watchlistActivity", "cameras", "alerts"]
      : ["detectionTimeline", "watchlistActivity"];
    const calls = includeShared
      ? [
          api.analytics.dashboard(tzOffset),
          api.analytics.detectionTimeline(24, "hour", tzOffset),
          api.analytics.watchlistActivity(7),
          api.cameras.list(false),
          api.analytics.recentAlerts(20),
        ]
      : [
          api.analytics.detectionTimeline(24, "hour", tzOffset),
          api.analytics.watchlistActivity(7),
        ];
    const results = await Promise.allSettled(calls);
    if (destroyed) return;

    const patch = {};
    let hadError = false;
    let firstErrMsg = "";

    results.forEach((res, idx) => {
      if (res.status === "fulfilled" && res.value !== null && res.value !== undefined) {
        patch[keys[idx]] = res.value;
      } else if (res.status === "rejected") {
        hadError = true;
        if (!firstErrMsg) {
          firstErrMsg = res.reason?.message || "Failed to refresh dashboard data";
        }
      }
    });

    if (Object.keys(patch).length > 0) {
      ctx.store.set(patch);
    }
    if (hadError) {
      ctx.store.set({ lastErrorAt: Date.now() });
      toast("error", firstErrMsg);
    }
  }

  return {
    title: "Dashboard",
    render(root, ctx) {
      destroyed = false;

      statEls = {
        total: h("div", { class: "stat-value", dataset: { stat: "total_persons" }, text: "0" }),
        watchlisted: h("div", { class: "stat-value", dataset: { stat: "watchlisted_persons" }, text: "0" }),
        missing: h("div", { class: "stat-value", dataset: { stat: "missing_persons" }, text: "0" }),
        suspects: h("div", { class: "stat-value", dataset: { stat: "suspects" }, text: "0" }),
        cameras: h("div", { class: "stat-value", dataset: { stat: "cameras" }, text: "0 / 0" }),
        detections: h("div", { class: "stat-value", dataset: { stat: "detections_today" }, text: "0" }),
      };

      const statCards = [
        ["Tracked profiles", statEls.total],
        ["Watchlisted", statEls.watchlisted],
        ["Missing", statEls.missing],
        ["Suspects", statEls.suspects],
        ["Cameras", statEls.cameras],
        ["Detections today", statEls.detections],
      ].map(([label, valueEl]) =>
        h("article", { class: "stat-card" }, h("div", { class: "stat-label", text: label }), valueEl),
      );

      chartEl = h("div", { class: "chart-container" });
      previewsEl = h("div");
      alertsEl = h("div");
      watchlistEl = h("div");

      root.appendChild(h("section", { class: "stats-grid", attrs: { "aria-label": "Summary statistics" } }, ...statCards));
      root.appendChild(
        h(
          "section",
          { class: "card" },
          h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Detections (last 24 hours)" })),
          chartEl,
        ),
      );
      root.appendChild(
        h(
          "section",
          { class: "card" },
          h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Camera previews" })),
          previewsEl,
        ),
      );
      root.appendChild(
        h(
          "div",
          { class: "dashboard-row" },
          h(
            "section",
            { class: "card" },
            h(
              "div",
              { class: "card-header" },
              h("h2", { class: "card-title", text: "Recent alerts" }),
              h("a", { href: "/alerts", dataset: { nav: "true" }, text: "View all" }),
            ),
            alertsEl,
          ),
          h(
            "section",
            { class: "card" },
            h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Watchlist activity" })),
            watchlistEl,
          ),
        ),
      );

      syncFromState(ctx.store.get());
      unsubscribe = ctx.store.subscribe(syncFromState);
      const skipShared = Boolean(ctx.consumeInitialSharedLoad && ctx.consumeInitialSharedLoad());
      refreshDashboard(ctx, { includeShared: !skipShared });
      onAuthUpdated = () => refreshDashboard(ctx, { includeShared: false });
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
      refreshTimer = window.setInterval(
        () => refreshDashboard(ctx, { includeShared: true }),
        REFRESH_INTERVAL_MS,
      );
    },
    destroy() {
      destroyed = true;
      if (refreshTimer !== null) {
        window.clearInterval(refreshTimer);
        refreshTimer = null;
      }
      if (onAuthUpdated) {
        window.removeEventListener("traceai:auth-updated", onAuthUpdated);
        onAuthUpdated = null;
      }
      if (unsubscribe) {
        unsubscribe();
        unsubscribe = null;
      }
    },
  };
}
