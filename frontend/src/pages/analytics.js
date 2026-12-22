import { api } from "../api.js";
import { barChart } from "../charts.js";
import {
  clearNode,
  emptyState,
  h,
  relativeTime,
  skeleton,
  statusChip,
  toast,
  watchlistBadge,
} from "../ui.js";

function formatLabel(iso, granularity) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  if (granularity === "day") {
    return d.toLocaleDateString([], { month: "short", day: "numeric" });
  }
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function createAnalyticsPage() {
  let destroyed = false;
  let onAuthUpdated = null;

  let granularity = "hour";
  let hours = 24;
  let watchlistDays = 7;

  let timelineBuckets = [];
  let cameraRows = [];
  let watchlistRows = [];

  let chartHost = null;
  let cameraHost = null;
  let watchlistHost = null;
  let initialLoading = true;

  function renderChart() {
    if (!chartHost) return;
    barChart(chartHost, timelineBuckets, {
      labelFormatter: (iso) => formatLabel(iso, granularity),
      height: 240,
      emptyMessage: "No detections in this period",
    });
  }

  function renderCameraTable() {
    if (!cameraHost) return;
    clearNode(cameraHost);
    if (cameraRows.length === 0) {
      cameraHost.appendChild(emptyState("No camera activity", "Add cameras to track detection summaries."));
      return;
    }
    const rows = cameraRows.map((c) =>
      h(
        "tr",
        null,
        h("td", { text: c.name }),
        h("td", null, statusChip("camera", c.status)),
        h("td", { text: c.zone || "—" }),
        h("td", { text: c.location || "—" }),
        h("td", { text: String(c.detections ?? 0) }),
        h("td", { text: String(c.watchlist_hits ?? 0) }),
      ),
    );
    cameraHost.appendChild(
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
              h("th", { text: "Camera" }),
              h("th", { text: "Status" }),
              h("th", { text: "Zone" }),
              h("th", { text: "Location" }),
              h("th", { text: "Detections" }),
              h("th", { text: "Hits" }),
            ),
          ),
          h("tbody", null, rows),
        ),
      ),
    );
  }

  function renderWatchlistTable() {
    if (!watchlistHost) return;
    clearNode(watchlistHost);
    if (watchlistRows.length === 0) {
      watchlistHost.appendChild(
        emptyState("No watchlisted persons", "Register watchlisted profiles to see rankings."),
      );
      return;
    }
    const rows = watchlistRows.map((w, idx) =>
      h(
        "tr",
        null,
        h("td", { text: String(idx + 1) }),
        h("td", { text: w.name }),
        h("td", null, watchlistBadge(w.status)),
        h("td", { text: String(w.detection_count ?? 0) }),
        h("td", { text: w.last_camera || "—" }),
        h("td", { text: relativeTime(w.last_seen) }),
      ),
    );
    watchlistHost.appendChild(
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
              h("th", { text: "#" }),
              h("th", { text: "Person" }),
              h("th", { text: "Status" }),
              h("th", { text: "Detections" }),
              h("th", { text: "Last camera" }),
              h("th", { text: "Last seen" }),
            ),
          ),
          h("tbody", null, rows),
        ),
      ),
    );
  }

  async function loadAll() {
    if (initialLoading) {
      if (chartHost) {
        clearNode(chartHost);
        chartHost.appendChild(skeleton(4));
      }
      if (cameraHost) {
        clearNode(cameraHost);
        cameraHost.appendChild(skeleton(3));
      }
      if (watchlistHost) {
        clearNode(watchlistHost);
        watchlistHost.appendChild(skeleton(3));
      }
    }
    const tzOffset = -new Date().getTimezoneOffset();
    const results = await Promise.allSettled([
      api.analytics.detectionTimeline(hours, granularity, tzOffset),
      api.analytics.cameraActivity(hours, false),
      api.analytics.watchlistActivity(watchlistDays),
    ]);
    if (destroyed) return;
    initialLoading = false;

    let firstErr = "";
    if (results[0].status === "fulfilled") {
      timelineBuckets = Array.isArray(results[0].value) ? results[0].value : [];
    } else {
      firstErr = firstErr || results[0].reason?.message || "Failed to load detection timeline";
    }
    if (results[1].status === "fulfilled") {
      cameraRows = Array.isArray(results[1].value) ? results[1].value : [];
    } else {
      firstErr = firstErr || results[1].reason?.message || "Failed to load camera activity";
    }
    if (results[2].status === "fulfilled") {
      watchlistRows = Array.isArray(results[2].value) ? results[2].value : [];
    } else {
      firstErr = firstErr || results[2].reason?.message || "Failed to load watchlist ranking";
    }

    renderChart();
    renderCameraTable();
    renderWatchlistTable();
    if (firstErr) toast("error", firstErr);
  }

  return {
    title: "Analytics",
    render(root) {
      destroyed = false;

      const granSelect = h(
        "select",
        {
          id: "an-granularity",
          attrs: { "aria-label": "Chart granularity" },
          onChange: (evt) => {
            granularity = evt.target.value;
            if (granularity === "day" && hours < 72) {
              hours = 168;
              hoursSelect.value = "168";
            }
            loadAll();
          },
        },
        h("option", { value: "hour", text: "Hourly" }),
        h("option", { value: "day", text: "Daily" }),
      );
      const hoursSelect = h(
        "select",
        {
          id: "an-hours",
          attrs: { "aria-label": "Detection window" },
          onChange: (evt) => {
            hours = Number(evt.target.value || 24);
            loadAll();
          },
        },
        h("option", { value: "24", text: "Last 24 hours" }),
        h("option", { value: "72", text: "Last 3 days" }),
        h("option", { value: "168", text: "Last 7 days" }),
      );
      const wlSelect = h(
        "select",
        {
          id: "an-days",
          attrs: { "aria-label": "Watchlist window" },
          onChange: (evt) => {
            watchlistDays = Number(evt.target.value || 7);
            loadAll();
          },
        },
        h("option", { value: "7", text: "Watchlist: 7 days" }),
        h("option", { value: "14", text: "Watchlist: 14 days" }),
        h("option", { value: "30", text: "Watchlist: 30 days" }),
      );

      root.appendChild(
        h("div", { class: "toolbar" }, h("div", { class: "toolbar-group" }, granSelect, hoursSelect, wlSelect)),
      );

      chartHost = h("div", { class: "chart-container" });
      cameraHost = h("div");
      watchlistHost = h("div");

      root.appendChild(
        h(
          "section",
          { class: "card" },
          h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Detection timeline" })),
          chartHost,
        ),
      );
      root.appendChild(
        h(
          "div",
          { class: "dashboard-row" },
          h(
            "section",
            { class: "card" },
            h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Camera activity" })),
            cameraHost,
          ),
          h(
            "section",
            { class: "card" },
            h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Watchlist ranking" })),
            watchlistHost,
          ),
        ),
      );

      loadAll();
      onAuthUpdated = () => loadAll();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
    },
    destroy() {
      destroyed = true;
      if (onAuthUpdated) {
        window.removeEventListener("traceai:auth-updated", onAuthUpdated);
        onAuthUpdated = null;
      }
    },
  };
}
