import { api, snapshotUrl } from "../api.js";
import {
  clearNode,
  emptyState,
  h,
  localDateTime,
  relativeTime,
  severityChip,
  skeleton,
  toast,
} from "../ui.js";

export function createAlertsPage() {
  let destroyed = false;
  let pageCtx = null;
  let onAuthUpdated = null;

  let alerts = [];
  let severityFilter = "";
  let unackOnly = false;
  let listHost = null;
  let initialLoading = true;

  function renderAlerts() {
    if (!listHost) return;
    clearNode(listHost);
    const visible = unackOnly ? alerts.filter((a) => !a.is_acknowledged) : alerts;
    if (visible.length === 0) {
      listHost.appendChild(
        emptyState(
          "No alerts found",
          unackOnly || severityFilter
            ? "Try adjusting your filters."
            : "Watchlist match alerts will appear here.",
        ),
      );
      return;
    }

    const list = h("div", { class: "alert-list" });
    for (const alert of visible) {
      const ackControl = alert.is_acknowledged
        ? h("span", {
            class: "chip chip-active",
            text: alert.acknowledged_at ? `Ack · ${relativeTime(alert.acknowledged_at)}` : "Acknowledged",
            attrs: { title: localDateTime(alert.acknowledged_at) },
          })
        : h("button", {
            class: "btn btn-primary",
            text: "Acknowledge",
            dataset: { alertId: alert.id },
            attrs: { type: "button" },
            onClick: (evt) => handleAcknowledge(alert, evt.currentTarget),
          });
      const ackSlot = h("div", { class: "alert-action-slot" }, ackControl);

      list.appendChild(
        h(
          "article",
          { class: `alert-item alert-sev-${alert.severity}`, dataset: { alertId: alert.id } },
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
              h("span", { class: "alert-person", text: alert.title || alert.person_name || "Watchlist Alert" }),
              severityChip(alert.severity),
            ),
            h("div", { class: "empty-hint", text: alert.message }),
            h("div", {
              class: "alert-meta",
              text: `${alert.person_name || "Unknown"} · ${alert.camera_name || "Deleted camera"} · ${localDateTime(alert.triggered_at)}`,
            }),
          ),
          ackSlot,
        ),
      );
    }
    listHost.appendChild(list);
  }

  async function loadAlerts() {
    if (initialLoading && listHost) {
      clearNode(listHost);
      listHost.appendChild(skeleton(4));
    }
    try {
      const data = await api.analytics.recentAlerts(100, severityFilter || null, unackOnly);
      if (destroyed) return;
      initialLoading = false;
      alerts = Array.isArray(data) ? data : [];
      renderAlerts();
    } catch (err) {
      if (initialLoading) {
        initialLoading = false;
        renderAlerts();
      }
      if (!destroyed) toast("error", err?.message || "Failed to load alerts");
    }
  }

  async function handleAcknowledge(alert, btn = null) {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Acknowledging…";
    }
    try {
      const updated = await api.analytics.acknowledge(alert.id);
      if (destroyed) return;
      alerts = alerts.map((a) => (a.id === alert.id ? updated : a));
      if (pageCtx?.store) {
        pageCtx.store.update((prev) => ({
          ...prev,
          alerts: prev.alerts.map((a) => (a.id === alert.id ? updated : a)),
          dashboard: {
            ...prev.dashboard,
            unacknowledged_alerts: Math.max(0, Number(prev.dashboard.unacknowledged_alerts || 0) - 1),
          },
        }));
      }
      renderAlerts();
      toast("success", "Alert acknowledged.");
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      if (btn && btn.isConnected) {
        btn.disabled = false;
        btn.textContent = "Acknowledge";
      }
      toast("error", err?.message || "Failed to acknowledge alert");
    }
  }

  return {
    title: "Alerts",
    render(root, ctx) {
      destroyed = false;
      pageCtx = ctx;

      const sevSelect = h(
        "select",
        {
          id: "alerts-severity",
          attrs: { "aria-label": "Filter by severity" },
          onChange: (evt) => {
            severityFilter = evt.target.value;
            loadAlerts();
          },
        },
        [
          ["", "All severities"],
          ["low", "Low"],
          ["medium", "Medium"],
          ["high", "High"],
          ["critical", "Critical"],
        ].map(([val, label]) => h("option", { value: val, text: label })),
      );
      const unackCheck = h("input", {
        id: "alerts-unack",
        type: "checkbox",
        style: { width: "auto" },
        onChange: (evt) => {
          unackOnly = Boolean(evt.target.checked);
          loadAlerts();
        },
      });
      const refreshBtn = h("button", {
        class: "btn",
        text: "Refresh",
        attrs: { type: "button" },
        onClick: () => loadAlerts(),
      });

      const toolbar = h(
        "div",
        { class: "toolbar" },
        h(
          "div",
          { class: "toolbar-group" },
          sevSelect,
          h("label", { class: "toolbar-group", attrs: { for: "alerts-unack" } }, unackCheck, h("span", { class: "empty-hint", text: "Unacknowledged only" })),
        ),
        refreshBtn,
      );

      listHost = h("section", { class: "card" });
      root.appendChild(toolbar);
      root.appendChild(listHost);
      loadAlerts();

      onAuthUpdated = () => loadAlerts();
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
