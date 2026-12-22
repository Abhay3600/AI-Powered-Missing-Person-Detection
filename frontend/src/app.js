import { api, getStoredToken, setStoredToken } from "./api.js";
import { createAlertsPage } from "./pages/alerts.js";
import { createAnalyticsPage } from "./pages/analytics.js";
import { createCamerasPage } from "./pages/cameras.js";
import { createDashboardPage } from "./pages/dashboard.js";
import { createPersonsPage } from "./pages/persons.js";
import { createSearchPage } from "./pages/search.js";
import { createTimelinePage } from "./pages/timeline.js";
import { createUploadPage } from "./pages/upload.js";
import { createRouter } from "./router.js";
import { createStore } from "./state.js";
import { clearNode, h, toast } from "./ui.js";
import { createWsClient } from "./ws.js";

function startClock(el) {
  if (!el) return () => {};
  const tick = () => {
    const now = new Date();
    el.textContent = now.toLocaleString();
    el.setAttribute("datetime", now.toISOString());
  };
  tick();
  const id = window.setInterval(tick, 1000);
  return () => window.clearInterval(id);
}

function boot() {
  const store = createStore();
  const viewRoot = document.getElementById("view");
  const titleEl = document.getElementById("page-title");
  const clockEl = document.getElementById("header-clock");
  const activeCamBadge = document.getElementById("badge-active-cameras");
  const unackBadge = document.getElementById("badge-unack-alerts");
  const bellCount = document.getElementById("bell-count");
  const wsStatusEl = document.getElementById("ws-status");
  const wsStatusText = document.getElementById("ws-status-text");

  function updateChrome(state) {
    const activeCams = Number(state.dashboard?.active_cameras ?? 0);
    const unack = Number(state.dashboard?.unacknowledged_alerts ?? 0);
    if (activeCamBadge) activeCamBadge.textContent = String(activeCams);
    if (unackBadge) {
      unackBadge.textContent = String(unack);
      unackBadge.classList.toggle("has-items", unack > 0);
    }
    if (bellCount) bellCount.textContent = String(unack);
    if (wsStatusEl && wsStatusText) {
      const wsState = state.wsState || "connecting";
      wsStatusEl.className = `ws-indicator ws-${wsState}`;
      wsStatusText.textContent = wsState;
    }
  }

  store.subscribe(updateChrome);
  updateChrome(store.get());

  async function refreshSharedData() {
    const tzOffset = -new Date().getTimezoneOffset();
    const results = await Promise.allSettled([
      api.analytics.dashboard(tzOffset),
      api.cameras.list(false),
      api.analytics.recentAlerts(20),
    ]);

    const patch = {};
    let hadError = false;
    let firstMsg = "";
    const keys = ["dashboard", "cameras", "alerts"];
    results.forEach((res, idx) => {
      if (res.status === "fulfilled" && res.value !== null && res.value !== undefined) {
        patch[keys[idx]] = res.value;
      } else if (res.status === "rejected") {
        hadError = true;
        if (!firstMsg) firstMsg = res.reason?.message || "Failed to load data";
      }
    });
    if (Object.keys(patch).length > 0) {
      store.set(patch);
    }
    if (hadError) {
      toast("error", firstMsg);
    }
  }

  const wsClient = createWsClient({
    store,
    onAlertRefresh: () => refreshSharedData(),
  });

  let tokenModalOpen = false;
  function openTokenPrompt(hadTokenBefore) {
    if (tokenModalOpen) return;
    const modalRoot = document.getElementById("modal-root");
    if (!modalRoot) return;
    tokenModalOpen = true;

    const input = h("input", {
      id: "api-token-input",
      type: "password",
      attrs: { placeholder: "Enter API token", autocomplete: "off" },
    });
    const errEl = h("div", {
      class: "field-error",
      text: hadTokenBefore ? "The saved API token was rejected. Please enter a valid token." : "",
    });
    const close = () => {
      tokenModalOpen = false;
      clearNode(modalRoot);
      modalRoot.hidden = true;
    };

    const form = h(
      "form",
      {
        class: "modal-panel",
        attrs: { role: "dialog", "aria-modal": "true", novalidate: "" },
        onSubmit: (evt) => {
          evt.preventDefault();
          const token = input.value.trim();
          if (!token) {
            errEl.textContent = "Please enter a token.";
            input.focus();
            return;
          }
          setStoredToken(token);
          close();
          wsClient.reconnect();
          refreshSharedData();
          window.dispatchEvent(new CustomEvent("traceai:auth-updated"));
        },
      },
      h("h2", { class: "modal-title", text: "API Token Required" }),
      h("div", {
        class: "modal-body",
        text: "This TraceAI server requires an API token. Enter it below to continue.",
      }),
      h("label", { class: "modal-field", attrs: { for: "api-token-input" } }, h("span", { text: "Token *" }), input),
      errEl,
      h(
        "div",
        { class: "modal-actions" },
        h("button", { class: "btn", text: "Cancel", attrs: { type: "button" }, onClick: close }),
        h("button", { class: "btn btn-primary", text: "Save & Retry", attrs: { type: "submit" } }),
      ),
    );
    clearNode(modalRoot);
    modalRoot.appendChild(form);
    modalRoot.hidden = false;
    input.focus();
  }

  window.addEventListener("traceai:auth-required", () => {
    openTokenPrompt(Boolean(getStoredToken()));
  });

  let initialSharedLoadPending = true;
  const ctx = {
    store,
    api,
    refreshSharedData,
    consumeInitialSharedLoad() {
      const pending = initialSharedLoadPending;
      initialSharedLoadPending = false;
      return pending;
    },
  };

  const router = createRouter({
    root: viewRoot,
    titleEl,
    ctx,
    routes: {
      "/": createDashboardPage,
      "/cameras": createCamerasPage,
      "/persons": createPersonsPage,
      "/search": createSearchPage,
      "/timeline": createTimelinePage,
      "/alerts": createAlertsPage,
      "/upload": createUploadPage,
      "/analytics": createAnalyticsPage,
    },
  });

  startClock(clockEl);
  wsClient.connect();
  refreshSharedData();
  router.start();
}

boot();
