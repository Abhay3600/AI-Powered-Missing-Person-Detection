const TOAST_DURATION_MS = 4500;
const TOAST_EXIT_MS = 200;
const MODAL_EXIT_MS = 160;
const ERROR_DEDUP_MS = 10000;
const lastErrorByMessage = new Map();

let modalGen = 0;
let modalCloseTimer = null;
let activeModalEscHandler = null;
let activeModalBackdropHandler = null;
let lastFocusedBeforeModal = null;

export function openModal(panel, { onCancel = null, focusEl = null } = {}) {
  const root = document.getElementById("modal-root");
  if (!root) return null;

  modalGen += 1;
  const gen = modalGen;
  if (modalCloseTimer !== null) {
    window.clearTimeout(modalCloseTimer);
    modalCloseTimer = null;
  }
  if (activeModalEscHandler) {
    document.removeEventListener("keydown", activeModalEscHandler);
    activeModalEscHandler = null;
  }
  if (activeModalBackdropHandler) {
    root.removeEventListener("click", activeModalBackdropHandler);
    activeModalBackdropHandler = null;
  }

  if (root.hidden && document.activeElement instanceof HTMLElement) {
    lastFocusedBeforeModal = document.activeElement;
  }

  clearNode(root);
  root.appendChild(panel);
  root.classList.remove("is-closing", "is-open");
  root.hidden = false;

  const escHandler = (evt) => {
    if (evt.key === "Escape" && modalGen === gen) {
      evt.preventDefault();
      if (typeof onCancel === "function") onCancel();
    }
  };
  const backdropHandler = (evt) => {
    if (evt.target === root && modalGen === gen) {
      if (typeof onCancel === "function") onCancel();
    }
  };
  activeModalEscHandler = escHandler;
  activeModalBackdropHandler = backdropHandler;
  document.addEventListener("keydown", escHandler);
  root.addEventListener("click", backdropHandler);

  window.requestAnimationFrame(() => {
    if (modalGen === gen && !root.hidden) {
      root.classList.add("is-open");
    }
  });

  const target = focusEl || panel.querySelector("input, select, textarea, button");
  if (target && typeof target.focus === "function") {
    target.focus();
  }

  let closed = false;
  return () => {
    if (closed) return;
    closed = true;
    if (modalGen !== gen) return;
    if (activeModalEscHandler) {
      document.removeEventListener("keydown", activeModalEscHandler);
      activeModalEscHandler = null;
    }
    if (activeModalBackdropHandler) {
      root.removeEventListener("click", activeModalBackdropHandler);
      activeModalBackdropHandler = null;
    }
    root.classList.remove("is-open");
    root.classList.add("is-closing");
    const restoreEl = lastFocusedBeforeModal;
    lastFocusedBeforeModal = null;

    modalCloseTimer = window.setTimeout(() => {
      if (modalGen !== gen) return;
      modalCloseTimer = null;
      clearNode(root);
      root.classList.remove("is-closing");
      root.hidden = true;
      if (restoreEl && restoreEl.isConnected && typeof restoreEl.focus === "function") {
        restoreEl.focus();
      }
    }, MODAL_EXIT_MS);
  };
}

export function h(tag, props = null, ...children) {
  const el = document.createElement(tag);
  if (props) {
    for (const [key, value] of Object.entries(props)) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class" || key === "className") {
        el.className = String(value);
      } else if (key === "text") {
        el.textContent = String(value);
      } else if (key === "attrs" && typeof value === "object") {
        for (const [ak, av] of Object.entries(value)) {
          if (av !== undefined && av !== null && av !== false) {
            el.setAttribute(ak, String(av));
          }
        }
      } else if (key === "dataset" && typeof value === "object") {
        for (const [dk, dv] of Object.entries(value)) {
          if (dv !== undefined && dv !== null) {
            el.dataset[dk] = String(dv);
          }
        }
      } else if (key === "style" && typeof value === "object") {
        Object.assign(el.style, value);
      } else if (key.startsWith("on") && typeof value === "function") {
        el.addEventListener(key.slice(2).toLowerCase(), value);
      } else if (value === true) {
        el.setAttribute(key, "");
      } else {
        el.setAttribute(key, String(value));
      }
    }
  }

  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    if (child instanceof Node) {
      el.appendChild(child);
    } else {
      el.appendChild(document.createTextNode(String(child)));
    }
  }
  return el;
}

export function clearNode(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function toast(kind, message) {
  const region = document.getElementById("toast-region");
  if (!region) return;
  const text = String(message || "");
  if (kind === "error") {
    const now = Date.now();
    const prev = lastErrorByMessage.get(text) || 0;
    if (now - prev < ERROR_DEDUP_MS) {
      return;
    }
    lastErrorByMessage.set(text, now);
  }

  let dismissed = false;
  let remainingMs = TOAST_DURATION_MS;
  let timerId = null;
  let timerStartedAt = 0;
  let hovered = false;

  const clearTimer = () => {
    if (timerId !== null) {
      window.clearTimeout(timerId);
      timerId = null;
    }
  };

  const pauseTimer = () => {
    if (timerId === null) return;
    clearTimer();
    remainingMs = Math.max(0, remainingMs - (Date.now() - timerStartedAt));
  };

  const startTimer = () => {
    if (dismissed || hovered || document.hidden || timerId !== null) return;
    if (remainingMs <= 0) {
      dismiss();
      return;
    }
    timerStartedAt = Date.now();
    timerId = window.setTimeout(dismiss, remainingMs);
  };

  const onVisibilityChange = () => {
    if (document.hidden) pauseTimer();
    else startTimer();
  };

  const dismiss = () => {
    if (dismissed) return;
    dismissed = true;
    clearTimer();
    document.removeEventListener("visibilitychange", onVisibilityChange);
    item.classList.add("toast-leaving");
    window.setTimeout(() => item.remove(), TOAST_EXIT_MS);
  };

  const item = h(
    "div",
    { class: `toast toast-${kind}`, attrs: { role: "status" } },
    h("span", { text }),
    h("button", {
      class: "btn",
      text: "×",
      attrs: { type: "button", "aria-label": "Dismiss notification" },
      onClick: dismiss,
    }),
  );

  item.addEventListener("mouseenter", () => {
    hovered = true;
    pauseTimer();
  });
  item.addEventListener("mouseleave", () => {
    hovered = false;
    startTimer();
  });
  item.addEventListener("focusin", () => {
    hovered = true;
    pauseTimer();
  });
  item.addEventListener("focusout", () => {
    if (!item.contains(document.activeElement)) {
      hovered = false;
      startTimer();
    }
  });
  document.addEventListener("visibilitychange", onVisibilityChange);

  region.appendChild(item);
  startTimer();
}

export function confirmModal({ title, body, confirmLabel = "Confirm", cancelLabel = "Cancel", danger = false }) {
  const root = document.getElementById("modal-root");
  if (!root) return Promise.resolve(false);

  return new Promise((resolve) => {
    let close = () => {};
    let settled = false;
    const cleanup = (result) => {
      if (settled) return;
      settled = true;
      close();
      resolve(result);
    };

    const cancelBtn = h("button", {
      class: "btn",
      text: cancelLabel,
      attrs: { type: "button" },
      onClick: () => cleanup(false),
    });
    const confirmBtn = h("button", {
      class: danger ? "btn btn-danger" : "btn btn-primary",
      text: confirmLabel,
      attrs: { type: "button" },
      onClick: () => cleanup(true),
    });
    const panel = h(
      "div",
      { class: "modal-panel", attrs: { role: "dialog", "aria-modal": "true" } },
      h("h2", { class: "modal-title", text: title }),
      h("div", { class: "modal-body", text: body }),
      h("div", { class: "modal-actions" }, cancelBtn, confirmBtn),
    );
    close = openModal(panel, { onCancel: () => cleanup(false), focusEl: danger ? cancelBtn : confirmBtn }) || (() => {});
  });
}

export function formModal({ title, fields = [], submitLabel = "Save", cancelLabel = "Cancel" }) {
  const root = document.getElementById("modal-root");
  if (!root) return Promise.resolve(null);

  return new Promise((resolve) => {
    const inputs = new Map();
    let close = () => {};
    let settled = false;
    const cleanup = (result) => {
      if (settled) return;
      settled = true;
      close();
      resolve(result);
    };

    const fieldNodes = fields.map((field) => {
      const id = `modal-field-${field.name}`;
      let control;
      if (field.type === "select") {
        control = h(
          "select",
          { id, name: field.name, attrs: { required: field.required ? "" : null } },
          (field.options || []).map((opt) =>
            h("option", {
              value: opt.value,
              text: opt.label,
              attrs: { selected: opt.value === field.value ? "" : null },
            }),
          ),
        );
      } else if (field.type === "textarea") {
        control = h("textarea", { id, name: field.name, rows: 3 });
        control.value = field.value ?? "";
      } else {
        control = h("input", {
          id,
          name: field.name,
          type: field.type || "text",
          attrs: {
            placeholder: field.placeholder || null,
            required: field.required ? "" : null,
          },
        });
        control.value = field.value ?? "";
      }
      inputs.set(field.name, control);
      return h("label", { class: "modal-field", attrs: { for: id } }, h("span", { text: field.label }), control);
    });

    const form = h(
      "form",
      {
        class: "modal-panel",
        attrs: { role: "dialog", "aria-modal": "true" },
        onSubmit: (evt) => {
          evt.preventDefault();
          const values = {};
          for (const [name, el] of inputs.entries()) {
            values[name] = el.value;
          }
          cleanup(values);
        },
      },
      h("h2", { class: "modal-title", text: title }),
      ...fieldNodes,
      h(
        "div",
        { class: "modal-actions" },
        h("button", { class: "btn", text: cancelLabel, attrs: { type: "button" }, onClick: () => cleanup(null) }),
        h("button", { class: "btn btn-primary", text: submitLabel, attrs: { type: "submit" } }),
      ),
    );
    const firstInput = inputs.values().next().value || null;
    close = openModal(form, { onCancel: () => cleanup(null), focusEl: firstInput }) || (() => {});
  });
}

export function emptyState(title, hint = "") {
  return h(
    "div",
    { class: "empty-state" },
    h("div", { class: "empty-title", text: title }),
    hint ? h("div", { class: "empty-hint", text: hint }) : null,
  );
}

export function skeleton(lines = 3) {
  return h(
    "div",
    { class: "skeleton-group", attrs: { "aria-hidden": "true" } },
    Array.from({ length: lines }, () => h("div", { class: "skeleton-line" })),
  );
}

export function relativeTime(iso, nowMs = Date.now()) {
  if (!iso) return "—";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "—";
  const diffSec = Math.floor((nowMs - ts) / 1000);
  if (diffSec < 5) return "just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin} min ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr} h ago`;
  const diffDay = Math.floor(diffHr / 24);
  return `${diffDay} d ago`;
}

export function localDateTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "—";
  return d.toLocaleString();
}

export function formatDuration(seconds) {
  if (seconds === null || seconds === undefined || Number.isNaN(Number(seconds))) {
    return "—";
  }
  const total = Math.max(0, Math.round(Number(seconds)));
  const hPart = Math.floor(total / 3600);
  const mPart = Math.floor((total % 3600) / 60);
  const sPart = total % 60;
  if (hPart > 0) {
    return `${hPart}h ${String(mPart).padStart(2, "0")}m ${String(sPart).padStart(2, "0")}s`;
  }
  if (mPart > 0) {
    return `${mPart}m ${String(sPart).padStart(2, "0")}s`;
  }
  return `${sPart}s`;
}

export function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "—";
  }
  return `${Number(value).toFixed(1)}%`;
}

export function statusChip(kind, value) {
  const safeVal = String(value || "unknown").toLowerCase();
  const raw = safeVal.replaceAll("_", " ");
  const label = raw.charAt(0).toUpperCase() + raw.slice(1);
  return h("span", {
    class: `chip chip-${safeVal}`,
    text: label,
    dataset: { kind },
  });
}

export function watchlistBadge(status) {
  return statusChip("watchlist", status || "none");
}

export function severityChip(severity) {
  return statusChip("severity", severity || "low");
}
