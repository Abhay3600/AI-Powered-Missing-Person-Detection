import { api, snapshotUrl } from "../api.js";
import {
  clearNode,
  confirmModal,
  emptyState,
  h,
  openModal,
  relativeTime,
  skeleton,
  statusChip,
  toast,
} from "../ui.js";

const STATS_REFRESH_MS = 5000;
const HEATMAP_W = 20;
const HEATMAP_H = 10;

function todayUtcDate() {
  return new Date().toISOString().slice(0, 10);
}

function formatStartError(err) {
  const status = err?.status;
  const detail = err?.message || "";
  if (status === 400) {
    return "Cannot start camera (400): a stream URL or video file path is required.";
  }
  if (status === 409) {
    return `Cannot start camera (409): ${detail || "stream is already running or max stream limit reached."}`;
  }
  if (status === 502) {
    return "Cannot start camera (502): could not open the stream source. Check the URL or file path.";
  }
  if (status === 503) {
    return "Cannot start camera (503): person detector model is unavailable. Check /api/health.";
  }
  return detail || "Failed to start camera.";
}

function openCameraModal({ title, initial = null, submitLabel = "Save" }) {
  const root = document.getElementById("modal-root");
  if (!root) return Promise.resolve(null);

  return new Promise((resolve) => {
    let close = () => {};
    let settled = false;
    const cleanup = (val) => {
      if (settled) return;
      settled = true;
      close();
      resolve(val);
    };

    const nameIn = h("input", { id: "cam-name", type: "text", attrs: { placeholder: "e.g. Main Lobby" } });
    const urlIn = h("input", { id: "cam-url", type: "text", attrs: { placeholder: "0, rtsp://..., or video path" } });
    const locIn = h("input", { id: "cam-loc", type: "text", attrs: { placeholder: "e.g. Ground floor" } });
    const zoneIn = h("input", { id: "cam-zone", type: "text", attrs: { placeholder: "e.g. Entry" } });
    const fpsIn = h("input", { id: "cam-fps", type: "number", attrs: { min: "1", step: "any" } });
    const resIn = h("input", { id: "cam-res", type: "text", attrs: { placeholder: "1920x1080" } });
    const errEl = h("div", { class: "field-error", attrs: { role: "alert" } });

    nameIn.value = initial?.name ?? "";
    urlIn.value = initial?.stream_url ?? "";
    locIn.value = initial?.location ?? "";
    zoneIn.value = initial?.zone ?? "";
    fpsIn.value = String(initial?.fps ?? 25);
    resIn.value = initial?.resolution ?? "1920x1080";

    const form = h(
      "form",
      {
        class: "modal-panel",
        attrs: { role: "dialog", "aria-modal": "true", novalidate: "" },
        onSubmit: (evt) => {
          evt.preventDefault();
          const name = nameIn.value.trim();
          if (!name) {
            errEl.textContent = "Camera name is required.";
            nameIn.focus();
            return;
          }
          const fpsNum = Number(fpsIn.value || 25);
          if (!Number.isFinite(fpsNum) || fpsNum <= 0) {
            errEl.textContent = "FPS must be a positive number.";
            fpsIn.focus();
            return;
          }
          const resolution = resIn.value.trim() || "1920x1080";
          if (!/^\d{2,5}x\d{2,5}$/.test(resolution)) {
            errEl.textContent = "Resolution must look like 1920x1080.";
            resIn.focus();
            return;
          }
          errEl.textContent = "";
          cleanup({
            name,
            stream_url: urlIn.value.trim() || null,
            location: locIn.value.trim() || null,
            zone: zoneIn.value.trim() || null,
            fps: fpsNum,
            resolution,
          });
        },
      },
      h("h2", { class: "modal-title", text: title }),
      h("label", { class: "modal-field", attrs: { for: "cam-name" } }, h("span", { text: "Name *" }), nameIn),
      h("label", { class: "modal-field", attrs: { for: "cam-url" } }, h("span", { text: "Stream URL / file path" }), urlIn),
      h(
        "div",
        { class: "form-grid" },
        h("label", { class: "modal-field", attrs: { for: "cam-loc" } }, h("span", { text: "Location" }), locIn),
        h("label", { class: "modal-field", attrs: { for: "cam-zone" } }, h("span", { text: "Zone" }), zoneIn),
      ),
      h(
        "div",
        { class: "form-grid" },
        h("label", { class: "modal-field", attrs: { for: "cam-fps" } }, h("span", { text: "FPS" }), fpsIn),
        h("label", { class: "modal-field", attrs: { for: "cam-res" } }, h("span", { text: "Resolution" }), resIn),
      ),
      errEl,
      h(
        "div",
        { class: "modal-actions" },
        h("button", { class: "btn", text: "Cancel", attrs: { type: "button" }, onClick: () => cleanup(null) }),
        h("button", { class: "btn btn-primary", text: submitLabel, attrs: { type: "submit" } }),
      ),
    );

    close = openModal(form, { onCancel: () => cleanup(null), focusEl: nameIn }) || (() => {});
  });
}

export function createCamerasPage() {
  let destroyed = false;
  let unsubscribe = null;
  let statsTimer = null;
  let onAuthUpdated = null;

  let cameras = [];
  let selectedId = null;
  let includeVirtual = false;
  let selectedDate = todayUtcDate();
  let detailStats = { running: false, fps: 0, frame_count: 0 };
  let detailDetections = [];
  let detailHeatmap = [];

  let listEl = null;
  let detailEl = null;
  let previewImgHost = null;
  let previewImgEl = null;
  let previewPlaceholder = null;
  let previewCamId = null;
  let statsHost = null;
  let detectionsHost = null;
  let heatmapHost = null;
  let pageCtx = null;
  let initialLoading = true;

  function selectedCamera() {
    return cameras.find((c) => c.id === selectedId) || null;
  }

  function renderList() {
    if (!listEl) return;
    clearNode(listEl);
    if (cameras.length === 0) {
      listEl.appendChild(emptyState("No cameras yet", "Click Add camera to register a stream or video file."));
      return;
    }
    const stack = h("div", { class: "item-list" });
    for (const cam of cameras) {
      const btn = h(
        "button",
        {
          class: `list-item${cam.id === selectedId ? " selected" : ""}`,
          dataset: { cameraId: cam.id },
          attrs: { type: "button" },
          onClick: () => {
            if (selectedId === cam.id) return;
            selectedId = cam.id;
            renderList();
            renderDetailShell();
            loadSelectedDetails();
          },
        },
        h(
          "div",
          { class: "list-item-body" },
          h("span", { class: "list-item-title", text: cam.name }),
          h("span", { class: "list-item-sub", text: cam.location || cam.zone || "Unspecified location" }),
        ),
        statusChip("camera", cam.status),
      );
      stack.appendChild(btn);
    }
    listEl.appendChild(stack);
  }

  function renderPreviewOnly() {
    if (!previewImgHost) return;
    const cam = selectedCamera();
    if (!cam) {
      previewImgEl = null;
      previewPlaceholder = null;
      previewCamId = null;
      clearNode(previewImgHost);
      return;
    }
    if (previewCamId !== cam.id) {
      previewCamId = cam.id;
      previewImgEl = null;
      previewPlaceholder = h("span", { text: "No live frame" });
      clearNode(previewImgHost);
      previewImgHost.appendChild(previewPlaceholder);
    }
    const live = pageCtx?.store.get().liveFrames?.[cam.id] || null;
    if (live?.dataUrl) {
      if (!previewImgEl) {
        previewImgEl = h("img", { src: live.dataUrl, alt: `${cam.name} live preview` });
        clearNode(previewImgHost);
        previewImgHost.appendChild(previewImgEl);
      } else if (previewImgEl.getAttribute("src") !== live.dataUrl) {
        previewImgEl.src = live.dataUrl;
      }
    } else if (previewImgEl) {
      previewImgEl = null;
      previewPlaceholder = h("span", { text: "No live frame" });
      clearNode(previewImgHost);
      previewImgHost.appendChild(previewPlaceholder);
    }
  }

  function renderStatsOnly() {
    if (!statsHost) return;
    clearNode(statsHost);
    const runText = detailStats.running ? "Yes" : "No";
    statsHost.appendChild(
      h(
        "div",
        { class: "mini-stats" },
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "Running" }),
          h("div", { class: "mini-stat-value", dataset: { camStat: "running" }, text: runText }),
        ),
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "FPS" }),
          h("div", {
            class: "mini-stat-value",
            dataset: { camStat: "fps" },
            text: Number(detailStats.fps || 0).toFixed(1),
          }),
        ),
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "Frames" }),
          h("div", {
            class: "mini-stat-value",
            dataset: { camStat: "frame_count" },
            text: String(detailStats.frame_count ?? 0),
          }),
        ),
      ),
    );
  }

  function renderDetectionsOnly() {
    if (!detectionsHost) return;
    clearNode(detectionsHost);
    if (detailDetections.length === 0) {
      detectionsHost.appendChild(emptyState("No recent detections", "Detections will appear as the camera runs."));
      return;
    }
    const rows = detailDetections.map((det) =>
      h(
        "tr",
        null,
        h(
          "td",
          null,
          det.snapshot_path
            ? h("img", {
                class: "det-thumb",
                src: snapshotUrl(det.snapshot_path),
                alt: det.person_name ? `Snapshot of ${det.person_name}` : "Detection snapshot",
              })
            : "—",
        ),
        h("td", { text: det.person_name || `Unknown (#${det.track_id})` }),
        h("td", { text: `${(Number(det.detector_confidence || 0) * 100).toFixed(0)}%` }),
        h("td", { text: det.match_similarity > 0 ? det.match_similarity.toFixed(2) : "—" }),
        h("td", { text: det.is_watchlist_hit ? "Hit" : "—" }),
        h("td", { text: relativeTime(det.timestamp) }),
      ),
    );
    detectionsHost.appendChild(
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
              h("th", { text: "Snap" }),
              h("th", { text: "Person" }),
              h("th", { text: "Conf" }),
              h("th", { text: "Sim" }),
              h("th", { text: "Hit" }),
              h("th", { text: "Seen" }),
            ),
          ),
          h("tbody", null, rows),
        ),
      ),
    );
  }

  function renderHeatmapOnly() {
    if (!heatmapHost) return;
    clearNode(heatmapHost);
    const map = new Map();
    let maxCount = 0;
    for (const pt of detailHeatmap) {
      const cnt = Number(pt.count || 0);
      map.set(`${pt.grid_x},${pt.grid_y}`, cnt);
      if (cnt > maxCount) maxCount = cnt;
    }

    const grid = h("div", { class: "heatmap-grid", attrs: { role: "img", "aria-label": "20 by 10 detection heatmap" } });
    for (let y = 0; y < HEATMAP_H; y += 1) {
      for (let x = 0; x < HEATMAP_W; x += 1) {
        const cnt = map.get(`${x},${y}`) || 0;
        const alpha = maxCount > 0 && cnt > 0 ? Math.max(0.2, cnt / maxCount) : 0;
        const cell = h("div", {
          class: "heatmap-cell",
          style: alpha > 0 ? { backgroundColor: `rgba(47, 107, 255, ${alpha.toFixed(2)})` } : null,
          attrs: { title: `(${x}, ${y}): ${cnt}` },
          dataset: { gx: x, gy: y, count: cnt },
        });
        grid.appendChild(cell);
      }
    }
    heatmapHost.appendChild(grid);

    if (maxCount === 0) {
      heatmapHost.appendChild(emptyState("No heatmap activity", `No detections recorded for ${selectedDate}.`));
    }
  }

  function renderDetailShell() {
    if (!detailEl) return;
    clearNode(detailEl);
    const cam = selectedCamera();
    if (!cam) {
      previewImgHost = null;
      statsHost = null;
      detectionsHost = null;
      heatmapHost = null;
      detailEl.appendChild(
        h("section", { class: "card" }, emptyState("Select a camera", "Choose a camera from the list to view controls, live preview, detections, and heatmap.")),
      );
      return;
    }

    previewImgHost = h("div", { class: "cam-detail-preview" });
    previewImgEl = null;
    previewPlaceholder = null;
    previewCamId = null;
    statsHost = h("div");
    detectionsHost = h("div");
    heatmapHost = h("div");

    const dateInput = h("input", {
      type: "date",
      attrs: { "aria-label": "Heatmap date" },
      style: { width: "auto" },
      onChange: (evt) => {
        selectedDate = evt.target.value || todayUtcDate();
        loadSelectedHeatmap();
      },
    });
    dateInput.value = selectedDate;

    const headerCard = h(
      "section",
      { class: "card" },
      h(
        "div",
        { class: "card-header" },
        h(
          "div",
          null,
          h("h2", { class: "card-title", text: cam.name }),
          h("div", {
            class: "empty-hint",
            text: `${cam.location || "No location"} · ${cam.zone || "No zone"} · ${cam.stream_url || "No stream URL"}`,
          }),
        ),
        statusChip("camera", cam.status),
      ),
      h(
        "div",
        { class: "action-row" },
        h("button", { class: "btn btn-primary", text: "Start", attrs: { type: "button" }, onClick: (evt) => handleStart(cam, evt.currentTarget) }),
        h("button", { class: "btn", text: "Stop", attrs: { type: "button" }, onClick: (evt) => handleStop(cam, evt.currentTarget) }),
        h("button", { class: "btn", text: "Edit", attrs: { type: "button" }, onClick: () => handleEdit(cam) }),
        h("button", { class: "btn btn-danger", text: "Delete", attrs: { type: "button" }, onClick: (evt) => handleDelete(cam, evt.currentTarget) }),
      ),
    );

    const previewCard = h(
      "section",
      { class: "card" },
      h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Live preview & stats" })),
      previewImgHost,
      h("div", { style: { height: "12px" } }),
      statsHost,
    );

    const detectionsCard = h(
      "section",
      { class: "card" },
      h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Latest 12 detections" })),
      detectionsHost,
    );

    const heatmapCard = h(
      "section",
      { class: "card" },
      h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Heatmap (20×10)" }), dateInput),
      heatmapHost,
    );

    detailEl.appendChild(h("div", { class: "detail-stack" }, headerCard, previewCard, detectionsCard, heatmapCard));

    renderPreviewOnly();
    renderStatsOnly();
    renderDetectionsOnly();
    renderHeatmapOnly();
  }

  async function loadCameras() {
    if (initialLoading && listEl) {
      clearNode(listEl);
      listEl.appendChild(skeleton(4));
    }
    try {
      const list = await api.cameras.list(includeVirtual);
      if (destroyed) return;
      initialLoading = false;
      cameras = Array.isArray(list) ? list : [];
      if (selectedId !== null && !cameras.some((c) => c.id === selectedId)) {
        selectedId = null;
      }
      if (selectedId === null && cameras.length > 0) {
        selectedId = cameras[0].id;
      }
      renderList();
      renderDetailShell();
      if (selectedId !== null) {
        await loadSelectedDetails();
      }
    } catch (err) {
      if (initialLoading) {
        initialLoading = false;
        renderList();
        renderDetailShell();
      }
      if (!destroyed) toast("error", err?.message || "Failed to load cameras");
    }
  }

  async function loadSelectedHeatmap() {
    const cam = selectedCamera();
    if (!cam) return;
    try {
      const pts = await api.cameras.heatmap(cam.id, selectedDate);
      if (destroyed || selectedId !== cam.id) return;
      detailHeatmap = Array.isArray(pts) ? pts : [];
      renderHeatmapOnly();
    } catch (err) {
      if (!destroyed) toast("error", err?.message || "Failed to load heatmap");
    }
  }

  async function loadSelectedDetails() {
    const cam = selectedCamera();
    if (!cam) return;
    const camId = cam.id;
    const results = await Promise.allSettled([
      api.cameras.stats(camId),
      api.cameras.detections(camId, 24, 12),
      api.cameras.heatmap(camId, selectedDate),
    ]);
    if (destroyed || selectedId !== camId) return;

    let firstErr = "";
    if (results[0].status === "fulfilled") {
      detailStats = results[0].value || detailStats;
    } else {
      firstErr = firstErr || results[0].reason?.message || "Failed to load camera stats";
    }
    if (results[1].status === "fulfilled") {
      detailDetections = Array.isArray(results[1].value) ? results[1].value : [];
    } else {
      firstErr = firstErr || results[1].reason?.message || "Failed to load detections";
    }
    if (results[2].status === "fulfilled") {
      detailHeatmap = Array.isArray(results[2].value) ? results[2].value : [];
    } else {
      firstErr = firstErr || results[2].reason?.message || "Failed to load heatmap";
    }

    renderStatsOnly();
    renderDetectionsOnly();
    renderHeatmapOnly();
    if (firstErr) toast("error", firstErr);
  }

  async function handleAdd() {
    const payload = await openCameraModal({ title: "Add camera", submitLabel: "Add camera" });
    if (!payload) return;
    try {
      const created = await api.cameras.create(payload);
      toast("success", `Camera "${created.name}" added.`);
      selectedId = created.id;
      await loadCameras();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", err?.message || "Failed to add camera");
    }
  }

  async function handleEdit(cam) {
    const payload = await openCameraModal({ title: "Edit camera", initial: cam, submitLabel: "Save changes" });
    if (!payload) return;
    try {
      await api.cameras.update(cam.id, payload);
      toast("success", "Camera updated.");
      await loadCameras();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", err?.message || "Failed to update camera");
    }
  }

  async function handleStart(cam, btn = null) {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Starting…";
    }
    try {
      await api.cameras.start(cam.id);
      toast("success", `Started "${cam.name}".`);
      await loadCameras();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", formatStartError(err));
      await loadCameras();
    } finally {
      if (btn && btn.isConnected) {
        btn.disabled = false;
        btn.textContent = "Start";
      }
    }
  }

  async function handleStop(cam, btn = null) {
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Stopping…";
    }
    try {
      await api.cameras.stop(cam.id);
      toast("success", `Stopped "${cam.name}".`);
      await loadCameras();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", err?.message || "Failed to stop camera");
    } finally {
      if (btn && btn.isConnected) {
        btn.disabled = false;
        btn.textContent = "Stop";
      }
    }
  }

  async function handleDelete(cam, btn = null) {
    const ok = await confirmModal({
      title: `Delete "${cam.name}"?`,
      body: "Deleting this camera permanently deletes all detections, timeline events and heatmap data of this camera. Existing alerts will be kept without a camera link.",
      confirmLabel: "Delete camera",
      danger: true,
    });
    if (!ok) return;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Deleting…";
    }
    try {
      await api.cameras.remove(cam.id);
      toast("success", `Deleted "${cam.name}".`);
      if (selectedId === cam.id) {
        selectedId = null;
        detailDetections = [];
        detailHeatmap = [];
        detailStats = { running: false, fps: 0, frame_count: 0 };
      }
      await loadCameras();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", err?.message || "Failed to delete camera");
    } finally {
      if (btn && btn.isConnected) {
        btn.disabled = false;
        btn.textContent = "Delete";
      }
    }
  }

  return {
    title: "Live Cameras",
    render(root, ctx) {
      destroyed = false;
      pageCtx = ctx;

      const virtCheck = h("input", {
        type: "checkbox",
        id: "cam-show-virtual",
        style: { width: "auto" },
        onChange: (evt) => {
          includeVirtual = Boolean(evt.target.checked);
          loadCameras();
        },
      });

      const toolbar = h(
        "div",
        { class: "toolbar" },
        h(
          "label",
          { class: "toolbar-group", attrs: { for: "cam-show-virtual" } },
          virtCheck,
          h("span", { class: "empty-hint", text: "Show uploaded video cameras" }),
        ),
        h("button", { class: "btn btn-primary", text: "Add camera", attrs: { type: "button" }, onClick: handleAdd }),
      );

      listEl = h("aside", { class: "card" });
      detailEl = h("div");

      root.appendChild(toolbar);
      root.appendChild(h("div", { class: "split-layout" }, listEl, detailEl));

      unsubscribe = ctx.store.subscribe(() => renderPreviewOnly());
      loadCameras();
      onAuthUpdated = () => loadCameras();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
      statsTimer = window.setInterval(() => {
        if (!destroyed && selectedId !== null) {
          loadSelectedDetails();
        }
      }, STATS_REFRESH_MS);
    },
    destroy() {
      destroyed = true;
      if (statsTimer !== null) {
        window.clearInterval(statsTimer);
        statsTimer = null;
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
