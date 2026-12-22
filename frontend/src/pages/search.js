import { api, fetchFaceImageBlobUrl, snapshotUrl } from "../api.js";
import {
  clearNode,
  emptyState,
  h,
  relativeTime,
  toast,
  watchlistBadge,
} from "../ui.js";

function initialsOf(name) {
  const parts = String(name || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (parts.length === 0) return "?";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function formatSearchError(err) {
  const status = err?.status;
  const msg = err?.message || "";
  if (status === 413) {
    return "Image is too large (413). Maximum allowed size is 10 MB.";
  }
  if (status === 422) {
    if (/no face/i.test(msg)) {
      return "No face was detected in this photo. Please try a clearer front-facing image.";
    }
    return `Invalid image (422): ${msg || "could not decode image."}`;
  }
  if (status === 503) {
    return "Face recognition engine is unavailable (503). Wait until the model loads.";
  }
  return msg || "Search failed.";
}

function resultAvatar(item, blobUrls = null) {
  const box = h("div", { class: "avatar avatar-lg" });
  const fallback = initialsOf(item.name);
  box.textContent = fallback;
  if (item.face_image_path) {
    fetchFaceImageBlobUrl(item.person_id)
      .then((objectUrl) => {
        if (!objectUrl) return;
        if (!box.isConnected) {
          URL.revokeObjectURL(objectUrl);
          return;
        }
        if (blobUrls) blobUrls.push(objectUrl);
        const img = h("img", { src: objectUrl, alt: `Face of ${item.name}` });
        img.addEventListener("error", () => {
          URL.revokeObjectURL(objectUrl);
          clearNode(box);
          box.textContent = fallback;
        });
        clearNode(box);
        box.appendChild(img);
      })
      .catch(() => {
        // keep initials fallback
      });
  }
  return box;
}

export function createSearchPage() {
  let destroyed = false;
  let hasSearched = false;
  let results = [];
  let resultsHost = null;
  let onAuthUpdated = null;
  const activeBlobUrls = [];

  function revokeBlobUrls() {
    while (activeBlobUrls.length > 0) {
      URL.revokeObjectURL(activeBlobUrls.pop());
    }
  }

  function renderResults() {
    if (!resultsHost) return;
    clearNode(resultsHost);

    if (!hasSearched) {
      resultsHost.appendChild(
        emptyState("Upload a probe photo to search", "Choose a face image and click Search faces."),
      );
      return;
    }
    if (results.length === 0) {
      resultsHost.appendChild(
        emptyState("No matching profiles found", "No enrolled faces are available in the gallery."),
      );
      return;
    }

    const grid = h("div", { class: "result-grid" });
    for (const item of results) {
      const matchBadge = h("span", {
        class: `chip ${item.is_match ? "chip-active" : "chip-inactive"}`,
        text: item.is_match ? "Match" : "Weak",
      });
      const simPct = `${(Number(item.similarity || 0) * 100).toFixed(1)}%`;
      const simRaw = Number(item.similarity || 0).toFixed(4);

      grid.appendChild(
        h(
          "article",
          { class: "result-card", dataset: { personId: item.person_id } },
          h(
            "div",
            { class: "result-top" },
            resultAvatar(item, activeBlobUrls),
            h(
              "div",
              { class: "list-item-body" },
              h("div", { class: "list-item-title", text: item.name }),
              h("div", { class: "action-row" }, watchlistBadge(item.watchlist_status), matchBadge),
              h("div", { class: "empty-hint", text: `Similarity: ${simPct} (${simRaw})` }),
            ),
          ),
          h(
            "div",
            { class: "result-footer" },
            h(
              "div",
              { class: "empty-hint" },
              item.last_camera_name
                ? `Last seen: ${item.last_camera_name} · ${relativeTime(item.last_seen)}`
                : "No camera sightings yet",
            ),
            item.last_snapshot_path
              ? h("img", {
                  class: "det-thumb",
                  src: snapshotUrl(item.last_snapshot_path),
                  alt: `Latest sighting of ${item.name}`,
                })
              : null,
          ),
        ),
      );
    }
    resultsHost.appendChild(grid);
  }

  return {
    title: "Search",
    render(root) {
      destroyed = false;

      const fileIn = h("input", {
        id: "search-file",
        type: "file",
        attrs: { accept: "image/*" },
        style: { width: "auto" },
      });
      const topSelect = h(
        "select",
        { id: "search-topk", attrs: { "aria-label": "Top results" }, style: { width: "auto" } },
        [3, 5, 10].map((k) =>
          h("option", { value: String(k), text: `Top ${k}`, attrs: { selected: k === 5 ? "" : null } }),
        ),
      );
      const errEl = h("div", { class: "field-error", attrs: { role: "alert" } });
      const submitBtn = h("button", { class: "btn btn-primary", text: "Search faces", attrs: { type: "submit" } });

      const form = h(
        "form",
        {
          class: "card",
          attrs: { novalidate: "" },
          onSubmit: async (evt) => {
            evt.preventDefault();
            const file = fileIn.files?.[0];
            if (!file) {
              errEl.textContent = "Please select a face photo before searching.";
              fileIn.focus();
              return;
            }
            errEl.textContent = "";
            submitBtn.disabled = true;

            const fd = new FormData();
            fd.append("file", file);
            const topK = Number(topSelect.value || 5);
            try {
              const data = await api.persons.searchByImage(fd, topK);
              if (destroyed) return;
              hasSearched = true;
              results = Array.isArray(data) ? data : [];
              renderResults();
            } catch (err) {
              if (!destroyed) toast("error", formatSearchError(err));
            } finally {
              if (!destroyed) submitBtn.disabled = false;
            }
          },
        },
        h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Search by face photo" })),
        h(
          "div",
          { class: "toolbar" },
          h(
            "div",
            { class: "toolbar-group" },
            h("label", { attrs: { for: "search-file" }, class: "empty-hint", text: "Probe image *" }),
            fileIn,
            h("label", { attrs: { for: "search-topk" }, class: "empty-hint", text: "Results" }),
            topSelect,
          ),
          submitBtn,
        ),
        errEl,
      );

      resultsHost = h("section", { class: "card" });
      root.appendChild(form);
      root.appendChild(resultsHost);
      renderResults();

      onAuthUpdated = () => renderResults();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
    },
    destroy() {
      destroyed = true;
      revokeBlobUrls();
      if (onAuthUpdated) {
        window.removeEventListener("traceai:auth-updated", onAuthUpdated);
        onAuthUpdated = null;
      }
    },
  };
}
