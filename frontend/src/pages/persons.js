import { api, fetchFaceImageBlobUrl } from "../api.js";
import {
  clearNode,
  confirmModal,
  emptyState,
  formatDuration,
  h,
  localDateTime,
  openModal,
  skeleton,
  toast,
  watchlistBadge,
} from "../ui.js";

const PAGE_LIMIT = 20;
const SEARCH_DEBOUNCE_MS = 250;

const WATCHLIST_OPTIONS = [
  { value: "none", label: "None" },
  { value: "missing", label: "Missing" },
  { value: "suspect", label: "Suspect" },
  { value: "person_of_interest", label: "Person of Interest" },
];

function initialsOf(name) {
  const parts = String(name || "")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (parts.length === 0) return "?";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function formatImageError(err, fallback) {
  const status = err?.status;
  if (status === 413) {
    return "Image is too large (413). Maximum allowed size is 10 MB.";
  }
  if (status === 422) {
    return `Invalid image or input (422): ${err?.message || "check the selected photo and fields."}`;
  }
  if (status === 503) {
    return "Face recognition engine is unavailable (503). Try again later or register without a photo.";
  }
  return err?.message || fallback;
}

function avatarEl(person, large = false, blobUrls = null) {
  const box = h("div", { class: large ? "avatar avatar-lg" : "avatar" });
  const fallbackText = initialsOf(person?.name);
  box.textContent = fallbackText;
  if (person?.face_image_path) {
    fetchFaceImageBlobUrl(person.id)
      .then((objectUrl) => {
        if (!objectUrl) return;
        if (!box.isConnected) {
          URL.revokeObjectURL(objectUrl);
          return;
        }
        if (blobUrls) blobUrls.push(objectUrl);
        const img = h("img", {
          src: objectUrl,
          alt: `Face of ${person.name}`,
        });
        img.addEventListener("error", () => {
          URL.revokeObjectURL(objectUrl);
          clearNode(box);
          box.textContent = fallbackText;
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

function openPersonModal({ title, initial = null, includePhoto = false, submitLabel = "Save" }) {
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

    const nameIn = h("input", { id: "per-name", type: "text", attrs: { placeholder: "Full name" } });
    const aliasIn = h("input", { id: "per-alias", type: "text", attrs: { placeholder: "Optional alias" } });
    const ageIn = h("input", { id: "per-age", type: "number", attrs: { min: "0", max: "120" } });
    const statusIn = h(
      "select",
      { id: "per-status" },
      WATCHLIST_OPTIONS.map((o) => h("option", { value: o.value, text: o.label })),
    );
    const descIn = h("textarea", { id: "per-desc", rows: 3 });
    const photoIn = includePhoto
      ? h("input", { id: "per-photo", type: "file", attrs: { accept: "image/*" } })
      : null;
    const errEl = h("div", { class: "field-error", attrs: { role: "alert" } });

    nameIn.value = initial?.name ?? "";
    aliasIn.value = initial?.alias ?? "";
    ageIn.value = initial?.age !== null && initial?.age !== undefined ? String(initial.age) : "";
    statusIn.value = initial?.watchlist_status ?? "none";
    descIn.value = initial?.description ?? "";

    const form = h(
      "form",
      {
        class: "modal-panel",
        attrs: { role: "dialog", "aria-modal": "true", novalidate: "" },
        onSubmit: (evt) => {
          evt.preventDefault();
          const name = nameIn.value.trim();
          if (!name) {
            errEl.textContent = "Person name is required.";
            nameIn.focus();
            return;
          }
          if (name.length > 200) {
            errEl.textContent = "Name must be at most 200 characters.";
            nameIn.focus();
            return;
          }
          const rawAge = ageIn.value.trim();
          let age = null;
          if (rawAge !== "") {
            const parsed = Number(rawAge);
            if (!Number.isInteger(parsed) || parsed < 0 || parsed > 120) {
              errEl.textContent = "Age must be a whole number between 0 and 120.";
              ageIn.focus();
              return;
            }
            age = parsed;
          }
          errEl.textContent = "";
          cleanup({
            name,
            alias: aliasIn.value.trim() || null,
            age,
            description: descIn.value.trim() || null,
            watchlist_status: statusIn.value,
            photo: photoIn?.files?.[0] || null,
          });
        },
      },
      h("h2", { class: "modal-title", text: title }),
      h("label", { class: "modal-field", attrs: { for: "per-name" } }, h("span", { text: "Name *" }), nameIn),
      h(
        "div",
        { class: "form-grid" },
        h("label", { class: "modal-field", attrs: { for: "per-alias" } }, h("span", { text: "Alias" }), aliasIn),
        h("label", { class: "modal-field", attrs: { for: "per-age" } }, h("span", { text: "Age" }), ageIn),
      ),
      h("label", { class: "modal-field", attrs: { for: "per-status" } }, h("span", { text: "Watchlist status" }), statusIn),
      h("label", { class: "modal-field", attrs: { for: "per-desc" } }, h("span", { text: "Description" }), descIn),
      photoIn
        ? h("label", { class: "modal-field", attrs: { for: "per-photo" } }, h("span", { text: "Face photo (optional)" }), photoIn)
        : null,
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

function openEnrollModal(personName) {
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

    const fileIn = h("input", { id: "enroll-file", type: "file", attrs: { accept: "image/*" } });
    const errEl = h("div", { class: "field-error", attrs: { role: "alert" } });

    const form = h(
      "form",
      {
        class: "modal-panel",
        attrs: { role: "dialog", "aria-modal": "true", novalidate: "" },
        onSubmit: (evt) => {
          evt.preventDefault();
          const file = fileIn.files?.[0];
          if (!file) {
            errEl.textContent = "Please choose a face photo before uploading.";
            fileIn.focus();
            return;
          }
          cleanup(file);
        },
      },
      h("h2", { class: "modal-title", text: `Update face photo for ${personName}` }),
      h("label", { class: "modal-field", attrs: { for: "enroll-file" } }, h("span", { text: "Face photo *" }), fileIn),
      errEl,
      h(
        "div",
        { class: "modal-actions" },
        h("button", { class: "btn", text: "Cancel", attrs: { type: "button" }, onClick: () => cleanup(null) }),
        h("button", { class: "btn btn-primary", text: "Upload photo", attrs: { type: "submit" } }),
      ),
    );

    close = openModal(form, { onCancel: () => cleanup(null), focusEl: fileIn }) || (() => {});
  });
}

export function createPersonsPage() {
  let destroyed = false;
  let searchTimer = null;
  let onAuthUpdated = null;
  let pageCtx = null;

  let persons = [];
  let selectedId = null;
  let selectedTimeline = [];
  let searchText = "";
  let watchlistFilter = "";
  let offset = 0;

  let listEl = null;
  let detailEl = null;
  let timelineHost = null;
  let initialLoading = true;
  const activeBlobUrls = [];

  function revokeBlobUrls() {
    while (activeBlobUrls.length > 0) {
      URL.revokeObjectURL(activeBlobUrls.pop());
    }
  }

  function selectedPerson() {
    return persons.find((p) => p.id === selectedId) || null;
  }

  function renderList() {
    if (!listEl) return;
    clearNode(listEl);

    if (persons.length === 0) {
      listEl.appendChild(
        emptyState(
          "No persons found",
          searchText || watchlistFilter
            ? "Try clearing your search or watchlist filter."
            : "Click Register person to add a profile.",
        ),
      );
    } else {
      const stack = h("div", { class: "item-list" });
      for (const person of persons) {
        stack.appendChild(
          h(
            "button",
            {
              class: `list-item${person.id === selectedId ? " selected" : ""}`,
              dataset: { personId: person.id },
              attrs: { type: "button" },
              onClick: () => {
                if (selectedId === person.id) return;
                selectedId = person.id;
                renderList();
                renderDetail();
                loadTimeline(person.id);
              },
            },
            avatarEl(person, false, activeBlobUrls),
            h(
              "div",
              { class: "list-item-body" },
              h("span", { class: "list-item-title", text: person.name }),
              h("span", { class: "list-item-sub", text: person.alias || (person.has_embedding ? "Face enrolled" : "No face photo") }),
            ),
            watchlistBadge(person.watchlist_status),
          ),
        );
      }
      listEl.appendChild(stack);
    }

    const pageNum = Math.floor(offset / PAGE_LIMIT) + 1;
    const prevBtn = h("button", {
      class: "btn",
      text: "Prev",
      attrs: { type: "button", disabled: offset <= 0 ? true : false },
      onClick: () => {
        offset = Math.max(0, offset - PAGE_LIMIT);
        loadPersons();
      },
    });
    const nextBtn = h("button", {
      class: "btn",
      text: "Next",
      attrs: { type: "button", disabled: persons.length < PAGE_LIMIT ? true : false },
      onClick: () => {
        offset += PAGE_LIMIT;
        loadPersons();
      },
    });
    listEl.appendChild(
      h("div", { class: "pagination-row" }, prevBtn, h("span", { text: `Page ${pageNum}` }), nextBtn),
    );
  }

  function renderTimelineOnly() {
    if (!timelineHost) return;
    clearNode(timelineHost);
    if (selectedTimeline.length === 0) {
      timelineHost.appendChild(emptyState("No timeline events", "Appearances on cameras will appear here."));
      return;
    }
    const last5 = selectedTimeline.slice(-5).reverse();
    const rows = last5.map((ev) =>
      h(
        "tr",
        null,
        h("td", { text: ev.camera_name || `Camera ${ev.camera_id}` }),
        h("td", { text: localDateTime(ev.entered_at) }),
        h("td", { text: ev.exited_at ? localDateTime(ev.exited_at) : "Active" }),
        h("td", { text: formatDuration(ev.duration_seconds) }),
        h("td", { text: Number(ev.mean_similarity || 0).toFixed(2) }),
      ),
    );
    timelineHost.appendChild(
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
              h("th", { text: "Entered" }),
              h("th", { text: "Exited" }),
              h("th", { text: "Duration" }),
              h("th", { text: "Sim" }),
            ),
          ),
          h("tbody", null, rows),
        ),
      ),
    );
  }

  function renderDetail() {
    if (!detailEl) return;
    clearNode(detailEl);
    const person = selectedPerson();
    if (!person) {
      timelineHost = null;
      detailEl.appendChild(
        h("section", { class: "card" }, emptyState("Select a person", "Choose a profile from the list to view details, face photo, and recent sightings.")),
      );
      return;
    }

    timelineHost = h("div");
    const faceLabel = person.has_embedding ? "Replace face photo" : "Add face photo";
    const metaParts = [];
    if (person.alias) metaParts.push(`Alias: ${person.alias}`);
    if (person.age !== null && person.age !== undefined) metaParts.push(`Age: ${person.age}`);

    const profileCard = h(
      "section",
      { class: "card" },
      h(
        "div",
        { class: "profile-header" },
        avatarEl(person, true, activeBlobUrls),
        h(
          "div",
          { class: "profile-meta" },
          h("h2", { class: "profile-name", text: person.name }),
          metaParts.length > 0 ? h("div", { class: "empty-hint", text: metaParts.join(" · ") }) : null,
          h("div", null, watchlistBadge(person.watchlist_status)),
        ),
      ),
      h("p", {
        class: "modal-body",
        style: { margin: "12px 0" },
        text: person.description || "No description provided.",
      }),
      h(
        "div",
        { class: "action-row" },
        h("button", { class: "btn btn-primary", text: "Edit", attrs: { type: "button" }, onClick: () => handleEdit(person) }),
        h("button", { class: "btn", text: faceLabel, attrs: { type: "button" }, onClick: () => handleEnroll(person) }),
        h("button", { class: "btn btn-danger", text: "Delete", attrs: { type: "button" }, onClick: () => handleDelete(person) }),
      ),
    );

    const tlCard = h(
      "section",
      { class: "card" },
      h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Last 5 timeline events" })),
      timelineHost,
    );

    detailEl.appendChild(h("div", { class: "detail-stack" }, profileCard, tlCard));
    renderTimelineOnly();
  }

  async function loadPersons() {
    if (initialLoading && listEl) {
      clearNode(listEl);
      listEl.appendChild(skeleton(4));
    }
    try {
      const list = await api.persons.list({
        search: searchText.trim() || undefined,
        watchlist: watchlistFilter || undefined,
        limit: PAGE_LIMIT,
        offset,
      });
      if (destroyed) return;
      initialLoading = false;
      persons = Array.isArray(list) ? list : [];
      if (selectedId !== null && !persons.some((p) => p.id === selectedId)) {
        selectedId = null;
        selectedTimeline = [];
      }
      if (selectedId === null && persons.length > 0) {
        selectedId = persons[0].id;
      }
      renderList();
      renderDetail();
      if (selectedId !== null) {
        await loadTimeline(selectedId);
      }
    } catch (err) {
      if (initialLoading) {
        initialLoading = false;
        renderList();
        renderDetail();
      }
      if (!destroyed) toast("error", err?.message || "Failed to load persons");
    }
  }

  async function loadTimeline(personId) {
    try {
      const res = await api.persons.timeline(personId);
      if (destroyed || selectedId !== personId) return;
      selectedTimeline = Array.isArray(res?.events) ? res.events : [];
      renderTimelineOnly();
    } catch (err) {
      if (!destroyed) toast("error", err?.message || "Failed to load timeline");
    }
  }

  async function handleRegister() {
    const result = await openPersonModal({
      title: "Register person",
      includePhoto: true,
      submitLabel: "Register",
    });
    if (!result) return;

    const form = new FormData();
    form.append("name", result.name);
    if (result.alias) form.append("alias", result.alias);
    if (result.age !== null) form.append("age", String(result.age));
    if (result.description) form.append("description", result.description);
    form.append("watchlist_status", result.watchlist_status);
    if (result.photo) form.append("face_photo", result.photo);

    try {
      const created = await api.persons.create(form);
      if (created?.warning === "no_face_detected") {
        toast("warning", "Person registered, but no face was detected in the photo. You can add a clearer face photo later.");
      } else {
        toast("success", `Registered "${created.name}".`);
      }
      selectedId = created.id;
      offset = 0;
      await loadPersons();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", formatImageError(err, "Failed to register person."));
    }
  }

  async function handleEdit(person) {
    const result = await openPersonModal({
      title: `Edit ${person.name}`,
      initial: person,
      includePhoto: false,
      submitLabel: "Save changes",
    });
    if (!result) return;
    try {
      await api.persons.update(person.id, {
        name: result.name,
        alias: result.alias,
        age: result.age,
        description: result.description,
        watchlist_status: result.watchlist_status,
      });
      toast("success", "Person updated.");
      await loadPersons();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", formatImageError(err, "Failed to update person."));
    }
  }

  async function handleEnroll(person) {
    const file = await openEnrollModal(person.name);
    if (!file) return;
    const form = new FormData();
    form.append("face_photo", file);
    try {
      await api.persons.enrollFace(person.id, form);
      toast("success", `Face photo updated for "${person.name}".`);
      await loadPersons();
    } catch (err) {
      toast("error", formatImageError(err, "Failed to update face photo."));
    }
  }

  async function handleDelete(person) {
    const ok = await confirmModal({
      title: `Delete "${person.name}"?`,
      body: "This removes the person from the active registry and deletes their face embedding so they will no longer be matched.",
      confirmLabel: "Delete person",
      danger: true,
    });
    if (!ok) return;
    try {
      await api.persons.remove(person.id);
      toast("success", `Deleted "${person.name}".`);
      if (selectedId === person.id) {
        selectedId = null;
        selectedTimeline = [];
      }
      await loadPersons();
      if (pageCtx?.refreshSharedData) pageCtx.refreshSharedData();
    } catch (err) {
      toast("error", err?.message || "Failed to delete person");
    }
  }

  return {
    title: "Persons",
    render(root, ctx) {
      destroyed = false;
      pageCtx = ctx;

      const searchInput = h("input", {
        type: "search",
        id: "persons-search",
        attrs: { placeholder: "Search name or alias...", "aria-label": "Search persons" },
        onInput: (evt) => {
          searchText = evt.target.value;
          offset = 0;
          if (searchTimer !== null) window.clearTimeout(searchTimer);
          searchTimer = window.setTimeout(() => {
            searchTimer = null;
            loadPersons();
          }, SEARCH_DEBOUNCE_MS);
        },
      });
      searchInput.value = searchText;

      const filterSelect = h(
        "select",
        {
          id: "persons-watchlist",
          attrs: { "aria-label": "Filter by watchlist status" },
          onChange: (evt) => {
            watchlistFilter = evt.target.value;
            offset = 0;
            loadPersons();
          },
        },
        h("option", { value: "", text: "All statuses" }),
        WATCHLIST_OPTIONS.map((o) => h("option", { value: o.value, text: o.label })),
      );
      filterSelect.value = watchlistFilter;

      const toolbar = h(
        "div",
        { class: "toolbar" },
        h("div", { class: "toolbar-group" }, searchInput, filterSelect),
        h("button", { class: "btn btn-primary", text: "Register person", attrs: { type: "button" }, onClick: handleRegister }),
      );

      listEl = h("aside", { class: "card" });
      detailEl = h("div");

      root.appendChild(toolbar);
      root.appendChild(h("div", { class: "split-layout" }, listEl, detailEl));

      loadPersons();
      onAuthUpdated = () => loadPersons();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
    },
    destroy() {
      destroyed = true;
      revokeBlobUrls();
      if (searchTimer !== null) {
        window.clearTimeout(searchTimer);
        searchTimer = null;
      }
      if (onAuthUpdated) {
        window.removeEventListener("traceai:auth-updated", onAuthUpdated);
        onAuthUpdated = null;
      }
    },
  };
}
