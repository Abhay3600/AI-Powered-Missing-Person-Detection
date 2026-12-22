import { api, snapshotUrl } from "../api.js";
import {
  clearNode,
  emptyState,
  formatDuration,
  h,
  localDateTime,
  skeleton,
  toast,
  watchlistBadge,
} from "../ui.js";

const SEARCH_DEBOUNCE_MS = 250;

export function createTimelinePage() {
  let destroyed = false;
  let searchTimer = null;
  let onAuthUpdated = null;

  let persons = [];
  let searchText = "";
  let daysFilter = "";
  let selectedId = null;
  let timelineData = null;

  let listEl = null;
  let detailEl = null;
  let initialLoading = true;

  function renderPersonList() {
    if (!listEl) return;
    clearNode(listEl);
    if (persons.length === 0) {
      listEl.appendChild(
        emptyState(
          "No persons found",
          searchText ? "Try a different name search." : "Register a person to view movement timelines.",
        ),
      );
      return;
    }
    const stack = h("div", { class: "item-list" });
    for (const p of persons) {
      stack.appendChild(
        h(
          "button",
          {
            class: `list-item${p.id === selectedId ? " selected" : ""}`,
            dataset: { personId: p.id },
            attrs: { type: "button" },
            onClick: () => {
              selectedId = p.id;
              renderPersonList();
              loadTimeline(p.id);
            },
          },
          h(
            "div",
            { class: "list-item-body" },
            h("span", { class: "list-item-title", text: p.name }),
            h("span", { class: "list-item-sub", text: p.alias || "Enrolled profile" }),
          ),
          watchlistBadge(p.watchlist_status),
        ),
      );
    }
    listEl.appendChild(stack);
  }

  function renderDetail() {
    if (!detailEl) return;
    clearNode(detailEl);

    if (!selectedId || !timelineData) {
      detailEl.appendChild(
        h(
          "section",
          { class: "card" },
          emptyState("Select a person", "Choose a person from the list to inspect camera sightings."),
        ),
      );
      return;
    }

    const person = timelineData.person || {};
    const events = Array.isArray(timelineData.events) ? timelineData.events : [];

    const summary = h(
      "section",
      { class: "card" },
      h(
        "div",
        { class: "card-header" },
        h("h2", { class: "card-title", text: person.name || "Timeline" }),
        watchlistBadge(person.watchlist_status),
      ),
      h(
        "div",
        { class: "mini-stats mini-stats-4" },
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "Cameras visited" }),
          h("div", { class: "mini-stat-value", text: String(timelineData.total_cameras ?? 0) }),
        ),
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "Total duration" }),
          h("div", { class: "mini-stat-value", text: formatDuration(timelineData.total_duration_seconds) }),
        ),
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "First seen" }),
          h("div", { class: "mini-stat-sub", text: localDateTime(timelineData.first_seen) }),
        ),
        h(
          "div",
          { class: "mini-stat" },
          h("div", { class: "mini-stat-label", text: "Last seen" }),
          h("div", { class: "mini-stat-sub", text: localDateTime(timelineData.last_seen) }),
        ),
      ),
    );

    const eventsCard = h(
      "section",
      { class: "card" },
      h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Sightings" })),
    );
    if (events.length === 0) {
      eventsCard.appendChild(emptyState("No timeline events", "No appearances recorded in this time window."));
    } else {
      const rows = events.map((ev) =>
        h(
          "tr",
          null,
          h(
            "td",
            null,
            ev.snapshot_path
              ? h("img", {
                  class: "det-thumb",
                  src: snapshotUrl(ev.snapshot_path),
                  alt: `Sighting of ${person.name || "person"}`,
                })
              : "—",
          ),
          h("td", { text: ev.camera_name || `Camera ${ev.camera_id}` }),
          h("td", { text: [ev.location, ev.zone].filter(Boolean).join(" · ") || "—" }),
          h("td", { text: localDateTime(ev.entered_at) }),
          h("td", { text: ev.exited_at ? localDateTime(ev.exited_at) : "Active" }),
          h("td", { text: formatDuration(ev.duration_seconds) }),
          h("td", { text: Number(ev.mean_similarity || 0).toFixed(2) }),
        ),
      );
      eventsCard.appendChild(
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
                h("th", { text: "Camera" }),
                h("th", { text: "Location" }),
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

    detailEl.appendChild(h("div", { class: "detail-stack" }, summary, eventsCard));
  }

  async function loadPersons() {
    if (initialLoading && listEl) {
      clearNode(listEl);
      listEl.appendChild(skeleton(4));
    }
    try {
      const list = await api.persons.list({ search: searchText.trim() || undefined, limit: 20, offset: 0 });
      if (destroyed) return;
      initialLoading = false;
      persons = Array.isArray(list) ? list : [];
      if (selectedId !== null && !persons.some((p) => p.id === selectedId)) {
        selectedId = null;
        timelineData = null;
      }
      if (selectedId === null && persons.length > 0) {
        selectedId = persons[0].id;
      }
      renderPersonList();
      if (selectedId !== null) {
        await loadTimeline(selectedId);
      } else {
        renderDetail();
      }
    } catch (err) {
      if (initialLoading) {
        initialLoading = false;
        renderPersonList();
        renderDetail();
      }
      if (!destroyed) toast("error", err?.message || "Failed to load persons");
    }
  }

  async function loadTimeline(personId) {
    try {
      const days = daysFilter ? Number(daysFilter) : null;
      const data = await api.persons.timeline(personId, days);
      if (destroyed || selectedId !== personId) return;
      timelineData = data;
      renderDetail();
    } catch (err) {
      if (!destroyed) toast("error", err?.message || "Failed to load timeline");
    }
  }

  return {
    title: "Timeline",
    render(root) {
      destroyed = false;

      const searchIn = h("input", {
        id: "tl-search",
        type: "search",
        attrs: { placeholder: "Search person...", "aria-label": "Search person for timeline" },
        onInput: (evt) => {
          searchText = evt.target.value;
          if (searchTimer !== null) window.clearTimeout(searchTimer);
          searchTimer = window.setTimeout(() => {
            searchTimer = null;
            loadPersons();
          }, SEARCH_DEBOUNCE_MS);
        },
      });
      const daysSelect = h(
        "select",
        {
          id: "tl-days",
          attrs: { "aria-label": "Time range" },
          onChange: (evt) => {
            daysFilter = evt.target.value;
            if (selectedId !== null) loadTimeline(selectedId);
          },
        },
        [
          ["", "All time"],
          ["1", "Last 24 hours"],
          ["7", "Last 7 days"],
          ["30", "Last 30 days"],
          ["90", "Last 90 days"],
        ].map(([val, label]) => h("option", { value: val, text: label })),
      );

      root.appendChild(h("div", { class: "toolbar" }, h("div", { class: "toolbar-group" }, searchIn, daysSelect)));
      listEl = h("aside", { class: "card" });
      detailEl = h("div");
      root.appendChild(h("div", { class: "split-layout" }, listEl, detailEl));

      loadPersons();
      onAuthUpdated = () => loadPersons();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
    },
    destroy() {
      destroyed = true;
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
