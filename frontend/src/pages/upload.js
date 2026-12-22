import { api } from "../api.js";
import {
  clearNode,
  emptyState,
  formatPercent,
  h,
  localDateTime,
  skeleton,
  statusChip,
  toast,
} from "../ui.js";

const POLL_INTERVAL_MS = 2000;

function formatUploadError(err) {
  const status = err?.status;
  const msg = err?.message || "";
  if (status === 413) {
    return "Video file is too large (413). Exceeds the maximum upload size.";
  }
  if (status === 415) {
    return "Unsupported or unreadable video file (415). Please upload a valid video.";
  }
  if (status === 422) {
    return `Invalid upload fields (422): ${msg || "check your inputs and try again."}`;
  }
  if (status === 503) {
    return "Person detector model is unavailable (503). Wait until the model loads.";
  }
  return msg || "Upload failed.";
}

export function createUploadPage() {
  let destroyed = false;
  let pollTimer = null;
  let onAuthUpdated = null;
  let jobs = [];

  let jobsHost = null;
  let progressTrack = null;
  let progressFill = null;
  let progressLabel = null;
  let initialLoading = true;

  function renderJobs() {
    if (!jobsHost) return;
    clearNode(jobsHost);
    if (jobs.length === 0) {
      jobsHost.appendChild(
        emptyState("No upload jobs yet", "Uploaded videos and their processing progress appear here."),
      );
      return;
    }

    const rows = jobs.map((job) =>
      h(
        "tr",
        { dataset: { jobId: job.job_id } },
        h("td", { class: "mono", text: job.job_id }),
        h("td", { text: job.original_name || "—" }),
        h("td", null, statusChip("job", job.status)),
        h(
          "td",
          null,
          h(
            "div",
            { class: "progress-track", attrs: { "aria-label": `Progress ${formatPercent(job.progress_percent)}` } },
            h("div", {
              class: "progress-fill",
              style: { transform: `scaleX(${Math.max(0, Math.min(100, Number(job.progress_percent || 0))) / 100})` },
            }),
          ),
          h("div", { class: "empty-hint progress-pct", text: formatPercent(job.progress_percent) }),
        ),
        h("td", {
          text:
            job.total_frames > 0
              ? `${job.processed_frames ?? 0} sampled (of ${job.total_frames} total)`
              : `${job.processed_frames ?? 0} sampled`,
        }),
        h("td", { text: String(job.detection_count ?? 0) }),
        h("td", { text: localDateTime(job.recorded_at) }),
        h("td", { class: "field-error", text: job.error || "" }),
      ),
    );

    jobsHost.appendChild(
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
              h("th", { text: "Job ID" }),
              h("th", { text: "File" }),
              h("th", { text: "Status" }),
              h("th", { text: "Progress" }),
              h("th", { text: "Processed" }),
              h("th", { text: "Detections" }),
              h("th", { text: "Recorded at" }),
              h("th", { text: "Error" }),
            ),
          ),
          h("tbody", null, rows),
        ),
      ),
    );
  }

  async function loadJobs() {
    if (initialLoading && jobsHost) {
      clearNode(jobsHost);
      jobsHost.appendChild(skeleton(3));
    }
    try {
      const data = await api.upload.jobs();
      if (destroyed) return;
      initialLoading = false;
      jobs = Array.isArray(data?.jobs) ? data.jobs : [];
      renderJobs();
    } catch (err) {
      if (initialLoading) {
        initialLoading = false;
        renderJobs();
      }
      if (!destroyed) toast("error", err?.message || "Failed to load upload jobs");
    }
  }

  return {
    title: "Upload",
    render(root) {
      destroyed = false;

      const fileIn = h("input", { id: "up-file", type: "file", attrs: { accept: "video/*" } });
      const nameIn = h("input", { id: "up-cam-name", type: "text", attrs: { placeholder: "Uploaded Video" } });
      const locIn = h("input", { id: "up-location", type: "text", attrs: { placeholder: "Unknown" } });
      const zoneIn = h("input", { id: "up-zone", type: "text", attrs: { placeholder: "General" } });
      const recIn = h("input", { id: "up-recorded", type: "datetime-local" });
      const errEl = h("div", { class: "field-error", attrs: { role: "alert" } });
      const submitBtn = h("button", { class: "btn btn-primary", text: "Upload video", attrs: { type: "submit" } });

      progressFill = h("div", { class: "progress-fill", style: { transform: "scaleX(0)" } });
      progressLabel = h("span", { class: "empty-hint progress-pct", text: "" });
      progressTrack = h(
        "div",
        { class: "upload-progress", attrs: { hidden: "" } },
        h("div", { class: "progress-track" }, progressFill),
        progressLabel,
      );

      const form = h(
        "form",
        {
          class: "card",
          attrs: { novalidate: "" },
          onSubmit: async (evt) => {
            evt.preventDefault();
            const file = fileIn.files?.[0];
            if (!file) {
              errEl.textContent = "Please choose a video file to upload.";
              fileIn.focus();
              return;
            }
            const camName = nameIn.value.trim();
            if (camName.length > 200) {
              errEl.textContent = "Camera name must be at most 200 characters.";
              nameIn.focus();
              return;
            }
            errEl.textContent = "";

            const fd = new FormData();
            fd.append("file", file);
            if (camName) fd.append("camera_name", camName);
            if (locIn.value.trim()) fd.append("location", locIn.value.trim());
            if (zoneIn.value.trim()) fd.append("zone", zoneIn.value.trim());
            if (recIn.value) {
              const dt = new Date(recIn.value);
              if (Number.isNaN(dt.getTime())) {
                errEl.textContent = "Recording start time is invalid.";
                recIn.focus();
                return;
              }
              fd.append("recorded_at", dt.toISOString());
            }

            submitBtn.disabled = true;
            progressTrack.hidden = false;
            progressFill.style.transform = "scaleX(0)";
            progressLabel.textContent = "Uploading 0%";

            try {
              const res = await api.upload.uploadVideo(fd, (pct) => {
                if (destroyed) return;
                const clamped = Math.max(0, Math.min(100, Number(pct || 0)));
                progressFill.style.transform = `scaleX(${clamped / 100})`;
                progressLabel.textContent = `Uploading ${pct}%`;
              });
              if (destroyed) return;
              toast("success", `Video queued as job ${res.job_id}.`);
              fileIn.value = "";
              progressTrack.hidden = true;
              await loadJobs();
            } catch (err) {
              if (!destroyed) {
                progressTrack.hidden = true;
                toast("error", formatUploadError(err));
              }
            } finally {
              if (!destroyed) submitBtn.disabled = false;
            }
          },
        },
        h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Upload recorded video" })),
        h("label", { class: "modal-field", attrs: { for: "up-file" } }, h("span", { text: "Video file *" }), fileIn),
        h(
          "div",
          { class: "form-grid", style: { marginTop: "12px" } },
          h("label", { class: "modal-field", attrs: { for: "up-cam-name" } }, h("span", { text: "Camera name" }), nameIn),
          h("label", { class: "modal-field", attrs: { for: "up-location" } }, h("span", { text: "Location" }), locIn),
          h("label", { class: "modal-field", attrs: { for: "up-zone" } }, h("span", { text: "Zone" }), zoneIn),
          h("label", { class: "modal-field", attrs: { for: "up-recorded" } }, h("span", { text: "Recording start (optional)" }), recIn),
        ),
        progressTrack,
        errEl,
        h("div", { class: "action-row", style: { marginTop: "12px" } }, submitBtn),
      );

      jobsHost = h("section", { class: "card" });
      const jobsHeader = h(
        "section",
        { class: "card" },
        h("div", { class: "card-header" }, h("h2", { class: "card-title", text: "Processing jobs" })),
        jobsHost,
      );
      jobsHost.className = "";

      root.appendChild(form);
      root.appendChild(jobsHeader);

      loadJobs();
      pollTimer = window.setInterval(() => {
        if (!destroyed) loadJobs();
      }, POLL_INTERVAL_MS);

      onAuthUpdated = () => loadJobs();
      window.addEventListener("traceai:auth-updated", onAuthUpdated);
    },
    destroy() {
      destroyed = true;
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
      if (onAuthUpdated) {
        window.removeEventListener("traceai:auth-updated", onAuthUpdated);
        onAuthUpdated = null;
      }
    },
  };
}
