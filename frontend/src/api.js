const TOKEN_KEY = "traceai-token";

export class ApiError extends Error {
  constructor(status, message, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function getApiOrigin() {
  const override = window.TRACEAI_API_ORIGIN;
  if (typeof override === "string" && override.trim()) {
    return override.trim().replace(/\/+$/, "");
  }
  return "";
}

export function getStoredToken() {
  try {
    return window.localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredToken(token) {
  try {
    const cleaned = String(token || "").trim();
    if (cleaned) {
      window.localStorage.setItem(TOKEN_KEY, cleaned);
    } else {
      window.localStorage.removeItem(TOKEN_KEY);
    }
  } catch {
    // ignore storage errors in restricted browser modes
  }
}

function formatDetail(detail, fallback) {
  if (typeof detail === "string" && detail.trim()) {
    return detail.trim();
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const parts = detail.map((item) => {
      if (typeof item === "string") return item;
      const loc = Array.isArray(item?.loc) ? item.loc.filter((s) => s !== "body").join(".") : "";
      const msg = item?.msg || "invalid value";
      return loc ? `${loc}: ${msg}` : msg;
    });
    return parts.join("; ");
  }
  return fallback;
}

function buildQuery(query) {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null && value !== "") {
      params.append(key, String(value));
    }
  }
  const encoded = params.toString();
  return encoded ? `?${encoded}` : "";
}

function buildUrl(path, query = null) {
  return `${getApiOrigin()}${path}${buildQuery(query)}`;
}

export function mediaUrl(path) {
  if (!path) return "";
  const base = path.startsWith("/") ? `${getApiOrigin()}${path}` : path;
  const token = getStoredToken();
  if (!token) return base;
  const sep = base.includes("?") ? "&" : "?";
  return `${base}${sep}token=${encodeURIComponent(token)}`;
}

export async function fetchFaceImageBlobUrl(personId) {
  const path = `/api/v1/persons/${encodeURIComponent(String(personId))}/face-image`;
  const headers = {};
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  const response = await fetch(buildUrl(path), { method: "GET", headers });
  if (response.status === 401) {
    window.dispatchEvent(new CustomEvent("traceai:auth-required"));
    return null;
  }
  if (!response.ok) {
    return null;
  }
  const blob = await response.blob();
  return URL.createObjectURL(blob);
}

export function snapshotUrl(filename) {
  if (!filename) return "";
  return mediaUrl(`/data/snapshots/${encodeURIComponent(String(filename))}`);
}

export function wsUrl() {
  const origin = getApiOrigin();
  const baseUrl = new URL(origin || window.location.origin);
  const wsProto = baseUrl.protocol === "https:" ? "wss:" : "ws:";
  const token = getStoredToken();
  const query = token ? `?token=${encodeURIComponent(token)}` : "";
  return `${wsProto}//${baseUrl.host}/ws${query}`;
}

export async function request(method, path, { query = null, json = undefined, form = undefined } = {}) {
  const headers = {};
  const token = getStoredToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let body;
  if (form !== undefined) {
    body = form;
  } else if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }

  const response = await fetch(buildUrl(path, query), { method, headers, body });

  if (response.status === 401) {
    window.dispatchEvent(new CustomEvent("traceai:auth-required"));
  }

  if (response.status === 204) {
    return null;
  }

  const contentType = response.headers.get("content-type") || "";
  let data = null;
  if (contentType.includes("application/json")) {
    try {
      data = await response.json();
    } catch {
      data = null;
    }
  } else {
    try {
      data = await response.text();
    } catch {
      data = null;
    }
  }

  if (!response.ok) {
    const detail = data && typeof data === "object" ? data.detail : data;
    const message = formatDetail(detail, `Request failed (${response.status})`);
    throw new ApiError(response.status, message, detail);
  }

  return data;
}

function uploadVideo(formData, onProgress = null) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", buildUrl("/api/v1/upload/video"), true);

    const token = getStoredToken();
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }

    if (typeof onProgress === "function" && xhr.upload) {
      xhr.upload.addEventListener("progress", (evt) => {
        if (evt.lengthComputable) {
          onProgress(Math.round((evt.loaded / evt.total) * 100));
        }
      });
    }

    xhr.addEventListener("load", () => {
      if (xhr.status === 401) {
        window.dispatchEvent(new CustomEvent("traceai:auth-required"));
      }
      let data = null;
      try {
        data = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        data = xhr.responseText || null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(data);
        return;
      }
      const detail = data && typeof data === "object" ? data.detail : data;
      reject(new ApiError(xhr.status, formatDetail(detail, `Upload failed (${xhr.status})`), detail));
    });

    xhr.addEventListener("error", () => {
      reject(new ApiError(0, "Network error during upload"));
    });

    xhr.send(formData);
  });
}

export const api = {
  health: () => request("GET", "/api/health"),

  persons: {
    list: ({ watchlist, search, limit = 50, offset = 0 } = {}) =>
      request("GET", "/api/v1/persons/", { query: { watchlist, search, limit, offset } }),
    get: (id) => request("GET", `/api/v1/persons/${encodeURIComponent(id)}`),
    create: (formData) => request("POST", "/api/v1/persons/", { form: formData }),
    update: (id, payload) => request("PUT", `/api/v1/persons/${encodeURIComponent(id)}`, { json: payload }),
    remove: (id) => request("DELETE", `/api/v1/persons/${encodeURIComponent(id)}`),
    enrollFace: (id, formData) =>
      request("POST", `/api/v1/persons/${encodeURIComponent(id)}/enroll-face`, { form: formData }),
    searchByImage: (formData, topK = 5) =>
      request("POST", "/api/v1/persons/search/by-image", { query: { top_k: topK }, form: formData }),
    timeline: (id, days = null) =>
      request("GET", `/api/v1/persons/${encodeURIComponent(id)}/timeline`, { query: { days } }),
  },

  cameras: {
    list: (includeVirtual = false) =>
      request("GET", "/api/v1/cameras/", { query: { include_virtual: includeVirtual } }),
    get: (id) => request("GET", `/api/v1/cameras/${encodeURIComponent(id)}`),
    create: (payload) => request("POST", "/api/v1/cameras/", { json: payload }),
    update: (id, payload) => request("PUT", `/api/v1/cameras/${encodeURIComponent(id)}`, { json: payload }),
    remove: (id) => request("DELETE", `/api/v1/cameras/${encodeURIComponent(id)}`),
    start: (id) => request("POST", `/api/v1/cameras/${encodeURIComponent(id)}/start`),
    stop: (id) => request("POST", `/api/v1/cameras/${encodeURIComponent(id)}/stop`),
    stats: (id) => request("GET", `/api/v1/cameras/${encodeURIComponent(id)}/stats`),
    detections: (id, hours = 24, limit = 100) =>
      request("GET", `/api/v1/cameras/${encodeURIComponent(id)}/detections`, { query: { hours, limit } }),
    heatmap: (id, date = null) =>
      request("GET", `/api/v1/cameras/${encodeURIComponent(id)}/heatmap`, { query: { date } }),
  },

  analytics: {
    dashboard: (tzOffsetMinutes = 0) =>
      request("GET", "/api/v1/analytics/dashboard", { query: { tz_offset_minutes: tzOffsetMinutes } }),
    detectionTimeline: (hours = 24, granularity = "hour", tzOffsetMinutes = 0) =>
      request("GET", "/api/v1/analytics/detections/timeline", {
        query: { hours, granularity, tz_offset_minutes: tzOffsetMinutes },
      }),
    watchlistActivity: (days = 7) =>
      request("GET", "/api/v1/analytics/watchlist/activity", { query: { days } }),
    recentAlerts: (limit = 20, severity = null, unacknowledgedOnly = false) =>
      request("GET", "/api/v1/analytics/alerts/recent", {
        query: { limit, severity, unacknowledged_only: unacknowledgedOnly },
      }),
    acknowledge: (id) => request("POST", `/api/v1/analytics/alerts/${encodeURIComponent(id)}/acknowledge`),
    cameraActivity: (hours = 24, includeVirtual = false) =>
      request("GET", "/api/v1/analytics/cameras/activity-summary", {
        query: { hours, include_virtual: includeVirtual },
      }),
  },

  upload: {
    uploadVideo,
    job: (jobId) => request("GET", `/api/v1/upload/jobs/${encodeURIComponent(jobId)}`),
    jobs: () => request("GET", "/api/v1/upload/jobs"),
  },
};
