// Typed REST + SSE client for P-Accept v4.2 local GUI server.
// Handles #token= hash bootstrap -> HttpOnly cookie + in-memory CSRF token.

let csrfToken = "";

export class GuiApiError extends Error {
  constructor(status, code, message, field = null) {
    super(message || code || `HTTP ${status}`);
    this.name = "GuiApiError";
    this.status = status;
    this.code = code || "HTTP_ERROR";
    this.field = field;
  }
}

export function extractHashToken() {
  const raw = window.location.hash || "";
  if (!raw.includes("token=")) return null;
  const params = new URLSearchParams(raw.replace(/^#/, ""));
  const token = params.get("token");
  if (token) {
    params.delete("token");
    const nextHash = params.toString();
    const cleanUrl = window.location.pathname + window.location.search + (nextHash ? `#${nextHash}` : "");
    window.history.replaceState(null, "", cleanUrl);
  }
  return token || null;
}

export async function getSession() {
  const resp = await fetch("/api/session", {
    method: "GET",
    credentials: "same-origin",
  });
  const data = await parseJsonResponse(resp);
  if (data.csrf_token) csrfToken = data.csrf_token;
  return data;
}

export async function createSession(token) {
  const resp = await fetch("/api/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "same-origin",
    body: JSON.stringify({ token }),
  });
  const data = await parseJsonResponse(resp);
  if (data.csrf_token) csrfToken = data.csrf_token;
  return data;
}

export function hasCsrfToken() {
  return Boolean(csrfToken);
}

async function parseJsonResponse(resp) {
  const text = await resp.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      throw new GuiApiError(resp.status, "INVALID_JSON", `Invalid JSON response (${resp.status})`);
    }
  }
  if (!resp.ok) {
    const err = data.error || {};
    throw new GuiApiError(resp.status, err.code || "HTTP_ERROR", err.message || resp.statusText, err.field || null);
  }
  return data;
}

async function request(path, { method = "GET", body = undefined, headers = {} } = {}) {
  const reqHeaders = { ...headers };
  let payload = body;
  if (method !== "GET" && method !== "HEAD" && csrfToken) {
    reqHeaders["X-CSRF-Token"] = csrfToken;
  }
  if (body !== undefined && !(body instanceof ArrayBuffer) && !(body instanceof Blob) && !(body instanceof Uint8Array)) {
    reqHeaders["Content-Type"] = reqHeaders["Content-Type"] || "application/json";
    payload = JSON.stringify(body);
  }
  const resp = await fetch(path, {
    method,
    headers: reqHeaders,
    body: payload,
    credentials: "same-origin",
  });
  return parseJsonResponse(resp);
}

export const api = {
  getConfig: () => request("/api/config"),
  getPresets: (venue = "", year = "") => {
    const q = new URLSearchParams();
    if (venue) q.set("venue", venue);
    if (year) q.set("year", String(year));
    const qs = q.toString();
    return request(qs ? `/api/presets?${qs}` : "/api/presets");
  },
  getModels: () => request("/api/models"),
  getExamples: () => request("/api/examples"),
  getBenchmarks: () => request("/api/benchmarks"),
  preflightCheck: (evalReq) => request("/api/preflight-check", { method: "POST", body: evalReq }),
  searchPeers: (payload) => request("/api/peers/search", { method: "POST", body: payload }),
  uploadFile: async (file, { role = "candidate", poolId = "" } = {}) => {
    const q = new URLSearchParams({ role, filename: file.name });
    if (poolId) q.set("pool_id", poolId);
    const buf = await file.arrayBuffer();
    return request(`/api/files/upload?${q.toString()}`, {
      method: "POST",
      body: buf,
      headers: { "Content-Type": file.type || "application/octet-stream" },
    });
  },
  registerPath: (path, role) => request("/api/files/register", { method: "POST", body: { path, role } }),
  getFileMeta: (fileId) => request(`/api/files/${encodeURIComponent(fileId)}`),
  fileContentUrl: (fileId) => `/api/files/${encodeURIComponent(fileId)}/content`,
  filePageUrl: (fileId, pageNum, width = 960) =>
    `/api/files/${encodeURIComponent(fileId)}/pages/${encodeURIComponent(String(pageNum))}?width=${encodeURIComponent(String(width))}`,
  pageCheck: (fileId, payload) =>
    request(`/api/files/${encodeURIComponent(fileId)}/page-check`, { method: "POST", body: payload }),
  blindPreview: (fileId) =>
    request(`/api/files/${encodeURIComponent(fileId)}/blind-preview`, { method: "POST", body: {} }),
  startJob: (evalReq) => request("/api/jobs", { method: "POST", body: evalReq }),
  resumeJob: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}/resume`, { method: "POST", body: {} }),
  listJobs: () => request("/api/jobs"),
  getJob: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: {} }),
  getHandoff: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}/handoff`),
  attachWatch: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}/watch`, { method: "POST", body: {} }),
  listReports: () => request("/api/reports"),
  loadReport: (fileId) => request("/api/reports/load", { method: "POST", body: { file_id: fileId } }),
  getReport: (reportId) => request(`/api/reports/${encodeURIComponent(reportId)}`),
  renderReportPdf: (reportId, lang = "en", title = null) => {
    const body = { lang };
    if (title) body.title = title;
    return request(`/api/reports/${encodeURIComponent(reportId)}/render`, { method: "POST", body });
  },
  shutdown: () => request("/api/shutdown", { method: "POST", body: {} }),
};

export function subscribeJobEvents(jobId, { onEvent, onError }) {
  const url = `/api/events?job_id=${encodeURIComponent(jobId)}`;
  const es = new EventSource(url, { withCredentials: true });
  const handleMessage = (ev) => {
    if (!ev.data) return;
    try {
      const parsed = JSON.parse(ev.data);
      onEvent(parsed, ev.type || "message");
    } catch {
      // ignore malformed heartbeat or comment frame
    }
  };
  es.onmessage = handleMessage;
  es.addEventListener("snapshot", handleMessage);
  es.addEventListener("stage", handleMessage);
  es.addEventListener("log", handleMessage);
  es.addEventListener("state", handleMessage);
  es.addEventListener("artifact", handleMessage);
  es.onerror = (err) => {
    if (onError) onError(err);
  };
  return () => es.close();
}
