/* =====================================================================
   Contract Review Agent - frontend (vanilla JS, no build step)
   Talks to the FastAPI backend under /api using the X-User header.
   All server data is HTML-escaped before rendering (contract text is untrusted).
   ===================================================================== */
"use strict";

// ---------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------
const NODES = [
  ["secure_intake", "Secure Intake"],
  ["clause_segmentation", "Clause Segmentation"],
  ["legal_retrieval", "Legal Retrieval"],
  ["deviation_analysis", "Deviation Analysis"],
  ["obligation_extraction", "Obligation Extraction"],
  ["validation", "Validation"],
  ["counsel_review", "Counsel Review"],
  ["reporting", "Reporting"],
];
const POLL_MS = 2500;
const HEALTH_MS = 30000;
const MIN_RATIONALE = 20;
const DEV_ORDER = ["ESCALATION", "DEVIATION", "INSUFFICIENT_EVIDENCE", "ACCEPTABLE_FALLBACK", "COMPLIANT"];
const LABELS = {
  RUNNING: "Running", PENDING: "Pending", AWAITING_REVIEW: "Awaiting review", COMPLETED: "Completed",
  APPROVED: "Approved", REJECTED: "Rejected", MANUAL_REVIEW: "Manual review", FAILED: "Failed", UNKNOWN: "Unknown",
  ESCALATION: "Escalation", DEVIATION: "Deviation", ACCEPTABLE_FALLBACK: "Acceptable fallback",
  COMPLIANT: "Compliant", INSUFFICIENT_EVIDENCE: "Insufficient evidence",
  EVIDENCED: "Evidenced", ERROR: "Error", PASSED: "Passed", PASSED_WITH_WARNINGS: "Passed with warnings",
  HIGH: "High", MEDIUM: "Medium", LOW: "Low", NONE: "None", COMPUTED: "Computed", STATED: "Stated",
  NOT_EVIDENCED: "Not evidenced", UNCERTAIN: "Uncertain", USED: "Used as evidence", BELOW: "Below threshold",
  OTHER_TYPE: "Other clause type", BLOCKING: "Blocking", WARNING: "Warning", PAUSED: "Paused",
};

// ---------------------------------------------------------------------
// State
// ---------------------------------------------------------------------
const state = {
  users: [],
  username: localStorage.getItem("cra.user") || "reviewer.demo",
  me: null,
  matters: [],
  matterId: null,
  files: [],
  selectedFile: null,
  runs: [],
  runId: null,
  run: null,
  runError: null,
  view: "workspace",
  tab: "deviations",
  devFilter: "ALL",
  oblUncertainOnly: false,
  showPassedChecks: false,
  pollTimer: null,
  loadToken: 0,
  draft: freshDraft(),
  reviewMsg: null,
  submitting: false,
  playbooks: null,
  config: null,
  graph: null,
};

function freshDraft() {
  return { decision: "APPROVED", rationale: "", ack: false, notes: {} };
}

// ---------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function esc(value) {
  if (value === null || value === undefined) return "";
  return String(value).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function label(key) {
  return LABELS[key] || String(key || "").replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
}

function badge(status, text) {
  const s = String(status || "UNKNOWN").replace(/[^A-Z_]/gi, "");
  return `<span class="badge st-${s}">${esc(text || label(s))}</span>`;
}

function toDate(iso) {
  if (!iso) return null;
  // Database timestamps may come without a timezone; they are stored in UTC.
  const fixed = /[zZ]|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`;
  const d = new Date(fixed);
  return Number.isNaN(d.getTime()) ? null : d;
}

function fmtDate(iso, withSeconds = false) {
  const d = toDate(iso);
  if (!d) return "—";
  return d.toLocaleString("en-IN", {
    day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
    ...(withSeconds ? { second: "2-digit" } : {}),
  });
}

function fmtDay(isoDate) {
  if (!isoDate) return "—";
  const d = new Date(`${isoDate}T00:00:00`);
  return Number.isNaN(d.getTime()) ? isoDate : d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
}

function fmtMs(ms) {
  if (ms === null || ms === undefined) return "";
  return ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`;
}

function fmtBytes(n) {
  if (!n && n !== 0) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1048576).toFixed(1)} MB`;
}

function shortId(id) {
  return id ? String(id).slice(0, 8) : "";
}

function num(n) {
  return (n || 0).toLocaleString("en-IN");
}

let toastTimer = null;
function toast(message, kind = "info") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, kind === "error" ? 6000 : 3500);
}

function errorText(err) {
  if (!err) return "Unknown error";
  const d = err.detail;
  if (Array.isArray(d)) {
    return d.map((e) => `${(e.loc || []).filter((p) => p !== "body").join(".") || "request"}: ${e.msg}`).join("; ");
  }
  if (d && typeof d === "object") return d.reason || d.message || JSON.stringify(d);
  return err.message || String(d);
}

// ---------------------------------------------------------------------
// API
// ---------------------------------------------------------------------
class ApiError extends Error {
  constructor(status, detail) {
    super(typeof detail === "string" ? detail : (detail && (detail.reason || detail.message)) || `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

async function api(path, { method = "GET", body, form } = {}) {
  const headers = { "X-User": state.username };
  let payload;
  if (form) {
    payload = form;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, { method, headers, body: payload });
  } catch {
    throw new ApiError(0, "Network error - the API server is not reachable.");
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!res.ok) {
    const detail = data && typeof data === "object" && "detail" in data ? data.detail : (data || res.statusText);
    throw new ApiError(res.status, detail);
  }
  return data;
}

function userLink(path) {
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}username=${encodeURIComponent(state.username)}`;
}

// ---------------------------------------------------------------------
// Hash routing: #/workspace/<matter>/<run>  or  #/playbooks
// ---------------------------------------------------------------------
function readHash() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  return { view: parts[0] === "playbooks" ? "playbooks" : "workspace", matter: parts[1] || null, run: parts[2] || null };
}

function writeHash() {
  const h = state.view === "playbooks"
    ? "#/playbooks"
    : `#/workspace/${state.matterId || ""}${state.runId ? `/${state.runId}` : ""}`;
  if (location.hash !== h) history.replaceState(null, "", h);
}

// ---------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", init);

async function init() {
  bindStatic();
  const route = readHash();
  state.view = route.view;
  state.runId = route.run;
  await loadUsers();
  await switchUser(state.username, { preferredMatter: route.matter, silent: true });
  setView(state.view);
  loadHealth();
  setInterval(loadHealth, HEALTH_MS);
}

function bindStatic() {
  $$(".view-tab").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("#userSelect").addEventListener("change", (e) => switchUser(e.target.value));
  $("#matterSelect").addEventListener("change", (e) => selectMatter(e.target.value));
  $("#healthBadge").addEventListener("click", loadHealth);
  $("#refreshFilesBtn").addEventListener("click", loadFiles);
  $("#refreshRunsBtn").addEventListener("click", loadRuns);
  $("#startBtn").addEventListener("click", startRun);

  const dz = $("#dropzone");
  const input = $("#fileInput");
  dz.addEventListener("click", () => input.click());
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { if (input.files.length) uploadFiles(input.files); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("is-over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("is-over"); }));
  dz.addEventListener("drop", (e) => { if (e.dataTransfer && e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files); });

  $("#ragForm").addEventListener("submit", (e) => { e.preventDefault(); runRagSearch(); });
  $$(".rag-presets .chip").forEach((chip) => chip.addEventListener("click", () => {
    $("#ragQuery").value = chip.dataset.q;
    $("#ragClauseType").value = chip.dataset.type || "";
    runRagSearch();
  }));
}

function setView(view) {
  state.view = view;
  $$(".view-tab").forEach((b) => {
    const active = b.dataset.view === view;
    b.classList.toggle("is-active", active);
    if (active) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
  $("#view-workspace").classList.toggle("hidden", view !== "workspace");
  $("#view-playbooks").classList.toggle("hidden", view !== "playbooks");
  if (view === "playbooks") loadPlaybooksView();
  writeHash();
}

// ---------------------------------------------------------------------
// Users, matters, health
// ---------------------------------------------------------------------
async function loadUsers() {
  try {
    state.users = await api("/api/users");
  } catch (err) {
    state.users = [];
    toast(`Could not load users: ${errorText(err)}`, "error");
  }
  const sel = $("#userSelect");
  sel.innerHTML = state.users.map((u) =>
    `<option value="${esc(u.username)}">${esc(u.full_name)} (${esc(u.username)})</option>`).join("");
  if (!state.users.some((u) => u.username === state.username) && state.users.length) {
    state.username = state.users[0].username;
  }
  sel.value = state.username;
}

async function switchUser(username, { preferredMatter = null, silent = false } = {}) {
  const previousMatters = state.matters.map((m) => m.id);
  state.username = username;
  localStorage.setItem("cra.user", username);
  $("#userSelect").value = username;
  state.draft = freshDraft();
  state.reviewMsg = null;

  try {
    state.me = await api("/api/me");
  } catch (err) {
    state.me = null;
    toast(`Sign-in failed for ${username}: ${errorText(err)}`, "error");
  }
  const rb = $("#roleBadge");
  rb.textContent = state.me ? state.me.role : "—";
  rb.className = `role-badge ${state.me ? `role-${state.me.role}` : ""}`;
  rb.title = state.me ? `${state.me.full_name} · ${state.me.role}` : "";

  try {
    state.matters = await api("/api/matters");
  } catch (err) {
    state.matters = [];
    toast(`Could not load matters: ${errorText(err)}`, "error");
  }
  const ids = state.matters.map((m) => m.id);
  $("#matterSelect").innerHTML = state.matters.length
    ? state.matters.map((m) => `<option value="${esc(m.id)}">${esc(m.id)} · ${esc(m.name)}</option>`).join("")
    : `<option value="">No accessible matters</option>`;

  let next = [preferredMatter, state.matterId].find((m) => m && ids.includes(m)) || ids[0] || null;
  if (!silent) {
    const lost = previousMatters.filter((m) => !ids.includes(m));
    const msg = `Signed in as ${state.me ? state.me.full_name : username} - ${ids.length} matter(s) visible`
      + (lost.length ? `; no access to ${lost.join(", ")}` : "");
    toast(msg, lost.length ? "info" : "success");
  }
  await selectMatter(next, { keepRun: true });
  if (state.view === "playbooks") renderRagScope();
}

async function selectMatter(matterId, { keepRun = false } = {}) {
  const changed = matterId !== state.matterId;
  state.matterId = matterId;
  $("#matterSelect").value = matterId || "";
  if (changed || !keepRun) {
    if (changed) { state.selectedFile = null; }
  }
  renderMatterCard();
  renderRagScope();
  if (!matterId) {
    state.files = []; state.runs = []; renderFiles(); renderRuns();
    clearRun("You have no access to any matter. Switch to another demo user.");
    writeHash();
    return;
  }
  await Promise.all([loadFiles(), loadRuns()]);
  // Keep the current run only if it belongs to this matter and the user can see it.
  if (state.runId && (state.runs.some((r) => r.run_id === state.runId))) {
    await loadRun(state.runId);
  } else if (state.runId && keepRun && !changed) {
    await loadRun(state.runId);
  } else {
    clearRun();
  }
  writeHash();
}

function renderMatterCard() {
  const m = state.matters.find((x) => x.id === state.matterId);
  const el = $("#matterCard");
  if (!m) {
    el.innerHTML = `<p class="muted">No matter selected.</p>`;
    return;
  }
  el.innerHTML = `
    <div class="matter-id">${esc(m.id)}</div>
    <div class="matter-name">${esc(m.name)}</div>
    <dl class="kv">
      <dt>Client</dt><dd>${esc(m.client_name || "—")}</dd>
      <dt>Status</dt><dd>${esc(m.status)}</dd>
      <dt>Contracts</dt><dd>${num(m.contract_count)}</dd>
      <dt>Runs</dt><dd>${num(m.run_count)}</dd>
    </dl>
    ${m.description ? `<p class="small muted" style="margin-top:6px">${esc(m.description)}</p>` : ""}`;
}

async function loadHealth() {
  const el = $("#healthBadge");
  try {
    const h = await api("/api/system/health");
    const failing = Object.entries(h.checks || {}).filter(([, v]) => v === false).map(([k]) => k);
    el.className = `health-badge ${h.status === "ok" ? "ok" : "degraded"}`;
    el.textContent = h.status === "ok" ? "System OK" : "Degraded";
    el.title = [
      `LLM: ${h.llm_model}`, `Embeddings: ${h.embedding_model}`,
      `Vector chunks: ${h.checks && h.checks.vector_chunks}`,
      failing.length ? `Failing: ${failing.join(", ")}` : "All checks passing",
    ].join("\n");
  } catch (err) {
    el.className = "health-badge down";
    el.textContent = "API offline";
    el.title = errorText(err);
  }
}

// ---------------------------------------------------------------------
// Files & upload
// ---------------------------------------------------------------------
async function loadFiles() {
  if (!state.matterId) return;
  try {
    state.files = await api(`/api/matters/${encodeURIComponent(state.matterId)}/files`);
  } catch (err) {
    state.files = [];
    setUploadMsg(`Could not list files: ${errorText(err)}`, "error");
  }
  if (state.selectedFile && !state.files.some((f) => f.file_name === state.selectedFile)) state.selectedFile = null;
  if (!state.selectedFile && state.files.length) state.selectedFile = state.files[0].file_name;
  renderFiles();
}

function renderFiles() {
  const ul = $("#fileList");
  if (!state.files.length) {
    ul.innerHTML = `<li class="muted small">No contract files in this matter yet.</li>`;
  } else {
    ul.innerHTML = state.files.map((f, i) => `
      <li class="file-item">
        <label for="file-${i}">
          <input type="radio" name="contractFile" id="file-${i}" value="${esc(f.file_name)}"
                 ${f.file_name === state.selectedFile ? "checked" : ""}>
          <span class="file-body">
            <span class="file-name">${esc(f.file_name)}</span><br>
            <span class="file-meta">${esc(f.source === "sample" ? "Sample" : "Uploaded")} · ${fmtBytes(f.size_bytes)} · ${fmtDate(f.modified_at)}</span>
          </span>
          <span class="ftype">${esc(f.file_type)}</span>
        </label>
      </li>`).join("");
    $$('input[name="contractFile"]', ul).forEach((r) => r.addEventListener("change", () => {
      state.selectedFile = r.value;
      updateStartButton();
    }));
  }
  updateStartButton();
}

function updateStartButton() {
  const btn = $("#startBtn");
  const allowed = state.me && ["REVIEWER", "COUNSEL", "ADMIN"].includes(state.me.role);
  btn.disabled = !state.selectedFile || !state.matterId || !allowed;
  btn.textContent = state.selectedFile ? `Start Review · ${state.selectedFile}` : "Start Review";
}

function setUploadMsg(text, kind = "info") {
  const el = $("#uploadMsg");
  el.className = `inline-msg ${kind}`;
  el.textContent = text || "";
}

async function uploadFiles(fileList) {
  if (!state.matterId) { setUploadMsg("Select a matter first.", "error"); return; }
  const dz = $("#dropzone");
  dz.classList.add("is-busy");
  const results = [];
  for (const file of Array.from(fileList)) {
    setUploadMsg(`Uploading ${file.name}…`, "info");
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await api(`/api/matters/${encodeURIComponent(state.matterId)}/files`, { method: "POST", form });
      results.push({ ok: true, text: `${file.name} uploaded and validated as ${res.file_name} (${res.file_type.toUpperCase()}, ${fmtBytes(res.size_bytes)}).` });
      state.selectedFile = res.file_name;
    } catch (err) {
      const prefix = err.status === 413 ? "Too large" : err.status === 400 ? "Rejected" : `Error ${err.status || ""}`;
      results.push({ ok: false, text: `${prefix}: ${file.name} - ${errorText(err)}` });
    }
  }
  dz.classList.remove("is-busy");
  const failed = results.filter((r) => !r.ok);
  setUploadMsg(results.map((r) => r.text).join(" "), failed.length ? "error" : "success");
  await loadFiles();
}

// ---------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------
async function loadRuns() {
  if (!state.matterId) return;
  try {
    state.runs = await api(`/api/matters/${encodeURIComponent(state.matterId)}/runs`);
  } catch (err) {
    state.runs = [];
    toast(`Could not load runs: ${errorText(err)}`, "error");
  }
  renderRuns();
}

function renderRuns() {
  const ul = $("#runList");
  if (!state.runs.length) {
    ul.innerHTML = `<li class="muted small">No runs yet in this matter.</li>`;
    return;
  }
  ul.innerHTML = state.runs.map((r) => `
    <li class="run-item ${r.run_id === state.runId ? "is-active" : ""}">
      <button type="button" data-run="${esc(r.run_id)}" aria-current="${r.run_id === state.runId}">
        <span class="run-row">
          <span class="run-title">${esc(r.contract_ref || r.source_file || "Run")}</span>
          ${badge(r.status)}
        </span>
        <span class="run-meta">
          <span>${fmtDate(r.started_at)}</span>
          <span class="mono">#${esc(shortId(r.run_id))}</span>
        </span>
        ${r.error_message ? `<span class="small" style="color:var(--red)">${esc(r.error_message.slice(0, 90))}</span>` : ""}
      </button>
    </li>`).join("");
  $$("button[data-run]", ul).forEach((b) => b.addEventListener("click", () => openRun(b.dataset.run)));
}

async function openRun(runId) {
  if (runId !== state.runId) {
    state.draft = freshDraft();
    state.reviewMsg = null;
    state.tab = "deviations";
    state.devFilter = "ALL";
  }
  state.runId = runId;
  renderRuns();
  writeHash();
  await loadRun(runId);
}

async function startRun() {
  if (!state.selectedFile || !state.matterId) return;
  const btn = $("#startBtn");
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner" aria-hidden="true"></span> Starting…`;
  try {
    const res = await api(`/api/matters/${encodeURIComponent(state.matterId)}/runs`, {
      method: "POST", body: { file_name: state.selectedFile },
    });
    toast(`Run #${shortId(res.run_id)} started on ${res.file_name}`, "success");
    await loadRuns();
    await openRun(res.run_id);
  } catch (err) {
    toast(`Could not start the run: ${errorText(err)}`, "error");
  } finally {
    updateStartButton();
  }
}

function clearRun(message) {
  clearTimeout(state.pollTimer);
  state.runId = null;
  state.run = null;
  $("#inspector").innerHTML = `
    <div class="empty-state">
      <div class="empty-icon" aria-hidden="true">§</div>
      <h2>${message ? "Nothing to show" : "No run selected"}</h2>
      <p>${esc(message || "Pick a contract file and press Start Review, or open a run from the history.")}</p>
    </div>`;
  renderRuns();
}

async function loadRun(runId, { fromPoll = false } = {}) {
  clearTimeout(state.pollTimer);
  const token = ++state.loadToken;
  if (!fromPoll && (!state.run || state.run.run_id !== runId)) {
    $("#inspector").innerHTML = `<div class="card loading"><span class="spinner"></span> Loading run #${esc(shortId(runId))}…</div>`;
  }
  let run;
  try {
    run = await api(`/api/runs/${encodeURIComponent(runId)}`);
  } catch (err) {
    if (token !== state.loadToken) return;
    state.run = null;
    const msg = err.status === 403 ? `Access denied: ${errorText(err)}`
      : err.status === 404 ? "This run does not exist (or has not started yet)." : errorText(err);
    $("#inspector").innerHTML = `<div class="banner danger"><span class="banner-icon">⛔</span><div><h3>Cannot open run #${esc(shortId(runId))}</h3><p>${esc(msg)}</p></div></div>`;
    return;
  }
  if (token !== state.loadToken || runId !== state.runId) return; // a newer request won
  const statusChanged = !state.run || state.run.status !== run.status;
  state.run = run;
  renderInspector();
  if (fromPoll && statusChanged) loadRuns();
  if (run.status === "RUNNING") {
    state.pollTimer = setTimeout(() => {
      if (state.runId === runId) { loadRun(runId, { fromPoll: true }); loadRuns(); }
    }, POLL_MS);
  } else if (fromPoll && statusChanged) {
    toast(`Run #${shortId(runId)} is now ${label(run.status).toLowerCase()}`, run.status === "MANUAL_REVIEW" ? "error" : "success");
    loadMattersQuietly();
  }
}

async function loadMattersQuietly() {
  try {
    state.matters = await api("/api/matters");
    renderMatterCard();
  } catch { /* non-critical */ }
}

// ---------------------------------------------------------------------
// Inspector
// ---------------------------------------------------------------------
function renderInspector() {
  const r = state.run;
  if (!r) return;
  const deviations = r.deviations || [];
  const obligations = r.obligations || [];
  const evidence = r.evidence || [];
  const contract = r.contract || {};

  $("#inspector").innerHTML = `
    <section class="card">
      <div class="run-header">
        <div>
          <h1>${esc(contract.contract_ref || (r.job && r.job.file_name) || "Workflow run")}
            <span class="muted" style="font-size:15px;font-weight:400">${esc(contract.title || "")}</span></h1>
          <div class="run-sub">
            <span>Run <span class="mono">#${esc(shortId(r.run_id))}</span></span>
            <span>Matter ${esc(r.matter_id)}</span>
            ${contract.source_file ? `<span>${esc(contract.source_file)}</span>` : ""}
            ${r.db_run ? `<span>Started ${fmtDate(r.db_run.started_at)}</span>` : (r.job ? `<span>Started ${fmtDate(r.job.started_at)}</span>` : "")}
            ${contract.parties && contract.parties.length ? `<span>${contract.parties.map((p) => `${esc(p.name)} (${esc(p.role || "role not evidenced")})`).join(" · ")}</span>` : ""}
            ${contract.effective_date ? `<span>Effective ${fmtDay(contract.effective_date)}</span>` : ""}
          </div>
        </div>
        <div class="run-actions">
          ${badge(r.status)}
          <button type="button" class="btn btn-sm" id="refreshRunBtn" title="Refresh this run">↻ Refresh</button>
        </div>
      </div>
    </section>

    ${renderErrorBanner(r)}
    ${renderTimeline(r)}
    ${renderInjectionBanner(r.injection)}
    ${r.status === "AWAITING_REVIEW" ? renderReviewGate(r) : ""}
    ${r.human_decision ? renderDecisionSummary(r.human_decision) : ""}
    ${r.status === "COMPLETED" && r.report ? renderReportBar(r) : ""}
    ${renderStats(r)}

    <section class="card">
      <div class="tabs" role="tablist" aria-label="Run details">
        ${tabButton("deviations", "Deviations", deviations.length)}
        ${tabButton("obligations", "Obligations", obligations.length)}
        ${tabButton("evidence", "Evidence & Validation", evidence.length)}
        ${tabButton("audit", "Audit Trail", (r.audit_logs || []).length)}
      </div>
      <div id="tabPanel" role="tabpanel"></div>
    </section>`;

  $("#refreshRunBtn").addEventListener("click", () => loadRun(r.run_id));
  $$(".tab").forEach((t) => t.addEventListener("click", () => { state.tab = t.dataset.tab; renderTabButtons(); renderTab(); }));
  if (r.status === "AWAITING_REVIEW") bindReviewGate(r);
  renderTab();
}

function tabButton(key, text, count) {
  const sel = state.tab === key;
  return `<button type="button" class="tab" role="tab" data-tab="${key}" aria-selected="${sel}" id="tab-${key}">
    ${esc(text)}<span class="count">${num(count)}</span></button>`;
}

function renderTabButtons() {
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === state.tab)));
}

function renderTab() {
  const panel = $("#tabPanel");
  if (!panel || !state.run) return;
  panel.setAttribute("aria-labelledby", `tab-${state.tab}`);
  if (state.tab === "deviations") panel.innerHTML = renderDeviations(state.run);
  else if (state.tab === "obligations") panel.innerHTML = renderObligations(state.run);
  else if (state.tab === "evidence") panel.innerHTML = renderEvidence(state.run);
  else panel.innerHTML = renderAudit(state.run);
  bindTabControls();
}

function bindTabControls() {
  $$("[data-dev-filter]").forEach((b) => b.addEventListener("click", () => { state.devFilter = b.dataset.devFilter; renderTab(); }));
  const unc = $("#oblUncertainOnly");
  if (unc) unc.addEventListener("change", () => { state.oblUncertainOnly = unc.checked; renderTab(); });
  const passed = $("#showPassed");
  if (passed) passed.addEventListener("change", () => { state.showPassedChecks = passed.checked; renderTab(); });
}

// --- Error banner -----------------------------------------------------
function renderErrorBanner(r) {
  if (r.status !== "MANUAL_REVIEW" && r.status !== "FAILED") return "";
  const e = r.error || {};
  const blocking = (e.details && e.details.blocking) || [];
  const message = e.message || (r.db_run && r.db_run.error_message) || (r.job && r.job.error) || "The run stopped before Counsel Review.";
  return `
    <div class="banner danger" role="alert">
      <span class="banner-icon" aria-hidden="true">⛔</span>
      <div>
        <h3>Routed to manual review${e.code ? ` - ${esc(e.code)}` : ""}</h3>
        <p>${esc(message)}${e.node ? ` <span class="muted">(at ${esc(e.node)})</span>` : ""}</p>
        ${blocking.length ? `<ul>${blocking.map((b) => `<li>${esc(b)}</li>`).join("")}</ul>` : ""}
        <p class="small">No legal conclusion was produced. A person must review this contract manually or start a new run.</p>
      </div>
    </div>`;
}

// --- Timeline ---------------------------------------------------------
function nodeStates(r) {
  const history = r.node_history || [];
  const dbStatus = (r.db_run && r.db_run.node_status) || {};
  const last = {};
  history.forEach((ev) => { last[ev.node] = ev; });
  let runningAssigned = false;
  return NODES.map(([key, name]) => {
    const ev = last[key];
    let status = "PENDING";
    if (ev) status = ev.status;
    else if (key === "counsel_review" && r.status === "AWAITING_REVIEW") status = "PAUSED";
    else if (dbStatus[key] && dbStatus[key].status) status = dbStatus[key].status;
    if (status === "RUNNING") runningAssigned = true;
    if (!ev && status === "PENDING" && r.status === "RUNNING" && !runningAssigned) {
      status = "RUNNING";
      runningAssigned = true;
    }
    if (status === "PENDING" && ["MANUAL_REVIEW", "REJECTED", "FAILED"].includes(r.status)) status = "SKIPPED";
    return { key, name, status, ev };
  });
}

function renderTimeline(r) {
  const steps = nodeStates(r);
  const manual = (r.node_history || []).find((e) => e.node === "manual_review");
  const icon = { COMPLETED: "✓", RUNNING: "●", PAUSED: "❚❚", FAILED: "✕", SKIPPED: "–", PENDING: "○" };
  const total = (r.node_history || []).reduce((s, e) => s + (e.duration_ms || 0), 0);
  return `
    <section class="card" aria-labelledby="tlHeading">
      <div class="card-head">
        <h2 id="tlHeading">Workflow timeline</h2>
        <span class="muted small">8 predefined LangGraph nodes · total node time ${fmtMs(total)}${r.status === "RUNNING" ? " · auto-refreshing" : ""}</span>
      </div>
      <ol class="timeline" aria-label="Workflow nodes">
        ${steps.map((s, i) => `
          <li class="tl-step s-${s.status}" title="${esc(s.ev ? s.ev.message : label(s.status))}">
            <span class="tl-num">${i + 1} ${icon[s.status] || ""} ${esc(label(s.status))}</span>
            <span class="tl-name">${esc(s.name)}</span>
            <span class="tl-meta">${s.ev ? fmtMs(s.ev.duration_ms) : s.status === "PAUSED" ? "waiting for counsel" : ""}</span>
          </li>`).join("")}
      </ol>
      ${manual ? `<div class="tl-branch">${badge("MANUAL_REVIEW", "Manual review path")} <span class="small">${esc(manual.message)}</span></div>` : ""}
      ${r.status === "REJECTED" ? `<div class="tl-branch">${badge("REJECTED")} <span class="small">Counsel rejected the findings - Reporting is skipped by design.</span></div>` : ""}
    </section>`;
}

// --- Injection banner -------------------------------------------------
function renderInjectionBanner(inj) {
  if (!inj || !inj.flagged) return "";
  const findings = inj.findings || [];
  return `
    <div class="banner ${inj.risk_level === "HIGH" ? "danger" : "warn"}" role="alert">
      <span class="banner-icon" aria-hidden="true">⚠</span>
      <div>
        <h3>Prompt-injection text detected - risk ${esc(inj.risk_level)}</h3>
        <p>${num(inj.finding_count)} finding(s) on page(s) ${esc((inj.pages || []).join(", ") || "n/a")}.
          Patterns: ${(inj.patterns || []).map((p) => `<span class="pattern-chip">${esc(p)}</span>`).join("")}</p>
        <p>${esc(inj.handling || "Flagged text was removed from every LLM prompt; the original is preserved for citations.")}</p>
        ${findings.length ? `
          <details class="disclosure"><summary>Show flagged passages</summary>
            <ul>${findings.map((f) => `<li><strong>${esc(f.pattern_id)}</strong> ${esc(f.severity)} · p.${esc(f.page ?? "?")} · ${esc(f.category)}:
              <span class="finding-quote">${esc(f.matched_text)}</span></li>`).join("")}</ul>
          </details>` : ""}
      </div>
    </div>`;
}

// --- Counsel Review gate ------------------------------------------------
function attentionItems(r) {
  return (r.deviations || []).filter((d) => ["ESCALATION", "DEVIATION", "INSUFFICIENT_EVIDENCE"].includes(d.status));
}

function renderReviewGate(r) {
  const isCounsel = state.me && state.me.role === "COUNSEL";
  const hasCounselUser = state.users.some((u) => u.username === "counsel.demo");
  const highRisk = r.injection && r.injection.risk_level === "HIGH";
  const d = state.draft;
  const items = attentionItems(r);
  const v = r.validation || {};
  const previous = r.review && r.review.previous_submission_rejected;
  const msg = state.reviewMsg;

  return `
    <section class="card review-gate" aria-labelledby="gateHeading">
      <div class="card-head">
        <h2 id="gateHeading">Counsel Review gate</h2>
        <span class="small muted">The workflow is paused. Nothing is reported without an authorised decision.</span>
      </div>

      ${!isCounsel ? `
        <div class="banner info" role="note">
          <span class="banner-icon" aria-hidden="true">🔒</span>
          <div>
            <h3>Only COUNSEL can record a decision</h3>
            <p>You are signed in as <strong>${esc(state.me ? state.me.full_name : state.username)}</strong>
              (${esc(state.me ? state.me.role : "unknown")}). Switch to <strong>counsel.demo</strong> to approve or reject.</p>
            ${hasCounselUser ? `<button type="button" class="btn btn-sm btn-gold" data-goto-counsel>Switch to counsel.demo</button>` : ""}
          </div>
        </div>` : ""}

      <p class="small" style="margin-top:10px">
        Validation: ${badge(v.status || "UNKNOWN")}
        ${num(v.passed)}/${num(v.total_checks)} checks passed · ${num(v.failed)} warning(s) · ${num(v.blocking_failures)} blocking.
        ${items.length} finding(s) need particular attention.
      </p>
      ${r.review && r.review.instructions ? `<p class="small muted">${esc(r.review.instructions)}</p>` : ""}

      <fieldset class="decision-choice" ${isCounsel ? "" : "disabled"} style="border:0;padding:0">
        <legend class="field-label">Decision</legend>
        <label class="approve"><input type="radio" name="decision" value="APPROVED" ${d.decision === "APPROVED" ? "checked" : ""}>
          <span><strong>Approve findings</strong><small>Generates the final cited report.</small></span></label>
        <label class="reject"><input type="radio" name="decision" value="REJECTED" ${d.decision === "REJECTED" ? "checked" : ""}>
          <span><strong>Reject findings</strong><small>Ends the run; no report is published.</small></span></label>
      </fieldset>

      <label for="rationale" class="field-label">Rationale <span class="muted">(required, at least ${MIN_RATIONALE} characters)</span></label>
      <textarea id="rationale" rows="4" maxlength="4000" ${isCounsel ? "" : "disabled"}
        placeholder="Explain why you approve or reject these findings - e.g. which escalations will be negotiated and how insufficient-evidence clauses were assessed.">${esc(d.rationale)}</textarea>
      <div id="rationaleCounter" class="counter"></div>

      ${items.length ? `
        <details class="disclosure" ${Object.keys(d.notes).length ? "open" : ""}>
          <summary>Optional notes per finding (${items.length})</summary>
          <div class="notes-grid">
            ${items.map((it) => `
              <label class="note-label" for="note-${esc(it.clause_number)}">${badge(it.status)} Clause ${esc(it.clause_number)} · ${esc(it.clause_type)}</label>
              <input type="text" id="note-${esc(it.clause_number)}" data-note="deviation:${esc(it.clause_number)}" maxlength="1000"
                     value="${esc(d.notes[`deviation:${it.clause_number}`] || "")}" ${isCounsel ? "" : "disabled"}
                     placeholder="e.g. Negotiate a mutual 12-month fee cap">`).join("")}
          </div>
        </details>` : ""}

      ${highRisk ? `
        <label class="ack-box" id="ackBox">
          <input type="checkbox" id="ackInjection" ${d.ack ? "checked" : ""} ${isCounsel ? "" : "disabled"}>
          <span><strong>I have reviewed the prompt-injection text flagged in this contract</strong> and confirm it did not
            influence my decision. <span class="small">(Required to approve a HIGH-risk contract.)</span></span>
        </label>` : ""}

      ${previous && !msg ? `<div class="inline-msg error" role="alert">Previous submission was refused: ${esc(previous)}</div>` : ""}
      ${msg ? `<div class="inline-msg ${msg.kind}" role="alert" id="reviewMsg">${esc(msg.text)}</div>` : ""}

      <div class="review-footer">
        <div class="checklist" id="reviewChecklist"></div>
        <button type="button" class="btn btn-primary" id="submitDecisionBtn">Submit decision</button>
      </div>
    </section>`;
}

function bindReviewGate(r) {
  const highRisk = r.injection && r.injection.risk_level === "HIGH";
  $$('input[name="decision"]').forEach((el) => el.addEventListener("change", () => { state.draft.decision = el.value; updateReviewControls(highRisk); }));
  const ta = $("#rationale");
  if (ta) ta.addEventListener("input", () => { state.draft.rationale = ta.value; updateReviewControls(highRisk); });
  const ack = $("#ackInjection");
  if (ack) ack.addEventListener("change", () => { state.draft.ack = ack.checked; updateReviewControls(highRisk); });
  $$("[data-note]").forEach((el) => el.addEventListener("input", () => {
    const key = el.dataset.note;
    if (el.value.trim()) state.draft.notes[key] = el.value; else delete state.draft.notes[key];
  }));
  $("#submitDecisionBtn").addEventListener("click", () => submitDecision(r));
  $$("[data-goto-counsel]").forEach((b) => b.addEventListener("click", () => switchUser("counsel.demo")));
  updateReviewControls(highRisk);
}

function reviewReadiness(highRisk) {
  const d = state.draft;
  const isCounsel = !!(state.me && state.me.role === "COUNSEL");
  const len = d.rationale.trim().length;
  const ackNeeded = highRisk && d.decision === "APPROVED";
  return {
    isCounsel,
    len,
    rationaleOk: len >= MIN_RATIONALE,
    ackNeeded,
    ackOk: !ackNeeded || d.ack,
    ready: isCounsel && len >= MIN_RATIONALE && (!ackNeeded || d.ack) && !state.submitting,
  };
}

function updateReviewControls(highRisk) {
  const s = reviewReadiness(highRisk);
  const counter = $("#rationaleCounter");
  if (counter) {
    counter.textContent = s.rationaleOk
      ? `${s.len} characters ✓`
      : `${s.len}/${MIN_RATIONALE} characters - ${MIN_RATIONALE - s.len} more needed`;
    counter.className = `counter ${s.rationaleOk ? "ok" : "bad"}`;
  }
  const box = $("#ackBox");
  if (box) box.classList.toggle("is-required", s.ackNeeded && !state.draft.ack);
  const list = $("#reviewChecklist");
  if (list) {
    list.innerHTML = [
      [s.isCounsel, "Signed in as counsel"],
      [s.rationaleOk, "Rationale ≥ 20 chars"],
      ...(s.ackNeeded ? [[s.ackOk, "Injection warning acknowledged"]] : []),
    ].map(([ok, t]) => `<span class="${ok ? "ok" : "no"}">${ok ? "✓" : "○"} ${esc(t)}</span>`).join("");
  }
  const btn = $("#submitDecisionBtn");
  if (btn) {
    btn.disabled = !s.ready;
    btn.className = `btn ${state.draft.decision === "APPROVED" ? "btn-primary" : "btn-gold"}`;
    btn.textContent = state.submitting ? "Submitting…" : state.draft.decision === "APPROVED" ? "Approve & generate report" : "Reject findings";
  }
}

async function submitDecision(r) {
  const highRisk = r.injection && r.injection.risk_level === "HIGH";
  if (!reviewReadiness(highRisk).ready) return;
  const d = state.draft;
  const notes = {};
  Object.entries(d.notes).forEach(([k, v]) => { if (v && v.trim()) notes[k] = v.trim(); });
  state.submitting = true;
  state.reviewMsg = null;
  updateReviewControls(highRisk);
  try {
    const res = await api(`/api/runs/${encodeURIComponent(r.run_id)}/decision`, {
      method: "POST",
      body: { decision: d.decision, rationale: d.rationale.trim(), item_notes: notes, acknowledged_injection_warning: !!d.ack },
    });
    state.draft = freshDraft();
    toast(res.status === "COMPLETED" ? "Approved - final report generated." : `Decision recorded: ${label(res.status)}.`,
      res.status === "COMPLETED" ? "success" : "info");
    state.submitting = false;
    await loadRun(r.run_id);
    await loadRuns();
    loadMattersQuietly();
  } catch (err) {
    state.submitting = false;
    const prefix = err.status === 422 ? "Refused by the Counsel Review gate"
      : err.status === 403 ? "Not permitted" : err.status === 409 ? "Conflict" : "Error";
    state.reviewMsg = { kind: "error", text: `${prefix}: ${errorText(err)}` };
    renderInspector();
    const m = $("#reviewMsg");
    if (m) m.scrollIntoView({ behavior: "smooth", block: "center" });
  }
}

function renderDecisionSummary(hd) {
  const approved = hd.decision === "APPROVED";
  const notes = Object.entries(hd.item_notes || {});
  return `
    <div class="banner ${approved ? "success" : "danger"}">
      <span class="banner-icon" aria-hidden="true">${approved ? "✔" : "✖"}</span>
      <div>
        <h3>${approved ? "Approved" : "Rejected"} by ${esc(hd.reviewer_name)} (${esc(hd.reviewer_username)}) · ${fmtDate(hd.decided_at)}</h3>
        <p>${esc(hd.rationale)}</p>
        ${notes.length ? `<ul>${notes.map(([k, v]) => `<li><strong>${esc(k)}</strong>: ${esc(v)}</li>`).join("")}</ul>` : ""}
      </div>
    </div>`;
}

function renderReportBar(r) {
  const base = `/api/runs/${encodeURIComponent(r.run_id)}`;
  return `
    <section class="card report-bar" aria-labelledby="reportHeading">
      <div class="grow">
        <h2 id="reportHeading">Final report ready</h2>
        <p class="small" style="margin:2px 0 0">${esc(r.report.headline || "")}</p>
        <p class="small muted" style="margin:0">Report ${esc(shortId(r.report.report_id))} · generated ${fmtDate(r.report.generated_at)}</p>
      </div>
      <a class="btn btn-primary" href="${esc(userLink(`${base}/report.html`))}" target="_blank" rel="noopener">Open HTML report ↗</a>
      <a class="btn" href="${esc(userLink(`${base}/report.pdf`))}" target="_blank" rel="noopener">Download PDF</a>
      <a class="btn" href="${esc(userLink(`${base}/report.json`))}" target="_blank" rel="noopener">Download JSON</a>
    </section>`;
}

function renderStats(r) {
  const devs = r.deviations || [];
  const obls = r.obligations || [];
  if (!devs.length && !obls.length && !r.validation) return "";
  const count = (s) => devs.filter((d) => d.status === s).length;
  const v = r.validation || {};
  return `
    <div class="stats" aria-label="Run summary">
      <div class="stat red"><div class="stat-value">${count("ESCALATION")}</div><div class="stat-label">Escalations</div></div>
      <div class="stat orange"><div class="stat-value">${count("DEVIATION")}</div><div class="stat-label">Deviations</div></div>
      <div class="stat green"><div class="stat-value">${count("COMPLIANT") + count("ACCEPTABLE_FALLBACK")}</div><div class="stat-label">Compliant / fallback</div></div>
      <div class="stat slate"><div class="stat-value">${count("INSUFFICIENT_EVIDENCE")}</div><div class="stat-label">Insufficient evidence</div></div>
      <div class="stat"><div class="stat-value">${obls.length}</div><div class="stat-label">Obligations</div></div>
      <div class="stat orange"><div class="stat-value">${obls.filter((o) => o.is_uncertain).length}</div><div class="stat-label">Uncertain items</div></div>
      <div class="stat ${v.status === "PASSED" ? "green" : v.status === "FAILED" ? "red" : "orange"}">
        <div class="stat-value">${v.total_checks ? `${num(v.passed)}/${num(v.total_checks)}` : "—"}</div><div class="stat-label">Validation checks</div></div>
    </div>`;
}

// --- Tab: Deviations ---------------------------------------------------
function renderDeviations(r) {
  const devs = (r.deviations || []).slice()
    .sort((a, b) => DEV_ORDER.indexOf(a.status) - DEV_ORDER.indexOf(b.status) || clauseSort(a.clause_number, b.clause_number));
  if (!devs.length) {
    return `<p class="muted">${r.status === "RUNNING" ? "Deviation analysis has not finished yet." : "No deviation findings for this run."}</p>`;
  }
  const counts = {};
  devs.forEach((d) => { counts[d.status] = (counts[d.status] || 0) + 1; });
  const shown = state.devFilter === "ALL" ? devs : devs.filter((d) => d.status === state.devFilter);
  const notes = (r.human_decision && r.human_decision.item_notes) || state.draft.notes || {};
  return `
    <div class="filters" role="group" aria-label="Filter deviations">
      <button type="button" class="chip ${state.devFilter === "ALL" ? "is-active" : ""}" data-dev-filter="ALL">All (${devs.length})</button>
      ${DEV_ORDER.filter((s) => counts[s]).map((s) => `
        <button type="button" class="chip ${state.devFilter === s ? "is-active" : ""}" data-dev-filter="${s}">${esc(label(s))} (${counts[s]})</button>`).join("")}
    </div>
    <div class="dev-list">${shown.map((d) => deviationCard(d, notes)).join("")}</div>`;
}

function deviationCard(d, notes) {
  const ie = d.status === "INSUFFICIENT_EVIDENCE";
  const note = notes[`deviation:${d.clause_number}`];
  return `
    <article class="dev-card k-${esc(d.status)}">
      <div class="dev-head">
        <div class="dev-title"><span class="clause-no">Clause ${esc(d.clause_number)}</span>${esc(d.clause_title || d.clause_type)}
          <span class="muted small" style="font-family:var(--sans)">· ${esc(d.clause_type)}</span></div>
        <div class="dev-badges">
          ${badge(d.status)}
          ${d.severity && d.severity !== "NONE" ? badge(d.severity, `${label(d.severity)} severity`) : ""}
          ${d.verified ? `<span class="badge st-PASSED plain" title="Quotes verified verbatim against the sources">✓ verified</span>`
            : `<span class="badge st-HIGH plain" title="A quote could not be verified">unverified</span>`}
          ${d.source === "DETERMINISTIC" ? `<span class="badge plain" title="Created without an LLM call">no LLM</span>` : ""}
        </div>
      </div>
      <p class="dev-summary">${esc(d.summary)}</p>
      ${d.rationale ? `<p class="dev-rationale">${esc(d.rationale)}</p>` : ""}
      <div class="compare">
        <div class="compare-col">
          <h4>Contract text</h4>
          <blockquote class="quote">${esc(d.contract_quote)}</blockquote>
          <span class="cite">${esc(d.contract_citation && d.contract_citation.display)}</span>
        </div>
        <div class="compare-col">
          <h4>Approved playbook</h4>
          ${ie ? `
            <div class="ie-box">${badge("INSUFFICIENT_EVIDENCE")}
              <span>No approved playbook rule covers this clause type, so no comparison was made. Counsel must assess it manually.</span></div>`
          : `
            ${d.playbook_quote ? `<blockquote class="quote">${esc(d.playbook_quote)}</blockquote>` : ""}
            ${(d.playbook_citations || []).map((c) => `<span class="cite">${esc(c.label)} ${esc(c.display)}${c.similarity != null ? ` · sim ${Number(c.similarity).toFixed(2)}` : ""}</span>`).join("")}`}
        </div>
      </div>
      ${note ? `<div class="counsel-note"><strong>Counsel note:</strong> ${esc(note)}</div>` : ""}
      ${(d.verification_notes || []).length ? `
        <details class="disclosure"><summary>Verification notes (${d.verification_notes.length})</summary>
          <ul class="notes-list">${d.verification_notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
    </article>`;
}

function clauseSort(a, b) {
  const na = parseFloat(a);
  const nb = parseFloat(b);
  if (!Number.isNaN(na) && !Number.isNaN(nb)) return na - nb;
  if (!Number.isNaN(na)) return -1;
  if (!Number.isNaN(nb)) return 1;
  return String(a).localeCompare(String(b));
}

// --- Tab: Obligations ----------------------------------------------------
function renderObligations(r) {
  const all = r.obligations || [];
  if (!all.length) {
    return `<p class="muted">${r.status === "RUNNING" ? "Obligation extraction has not finished yet." : "No obligations were extracted."}</p>`;
  }
  const rows = state.oblUncertainOnly ? all.filter((o) => o.is_uncertain) : all;
  const uncertain = all.filter((o) => o.is_uncertain).length;
  const computed = all.filter((o) => o.due_date_source === "COMPUTED").length;
  return `
    <div class="filters">
      <span class="small muted">${all.length} obligation(s) · ${uncertain} uncertain · ${computed} computed date(s)
        ${r.initial_term_months ? ` · initial term ${r.initial_term_months} months (verified)` : " · initial term not evidenced"}</span>
      <label class="small" style="margin-left:auto"><input type="checkbox" id="oblUncertainOnly" ${state.oblUncertainOnly ? "checked" : ""}> Uncertain only</label>
    </div>
    <div class="table-wrap">
      <table class="data">
        <thead><tr>
          <th>#</th><th>Obligation</th><th>Party / owner</th><th>Due</th><th>Recurrence</th><th>Renewal / notice</th><th>Evidence</th>
        </tr></thead>
        <tbody>
          ${rows.map((o) => {
            const idx = all.indexOf(o) + 1;
            return `
            <tr class="${o.is_uncertain ? "row-uncertain" : ""}">
              <td class="mono">${idx}</td>
              <td>
                <div class="cell-stack">
                  <strong>${esc(o.description)}</strong>
                  <span class="small muted">Clause ${esc(o.clause_number)}${o.clause_title ? ` · ${esc(o.clause_title)}` : ""}</span>
                  ${o.is_uncertain ? `${badge("UNCERTAIN")}<span class="small" style="color:var(--orange)">${esc(o.uncertainty_reason)}</span>` : ""}
                </div>
              </td>
              <td><div class="cell-stack"><span>${esc(o.party)}</span><span class="small muted">Owner: ${esc(o.owner)}</span></div></td>
              <td>
                <div class="cell-stack">
                  <strong class="nowrap">${o.due_date ? fmtDay(o.due_date) : "—"}</strong>
                  ${o.due_date_source && o.due_date_source !== "NONE" ? `<span title="${esc(o.due_date_basis || "")}">${badge(o.due_date_source)}</span>` : ""}
                  ${o.due_date_text ? `<span class="small muted">“${esc(o.due_date_text)}”</span>` : ""}
                  ${o.due_date_source === "COMPUTED" && o.due_date_basis ? `<span class="small muted">${esc(o.due_date_basis)}</span>` : ""}
                </div>
              </td>
              <td class="nowrap">${esc(label(o.recurrence))}</td>
              <td><div class="cell-stack small">
                ${o.renewal_details ? `<span><strong>Renewal:</strong> ${esc(o.renewal_details)}</span>` : ""}
                ${o.notice_details ? `<span><strong>Notice:</strong> ${esc(o.notice_details)}</span>` : ""}
                ${!o.renewal_details && !o.notice_details ? `<span class="muted">—</span>` : ""}
              </div></td>
              <td>
                <div class="cell-stack">
                  <span class="cite">${esc(o.contract_citation && o.contract_citation.display)}</span>
                  ${(o.playbook_citations || []).length
                    ? o.playbook_citations.map((c) => `<span class="cite">${esc(c.display)}</span>`).join("")
                    : badge("NOT_EVIDENCED", "Playbook: not evidenced")}
                  <details><summary class="small">Contract quote</summary><blockquote class="quote">${esc(o.contract_quote)}</blockquote></details>
                </div>
              </td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>`;
}

// --- Tab: Evidence & Validation -----------------------------------------
function renderEvidence(r) {
  const vi = r.vector_index || {};
  const ev = r.evidence || [];
  const rs = r.retrieval_summary || {};
  const kn = r.knowledge_refs || [];
  const threshold = vi.relevance_threshold != null ? vi.relevance_threshold : (ev[0] && ev[0].relevance_threshold) || 0;
  return `
    <div class="section-title"><h3>Top-3 retrieval per clause</h3>
      ${rs.clauses_queried != null ? `<span class="small muted">${num(rs.clauses_queried)} queried · ${num(rs.evidenced)} evidenced · ${num(rs.insufficient_evidence)} insufficient · ${num(rs.errors)} errors</span>` : ""}
    </div>
    <div class="ev-meta">
      <span>Store <strong>${esc(vi.store || "chromadb")}</strong> / ${esc(vi.collection || "—")}</span>
      <span>Chunks <strong>${num(vi.chunk_count)}</strong></span>
      <span>Embedding <strong>${esc(vi.embedding_model || "—")}</strong></span>
      <span>Chunking <strong>${esc(vi.chunk_size || "—")}/${esc(vi.chunk_overlap || "—")}</strong></span>
      <span>Top-k <strong>${esc(vi.top_k || 3)}</strong></span>
      <span>Threshold <strong>${Number(threshold).toFixed(2)}</strong></span>
      ${kn.length ? `<span>Playbooks <strong>${kn.map((k) => `${esc(k.playbook_id)} v${esc(k.version)}`).join(", ")}</strong></span>` : ""}
    </div>
    ${ev.length ? ev.map((item) => evidenceCard(item, threshold)).join("") : `<p class="muted">No retrieval results yet.</p>`}
    ${renderValidation(r.validation)}`;
}

function evidenceCard(item, threshold) {
  const used = new Set((item.evidence || []).map((e) => e.chunk_id));
  return `
    <details class="ev-card" ${item.status === "EVIDENCED" ? "" : "open"}>
      <summary>
        <span><strong>Clause ${esc(item.clause_number)}</strong> · ${esc(item.clause_type || "Other")}</span>
        <span class="dev-badges">${badge(item.status)}<span class="small muted">${(item.candidates || []).length} candidate(s)</span></span>
      </summary>
      <div class="ev-body">
        <p class="small" style="margin:0">${esc(item.message)}</p>
        <p class="ev-query">Query: ${esc((item.query || "").slice(0, 220))}${(item.query || "").length > 220 ? "…" : ""}</p>
        ${(item.candidates || []).map((c) => {
          const isUsed = used.has(c.chunk_id);
          const kind = isUsed ? "USED" : c.above_threshold ? "OTHER_TYPE" : "BELOW";
          return `
            <div class="cand ${isUsed ? "is-used" : ""}">
              <div class="cand-head">
                <span><span class="cand-label">${esc(c.label)}</span> · ${esc(c.rule_id || c.chunk_id)} · ${esc(c.section)}</span>
                <span class="sim-wrap">${simBar(c.similarity, threshold)} <strong>${Number(c.similarity).toFixed(3)}</strong> ${badge(kind)}</span>
              </div>
              <span class="cite">${esc(c.citation && c.citation.display)}</span>
              <details><summary class="small">Chunk text</summary><pre class="chunk-text">${esc(c.text)}</pre></details>
            </div>`;
        }).join("")}
      </div>
    </details>`;
}

function simBar(sim, threshold) {
  const pct = Math.max(0, Math.min(100, (Number(sim) || 0) * 100));
  const thr = Math.max(0, Math.min(100, (Number(threshold) || 0) * 100));
  return `<span class="simbar ${pct < thr ? "below" : ""}" role="img" aria-label="similarity ${pct.toFixed(0)}%, threshold ${thr.toFixed(0)}%">
    <span style="width:${pct}%"></span><i style="left:${thr}%"></i></span>`;
}

function renderValidation(v) {
  if (!v) return `<div class="section-title"><h3>Validation</h3></div><p class="muted">Validation has not run yet.</p>`;
  const checks = v.checks || [];
  const failed = checks.filter((c) => !c.passed);
  const blocking = failed.filter((c) => c.severity === "HIGH");
  const warnings = failed.filter((c) => c.severity !== "HIGH");
  const shown = state.showPassedChecks ? checks : failed;
  const order = { HIGH: 0, MEDIUM: 1, LOW: 2, NONE: 3 };
  shown.sort((a, b) => (a.passed - b.passed) || (order[a.severity] - order[b.severity]));
  return `
    <div class="section-title"><h3>Validation (schema · safety · policy)</h3>
      <label class="small"><input type="checkbox" id="showPassed" ${state.showPassedChecks ? "checked" : ""}> Show passed checks</label>
    </div>
    <div class="val-summary">
      ${badge(v.status)}
      ${badge("PASSED", `${num(v.passed)} passed`)}
      ${badge("WARNING", `${warnings.length} warning(s)`)}
      ${badge(blocking.length ? "BLOCKING" : "NONE", `${blocking.length} blocking`)}
      <span class="small muted">${["SCHEMA", "SAFETY", "POLICY"].map((t) => `${t}: ${checks.filter((c) => c.check_type === t && c.passed).length}/${checks.filter((c) => c.check_type === t).length}`).join(" · ")}</span>
    </div>
    ${shown.length ? `
      <div class="table-wrap"><table class="data">
        <thead><tr><th>Result</th><th>Type</th><th>Check</th><th>Item</th><th>Message</th></tr></thead>
        <tbody>${shown.map((c) => `
          <tr>
            <td>${c.passed ? badge("PASSED") : badge(c.severity === "HIGH" ? "BLOCKING" : c.severity, c.severity === "HIGH" ? "Blocking" : label(c.severity))}</td>
            <td class="small">${esc(c.check_type)}</td>
            <td class="mono">${esc(c.check_name)}</td>
            <td class="mono">${esc(c.item_ref || "")}</td>
            <td class="small">${esc(c.message)}</td>
          </tr>`).join("")}</tbody>
      </table></div>` : `<p class="small muted">All ${num(checks.length)} checks passed.</p>`}`;
}

// --- Tab: Audit ----------------------------------------------------------------
function renderAudit(r) {
  const calls = r.llm_calls || [];
  const inTok = calls.reduce((s, c) => s + (c.input_tokens || 0), 0);
  const outTok = calls.reduce((s, c) => s + (c.output_tokens || 0), 0);
  const repairs = calls.reduce((s, c) => s + (c.repairs || 0), 0);
  const latency = calls.reduce((s, c) => s + (c.latency_ms || 0), 0);
  const logs = r.audit_logs || [];
  const cfg = r.config_snapshot || {};
  return `
    <div class="section-title"><h3>LLM usage</h3>
      <span class="small muted">${esc((cfg.llm && cfg.llm.provider) || cfg.llm_provider || "")} / ${esc((cfg.llm && cfg.llm.model) || cfg.llm_model || "")} · prompts v${esc(cfg.prompt_version || "?")}</span></div>
    <div class="stats">
      <div class="stat"><div class="stat-value">${calls.length}</div><div class="stat-label">LLM calls</div></div>
      <div class="stat"><div class="stat-value">${num(inTok)}</div><div class="stat-label">Input tokens</div></div>
      <div class="stat"><div class="stat-value">${num(outTok)}</div><div class="stat-label">Output tokens</div></div>
      <div class="stat ${repairs ? "orange" : "green"}"><div class="stat-value">${repairs}</div><div class="stat-label">JSON repairs</div></div>
      <div class="stat"><div class="stat-value">${fmtMs(latency) || "0 ms"}</div><div class="stat-label">Total LLM latency</div></div>
    </div>
    ${calls.length ? `
      <details class="disclosure"><summary>Per-call details (${calls.length})</summary>
        <div class="table-wrap" style="margin-top:8px"><table class="data">
          <thead><tr><th>Node</th><th>Prompt</th><th>Clause(s)</th><th>Attempts</th><th>Latency</th><th>Tokens in/out</th></tr></thead>
          <tbody>${calls.map((c) => `
            <tr><td class="mono">${esc(c.node)}</td><td class="mono">${esc(c.prompt_name)} v${esc(c.prompt_version)}</td>
              <td class="small">${esc(c.clause || (c.clauses || []).join(", "))}</td>
              <td>${esc(c.attempts)}${c.repairs ? ` (${esc(c.repairs)} repair)` : ""}</td>
              <td class="nowrap">${fmtMs(c.latency_ms)}</td>
              <td class="nowrap">${num(c.input_tokens)} / ${num(c.output_tokens)}</td></tr>`).join("")}</tbody>
        </table></div></details>` : ""}

    <div class="section-title"><h3>Audit trail</h3><span class="small muted">${logs.length} event(s), oldest first</span></div>
    ${logs.length ? `
      <div class="table-wrap"><table class="data">
        <thead><tr><th>Time</th><th>Event</th><th>Node</th><th>Actor</th><th>Message</th></tr></thead>
        <tbody>${logs.map((a) => `
          <tr>
            <td class="nowrap small">${fmtDate(a.at, true)}</td>
            <td>${badge(auditKind(a.event_type), a.event_type)}</td>
            <td class="mono">${esc(a.node || "")}</td>
            <td class="mono small" title="${esc(a.actor)}">${esc(actorName(a.actor))}</td>
            <td class="small">${esc(a.message)}
              ${a.details && Object.keys(a.details).length ? `<details><summary class="small">details</summary><pre class="chunk-text">${esc(JSON.stringify(a.details, null, 2))}</pre></details>` : ""}</td>
          </tr>`).join("")}</tbody>
      </table></div>` : `<p class="muted">No audit events yet.</p>`}`;
}

function auditKind(evt) {
  if (/ERROR|MANUAL_REVIEW|REJECTED|INJECTION/.test(evt)) return "HIGH";
  if (/DECISION|REPORT|EXIT|INGESTED/.test(evt)) return "COMPLETED";
  if (/WAIT|ENTER|STARTED/.test(evt)) return "RUNNING";
  return "NONE";
}

function actorName(actor) {
  if (!actor) return "";
  if (state.me && actor === state.me.id) return state.me.username;
  return /^[0-9a-f-]{36}$/i.test(actor) ? `user:${actor.slice(0, 8)}` : actor;
}

// ---------------------------------------------------------------------
// Playbooks & Live RAG view
// ---------------------------------------------------------------------
async function loadPlaybooksView() {
  renderRagScope();
  const tasks = [];
  if (!state.playbooks) {
    tasks.push(api("/api/playbooks").then((d) => { state.playbooks = d; }).catch((err) => {
      $("#playbookList").innerHTML = `<p class="inline-msg error">${esc(errorText(err))}</p>`;
    }));
  }
  if (!state.config) {
    tasks.push(api("/api/system/config").then((d) => { state.config = d; }).catch((err) => {
      $("#configPanel").innerHTML = `<p class="inline-msg error">${esc(errorText(err))}</p>`;
    }));
  }
  if (!state.graph) {
    tasks.push(api("/api/system/graph").then((d) => { state.graph = d; }).catch(() => { state.graph = ""; }));
  }
  await Promise.all(tasks);
  if (state.playbooks) renderPlaybooks();
  if (state.config) renderConfig();
  renderGraph();
}

function renderRagScope() {
  const el = $("#ragScope");
  if (el) el.textContent = state.matterId ? `Matter scope: ${state.matterId} (+ GLOBAL playbooks)` : "Matter scope: none";
}

function renderPlaybooks() {
  const list = $("#playbookList");
  if (!state.playbooks.length) {
    list.innerHTML = `<p class="muted">No active approved playbook. Run <code>scripts/build_index.py</code> and <code>scripts/init_db.py</code>.</p>`;
    return;
  }
  const types = new Set();
  list.innerHTML = state.playbooks.map((pb) => {
    (pb.rules || []).forEach((r) => types.add(r.clause_type));
    return `
      <article style="margin-bottom:14px">
        <div class="pb-doc-head">
          <span class="pb-doc-title">${esc(pb.title)}</span>
          <span class="dev-badges">${badge("APPROVED", pb.status)}<span class="badge plain">v${esc(pb.version)}</span></span>
        </div>
        <dl class="kv">
          <dt>Playbook</dt><dd class="mono">${esc(pb.playbook_id)}</dd>
          <dt>Approved by</dt><dd>${esc(pb.approved_by || "—")}</dd>
          <dt>Effective</dt><dd>${esc(pb.effective_date || "—")}</dd>
          <dt>Scope</dt><dd>${esc(pb.matter_scope)}</dd>
          <dt>Index</dt><dd>${num(pb.chunk_count)} chunks · ${esc(pb.embedding_model)} (${esc(pb.embedding_dimension)}-d) · ${esc(pb.chunk_size)}/${esc(pb.chunk_overlap)}</dd>
        </dl>
        ${(pb.rules || []).map((r) => `
          <details class="rule">
            <summary><span><span class="mono" style="color:var(--gold)">${esc(r.rule_id)}</span> · ${esc(r.clause_type)}</span></summary>
            <div class="rule-body">
              <div><div class="lbl std">Standard position</div>${esc(r.standard_position)}</div>
              ${r.acceptable_fallback ? `<div><div class="lbl fb">Acceptable fallback</div>${esc(r.acceptable_fallback)}</div>` : ""}
              ${r.escalation_triggers ? `<div><div class="lbl esc">Escalation triggers</div>${esc(r.escalation_triggers)}</div>` : ""}
              ${Object.entries(r.additional_notes || {}).map(([k, v]) => `<div><div class="lbl note">${esc(k)}</div>${esc(v)}</div>`).join("")}
            </div>
          </details>`).join("")}
      </article>`;
  }).join("");
  const sel = $("#ragClauseType");
  const current = sel.value;
  sel.innerHTML = `<option value="">Any clause type</option>`
    + [...types, "Data Protection", "Insurance"].filter((t, i, a) => a.indexOf(t) === i)
      .map((t) => `<option value="${esc(t)}">${esc(t)}${types.has(t) ? "" : " (no rule)"}</option>`).join("");
  sel.value = current;
}

function renderConfig() {
  const c = state.config;
  const rag = c.rag || {};
  const llm = c.llm || {};
  const im = c.index_manifest || {};
  const kv = (obj) => Object.entries(obj).map(([k, v]) => `<dt>${esc(k.replace(/_/g, " "))}</dt><dd>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</dd>`).join("");
  $("#configPanel").innerHTML = `
    <div class="cfg-grid">
      <div class="cfg-block"><h4>RAG</h4><dl class="kv">${kv({
        embedding: rag.embedding_model_name, vector_store: `${rag.vector_store} / ${rag.chroma_collection}`,
        chunking: `${rag.chunk_size} chars, ${rag.chunk_overlap} overlap`, top_k: rag.top_k,
        relevance_threshold: rag.relevance_threshold,
      })}</dl></div>
      <div class="cfg-block"><h4>LLM</h4><dl class="kv">${kv({
        provider: llm.provider, model: llm.model, temperature: llm.temperature, timeout: `${llm.timeout_seconds}s`,
        json_mode: llm.json_mode, api_key_configured: rag.llm_api_key_configured ? "yes (hidden)" : "no", prompt_version: c.prompt_version,
      })}</dl></div>
      <div class="cfg-block"><h4>Index manifest</h4><dl class="kv">${kv({
        generated: fmtDate(im.generated_at),
        documents: (im.knowledge_documents || []).map((d) => `${d.playbook_id} v${d.version} (${d.chunk_count} chunks)`).join(", ") || "—",
        skipped: (im.skipped || []).length,
      })}</dl></div>
      <div class="cfg-block"><h4>Limits</h4><dl class="kv">${kv({
        max_upload: `${(c.limits || {}).max_upload_mb} MB`, file_types: ((c.limits || {}).allowed_extensions || []).join(", "),
        max_playbooks: (c.limits || {}).max_playbooks,
      })}</dl></div>
    </div>`;
}

function renderGraph() {
  const nodes = (state.config && state.config.workflow_nodes) || NODES.map(([node, l]) => ({ node, label: l }));
  const flow = nodes.map((n) => `<span class="flow-node ${n.node === "counsel_review" ? "gate" : ""}">${esc(n.label)}</span>`)
    .join(`<span class="flow-arrow" aria-hidden="true">→</span>`);
  $("#graphPanel").innerHTML = `
    <div class="flow" aria-label="Workflow order">
      <span class="flow-node terminal">START</span><span class="flow-arrow">→</span>${flow}<span class="flow-arrow">→</span><span class="flow-node terminal">END</span>
    </div>
    <p class="small" style="margin-top:10px">
      <span class="flow-node danger" style="padding:2px 8px">Manual Review</span>
      is reached from any node that sets an error (parse, retrieval, model or blocking validation failure).
      Reporting is reachable <strong>only</strong> from Counsel Review with an APPROVED decision; REJECTED ends the run.
    </p>
    ${state.graph ? `
      <details class="disclosure"><summary>Mermaid source (from <code>/api/system/graph</code>)</summary>
        <div style="display:flex;justify-content:flex-end;margin:6px 0"><button type="button" class="btn btn-sm" id="copyMermaid">Copy</button></div>
        <pre class="mermaid-src">${esc(state.graph)}</pre>
      </details>` : ""}`;
  const copy = $("#copyMermaid");
  if (copy) copy.addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.graph); toast("Mermaid source copied", "success"); }
    catch { toast("Copy failed - select the text manually", "error"); }
  });
}

async function runRagSearch() {
  const q = $("#ragQuery").value.trim();
  const out = $("#ragResult");
  if (q.length < 3) { out.innerHTML = `<p class="inline-msg error">Enter at least 3 characters.</p>`; return; }
  if (!state.matterId) { out.innerHTML = `<p class="inline-msg error">Select a matter first (top bar).</p>`; return; }
  const clauseType = $("#ragClauseType").value;
  const btn = $("#ragBtn");
  btn.disabled = true;
  out.innerHTML = `<div class="loading"><span class="spinner"></span> Embedding query and searching…</div>`;
  const params = new URLSearchParams({ q, matter_id: state.matterId });
  if (clauseType) params.set("clause_type", clauseType);
  const t0 = performance.now();
  try {
    const r = await api(`/api/retrieval/search?${params}`);
    const ms = Math.round(performance.now() - t0);
    const used = new Set((r.evidence || []).map((e) => e.chunk_id));
    out.innerHTML = `
      <div class="val-summary">${badge(r.status)}<span class="small">${esc(r.message)}</span>
        <span class="small muted">· ${ms} ms · threshold ${Number(r.relevance_threshold).toFixed(2)} · ${esc(r.embedding_model)}</span></div>
      ${(r.candidates || []).length ? r.candidates.map((c) => `
        <div class="cand ${used.has(c.chunk_id) ? "is-used" : ""}" style="margin-bottom:8px">
          <div class="cand-head">
            <span><span class="cand-label">${esc(c.label)}</span> · rank ${esc(c.rank)}</span>
            <span class="sim-wrap">${simBar(c.similarity, r.relevance_threshold)} <strong>${Number(c.similarity).toFixed(3)}</strong>
              ${badge(c.above_threshold ? "USED" : "BELOW", c.above_threshold ? "Above threshold" : "Below threshold")}</span>
          </div>
          <span class="cite">${esc(c.citation && c.citation.display)}</span>
          <details><summary class="small">Chunk text</summary><pre class="chunk-text">${esc(c.text)}</pre></details>
        </div>`).join("") : `<p class="small muted">No candidates were returned for this filter.</p>`}`;
  } catch (err) {
    out.innerHTML = `<p class="inline-msg error">${esc(err.status === 403 ? `Access denied: ${errorText(err)}` : errorText(err))}</p>`;
  } finally {
    btn.disabled = false;
  }
}
