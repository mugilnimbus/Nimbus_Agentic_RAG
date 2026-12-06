import { $, api, appearancePanel, cardSkeleton, classifyFile, cleanLocalPath, confirmAction, emptyState, failure, formatTime, listSkeleton, loadBenchLink, loadServices, node, openDrawer, readBase64, readyStatus, renderMarkdown, serviceRows, skels, svg } from "/shared.js?v=12";

const state = {
  view: "overview", nav: 0, strategies: [], assets: [], jobs: [], logs: [], settings: null,
  timer: null, performanceWindow: 60, performanceAll: false, executionKind: "", executionPage: 1, logPage: 1,
  logFacets: { categories: [], subcategories: {}, sources: [], targets: [], statuses: [] },
  logFilters: { scope: "all", category: "", subcategory: "", source: "", target: "", status: "", level: "", limit: "250", search: "" },
  assetSearch: "", assetStrategy: "", assetSort: "updated_desc", assetPage: 1, assetPageSize: 12,
  jobsShowAll: false, sourceMode: "file",
  executionStatus: "", executionSearch: "", executions: [],
  promptCatalog: [], promptSelected: "", promptDraft: "", promptDirty: false,
  promptSearch: "", promptGroup: "", promptViewMode: "edit",
};
// Title, one line of help, and the section of the side list for every view.
const viewInfo = {
  overview: ["Overview", "Whether the system is healthy and what was indexed.", "Workspace"],
  assets: ["Assets", "Original files and the knowledge units extracted from them.", "Workspace"],
  ingestion: ["Ingestion", "Add data, and follow the durable jobs that index it.", "Workspace"],
  pipeline: ["Pipeline", "The pipeline that normal chat and new uploads use.", "Workspace"],
  ingestion_logs: ["Ingestion Logs", "Every asset ingestion with exact per-stage processing time.", "Observability"],
  retrieval_logs: ["Retrieval Logs", "Every query with its complete agent and store-retrieval timeline.", "Observability"],
  performance: ["Performance", "Complete request, retrieval, agent, and model timings.", "Observability"],
  logs: ["Logs", "Search every component interaction of the RAG app.", "Observability"],
  prompts: ["Prompts", "Inspect and edit the prompts and policies used by the running system.", "System"],
  settings: ["Settings", "Models, ingestion, and retrieval controls for the RAG app.", "System"],
};
const renderers = {
  overview: () => renderOverview(), assets: () => renderAssets(), ingestion: () => renderIngestion(), pipeline: () => renderPipeline(),
  ingestion_logs: () => renderExecutionLogs("ingestion"), retrieval_logs: () => renderExecutionLogs("retrieval"),
  performance: () => renderPerformance(), logs: () => renderLogs(), prompts: () => renderPrompts(), settings: () => renderSettings(),
};

const say = (text) => window.Kit?.toast(text);
const words = (value) => String(value ?? "").replaceAll("_", " ");
const sentence = (value) => { const text = words(value); return text ? text[0].toUpperCase() + text.slice(1) : text; };
const hashView = () => (viewInfo[location.hash.slice(1)] ? location.hash.slice(1) : "overview");
function goTo(view) { if (location.hash === `#${view}`) setView(view); else location.hash = view; }
function shortTime(seconds) {
  if (!seconds) return "—";
  return new Date(Number(seconds) * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}
function dateText(value) {
  const time = Date.parse(String(value || "").replace(" ", "T"));
  return Number.isFinite(time) ? new Date(time).toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" }) : "—";
}

// Loading shapes for each view.
function skeleton(view) {
  if (view === "overview") return node("div", { class: "stack" },
    node("div", { class: "tiles" }, ...[0, 1, 2].map(() => node("div", { class: "tile", "aria-busy": "true" }, ...skels(3)))),
    node("div", { class: "grid", style: "--cols:2" }, node("div", { class: "card" }, ...skels(1), listSkeleton(5)), node("div", { class: "card" }, ...skels(1), listSkeleton(4))));
  if (view === "assets") return node("div", { class: "stack" }, node("span", { class: "skel toolbar-skel" }), node("div", { class: "card flush" }, listSkeleton(6)));
  if (view === "ingestion") return node("div", { class: "split" }, cardSkeleton(7), node("div", { class: "card" }, ...skels(1), listSkeleton(4)));
  if (view === "pipeline") return node("div", { class: "grid", style: "--cols:2" }, cardSkeleton(8), cardSkeleton(8));
  if (view === "ingestion_logs" || view === "retrieval_logs" || view === "logs") return node("div", { class: "stack" }, node("span", { class: "skel toolbar-skel" }), tableSkeleton(view === "logs" ? 10 : 8));
  if (view === "performance") return node("div", { class: "stack" },
    node("div", { class: "tiles" }, ...[0, 1, 2].map(() => node("div", { class: "tile", "aria-busy": "true" }, ...skels(3)))), cardSkeleton(5), tableSkeleton(5));
  if (view === "prompts") return node("div", { class: "split prompts" }, node("div", { class: "card" }, ...skels(1), listSkeleton(6)), cardSkeleton(9));
  if (view === "settings") return node("div", { class: "stack" }, node("span", { class: "skel toolbar-skel" }), cardSkeleton(6), cardSkeleton(6));
  return cardSkeleton(5);
}

// Buttons inside a drawer are copies, so they carry data-act and these handlers run them.
const actions = {
  asset: ({ id }) => openAsset(state.assets.find((asset) => asset.asset_id === id)),
  history: ({ id }) => openAssetHistory(state.assets.find((asset) => asset.asset_id === id)),
  "delete-asset": ({ id }) => deleteAsset(state.assets.find((asset) => asset.asset_id === id)),
  "job-logs": () => goTo("logs"),
  reindex: () => reindexAssets(),
};
document.addEventListener("click", (event) => {
  const target = event.target.closest("[data-act]");
  if (target) actions[target.dataset.act]?.({ ...target.dataset });
});

async function boot() {
  window.addEventListener("hashchange", () => setView(hashView()));
  window.addEventListener("beforeunload", (event) => {
    if (!state.promptDirty) return;
    event.preventDefault();
    event.returnValue = "";
  });
  await setView(hashView());
}

async function setView(view) {
  if (state.view === "prompts" && view !== "prompts" && state.promptDirty
      && !confirm("Discard the unsaved prompt changes?")) { history.replaceState(null, "", `#${state.view}`); return; }
  const token = ++state.nav;
  state.view = view;
  clearTimeout(state.timer);
  document.querySelectorAll("#dashboard-nav [data-view]").forEach((item) => {
    const on = item.dataset.view === view;
    item.classList.toggle("sel", on);
    if (on) item.setAttribute("aria-current", "true"); else item.removeAttribute("aria-current");
  });
  const settings = view === "settings";
  if (settings) $("#rail-settings").setAttribute("aria-current", "page"); else $("#rail-settings").removeAttribute("aria-current");
  if (settings) $("#rail-dashboard").removeAttribute("aria-current"); else $("#rail-dashboard").setAttribute("aria-current", "page");
  const [title, help, group] = viewInfo[view];
  document.title = `Nimbus · ${title}`;
  $("#view-title").textContent = title;
  $("#view-crumb").textContent = group;
  $("#view-subtitle").textContent = help;
  $("#header-actions").replaceChildren();
  $("#dashboard-main").scrollTop = 0;
  $("#dashboard-view").replaceChildren(skeleton(view));
  try { await renderers[view](); }
  catch (error) {
    if (token === state.nav) $("#dashboard-view").replaceChildren(failure(title, () => setView(view), error.message));
  }
}

// Small builders the six observability and system views share.
const searchBox = (id, placeholder, value, oninput) => node("div", { class: "input-wrap" }, svg('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>'),
  node("input", { class: "input", id, type: "search", value, placeholder, "aria-label": placeholder, oninput }));
const chipRow = (label, options, current, pick) => node("div", { class: "chips", role: "group", "aria-label": label },
  ...options.map(([value, text]) => node("button", { class: "chip", type: "button", "data-filter": true, "aria-pressed": String(value === current), text, onclick: () => pick(value) })));
const debounced = (run, wait = 250) => { let timer; return (...args) => { clearTimeout(timer); timer = setTimeout(() => run(...args), wait); }; };
const tableSkeleton = (rows = 8) => node("div", { class: "card flush", "aria-busy": "true" }, listSkeleton(rows));
function pager(page, size, total, change) {
  const pages = Math.max(1, Math.ceil(total / size));
  const start = (page - 1) * size;
  return node("div", { class: "pager" }, node("span", { text: `Showing ${start + 1}–${Math.min(start + size, total)} of ${total}` }),
    node("div", { class: "row" },
      node("button", { class: "btn sm", type: "button", text: "Previous", disabled: page <= 1, onclick: () => change(page - 1) }),
      node("button", { class: "btn sm", type: "button", text: "Next", disabled: page >= pages, onclick: () => change(page + 1) })));
}
const dataRow = (cells, props = {}) => node("tr", { tabindex: "0", ...props }, ...cells);
const jsonBlock = (value, label) => node("pre", { class: "code", tabindex: "0", "aria-label": label, text: JSON.stringify(value, null, 2) });
const disclosure = (summary, value) => node("details", { class: "disclosure" }, node("summary", { text: summary }), jsonBlock(value, summary));
const specList = (rows) => { const list = dlList(rows); list.classList.add("spec"); return list; };
const shortLabel = (value) => String(value || "").split("/").pop() || String(value || "");
const MARK_FOR = { complete: "ok", success: "ok", running: "run", started: "run", failed: "bad", error: "bad", interrupted: "warn", warning: "warn", info: "info", debug: "idle", ok: "ok" };
const TAG_FOR = { complete: "ok", success: "ok", ok: "ok", running: "info", started: "info", failed: "bad", error: "bad", interrupted: "warn", warning: "warn" };
const statusTag = (status) => node("span", { class: `tag ${TAG_FOR[status] || ""}`.trim(), text: status || "unknown" });
const pressEnter = (open) => (event) => { if (event.key === "Enter" && event.target === event.currentTarget) open(event.currentTarget); };

// Performance: is the app fast, and are the answers good?
const WINDOWS = [[15, "Last 15 minutes"], [60, "Last hour"], [360, "Last 6 hours"], [1440, "Last 24 hours"]];
async function renderPerformance(refresh = false) {
  clearTimeout(state.timer);
  const data = await api(`/api/performance?window_minutes=${state.performanceWindow}`);
  if (state.view !== "performance") return;
  if (!$("#performance-window")) {
    const picker = node("select", { class: "select", id: "performance-window", "aria-label": "Performance window",
      onchange: (event) => { state.performanceWindow = Number(event.target.value); renderPerformance(true).catch((error) => say(error.message)); } },
      ...WINDOWS.map(([value, label]) => node("option", { value, text: label, selected: value === state.performanceWindow ? "selected" : null })));
    $("#header-actions").replaceChildren(picker, node("button", { class: "btn", type: "button", text: "Refresh", onclick: () => renderPerformance(true).catch((error) => say(error.message)) }));
  }
  const overall = data.overall, usage = data.llm_usage, none = overall.count === 0;
  const latency = tile({ label: "Slowest 5% take", hint: "p95 latency: 95 of every 100 measured operations finish faster than this.",
    value: none ? "—" : duration(overall.p95_ms), detail: none ? "No measurements in this window" : `median ${duration(overall.p50_ms)} · ${overall.count.toLocaleString()} measured`,
    tone: none ? "" : "good", title: "Response time",
    body: [specList([["Measurements", overall.count.toLocaleString()], ["Average", duration(overall.avg_ms)], ["Median (p50)", duration(overall.p50_ms)], ["Slowest 5% (p95)", duration(overall.p95_ms)], ["Slowest", duration(overall.max_ms)], ["Window", `${data.window_minutes} minutes`]]),
      node("p", { class: "small muted", text: "Every timed step counts: retrieval, the agent, and model calls. The table below shows which step is slowest." })] });
  const tokens = tile({ label: "Model tokens", hint: "Text units the language model read and wrote. More tokens mean slower and costlier answers.",
    value: usage.total_tokens.toLocaleString(), detail: `${usage.prompt_tokens.toLocaleString()} in · ${usage.completion_tokens.toLocaleString()} out`, title: "Model tokens",
    body: specList([["Input (prompt)", usage.prompt_tokens.toLocaleString()], ["Output (answer)", usage.completion_tokens.toLocaleString()], ["Total", usage.total_tokens.toLocaleString()], ["Window", `${data.window_minutes} minutes`]]) });
  const groups = [...data.groups].sort((a, b) => b.p95_ms - a.p95_ms);
  const chart = groups.length >= 2 ? node("div", { class: "card" },
    node("div", { class: "card-head" }, node("h4", { text: "Slowest steps" }), node("span", { class: "muted", text: "p95 per operation" })),
    node("div", { class: "chart", "data-chart": JSON.stringify({ type: "bar", values: groups.slice(0, 8).map((group) => Math.round(group.p95_ms)), labels: groups.slice(0, 8).map((group) => (group.operation.length > 14 ? `${group.operation.slice(0, 13)}…` : group.operation)), unit: "ms", label: "Slowest 5% of each operation, in milliseconds" }) })) : null;
  const table = node("div", { class: "card flush" },
    node("div", { class: "card-head" }, node("h4", { text: "Timing by operation" }), node("span", { class: "muted", text: `${groups.length} operations` })),
    groups.length ? node("div", { class: "table-wrap" }, node("table", { class: "table static" },
      node("thead", {}, node("tr", {}, node("th", { text: "Operation" }), node("th", { class: "n", text: "Calls" }), node("th", { class: "n hide-sm", text: "Average" }),
        node("th", { class: "n", text: "p50", "data-hint": "Median: half of the calls were faster." }), node("th", { class: "n", text: "p95", "data-hint": "95 of 100 calls were faster." }), node("th", { class: "n hide-sm", text: "Slowest" }))),
      node("tbody", {}, ...groups.map((group) => node("tr", {},
        node("td", {}, node("b", { text: group.operation }), node("div", { class: "small muted", text: group.component })),
        node("td", { class: "n", text: group.count }), node("td", { class: "n hide-sm", text: duration(group.avg_ms) }), node("td", { class: "n", text: duration(group.p50_ms) }),
        node("td", { class: "n", text: duration(group.p95_ms) }), node("td", { class: "n hide-sm", text: duration(group.max_ms) }))))))
      : emptyState("No timings in this window", "Ask a question in Chat or add data. Each timed step appears here."));
  const recent = data.recent.slice(0, state.performanceAll ? 100 : 12);
  const feed = node("div", { class: "card" },
    node("div", { class: "card-head" }, node("h4", { text: "Recent measurements" }), node("span", { class: "muted", text: `${data.recent.length} in the window` })),
    recent.length ? node("div", { class: "list" }, ...recent.map((item) => node("div", { class: "item", tabindex: "0", onclick: (event) => openTiming(item, event.currentTarget), onkeydown: pressEnter((el) => openTiming(item, el)) },
      node("span", { class: `mark ${MARK_FOR[item.status] || "ok"}` }), node("span", { class: "name", text: item.operation }),
      node("span", { class: "meta", text: `${item.component} · ${formatTime(item.timestamp)}` }), node("span", { class: "end", text: duration(item.duration_ms) }))))
      : emptyState("No recent measurements", "New timed steps appear here as the app works."),
    data.recent.length > 12 ? node("button", { class: "btn sm more-jobs", type: "button", text: state.performanceAll ? "Show fewer" : `Show ${Math.min(100, data.recent.length)}`, onclick: () => { state.performanceAll = !state.performanceAll; renderPerformance(true); } }) : null);
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" },
    node("div", { class: "tiles" }, latency, tokens, correctionTile(data.correction)),
    chart, table, feed));
  window.dispatchEvent(new Event("resize"));   // the kit draws a new data-chart on resize
  clearTimeout(state.timer);   // a second load that overlapped this one must not start a second chain
  state.timer = setTimeout(() => state.view === "performance" && renderPerformance(true).catch(() => {}), 5000);
}

function duration(milliseconds) {
  const value = Number(milliseconds || 0);
  return value >= 1000 ? `${(value / 1000).toFixed(2)} s` : `${value.toFixed(value >= 100 ? 0 : 1)} ms`;
}

function openTiming(item, opener) {
  openDrawer(item.operation, [
    node("div", { class: "row" }, statusTag(item.status), node("span", { class: "small muted", text: item.component })),
    specList([["Duration", duration(item.duration_ms)], ["When", formatTime(item.timestamp)], ["Component", item.component]]),
    Object.keys(item.metadata || {}).length ? disclosure("Details", item.metadata) : null,
  ], opener);
}

// Ingestion Logs and Retrieval Logs share one list; a row opens the full run in the drawer.
const EXEC_STATUS = [["", "All"], ["running", "Running"], ["complete", "Complete"], ["failed", "Failed"], ["interrupted", "Interrupted"]];
const EXEC_PAGE = 15;
async function renderExecutionLogs(kind) {
  clearTimeout(state.timer);
  if (state.executionKind !== kind) { state.executionKind = kind; state.executionStatus = ""; state.executionSearch = ""; }
  state.executionPage = 1;
  const reload = () => { state.executionPage = 1; loadExecutionLogs(kind); };
  const run = debounced((value) => { state.executionSearch = value.trim(); reload(); });
  $("#header-actions").replaceChildren(node("button", { class: "btn", type: "button", text: "Refresh", onclick: reload }));
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" },
    node("div", { class: "toolbar" },
      searchBox("execution-search", kind === "ingestion" ? "Search asset or ID" : "Search query or session", state.executionSearch, (event) => run(event.target.value)),
      chipRow(`Filter ${kind} logs by status`, EXEC_STATUS, state.executionStatus, (value) => { state.executionStatus = value; reload(); })),
    node("div", { id: "execution-results", "aria-live": "polite" }, tableSkeleton())));
  await loadExecutionLogs(kind, true);
}

async function loadExecutionLogs(kind, first = false) {
  const params = new URLSearchParams({ kind, limit: "500" });
  if (state.executionStatus) params.set("status", state.executionStatus);
  if (state.executionSearch) params.set("search", state.executionSearch);
  let executions;
  try { executions = (await api(`/api/executions?${params}`)).executions.sort((a, b) => Number(b.started_at) - Number(a.started_at)); }
  catch (error) {
    if (state.view !== `${kind}_logs`) return;
    if (first) throw error;
    $("#execution-results")?.replaceChildren(failure("The logs", () => loadExecutionLogs(kind), error.message));
    return;
  }
  if (state.view !== `${kind}_logs`) return;   // the person switched views while this loaded
  state.executions = executions;
  drawExecutions(kind);
  clearTimeout(state.timer);
  if (state.executions.some((item) => item.status === "running")) state.timer = setTimeout(() => state.view === `${kind}_logs` && loadExecutionLogs(kind), 1500);
}

function drawExecutions(kind) {
  const target = $("#execution-results");
  if (!target) return;
  const rows = state.executions;
  if (!rows.length) {
    const filtered = state.executionStatus || state.executionSearch;
    target.replaceChildren(emptyState(filtered ? "No runs match" : `No ${kind} runs yet`,
      filtered ? "Try another status or a shorter search." : kind === "ingestion" ? "Each time data is added, its run and per-step timings appear here." : "Each question asked in Chat appears here with its search steps and timings."));
    return;
  }
  const pages = Math.max(1, Math.ceil(rows.length / EXEC_PAGE));
  state.executionPage = Math.max(1, Math.min(state.executionPage, pages));
  const start = (state.executionPage - 1) * EXEC_PAGE;
  const visible = rows.slice(start, start + EXEC_PAGE);
  target.replaceChildren(node("div", { class: "card flush" },
    node("div", { class: "table-wrap" }, node("table", { class: "table" },
      node("thead", {}, node("tr", {}, node("th", { text: "Started" }), node("th", { text: "Status" }), node("th", { text: kind === "ingestion" ? "Asset" : "Query" }),
        node("th", { class: "n hide-sm", text: "Steps" }), node("th", { class: "n", text: "Total time" }))),
      node("tbody", {}, ...visible.map(executionRow)))),
    pager(state.executionPage, EXEC_PAGE, rows.length, (page) => { state.executionPage = page; drawExecutions(kind); $("#execution-results")?.scrollIntoView({ block: "start" }); })));
}

function executionRow(item) {
  const summary = item.summary || {};
  const secondary = item.kind === "ingestion"
    ? [summary.chunking_strategy, summary.units !== undefined ? `${summary.units} units` : "", item.subject_id].filter(Boolean).join(" · ")
    : [summary.source, summary.route, summary.sources !== undefined ? `${summary.sources} sources` : "", item.session_id ? "session" : ""].filter(Boolean).join(" · ");
  return dataRow([
    node("td", { class: "nowrap", text: shortTime(item.started_at) }),
    node("td", {}, statusTag(item.status)),
    node("td", {}, node("b", { class: "cell-clip", text: shortLabel(item.label) }), node("div", { class: "small muted cell-clip", text: secondary || item.id })),
    node("td", { class: "n hide-sm", text: String(item.step_count || 0) }),
    node("td", { class: "n", text: item.duration_ms == null ? "Running…" : duration(item.duration_ms) })],
  { "aria-label": `Open ${shortLabel(item.label)}`, onclick: (event) => openExecution(item.id, event.currentTarget), onkeydown: pressEnter((el) => openExecution(item.id, el)) });
}

async function openExecution(executionId, opener) {
  try {
    const run = (await api(`/api/executions/${encodeURIComponent(executionId)}`)).execution;
    const summary = run.summary || {};
    const steps = run.steps || [];
    const maximum = Math.max(1, ...steps.map((step) => Number(step.duration_ms || 0)));
    const broken = steps.find((step) => step.status === "failed");
    openDrawer(shortLabel(run.label), [
      node("div", { class: "row" }, statusTag(run.status), node("span", { class: "small muted", text: `${run.kind} run` })),
      run.status === "failed" ? node("div", { class: "attention bad" }, node("span", { class: "mark bad" }),
        node("div", {}, node("div", { class: "what", text: broken ? `Failed at ${words(broken.name)}` : "This run failed" }),
          node("div", { class: "why", text: broken?.detail || "Open the step details below to see why." }))) : null,
      specList([["Source", run.label], ["Run ID", run.id], ["Started", formatTime(run.started_at)], ["Total time", run.duration_ms == null ? "Running…" : duration(run.duration_ms)], ["Recorded steps", run.step_count || 0]]),
      node("h4", { text: "Steps" }),
      steps.length ? node("div", { class: "stack steps" }, ...steps.map((step) => executionStep(step, maximum))) : node("p", { class: "muted", text: "No steps were recorded for this run." }),
      Object.keys(summary).length ? disclosure("Run summary", summary) : null,
      node("div", { "data-foot": true }, node("button", { class: "btn", type: "button", "data-copy": run.id, text: "Copy run ID" })),
    ], opener);
  } catch (error) { say(error.message); }
}

function executionStep(step, maximum) {
  const width = Math.max(2, (Number(step.duration_ms || 0) / maximum) * 100);
  const metadata = step.metadata || {};
  return node("article", { class: "step" },
    node("div", { class: "item" },
      node("span", { class: `mark ${MARK_FOR[step.status] || "ok"}` }), node("span", { class: "name", text: `${step.sequence}. ${words(step.name)}` }),
      node("span", { class: "meta", text: [step.component, step.detail && step.detail !== step.name ? step.detail : ""].filter(Boolean).join(" · ") }),
      node("span", { class: "end", text: duration(step.duration_ms) }),
      node("div", { class: "progress", "aria-hidden": "true" }, node("i", { style: `width:${width}%` }))),
    Object.keys(metadata).length ? disclosure("Step details", metadata) : null);
}


const JOB_TONE = { complete: "ok", running: "run", queued: "idle", failed: "bad", interrupted: "warn" };
const JOB_TAG = { complete: "ok", running: "info", failed: "bad", interrupted: "warn" };
const jobTag = (status) => node("span", { class: `tag ${JOB_TAG[status] || ""}`.trim(), text: status || "unknown" });
const jobName = (job) => job.result?.original_key?.split("/").pop() || job.detail || job.type;
const isLive = (job) => ["queued", "running"].includes(job.status);


function openService(row, opener) {
  const info = row.info || {};
  const details = Object.entries(info).filter(([, value]) => value !== null && typeof value !== "object" && value !== "");
  openDrawer(row.name, [
    node("div", { class: "row" }, node("span", { class: `tag ${readyStatus(info) ? "ok" : "bad"}`, text: info.status || "unknown" }), node("span", { class: "small muted", text: row.role })),
    readyStatus(info) ? null : node("div", { class: "attention bad" }, node("span", { class: "mark bad" }),
      node("div", {}, node("div", { class: "what", text: `${row.name} is not ready` }),
        node("div", { class: "why", text: "Chat answers and ingestion that need it will fail. Check that it is running, start it if it is not, then reload this page." }))),
    node("dl", { class: "dl" }, ...details.flatMap(([key, value]) => [node("dt", { text: sentence(key) }), node("dd", { text: String(value) })])),
  ], opener);
}

function openJob(job, opener) {
  const percent = Number(job.progress_percent || 0);
  const result = job.result || {};
  const facts = [
    ["Job", `#${job.id}`], ["Type", job.type], ["Stage", job.stage || "queued"], ["Progress", `${percent}%`],
    ["Started", shortTime(job.created_at)], ["Updated", shortTime(job.updated_at)],
    ["Chunking", result.chunking_strategy ? sentence(result.chunking_strategy) : null], ["Knowledge units", result.units ?? null],
    ["Stored in", result.stores?.join(", ") || null],
  ].filter(([, value]) => value !== null && value !== undefined);
  openDrawer(jobName(job), [
    node("div", { class: "row" }, jobTag(job.status), node("span", { class: "small muted", text: job.detail || "" })),
    isLive(job) ? node("div", { class: "progress", role: "progressbar", "aria-label": "Job progress", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100 }, node("i", { style: `width:${percent}%` })) : null,
    job.error ? node("div", { class: "attention bad" }, node("span", { class: "mark bad" }),
      node("div", {}, node("div", { class: "what", text: "This job failed" }), node("div", { class: "why", text: "The cause is below. Fix it, then add the data again from Ingestion." }))) : null,
    job.error ? node("pre", { class: "code", tabindex: "0", "aria-label": "Error text", text: job.error }) : null,
    node("dl", { class: "dl" }, ...facts.flatMap(([term, value]) => [node("dt", { text: term }), node("dd", { text: String(value) })])),
    result.asset_id ? node("details", { class: "disclosure" }, node("summary", { text: "Result and identifiers" }), node("pre", { class: "code", tabindex: "0", text: JSON.stringify(job.result, null, 2) })) : null,
    node("div", { "data-foot": true },
      node("button", { class: "btn", type: "button", "data-close": true, "data-act": "job-logs", text: "View job logs" }),
      result.asset_id ? node("button", { class: "btn primary", type: "button", "data-close": true, "data-act": "asset", "data-id": result.asset_id, text: "Open asset" }) : null),
  ], opener);
}

function tile({ label, hint, value, unit, detail, tone, title, body }) {
  return node("button", { class: `tile${tone ? ` ${tone}` : ""}`, type: "button", onclick: (event) => openDrawer(title, body, event.currentTarget) },
    node("span", { class: "k" }, tone ? node("span", { class: `mark ${tone === "good" ? "ok" : tone}` }) : null, node("span", { "data-hint": hint, text: label })),
    node("span", { class: "v" }, String(value), unit ? node("small", { text: unit }) : null),
    node("span", { class: "d", text: detail }));
}
const dlList = (rows) => node("dl", { class: "dl" }, ...rows.flatMap(([term, value]) => [node("dt", { text: term }), node("dd", { text: String(value) })]));

async function renderOverview() {
  const [system, jobs, performance, logs] = await Promise.all([
    api("/api/system"), api("/api/jobs?limit=5"), api(`/api/performance?window_minutes=${state.performanceWindow}`).catch(() => null),
    api("/api/logs?limit=6&summary=1").catch(() => null)]);
  if (state.view !== "overview") return;
  const health = system.health;
  const services = serviceRows(system);
  const down = services.filter((row) => !readyStatus(row.info));
  const failed = jobs.jobs.filter((job) => job.status === "failed");
  const integrity = health.integrity?.issues || [];
  const servicesBody = (interactive = true) => node("div", { class: "list" }, ...services.map((row) => serviceItem(row, interactive)));
  const notes = [];
  if (down.length) notes.push(node("div", { class: "attention bad" }, node("span", { class: "mark bad" }),
    node("div", {}, node("div", { class: "what", text: `${down.map((row) => row.name).join(", ")} ${down.length === 1 ? "is" : "are"} not ready` }),
      node("div", { class: "why", text: "Chat answers and ingestion that need them will fail. Check that they are running, then reload." })),
    node("div", { class: "acts" }, node("button", { class: "btn sm primary", type: "button", text: "See services", onclick: (event) => openDrawer("Services", servicesBody(false), event.currentTarget) }))));
  if (failed.length) notes.push(node("div", { class: "attention bad" }, node("span", { class: "mark bad" }),
    node("div", {}, node("div", { class: "what", text: `${failed.length === 1 ? `Job #${failed[0].id}` : `${failed.length} recent jobs`} failed` }),
      node("div", { class: "why", text: (failed[0].error || "Open the job to see why.").split("\n")[0].slice(0, 160) })),
    node("div", { class: "acts" }, node("button", { class: "btn sm primary", type: "button", text: "Open job", onclick: (event) => openJob(failed[0], event.currentTarget) }))));
  if (integrity.length) notes.push(node("div", { class: "attention" }, node("span", { class: "mark warn" }),
    node("div", {}, node("div", { class: "what", text: `${integrity.length} ${integrity.length === 1 ? "asset has" : "assets have"} missing stored files` }),
      node("div", { class: "why", text: "Chat may not find them. Open Assets, then delete and add them again." })),
    node("div", { class: "acts" }, node("button", { class: "btn sm", type: "button", text: "Open Assets", onclick: () => goTo("assets") }))));
  if (!notes.length) notes.push(node("div", { class: "attention ok" }, node("span", { class: "mark ok" }),
    node("div", {}, node("div", { class: "what", text: "Everything is running" }),
      node("div", { class: "why", text: `All ${services.length} services answer and no recent job failed.` }))));

  const correction = performance?.correction;
  const embedding = health.metadata?.embedding || {};
  const tiles = [
    tile({ label: "Assets", hint: "Original files, folders, or texts you added. Each one is stored once and cut into knowledge units.", value: health.assets, detail: "indexed originals",
      title: "Assets", body: [specList([["Indexed assets", health.assets], ["Knowledge units", health.units], ["Integrity check", health.integrity?.status || "unknown"], ["Assets checked", health.integrity?.assets_checked ?? "—"], ["Problems found", integrity.length]]),
        node("div", { "data-foot": true }, node("a", { class: "btn primary", href: "#assets", "data-close": true, text: "Open Assets" }))] }),
    tile({ label: "Knowledge units", hint: "The searchable pieces the files were cut into. Chat answers come from these.", value: health.units, detail: `${health.metadata?.vector?.points_count ?? 0} in vector search`,
      title: "Knowledge units", body: specList([["Knowledge units", health.units], ["Metadata vectors", health.metadata?.vector?.points_count ?? "—"], ["Detail vectors", health.metadata?.detail_vector?.points_count ?? "—"],
        ["Embedding mode", embedding.mode || "unknown"], ["Embedding model", health.embedding_model || "unknown"], ["Vector size", embedding.expected_dimension ?? "—"], ["Last embedding error", embedding.last_error || "none"]]) }),
    correctionTile(correction, health),
  ];
  const jobsCard = node("div", { class: "card" },
    node("div", { class: "card-head" }, node("h4", { text: "Recent jobs" }), node("button", { class: "link", type: "button", text: "See all", onclick: () => goTo("ingestion") })),
    jobs.jobs.length ? node("div", { class: "list" }, ...jobs.jobs.map((job) => jobItem(job)))
      : emptyState("No ingestion jobs yet", "Jobs appear here while data is indexed.", node("button", { class: "btn sm primary", type: "button", text: "Ingest data", onclick: () => goTo("ingestion") })));
  $("#header-actions").replaceChildren(node("button", { class: "btn primary", type: "button", text: "Ingest data", "data-hint": "Add a file, folder, or text to the knowledge base.", onclick: () => goTo("ingestion") }));
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" },
    ...notes, node("div", { class: "tiles" }, ...tiles),
    node("div", { class: "grid", style: "--cols:2" },
      node("div", { class: "card" },
        node("div", { class: "card-head" }, node("h4", { text: "Services" })),
        servicesBody()),
      jobsCard),
    recentLogsCard(logs),
    node("div", { class: "card" }, node("div", { class: "row between" },
      node("div", {}, node("h4", { text: "Reset the system" }), node("p", { class: "small muted", text: "Clears assets, vectors, graph data, structured rows, sessions, memory, jobs, and logs. You cannot undo it." })),
      node("button", { class: "btn danger", type: "button", text: "Reset everything", onclick: resetAll })))));
}

function recentLogsCard(logs) {
  const head = node("div", { class: "card-head" }, node("h4", { text: "Recent logs" }),
    node("button", { class: "link", type: "button", text: "See all logs", "data-hint": "Every component interaction, searchable.", onclick: () => goTo("logs") }));
  if (!logs) return node("div", { class: "card" }, head, failure("Recent logs", () => renderOverview()));
  if (!logs.logs.length) return node("div", { class: "card" }, head, emptyState("No logs yet", "Every component interaction appears here as it happens."));
  return node("div", { class: "card" }, head, node("div", { class: "list" }, ...logs.logs.map((log) => node("div", {
    class: "item", tabindex: "0", "aria-label": `Open ${log.event}`, onclick: (event) => openLog(log, event.currentTarget), onkeydown: pressEnter((el) => openLog(log, el)) },
    node("span", { class: `mark ${MARK_FOR[log.level] || "idle"}` }), node("span", { class: "name", text: log.event }),
    node("span", { class: "meta", text: `${logCategoryLabel(log.category)} · ${log.message || ""}` }), node("span", { class: "end", text: shortTime(log.timestamp) })))));
}

function correctionTile(correction, health) {
  if (correction === undefined || correction === null) return tile({ label: "Correction rate", hint: "The share of rated answers that people marked as wrong.", value: "—", detail: "Could not load ratings", title: "Correction rate", body: node("p", { class: "muted", text: "The ratings did not load. Reload the page to try again." }) });
  const none = correction.rate === null;
  const percent = none ? "None" : `${Math.round(correction.rate * 100)}%`;
  return tile({ label: "Correction rate", hint: "The share of rated answers that people marked as wrong. Review the answers when it passes the limit.",
    value: percent, detail: none ? "No rated answers yet" : `${correction.down} of ${correction.rated} latest ratings down`, tone: none ? "" : correction.review_needed ? "warn" : "good",
    title: "Correction rate", body: [specList([["Rate", percent], ["Rated answers", correction.rated ?? 0], ["Rated down", correction.down ?? 0], ["Review above", `${Math.round((correction.threshold ?? 0) * 100)}%`],
      ...(health ? [["Sessions", health.sessions]] : [])]), correction.review_needed ? node("div", { class: "attention" }, node("span", { class: "mark warn" }), node("div", {}, node("div", { class: "what", text: "Review the corrected answers" }), node("div", { class: "why", text: "Too many answers were rated down. Open the chat history to see which ones." }))) : null] });
}

function serviceItem(row, interactive = true) {
  const ok = readyStatus(row.info);
  return node("div", interactive ? { class: "item", tabindex: "0", onclick: (event) => openService(row, event.currentTarget) } : { class: "item static" },
    node("span", { class: `mark ${ok ? "ok" : "bad"}` }), node("span", { class: "name", text: row.name }),
    node("span", { class: "meta", text: row.role }), node("span", { class: "end", text: row.info?.status || "unknown" }));
}

function jobItem(job) {
  const percent = Number(job.progress_percent || 0);
  return node("div", { class: "item", tabindex: "0", onclick: (event) => openJob(job, event.currentTarget) },
    node("span", { class: `mark ${JOB_TONE[job.status] || "idle"}` }), node("span", { class: "name", text: jobName(job) }),
    node("span", { class: "meta", text: [`Job #${job.id}`, isLive(job) ? `${job.stage || "queued"} ${percent}%` : job.detail, shortTime(job.updated_at)].filter(Boolean).join(" · ") }),
    node("span", { class: "end" }, jobTag(job.status)),
    isLive(job) ? node("div", { class: "progress", role: "progressbar", "aria-label": `Progress of job ${job.id}`, "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100 }, node("i", { style: `width:${percent}%` })) : null);
}

function resetAll() {
  confirmAction("Reset everything?", "This permanently clears every Nimbus data store and local session. You cannot undo it.", "Reset everything", async () => {
    try { await api("/api/reset", { method: "POST", body: { confirm: true } }); say("System reset complete"); await setView(state.view); }
    catch (error) { say(error.message); }
  });
}

async function renderIngestion() {
  if (!state.strategies.length) state.strategies = (await api("/api/chunking-strategies")).strategies;
  if (state.view !== "ingestion") return;
  $("#dashboard-view").replaceChildren(node("div", { class: "split" }, ingestForm(),
    node("div", { class: "card", id: "jobs-card" }, node("div", { class: "card-head" }, node("h4", { text: "Jobs" })), listSkeleton(4))));
  await loadJobs(true);
}

async function loadJobs(initial = false) {
  clearTimeout(state.timer);
  const card = $("#jobs-card");
  let jobs;
  try { jobs = (await api("/api/jobs?limit=100")).jobs; }
  catch (error) {
    if (initial && card) card.replaceChildren(failure("Jobs", () => loadJobs(true), error.message));
    return;
  }
  if (state.view !== "ingestion" || !$("#jobs-card")) return;
  state.jobs = jobs;
  const shown = state.jobsShowAll ? jobs : jobs.slice(0, 20);
  const live = jobs.filter(isLive).length;
  $("#jobs-card").replaceChildren(
    node("div", { class: "card-head" }, node("h4", { text: "Jobs" }), node("span", { class: "muted", text: jobs.length ? `${live ? `${live} running · ` : ""}${jobs.length} in all` : "" })),
    jobs.length ? node("div", { class: "list" }, ...shown.map((job) => jobItem(job))) : emptyState("No ingestion jobs yet", "Add data with the form. Each job shows its stage and progress here."),
    jobs.length > 20 ? node("button", { class: "link more-jobs", type: "button", text: state.jobsShowAll ? "Show fewer" : `Show all ${jobs.length}`, onclick: () => { state.jobsShowAll = !state.jobsShowAll; loadJobs(); } }) : null);
  if (live) state.timer = setTimeout(() => state.view === "ingestion" && loadJobs(), 1200);
}

function ingestForm() {
  const strategy = node("select", { class: "select", id: "ing-strategy", "aria-label": "Chunking strategy", "aria-describedby": "ing-strategy-help" },
    node("option", { value: "", text: "Select a chunking strategy…" }),
    ...state.strategies.map((item) => node("option", { value: item.id, text: item.label })));
  const strategyHelp = node("span", { class: "help", id: "ing-strategy-help", text: "Choose how Nimbus cuts the text into retrieval chunks." });
  const queryPatterns = node("textarea", { class: "textarea", id: "ing-patterns", rows: "3", placeholder: "One expected question per line" });
  const queryField = node("div", { class: "field", hidden: true },
    node("label", { for: "ing-patterns", "data-hint": "Questions you expect to ask. The chunk boundaries are chosen to answer them.", text: "Known question patterns" }), queryPatterns);
  const databases = ["vector", "graph", "sql"].map((value) => ({ value, box: node("input", { type: "checkbox", value, checked: true }) }));
  const name = node("input", { class: "input", id: "ing-label", name: "asset_display_label", placeholder: "Optional. The file name is used when empty.", autocomplete: "off", spellcheck: "false", "data-np-autofill": "off", "data-1p-ignore": "true", "data-lpignore": "true", "data-bwignore": "true" });
  const file = node("input", { class: "input", id: "ing-file", type: "file", "aria-label": "File to upload" });
  const path = node("input", { class: "input", id: "ing-path", placeholder: "Path of a file or folder on the machine that runs Nimbus", "aria-label": "Local file or folder path", autocomplete: "off" });
  const text = node("textarea", { class: "textarea", id: "ing-text", rows: "6", placeholder: "Paste the text here", "aria-label": "Pasted text" });
  const panes = { file, path, text };
  const errorText = node("span", {});
  const error = node("span", { class: "err", id: "ing-error", role: "alert", hidden: true }, node("span", { class: "mark bad" }), errorText);
  const submit = node("button", { class: "btn primary", type: "submit", text: "Start ingestion", "data-hint": "Queue the job. It keeps running if you leave this page." });
  const sync = () => {
    Object.entries(panes).forEach(([mode, element]) => { element.hidden = mode !== state.sourceMode; });
    modes.forEach(([mode], index) => segmented.children[index].setAttribute("aria-pressed", String(mode === state.sourceMode)));
  };
  const modes = [["file", "Upload a file"], ["path", "Local path"], ["text", "Pasted text"]];
  const segmented = node("div", { class: "segmented", role: "group", "aria-label": "Where the data comes from" },
    ...modes.map(([mode, label]) => node("button", { type: "button", "aria-pressed": "false", text: label, onclick: () => { state.sourceMode = mode; sync(); } })));
  sync();
  strategy.addEventListener("change", () => {
    const selected = state.strategies.find((item) => item.id === strategy.value);
    strategyHelp.textContent = selected ? `Best for: ${selected.best_for}. Trade-off: ${selected.trade_off}.` : "Choose how Nimbus cuts the text into retrieval chunks.";
    queryField.hidden = strategy.value !== "query_aware";
    strategy.removeAttribute("aria-invalid");
  });
  const fail = (message) => { errorText.textContent = message; error.hidden = false; };
  return node("form", { class: "card stack", id: "ingest-form", novalidate: true, onsubmit: async (event) => {
    event.preventDefault();
    error.hidden = true;
    if (!strategy.value) { strategy.setAttribute("aria-invalid", "true"); return fail("Select a chunking strategy first."); }
    const chosen = databases.filter((item) => item.box.checked).map((item) => item.value);
    if (!chosen.length) return fail("Select at least one database to store the chunks in.");
    const selected = state.sourceMode === "file" ? file.files[0] : null;
    const localPath = state.sourceMode === "path" ? cleanLocalPath(path.value) : "";
    const pasted = state.sourceMode === "text" ? text.value.trim() : "";
    if (!selected && !localPath && !pasted) return fail("Choose a file, give a path, or paste some text.");
    const payload = { chunking_strategy: strategy.value, databases: chosen, query_patterns: queryPatterns.value.split("\n").map((value) => value.trim()).filter(Boolean),
      name: name.value.trim() || selected?.name || localPath.split(/[\\/]/).pop() || "Pasted asset" };
    submit.setAttribute("aria-busy", "true"); submit.disabled = true;
    try {
      if (localPath) payload.path = localPath;
      else if (selected) { payload.file_data = await readBase64(selected); payload.source_name = selected.name; payload.mime_type = selected.type || "application/octet-stream"; payload.file_type = classifyFile(selected); }
      else { payload.text = pasted; payload.file_type = "text"; }
      await api("/api/assets", { method: "POST", body: payload });
      file.value = ""; path.value = ""; text.value = ""; name.value = ""; queryPatterns.value = "";
      say("Ingestion queued");
      await loadJobs();
    } catch (failed) { fail(failed.message); }
    finally { submit.removeAttribute("aria-busy"); submit.disabled = false; }
  } },
    node("div", { class: "card-head" }, node("h4", { text: "Add data" }), node("span", { class: "muted", text: "The original stays in MinIO" })),
    node("div", { class: "field" }, node("label", { for: "ing-strategy", "data-hint": "How the text is cut into pieces for search. Each strategy suits different files.", text: "Chunking strategy" }), strategy, strategyHelp),
    node("div", { class: "field", role: "group", "aria-labelledby": "ing-stores" },
      node("span", { class: "flabel", id: "ing-stores", "data-hint": "Chunks are copied to every database you tick. Vector finds by meaning, Graph by relationships, SQL by fields.", text: "Store chunks in" }),
      node("div", { class: "row" }, ...databases.map((item) => node("label", { class: "check" }, item.box, node("span", { class: "t", text: item.value === "sql" ? "SQL" : sentence(item.value) }))))),
    queryField,
    node("div", { class: "field" }, node("label", { for: "ing-label", text: "Asset label" }), name),
    node("div", { class: "field" }, node("span", { class: "flabel", "data-hint": "Pick one source. A path is read on the machine that runs Nimbus.", text: "Source" }), segmented, file, path, text),
    error,
    node("div", { class: "row" }, submit));
}

async function renderAssets() {
  state.assets = (await api("/api/assets")).assets;
  if (state.view !== "assets") return;
  const ingest = node("button", { class: "btn primary", type: "button", text: "Ingest data", "data-hint": "Add a file, folder, or text to the knowledge base.", onclick: () => goTo("ingestion") });
  $("#header-actions").replaceChildren(ingest);
  if (!state.assets.length) {
    $("#dashboard-view").replaceChildren(emptyState("No assets indexed yet", "Documents, code, datasets, and folders you add appear here with their knowledge units.",
      node("button", { class: "btn sm primary", type: "button", text: "Ingest data", onclick: () => goTo("ingestion") })));
    return;
  }
  const strategies = [...new Set(state.assets.map((asset) => asset.chunking_strategy))].sort();
  const totalUnits = state.assets.reduce((total, asset) => total + Number(asset.unit_count || 0), 0);
  const search = node("input", { class: "input", id: "asset-search", type: "search", value: state.assetSearch, placeholder: "Search assets", "aria-label": "Search assets by name or ID",
    oninput: (event) => { state.assetSearch = event.target.value; state.assetPage = 1; renderAssetResults(); } });
  const strategyFilter = node("select", { class: "select", id: "asset-strategy", "aria-label": "Filter assets by chunking strategy",
    onchange: (event) => { state.assetStrategy = event.target.value; state.assetPage = 1; renderAssetResults(); } },
    node("option", { value: "", text: "All strategies" }),
    ...strategies.map((value) => node("option", { value, text: strategyLabel(value), selected: value === state.assetStrategy ? "selected" : null })));
  const sort = node("select", { class: "select", id: "asset-sort", "aria-label": "Sort assets",
    onchange: (event) => { state.assetSort = event.target.value; state.assetPage = 1; renderAssetResults(); } },
    ...[["updated_desc", "Recently updated"], ["name_asc", "Name A–Z"], ["name_desc", "Name Z–A"], ["units_desc", "Most knowledge units"], ["units_asc", "Fewest knowledge units"]]
      .map(([value, label]) => node("option", { value, text: label, selected: value === state.assetSort ? "selected" : null })));
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" },
    node("div", { class: "toolbar" },
      node("div", { class: "input-wrap" }, svg('<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>'), search),
      strategyFilter, sort, node("span", { class: "spacer" }),
      node("span", { class: "small muted", text: `${state.assets.length} assets · ${totalUnits.toLocaleString()} knowledge units` })),
    node("div", { id: "asset-results", "aria-live": "polite" })));
  renderAssetResults();
}

function renderAssetResults() {
  const target = $("#asset-results");
  if (!target) return;
  const query = state.assetSearch.trim().toLowerCase();
  const filtered = state.assets.filter((asset) => {
    if (state.assetStrategy && asset.chunking_strategy !== state.assetStrategy) return false;
    return !query || `${asset.name} ${asset.asset_id} ${asset.chunking_strategy}`.toLowerCase().includes(query);
  });
  const comparators = {
    updated_desc: (a, b) => assetTimestamp(b) - assetTimestamp(a) || a.name.localeCompare(b.name),
    name_asc: (a, b) => assetDisplayName(a.name).label.localeCompare(assetDisplayName(b.name).label),
    name_desc: (a, b) => assetDisplayName(b.name).label.localeCompare(assetDisplayName(a.name).label),
    units_desc: (a, b) => Number(b.unit_count || 0) - Number(a.unit_count || 0) || a.name.localeCompare(b.name),
    units_asc: (a, b) => Number(a.unit_count || 0) - Number(b.unit_count || 0) || a.name.localeCompare(b.name),
  };
  filtered.sort(comparators[state.assetSort] || comparators.updated_desc);
  if (!filtered.length) {
    target.replaceChildren(emptyState("No matching assets", "Try a different name, asset ID, or chunking strategy.",
      node("button", { class: "btn sm", type: "button", text: "Clear filters", onclick: clearAssetFilters })));
    return;
  }
  const pageCount = Math.max(1, Math.ceil(filtered.length / state.assetPageSize));
  state.assetPage = Math.max(1, Math.min(state.assetPage, pageCount));
  const start = (state.assetPage - 1) * state.assetPageSize;
  const visible = filtered.slice(start, start + state.assetPageSize);
  target.replaceChildren(node("div", { class: "card flush" },
    node("div", { class: "table-wrap" }, node("table", { class: "table assets-table" },
      node("thead", {}, node("tr", {}, node("th", { text: "Name" }), node("th", { class: "hide-sm", text: "Strategy", "data-hint": "How the file was cut into knowledge units." }),
        node("th", { class: "n", text: "Units", "data-hint": "Knowledge units: the searchable pieces of this asset." }), node("th", { class: "hide-sm", text: "Updated" }))),
      node("tbody", {}, ...visible.map(assetRow)))),
    node("div", { class: "pager" }, node("span", { text: `Showing ${start + 1}–${start + visible.length} of ${filtered.length}` }),
      node("div", { class: "row" },
        node("button", { class: "btn sm", type: "button", text: "Previous", disabled: state.assetPage === 1, onclick: () => changeAssetPage(state.assetPage - 1) }),
        node("button", { class: "btn sm", type: "button", text: "Next", disabled: state.assetPage === pageCount, onclick: () => changeAssetPage(state.assetPage + 1) })))));
}

function assetRow(asset) {
  const display = assetDisplayName(asset.name);
  return node("tr", { tabindex: "0", "aria-label": `Open ${display.label}`, onclick: (event) => openAsset(asset, event.currentTarget) },
    node("td", {}, node("div", { class: "row name-cell" }, node("span", { class: "tag", text: display.extension }), node("b", { class: "asset-name", text: display.label }))),
    node("td", { class: "hide-sm" }, node("span", { class: "muted", text: strategyLabel(asset.chunking_strategy) })),
    node("td", { class: "n", text: Number(asset.unit_count || 0).toLocaleString() }),
    node("td", { class: "hide-sm muted", text: dateText(asset.updated_at || asset.created_at) }));
}

function changeAssetPage(page) {
  state.assetPage = page;
  renderAssetResults();
  $("#asset-results")?.scrollIntoView({ block: "start" });
}

function clearAssetFilters() {
  state.assetSearch = ""; state.assetStrategy = ""; state.assetPage = 1;
  $("#asset-search").value = "";
  const strategy = $("#asset-strategy");
  strategy.value = "";
  window.Kit?.syncSelect(strategy);
  renderAssetResults();
}

function assetDisplayName(name) {
  const value = String(name || "Untitled asset").trim();
  const match = value.match(/\.([a-z0-9]+)$/i);
  const extension = (match?.[1] || "FILE").toUpperCase();
  let label = match ? value.slice(0, -match[0].length) : value;
  label = label.replace(/\s+_\s+uv$/i, "").replaceAll("_", " ").replace(/\s+/g, " ").trim();
  return { label: label || value, extension };
}
const strategyLabel = (value) => words(value || "unknown").replace(/\b\w/g, (letter) => letter.toUpperCase());
function assetTimestamp(asset) {
  const value = Date.parse(String(asset.updated_at || asset.created_at || "").replace(" ", "T"));
  return Number.isFinite(value) ? value : 0;
}

function openAsset(asset, opener) {
  if (!asset) return;
  const display = assetDisplayName(asset.name);
  const problems = asset.integrity || [];
  openDrawer(display.label, [
    node("div", { class: "row" }, node("span", { class: "tag info", text: strategyLabel(asset.chunking_strategy) }), node("span", { class: "small muted", text: `${Number(asset.unit_count || 0).toLocaleString()} knowledge units` })),
    problems.length ? node("div", { class: "attention" }, node("span", { class: "mark warn" }),
      node("div", {}, node("div", { class: "what", text: "Some stored files are missing" }), node("div", { class: "why", text: `${problems.join(", ")}. Delete this asset and add it again.` }))) : null,
    node("dl", { class: "dl spec" },
      node("dt", { text: "File name" }), node("dd", { text: asset.name }),
      node("dt", { text: "Asset ID", "data-hint": "The permanent identifier other tools use for this asset." }), node("dd", {}, node("code", { class: "wrap", text: asset.asset_id })),
      node("dt", { text: "Version" }), node("dd", { text: asset.version_id || "—" }),
      node("dt", { text: "Stored in", "data-hint": "The databases that hold this asset's chunks." }), node("dd", { text: (asset.databases || []).join(", ") || "—" }),
      node("dt", { text: "Added" }), node("dd", { text: dateText(asset.created_at) }),
      node("dt", { text: "Updated" }), node("dd", { text: dateText(asset.updated_at) }),
      node("dt", { text: "Checksum", "data-hint": "A fingerprint of the original file." }), node("dd", {}, node("code", { class: "wrap", text: asset.checksum || "—" }))),
    node("div", { "data-foot": true },
      node("button", { class: "btn danger", type: "button", "data-close": true, "data-act": "delete-asset", "data-id": asset.asset_id, "aria-label": `Delete ${display.label}`, text: "Delete" }),
      node("button", { class: "btn", type: "button", "data-copy": asset.asset_id, text: "Copy ID" }),
      node("button", { class: "btn", type: "button", "data-act": "history", "data-id": asset.asset_id, text: "History" }),
      node("a", { class: "btn", href: `/api/assets/${asset.asset_id}/original`, text: "Download" }),
      node("a", { class: "btn primary", href: `/manifest?asset=${encodeURIComponent(asset.asset_id)}`, text: "Open manifest" })),
  ], opener);
}

async function openAssetHistory(asset) {
  if (!asset) return;
  const label = assetDisplayName(asset.name).label;
  openDrawer(`History: ${label}`, [node("div", { class: "stack", "aria-busy": "true" }, ...skels(5))]);
  try {
    const data = await api(`/api/assets/${asset.asset_id}/history`);
    const eventItem = (event) => node("div", { class: "item" },
      node("span", { class: `mark ${event.level === "error" ? "bad" : event.level === "warning" ? "warn" : "ok"}` }),
      node("span", { class: "name", text: words(event.event) }), node("span", { class: "meta", text: event.message }),
      node("span", { class: "end", text: event.context?.current !== undefined ? `${event.context.current}/${event.context.total}` : shortTime(event.timestamp) }));
    const runs = data.history.length ? data.history.map((run) => node("section", { class: "stack history-run" },
      node("div", { class: "row" }, jobTag(run.job.status), node("b", { text: `Job #${run.job.id}` }), node("span", { class: "small muted", text: formatTime(run.job.created_at) })),
      node("div", { class: "list events" }, ...run.events.map(eventItem))))
      : [node("p", { class: "muted", text: `This asset was ingested before job timelines were recorded (${data.ingestion.extracted_at || "earlier"}). Its manifest and extraction details are still available.` })];
    openDrawer(`History: ${label}`, [
      specList([["Extractor", data.ingestion.extractor || "unknown"], ["Extracted", data.ingestion.extracted_at || "unknown"], ["Primary sources", data.ingestion.primary_sources ?? "—"]]),
      ...runs,
      node("div", { "data-foot": true }, node("button", { class: "btn", type: "button", "data-act": "asset", "data-id": asset.asset_id, text: "Back to asset" })),
    ]);
  } catch (error) {
    openDrawer(`History: ${label}`, [failure("The history", { "data-act": "history", "data-id": asset.asset_id }, error.message)]);
  }
}

function deleteAsset(asset) {
  if (!asset) return;
  const label = assetDisplayName(asset.name).label;
  confirmAction(`Delete ${label}?`, "This removes the original, its knowledge units, and its graph and vector entries from every store. You cannot undo it.", "Delete asset", async () => {
    try { await api(`/api/assets/${asset.asset_id}`, { method: "DELETE" }); say("Asset deleted"); if (state.view === "assets") await renderAssets(); }
    catch (error) { say(error.message); }
  });
}

// Logs: every component interaction, filtered by level and component, newest first.
const LOG_LEVELS = [["", "All levels"], ["error", "Errors"], ["warning", "Warnings"], ["info", "Info"], ["debug", "Debug"]];
const LOG_PAGE = 25;
async function renderLogs() {
  state.logFacets = await api(`/api/log-facets?scope=${encodeURIComponent(state.logFilters.scope)}`);
  if (state.view !== "logs") return;
  state.logPage = 1;
  const apply = () => { state.logPage = 1; loadFilteredLogs(); };
  const run = debounced((value) => { state.logFilters.search = value.trim(); apply(); });
  const component = [["", "All components"], ...state.logFacets.categories.map((value) => [value, logCategoryLabel(value)])];
  const more = [
    logSelect("log-subcategory", "Subcategory", logSubcategoryOptions(), state.logFilters.subcategory, (value) => { state.logFilters.subcategory = value; apply(); }),
    logSelect("log-source", "Source", [["", "All sources"], ...state.logFacets.sources.map((value) => [value, value])], state.logFilters.source, (value) => { state.logFilters.source = value; apply(); }),
    logSelect("log-target", "Target", [["", "All targets"], ...state.logFacets.targets.map((value) => [value, value])], state.logFilters.target, (value) => { state.logFilters.target = value; apply(); }),
    logSelect("log-status", "Status", [["", "All statuses"], ...["success", "error", "running", "started", "complete", "failed"].map((value) => [value, value])], state.logFilters.status, (value) => { state.logFilters.status = value; apply(); }),
    logSelect("log-limit", "Rows to load", [100, 250, 500, 1000].map((value) => [String(value), `${value} rows`]), state.logFilters.limit, (value) => { state.logFilters.limit = value; apply(); }),
  ];
  $("#header-actions").replaceChildren(node("button", { class: "btn", type: "button", text: "Refresh", onclick: apply }));
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" },
    node("div", { class: "toolbar" },
      searchBox("log-search", "Search event, message, or ID", state.logFilters.search, (event) => run(event.target.value)),
      chipRow("Filter by level", LOG_LEVELS, state.logFilters.level, (value) => { state.logFilters.level = value; apply(); })),
    node("div", { class: "toolbar" }, chipRow("Filter by component", component, state.logFilters.category, async (value) => {
      state.logFilters.category = value; state.logFilters.subcategory = "";
      const sub = $("#log-subcategory");
      if (sub) { sub.replaceChildren(...logSubcategoryOptions().map(([optionValue, text]) => node("option", { value: optionValue, text }))); sub.value = ""; window.Kit?.syncSelect(sub); }
      apply();
    })),
    node("details", { class: "disclosure" }, node("summary", { text: "More filters" }), node("div", { class: "toolbar filters-more" }, ...more)),
    node("div", { id: "log-results", "aria-live": "polite" }, tableSkeleton(10))));
  await loadFilteredLogs(true);
}

function logSelect(id, label, values, selected, onchange) {
  return node("select", { class: "select", id, "aria-label": label, onchange: (event) => onchange(event.target.value) },
    ...values.map(([value, text]) => node("option", { value, text, selected: String(value) === String(selected) ? "selected" : null })));
}

function logCategoryLabel(value) {
  return ({ tool: "Tool calls", frontend_api: "Frontend / API", llm: "LLM requests", database: "Database requests", internal: "Internal" })[value] || sentence(value);
}

function logSubcategoryOptions() {
  const category = state.logFilters.category;
  const values = category ? (state.logFacets.subcategories[category] || []) : [...new Set(Object.values(state.logFacets.subcategories || {}).flat())].sort();
  return [["", "All subcategories"], ...values.map((value) => [value, words(value)])];
}

async function loadFilteredLogs(first = false) {
  const params = new URLSearchParams({ limit: state.logFilters.limit || "250", summary: "1", scope: state.logFilters.scope || "all" });
  ["category", "subcategory", "source", "target", "status", "level", "search"].forEach((key) => { if (state.logFilters[key]) params.set(key, state.logFilters[key]); });
  try { state.logs = (await api(`/api/logs?${params}`)).logs; }
  catch (error) {
    if (first) throw error;
    $("#log-results")?.replaceChildren(failure("The logs", () => loadFilteredLogs(), error.message));
    return;
  }
  drawLogs();
}

function drawLogs() {
  const target = $("#log-results");
  if (!target) return;
  const rows = [...state.logs].sort((a, b) => Number(b.timestamp) - Number(a.timestamp));
  if (!rows.length) {
    const filtered = Object.entries(state.logFilters).some(([key, value]) => value && !["scope", "limit"].includes(key));
    target.replaceChildren(emptyState(filtered ? "No log entries match" : "No log entries yet",
      filtered ? "Try fewer filters or a shorter search." : "Every model call, tool call, and database request appears here once the app is used.",
      filtered ? node("button", { class: "btn sm", type: "button", text: "Clear filters", onclick: clearLogFilters }) : null));
    return;
  }
  const pages = Math.max(1, Math.ceil(rows.length / LOG_PAGE));
  state.logPage = Math.max(1, Math.min(state.logPage || 1, pages));
  const start = (state.logPage - 1) * LOG_PAGE;
  const visible = rows.slice(start, start + LOG_PAGE);
  target.replaceChildren(node("div", { class: "card flush" },
    node("div", { class: "table-wrap" }, node("table", { class: "table" },
      node("thead", {}, node("tr", {}, node("th", { text: "Time" }), node("th", { text: "Level" }), node("th", { class: "hide-sm", text: "Component" }), node("th", { text: "Event" }),
        node("th", { class: "n hide-sm", text: "Duration" }), node("th", { class: "hide-sm", text: "Status" }))),
      node("tbody", {}, ...visible.map(logRow)))),
    pager(state.logPage, LOG_PAGE, rows.length, (page) => { state.logPage = page; drawLogs(); $("#log-results")?.scrollIntoView({ block: "start" }); })));
}

function clearLogFilters() {
  Object.assign(state.logFilters, { category: "", subcategory: "", source: "", target: "", status: "", level: "", search: "" });
  renderLogs();
}

function logRow(log) {
  const path = [log.source_component, log.target_component].filter(Boolean);
  return dataRow([
    node("td", { class: "nowrap", text: shortTime(log.timestamp) }),
    node("td", {}, node("span", { class: "row level" }, node("span", { class: `mark ${MARK_FOR[log.level] || "idle"}` }), node("span", { text: log.level }))),
    node("td", { class: "hide-sm" }, node("b", { class: "cell-clip", text: path.length > 1 ? `${path[0]} → ${path[1]}` : path[0] || log.component || "system" }), node("div", { class: "small muted cell-clip", text: logCategoryLabel(log.category) })),
    node("td", {}, node("b", { class: "cell-clip", text: log.event }), node("div", { class: "small muted cell-clip", text: log.message })),
    node("td", { class: "n hide-sm", text: log.duration_ms == null ? "—" : duration(log.duration_ms) }),
    node("td", { class: "hide-sm" }, statusTag(log.status || log.level))],
  { "aria-label": `Open ${log.event}`, onclick: (event) => openLog(log, event.currentTarget), onkeydown: pressEnter((el) => openLog(log, el)) });
}

async function openLog(log, opener) {
  let full = log;
  try { full = (await api(`/api/logs/${log.id}?scope=${encodeURIComponent(log.scope || "main")}`)).log; }
  catch (error) { say(`Showing the summary only: ${error.message}`); }
  const path = [full.source_component, full.target_component].filter(Boolean);
  const facts = [["Time", formatTime(full.timestamp)], ["Level", full.level], ["Status", full.status || full.level], ["Component", path.length > 1 ? `${path[0]} → ${path[1]}` : path[0] || full.component || "system"],
    ["Type", `${logCategoryLabel(full.category)}${full.subcategory ? ` · ${words(full.subcategory)}` : ""}`], ["Runtime", full.scope || "main"],
    ["Duration", full.duration_ms == null ? null : duration(full.duration_ms)], ["Interaction ID", full.interaction_id || null], ["Job", full.job_id ? `#${full.job_id}` : null], ["Session", full.session_id ? "linked" : null]]
    .filter(([, value]) => value);
  openDrawer(full.event, [
    node("div", { class: "row" }, node("span", { class: `mark ${MARK_FOR[full.level] || "idle"}` }), statusTag(full.status || full.level)),
    full.level === "error" ? node("div", { class: "attention bad" }, node("span", { class: "mark bad" }), node("div", {}, node("div", { class: "what", text: "This interaction failed" }), node("div", { class: "why", text: "The message and context below say why." }))) : null,
    node("h4", { text: "Message" }),
    node("pre", { class: "code", tabindex: "0", "aria-label": "Message", text: full.message || "—" }),
    specList(facts),
    Object.keys(full.context || {}).length ? disclosure("Context", full.context) : null,
    full.interaction_id ? node("div", { "data-foot": true }, node("button", { class: "btn", type: "button", "data-copy": full.interaction_id, text: "Copy interaction ID" })) : null,
  ], opener);
}

// Prompts: pick one from the list, edit it in the card, save, and see its version details in the drawer.
async function renderPrompts() {
  const payload = await api("/api/prompts");
  if (state.view !== "prompts") return;
  state.promptCatalog = payload.prompts || [];
  const selected = state.promptCatalog.find((prompt) => prompt.id === state.promptSelected) || state.promptCatalog[0] || null;
  state.promptSelected = selected?.id || "";
  state.promptDraft = selected?.content || "";
  state.promptDirty = false;
  $("#header-actions").replaceChildren(node("button", { class: "btn", type: "button", text: "Reload prompts", onclick: reloadPrompts }));
  drawPromptWorkspace();
}

function drawPromptWorkspace() {
  if (!state.promptCatalog.length) {
    $("#dashboard-view").replaceChildren(emptyState("No prompts found", "Add prompt files under src/prompts and they appear here."));
    return;
  }
  const selected = selectedPrompt();
  const groups = [...new Set(state.promptCatalog.map((prompt) => prompt.group))].sort();
  const customized = state.promptCatalog.filter((prompt) => prompt.source === "custom").length;
  const group = node("select", { class: "select", "aria-label": "Filter by group", onchange: (event) => { state.promptGroup = event.target.value; renderPromptList(); } },
    node("option", { value: "", text: "All groups" }),
    ...groups.map((value) => node("option", { value, text: value, selected: value === state.promptGroup ? "selected" : null })));
  const catalog = node("div", { class: "card prompt-catalog" },
    node("div", { class: "card-head" }, node("h4", { text: `${state.promptCatalog.length} prompts` }), node("span", { class: "muted", text: `${customized} customized` })),
    node("div", { class: "stack" }, searchBox("prompt-search", "Search prompts", state.promptSearch, (event) => { state.promptSearch = event.target.value; renderPromptList(); }), group),
    node("div", { id: "prompt-catalog-list", class: "list" }));
  $("#dashboard-view").replaceChildren(node("div", { class: "split prompts" }, catalog, selected ? promptEditor(selected) : emptyState("Pick a prompt", "Choose one from the list to read or edit it.")));
  renderPromptList();
}

function promptEditor(prompt) {
  const editing = state.promptViewMode !== "preview";
  const textarea = node("textarea", { id: "prompt-content", class: "textarea prompt-content", wrap: "soft", spellcheck: "false", "aria-label": `Edit ${prompt.name}`,
    oninput: (event) => { state.promptDraft = event.target.value; state.promptDirty = state.promptDraft !== prompt.content; updatePromptEditorState(); } });
  textarea.value = state.promptDraft;
  const preview = node("div", { id: "prompt-pane-preview", class: "prompt-preview", role: "tabpanel", "aria-labelledby": "prompt-tab-preview", hidden: editing }, renderMarkdown(state.promptDraft));
  const tab = (mode, label) => node("button", { type: "button", role: "tab", id: `prompt-tab-${mode}`, "aria-selected": String(state.promptViewMode === mode || (mode === "edit" && editing)), "aria-controls": `prompt-pane-${mode}`, text: label,
    onclick: () => { state.promptViewMode = mode; if (mode === "preview") $("#prompt-pane-preview").replaceChildren(renderMarkdown(state.promptDraft)); } });
  const variables = prompt.placeholders.length ? prompt.placeholders.map((value) => node("code", { text: `{{${value}}}` })) : [node("span", { class: "muted small", text: "No template variables" })];
  return node("div", { class: "card prompt-editor" },
    node("div", { class: "card-head" }, node("div", {}, node("h4", { text: prompt.name }), node("code", { class: "wrap muted", text: prompt.id })),
      node("div", { class: "row" }, node("span", { class: `tag ${prompt.source === "custom" ? "info" : ""}`.trim(), text: prompt.source }), node("span", { class: "tag", text: prompt.kind }))),
    node("div", { class: "row between" },
      node("div", { class: "row", "data-hint": "Placeholders the prompt fills in at run time. They cannot be removed or renamed." }, node("span", { class: "small muted", text: "Variables" }), ...variables),
      node("div", { class: "row" },
        node("button", { class: "btn", type: "button", text: "History", onclick: () => openPromptHistory(prompt) }),
        node("button", { class: "btn", id: "prompt-reset", type: "button", text: "Restore default", disabled: prompt.source !== "custom", onclick: resetPrompt }),
        node("button", { class: "btn primary", id: "prompt-save", type: "button", text: "Save prompt", disabled: !state.promptDirty, onclick: savePrompt }))),
    node("div", { class: "tabs", role: "tablist", "data-tabs": true, "aria-label": "Prompt display mode" }, tab("edit", "Edit"), tab("preview", "Rendered preview")),
    node("div", { id: "prompt-pane-edit", role: "tabpanel", "aria-labelledby": "prompt-tab-edit", hidden: !editing }, textarea),
    preview,
    node("p", { id: "prompt-editor-status", class: `small ${state.promptDirty ? "dirty" : "muted"}`, "aria-live": "polite",
      text: state.promptDirty ? `${state.promptDraft.length.toLocaleString()} characters · Unsaved changes` : `${prompt.character_count.toLocaleString()} characters · Changes apply to new model calls immediately` }));
}

function openPromptHistory(prompt) {
  openDrawer(`Versions: ${prompt.name}`, [
    node("div", { class: "row" }, node("span", { class: `tag ${prompt.source === "custom" ? "info" : ""}`.trim(), text: prompt.source === "custom" ? "Customized" : "Checked-in default" })),
    specList([["Current revision", prompt.revision.slice(0, 12)], ["Last changed", prompt.updated_at ? new Date(prompt.updated_at).toLocaleString() : "—"], ["Characters", prompt.character_count.toLocaleString()],
      ["Variables", prompt.placeholders.length ? prompt.placeholders.map((value) => `{{${value}}}`).join(", ") : "None"], ["File", `src/prompts/${prompt.id}`]]),
    node("p", { class: "small muted", text: prompt.source === "custom" ? "Restore default returns to the checked-in text. Earlier saved revisions are not kept." : "This prompt still uses the checked-in text. Saving a change creates a customized revision." }),
    node("div", { "data-foot": true }, node("button", { class: "btn", type: "button", "data-copy": prompt.revision, text: "Copy full revision" })),
  ]);
}

function filteredPrompts() {
  const search = state.promptSearch.trim().toLowerCase();
  return state.promptCatalog.filter((prompt) => (!state.promptGroup || prompt.group === state.promptGroup)
    && (!search || `${prompt.name} ${prompt.id} ${prompt.group}`.toLowerCase().includes(search)));
}

function renderPromptList() {
  const target = $("#prompt-catalog-list");
  if (!target) return;
  const prompts = filteredPrompts();
  target.replaceChildren(...(prompts.length ? prompts.map((prompt) => node("button", { type: "button", class: `item${prompt.id === state.promptSelected ? " sel" : ""}`, "aria-pressed": String(prompt.id === state.promptSelected), onclick: () => selectPrompt(prompt.id) },
    node("span", { class: "name", text: prompt.name }), node("span", { class: "meta", text: prompt.id }),
    node("span", { class: "end" }, node("span", { class: `tag ${prompt.source === "custom" ? "info" : ""}`.trim(), text: prompt.source === "custom" ? "Custom" : prompt.group }))))
    : [emptyState("No prompts match", "Try another word or group.")]));
}

function selectedPrompt() { return state.promptCatalog.find((prompt) => prompt.id === state.promptSelected) || null; }

function selectPrompt(identifier) {
  if (identifier === state.promptSelected) return;
  if (state.promptDirty && !confirm("Discard the unsaved prompt changes?")) return;
  const prompt = state.promptCatalog.find((item) => item.id === identifier);
  if (!prompt) return;
  state.promptSelected = identifier;
  state.promptDraft = prompt.content;
  state.promptDirty = false;
  drawPromptWorkspace();
}

function updatePromptEditorState() {
  const save = $("#prompt-save");
  if (save) save.disabled = !state.promptDirty;
  const status = $("#prompt-editor-status");
  if (status) {
    status.textContent = state.promptDirty ? `${state.promptDraft.length.toLocaleString()} characters · Unsaved changes` : `${state.promptDraft.length.toLocaleString()} characters · Saved`;
    status.classList.toggle("dirty", state.promptDirty);
    status.classList.toggle("muted", !state.promptDirty);
  }
}

async function savePrompt() {
  const prompt = selectedPrompt();
  if (!prompt || !state.promptDirty) return;
  const save = $("#prompt-save");
  save?.setAttribute("aria-busy", "true");
  if (save) save.disabled = true;
  try {
    const payload = await api("/api/prompts", { method: "PATCH", body: { id: prompt.id, content: state.promptDraft, expected_revision: prompt.revision } });
    replacePrompt(payload.prompt);
    state.promptDraft = payload.prompt.content;
    state.promptDirty = false;
    drawPromptWorkspace();
    say("Prompt saved and active for new model calls");
  } catch (error) {
    save?.removeAttribute("aria-busy");
    if (save) save.disabled = false;
    say(error.message);
  }
}

function resetPrompt() {
  const prompt = selectedPrompt();
  if (!prompt || prompt.source !== "custom") return;
  confirmAction(`Restore the default for ${prompt.name}?`, "Your customized text is replaced by the checked-in default. You cannot undo it.", "Restore default", async () => {
    try {
      const payload = await api("/api/prompts/reset", { method: "POST", body: { id: prompt.id, expected_revision: prompt.revision } });
      replacePrompt(payload.prompt);
      state.promptDraft = payload.prompt.content;
      state.promptDirty = false;
      drawPromptWorkspace();
      say("Default prompt restored");
    } catch (error) { say(error.message); }
  });
}

function replacePrompt(updated) { state.promptCatalog = state.promptCatalog.map((prompt) => (prompt.id === updated.id ? updated : prompt)); }

async function reloadPrompts() {
  if (state.promptDirty && !confirm("Discard the unsaved prompt changes and reload?")) return;
  try { await renderPrompts(); say("Prompts reloaded"); }
  catch (error) { say(error.message); }
}


const STAGE_HINTS = {
  chunking: "How text is cut into pieces for search.", cleaning: "How text is tidied before chunking.", embedded_text: "Which text is turned into vectors.",
  embedding: "The model that turns text into vectors.", extraction: "How text is read from files, with or without OCR.", keywords: "How search keywords are chosen per chunk.",
  questions: "Questions generated for each chunk to help matching.", stores: "The databases chunks are copied to.", summary: "How each asset's short summary is written.",
  answer: "The model that writes the final answer.", context: "How much surrounding text goes with each source.", cutoff: "Drops weak matches below a score.",
  fusion: "How results from several searches are merged.", graph_expansion: "Follows relationships in the graph to find related sources.", judge: "A check that rates retrieved sources.",
  mode: "How many searches the agent may run.", policy: "Who decides when to search.", rerankers: "Reorders the merged results for relevance.",
  search: "Where and how the question is searched.", transform: "How the question is rewritten before searching.",
};
function valueText(value) {
  if (value === null || value === undefined || value === "") return "none";
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (Array.isArray(value)) return value.map(valueText).join(", ") || "none";
  if (typeof value === "object") return value.model ? `${value.connection ? `${value.connection}/` : ""}${value.model}` : Object.entries(value).map(([key, item]) => `${words(key)} ${valueText(item)}`).join(" · ");
  return words(value);
}
function stageText(stage) {
  if (Array.isArray(stage)) return stage.length ? stage.map(stageText).join(" → ") : "none";
  if (!stage || typeof stage !== "object") return valueText(stage);
  const { option, ...rest } = stage;
  const named = option === "model" && rest.model;   // "model" would only repeat the model's name
  return [option === undefined || named ? "" : words(option), ...Object.entries(rest).map(([key, value]) => `${words(key)} ${valueText(value)}`)].filter(Boolean).join(" · ") || "default";
}
const stageCard = (title, pipeline) => node("div", { class: "card" },
  node("div", { class: "card-head" }, node("h4", { text: title }), node("span", { class: "muted", text: pipeline.name })),
  node("dl", { class: "dl spec" }, ...Object.entries(pipeline.stages).flatMap(([key, stage]) => [node("dt", { text: sentence(key), "data-hint": STAGE_HINTS[key] || null }), node("dd", { text: stageText(stage) })])));

let pipelineStatus = null;
async function renderPipeline() {
  const status = await api("/api/pipeline");
  if (state.view !== "pipeline") return;
  pipelineStatus = status;
  $("#header-actions").replaceChildren(node("a", { class: "btn", href: status.bench_url, text: "Open the test bench", "data-hint": "Compare pipeline settings on test data, then adopt the best one." }));
  if (!status.active) {
    $("#dashboard-view").replaceChildren(emptyState("The app uses its Settings page", "Compare pipelines in the test bench, then press Use in RAG app on the best row. It appears here.",
      node("a", { class: "btn sm primary", href: "#settings", text: "Open Settings" })));
    return;
  }
  const { ingestion, retrieval, source } = status.pipeline;
  const stale = status.stale_assets.length;
  const note = stale
    ? node("div", { class: "attention" }, node("span", { class: "mark warn" }),
        node("div", {}, node("div", { class: "what", text: `${stale} of ${status.assets} assets use an older pipeline` }),
          node("div", { class: "why", text: `Chat still finds them. Re-index them to use ${ingestion.name}.${status.embedding_pending ? " The embedding model is different, so new uploads keep the old model until you re-index." : ""}` })),
        node("div", { class: "acts" }, node("button", { class: "btn sm primary", type: "button", text: "Re-index assets", onclick: reindexAssets })))
    : node("div", { class: "attention ok" }, node("span", { class: "mark ok" }),
        node("div", {}, node("div", { class: "what", text: "Every asset uses this pipeline" }), node("div", { class: "why", text: `Adopted from the test bench: ${source}.` })));
  $("#dashboard-view").replaceChildren(node("div", { class: "stack" }, note,
    node("div", { class: "grid", style: "--cols:2" }, stageCard("Ingestion", ingestion), stageCard("Retrieval", retrieval))));
}

function reindexAssets() {
  const status = pipelineStatus;
  if (!status) return;
  const warning = status.embedding_pending ? " The embedding model changes, so search has no vectors until each asset finishes." : "";
  confirmAction(`Re-index ${status.stale_assets.length} assets?`, `Each asset is rebuilt from its stored original.${warning}`, "Re-index", async () => {
    try {
      const result = await api("/api/pipeline/reindex", { method: "POST", body: {} });
      say(`${result.queued} asset(s) queued${result.skipped.length ? `, ${result.skipped.length} skipped` : ""}. See Ingestion for progress.`);
      await renderPipeline();
    } catch (error) { say(error.message); }
  });
}

async function renderSettings() {
  state.settings = await api("/api/settings");
  const models = state.settings.models, generation = state.settings.generation;
  const ingestion = state.settings.ingestion, retrieval = state.settings.retrieval;
  const availableModels = models.available_chat_models || models.available_models || [];
  const rerankerModel = retrieval.reranker_model || models.chat_model;
  const groups = [
    settingsGroup("AI runtime", "Models, local inference capacity, answer generation, and telemetry.", [
      settingsPanel("Models and capacity", "Select the models used by the live application. Credentials remain in environment configuration.", [
        selectField("Chat model", "chat_model", models.chat_model, availableModels, "Receives every chat question first, chooses tools, and writes the answer. An adopted test bench pipeline uses its own answer model."),
        selectField("Image model", "image_model", models.image_model, availableModels, "Understands query images and extracts meaning from document drawings."),
        field("Embedding model", "embedding_model", models.embedding_model, "text", null, null, null, "Read-only here because changing vector dimensions requires a full reindex.", true),
        selectField("Reasoning effort", "reasoning_effort", models.reasoning_effort, ["none", "low", "medium", "high"], "Requests this reasoning budget from compatible model servers."),
        field("LM Studio concurrent predictions", "inference_concurrency", models.inference_concurrency, "number", 1, 32, 1, "Prediction slots for concurrent LLM calls. Higher values need more memory."),
        field("LM Studio context length", "context_length", models.context_length, "number", 2048, 262144, 1024, "Context tokens retained when Nimbus loads or reloads the chat model. Evaluation validates this together with concurrent prediction slots."),
        models.catalog_error ? node("p", { class: "setting-warning", text: "Model catalog is unavailable; the current configured models remain selectable." }) : null,
      ]),
      settingsPanel("Answer generation and logs", "Controls answer variability, output size, and how much model content is retained in telemetry.", [
        field("Answer temperature", "response_temperature", generation.response_temperature, "number", 0, 2, 0.05, "Higher values make wording more varied; 0.5–0.6 is a balanced conversational setting."),
        field("Response token budget", "answer_max_tokens", generation.answer_max_tokens, "number", 64, 32768, 1, "Maximum tokens available for one final answer."),
        field("Logged model content (characters)", "log_content_max_chars", generation.log_content_max_chars, "number", 1000, 2000000, 1000, "Maximum request or response text retained per model log event."),
      ]),
    ]),
    settingsGroup("Ingestion pipeline", "Bounded parallel work, extraction, media handling, and chunk-strategy limits. New limits apply to newly queued work.", [
      settingsPanel("Throughput and safety", "Parallelism is bounded at every layer. Start conservatively, then raise one control at a time while watching CPU, RAM, VRAM, and database latency.", [
        field("Concurrent asset ingestions", "ingestion_concurrency", ingestion.ingestion_concurrency, "number", 1, 32, 1, "Maximum files actively ingested at once. Extra files wait in the durable job queue."),
        field("Pending ingestion limit", "max_queued_ingestions", ingestion.max_queued_ingestions, "number", 1, 10000, 1, "Maximum waiting jobs accepted before new requests are rejected clearly."),
        field("Page extraction workers per asset", "extraction_workers", ingestion.extraction_workers, "number", 1, 32, 1, "Parallel PDF pages or document parts inside each active asset. Total extraction work can reach assets × workers."),
        field("Parallel database writers per asset", "storage_writer_concurrency", ingestion.storage_writer_concurrency, "number", 1, 6, 1, "Runs selected detail-store writes together, then runs Graph, Vector, and SQL metadata projections together after a safety barrier."),
        field("Concurrent embedding requests", "embedding_concurrency", ingestion.embedding_concurrency, "number", 1, 16, 1, "Global request limit for this application process when creating vectors."),
        field("Embedding batch size", "embedding_batch_size", ingestion.embedding_batch_size, "number", 1, 256, 1, "Number of chunks sent in one embedding request. Larger batches improve throughput but use more memory."),
        field("Maximum file size (MB)", "max_file_mb", ingestion.max_file_mb, "number", 1, 2048, 1, "Files above this size are rejected before expensive extraction begins."),
      ]),
      settingsPanel("Document and media extraction", "Format-specific controls used before chunking.", [
        toggle("OCR scanned PDF and image content", "ocr_enabled", ingestion.ocr_enabled, "Uses OCR when pages do not contain reliable embedded text."),
        field("Tesseract language", "tesseract_language", ingestion.tesseract_language, "text", null, null, null, "OCR language packs, for example eng or eng+fra."),
        field("Whisper model", "whisper_model", ingestion.whisper_model, "text", null, null, null, "Local Whisper model size used for audio and video transcription."),
        field("Whisper language", "whisper_language", ingestion.whisper_language, "text", null, null, null, "Language code for transcription; leave blank for automatic detection."),
        toggle("Extract embedded document drawings", "extract_embedded_drawings", ingestion.extract_embedded_drawings, "Sends meaningful document drawings through the configured image model."),
        field("Maximum embedded drawings", "max_embedded_drawings", ingestion.max_embedded_drawings, "number", 0, 200, 1, "Caps image-model calls per asset to control latency and resource use."),
      ]),
      settingsPanel("Chunk strategy limits", "Upper bounds used only by the corresponding user-selected chunking strategy.", [
        field("Fixed-size words", "fixed_size_words", ingestion.fixed_size_words, "number", 20, 5000, 10, "Target words in every fixed-size chunk."),
        field("Sentence maximum words", "sentence_max_words", ingestion.sentence_max_words, "number", 20, 5000, 10, "Combines complete sentences until this word limit."),
        field("Paragraph maximum words", "paragraph_max_words", ingestion.paragraph_max_words, "number", 20, 5000, 10, "Splits unusually long paragraphs at this limit."),
        field("Recursive maximum words", "recursive_max_words", ingestion.recursive_max_words, "number", 20, 5000, 10, "Maximum size after recursive separator-aware splitting."),
        field("Semantic similarity threshold", "semantic_similarity_threshold", ingestion.semantic_similarity_threshold, "number", 0, 1, 0.01, "Starts a new semantic chunk when adjacent content similarity falls below this value."),
        field("Semantic maximum words", "semantic_max_words", ingestion.semantic_max_words, "number", 20, 5000, 10, "Hard size cap for a semantic chunk."),
        field("Structure section maximum words", "structure_max_words", ingestion.structure_max_words, "number", 20, 5000, 10, "Maximum section size while preserving headings, code, tables, or story structure."),
        field("Sliding-window words", "sliding_window_words", ingestion.sliding_window_words, "number", 20, 5000, 10, "Words in each overlapping window."),
        field("Sliding-window overlap", "sliding_window_overlap", ingestion.sliding_window_overlap, "number", 0, 4999, 10, "Words repeated between adjacent sliding windows."),
        field("Parent chunk words", "parent_chunk_words", ingestion.parent_chunk_words, "number", 40, 10000, 10, "Broad context size returned with matching child chunks."),
        field("Child chunk words", "child_chunk_words", ingestion.child_chunk_words, "number", 20, 5000, 10, "Precise retrieval unit size inside each parent."),
        field("Agentic maximum chunks", "agentic_max_chunks", ingestion.agentic_max_chunks, "number", 1, 200, 1, "Maximum chunks the model may create for one asset."),
        field("Query-aware maximum words", "query_aware_max_words", ingestion.query_aware_max_words, "number", 20, 5000, 10, "Maximum chunk size when known application queries guide boundaries."),
        toggle("Contextual chunk headers", "contextual_chunk_headers", ingestion.contextual_chunk_headers, "Prepends the document and section path to the text embedded for each chunk. Applies to new ingestions."),
      ]),
    ]),
    settingsGroup("Agentic retrieval", "Controls metadata discovery, detailed-store access, durable conversation state, and optional reranking.", [
      settingsPanel("Search and agent behavior", "The same database selection applies to main RAG metadata searches and detailed-store reads.", [
        selectField("Default mode", "default_mode", retrieval.default_mode, ["fast", "balanced", "deep"], "Fast: one retrieval. Balanced: up to two retrievals and one detail fallback. Deep: bounded complete agent loop."),
        settingsDatabasePicker("Retrieval databases", "retrieval_databases", retrieval.databases || ["vector", "graph", "sql"], "Select which metadata projections and corresponding detail stores the main RAG may query."),
        field("Results per retrieval", "top_k", retrieval.top_k, "number", 1, 20, 1, "Maximum fused sources returned by each retrieval tool call."),
        field("Deep-mode agent steps", "max_agent_steps", retrieval.max_agent_steps, "number", 2, 12, 1, "Hard cap on model and tool iterations in Deep mode."),
        field("Session memory messages", "memory_messages", retrieval.memory_messages, "number", 2, 100, 1, "Recent conversation messages that the agent sees with each new question."),
        toggle("Detailed-store micro queries", "micro_query", retrieval.micro_query, "Allows focused fallback reads from the selected detailed databases."),
        field("Maximum characters per source", "source_max_chars", retrieval.source_max_chars, "number", 1000, 100000, 1000, "Truncates each fetched source before it is supplied to the answer model."),
        toggle("Embedding outage fallback", "metadata_embedding_fallback", retrieval.metadata_embedding_fallback, "Uses feature-hash metadata vectors only when their dimensions match the collection."),
      ]),
      settingsPanel("Retrieval pipeline", "Each stage is selectable, so one choice can change at a time in a comparison. Fast mode skips query transforms, reranking, and graph expansion.", [
        selectField("Search scope", "search_scope", retrieval.search_scope || "hybrid", ["hybrid", "metadata", "content"], "Metadata: title, summary, and keywords. Content: the full chunk text in the selected stores. Hybrid: both."),
        selectField("Fusion", "fusion", retrieval.fusion || "rrf", ["rrf", "weighted", "legacy"], "RRF ranks by position across branches. Weighted adds min-max scaled scores. Legacy is the original formula."),
        field("RRF constant k", "rrf_k", retrieval.rrf_k ?? 60, "number", 1, 1000, 1, "Higher values flatten the rank bonus. 60 is the usual value."),
        selectField("Query transform", "query_transform", retrieval.query_transform || "none", ["none", "rewrite", "multi_query", "hyde"], "Rewrite one query, search several variants, or search with a hypothetical answer passage. Failures use the original query."),
        field("Multi-query variants", "multi_query_count", retrieval.multi_query_count ?? 3, "number", 1, 5, 1, "Extra queries searched with multi-query, besides the original."),
        selectField("Graph expansion", "graph_expansion", retrieval.graph_expansion === true ? "auto" : retrieval.graph_expansion === false ? "off" : (retrieval.graph_expansion || "auto"), ["auto", "always", "off"], "Auto expands only when the question names a relationship such as depends, parent, or causes."),
        selectField("Context expansion", "context_expansion", retrieval.context_expansion || "none", ["none", "neighbors", "parent"], "Adds the previous and next chunk, or the parent chunk, to each selected source."),
      ]),
      settingsPanel("Reranking", "Optional fail-open reordering after fusion. Fast mode always skips reranking.", [
        selectField("Reranker", "reranker", retrieval.reranker || "none", ["none", "llm", "mmr", "api"], "LLM: listwise ranking by a chat model. MMR: relevance with diversity. API: a cross-encoder at RERANK_BASE_URL."),
        selectField("Reranker model", "reranker_model", rerankerModel, availableModels, "Chat-capable model used by the LLM reranker and the query transforms."),
        field("MMR lambda", "mmr_lambda", retrieval.mmr_lambda ?? 0.7, "number", 0, 1, 0.05, "1 keeps the fused order; lower values prefer diverse sources."),
        field("Candidate pool", "reranker_candidate_pool", retrieval.reranker_candidate_pool, "number", 2, 40, 1, "Number of fused metadata candidates considered; always at least Results per retrieval."),
        field("Reranker token budget", "reranker_max_tokens", retrieval.reranker_max_tokens, "number", 128, 4096, 1, "Maximum output tokens for one ranking response."),
        field("Reranker temperature", "reranker_temperature", retrieval.reranker_temperature, "number", 0, 2, 0.05, "Use 0 for repeatable rankings and evaluation comparisons."),
      ]),
    ]),
    node("section", { class: "stack", role: "tabpanel", id: "set-appearance", "aria-labelledby": "tab-set-appearance", "data-label": "Appearance", hidden: true },
      node("p", { class: "muted", text: "How this web app looks in this browser. Each web app keeps its own choice." }), appearancePanel()),
    node("section", { class: "stack", role: "tabpanel", id: "set-danger-zone", "aria-labelledby": "tab-set-danger-zone", "data-label": "Danger zone", hidden: true },
      node("div", { class: "card danger-zone" }, node("div", { class: "row between" },
        node("div", {}, node("h4", { text: "Reset the system" }), node("p", { class: "small muted", text: "Clears assets, vectors, graph data, structured rows, sessions, memory, jobs, and logs. You cannot undo it." })),
        node("button", { class: "btn danger", type: "button", text: "Reset everything", onclick: resetAll })))),
  ];
  groups[0].hidden = false;
  const bar = node("div", { class: "savebar", hidden: true },
    node("span", {}, node("b", { text: "You have unsaved changes" })),
    node("div", { class: "row" }, node("button", { class: "btn sm ghost", type: "button", text: "Discard", onclick: () => renderSettings().then(() => say("Changes discarded")) }),
      node("button", { class: "btn sm primary", type: "submit", id: "settings-save", text: "Save changes" })));
  const tabs = node("div", { class: "tabs", role: "tablist", "data-tabs": true, "aria-label": "Settings sections" },
    ...groups.map((group, index) => node("button", { type: "button", role: "tab", id: `tab-${group.id}`, "aria-selected": String(index === 0), "aria-controls": group.id, text: group.dataset.label })));
  const form = node("form", { class: "stack", onsubmit: saveSettings, oninput: () => { bar.hidden = false; }, onchange: () => { bar.hidden = false; } }, tabs, ...groups, bar);
  $("#dashboard-view").replaceChildren(form);
}

function settingsPanel(title, description, children) { return node("section", { class: "card" }, node("div", { class: "card-head" }, node("h4", { text: title })), node("p", { class: "small muted", text: description }), ...children.filter(Boolean)); }
function settingsGroup(title, description, panels) {
  return node("section", { class: "stack", role: "tabpanel", id: `set-${title.toLowerCase().replace(/\W+/g, "-")}`, "aria-labelledby": `tab-set-${title.toLowerCase().replace(/\W+/g, "-")}`, "data-label": title, hidden: true },
    node("p", { class: "muted", text: description }), ...panels.filter(Boolean));
}
const formRow = (label, help, control) => node("div", { class: "form-row" }, node("div", { class: "about" }, node("h4", { text: label }), help ? node("p", { text: help }) : null), node("div", { class: "field" }, control));
function field(label, name, value, type = "text", min, max, step, help, disabled = false) { return formRow(label, help, node("input", { class: "input", name, type, value, min, max, step, disabled, "aria-label": label })); }
function selectField(label, name, value, options, help) {
  const values = [...new Set([value, ...(options || [])].filter(Boolean))];
  return formRow(label, help, node("select", { class: "select", name, "aria-label": label }, ...values.map((option) => node("option", { value: option, text: option, selected: option === value ? "selected" : null }))));
}
function toggle(label, name, checked, help) { return formRow(label, help, node("input", { class: "switch", name, type: "checkbox", checked, "aria-label": label })); }
function settingsDatabasePicker(label, name, selected, help) {
  const values = new Set(selected || []);
  return formRow(label, help, node("div", { class: "stack", role: "group", "aria-label": label },
    ...["vector", "graph", "sql"].map((database) => node("label", { class: "check" },
      node("input", { type: "checkbox", name, value: database, checked: values.has(database) }),
      node("span", {}, node("span", { class: "t", text: database === "sql" ? "SQL" : database[0].toUpperCase() + database.slice(1) }))))));
}

async function saveSettings(event) {
  event.preventDefault(); const form = event.currentTarget;
  if (!form.checkValidity()) {
    const bad = form.querySelector(":invalid");
    form.querySelector(`[aria-controls="${bad.closest('[role="tabpanel"]').id}"]`).click();
    bad.reportValidity();
    return;
  }
  const value = (name) => form.elements[name];
  const retrievalDatabases = [...form.querySelectorAll('input[name="retrieval_databases"]:checked')].map((input) => input.value);
  if (!retrievalDatabases.length) {
    say("Select at least one retrieval database.");
    return;
  }
  const payload = {
    models: { chat_model: value("chat_model").value, image_model: value("image_model").value, embedding_model: value("embedding_model").value, reasoning_effort: value("reasoning_effort").value, inference_concurrency: Number(value("inference_concurrency").value), context_length: Number(value("context_length").value) },
    generation: { response_temperature: Number(value("response_temperature").value), answer_max_tokens: Number(value("answer_max_tokens").value), log_content_max_chars: Number(value("log_content_max_chars").value) },
    ingestion: { ingestion_concurrency: Number(value("ingestion_concurrency").value), max_queued_ingestions: Number(value("max_queued_ingestions").value), extraction_workers: Number(value("extraction_workers").value), storage_writer_concurrency: Number(value("storage_writer_concurrency").value), embedding_concurrency: Number(value("embedding_concurrency").value), embedding_batch_size: Number(value("embedding_batch_size").value), max_file_mb: Number(value("max_file_mb").value), ocr_enabled: value("ocr_enabled").checked, tesseract_language: value("tesseract_language").value, whisper_model: value("whisper_model").value, whisper_language: value("whisper_language").value, extract_embedded_drawings: value("extract_embedded_drawings").checked, max_embedded_drawings: Number(value("max_embedded_drawings").value), fixed_size_words: Number(value("fixed_size_words").value), sentence_max_words: Number(value("sentence_max_words").value), paragraph_max_words: Number(value("paragraph_max_words").value), recursive_max_words: Number(value("recursive_max_words").value), semantic_similarity_threshold: Number(value("semantic_similarity_threshold").value), semantic_max_words: Number(value("semantic_max_words").value), structure_max_words: Number(value("structure_max_words").value), sliding_window_words: Number(value("sliding_window_words").value), sliding_window_overlap: Number(value("sliding_window_overlap").value), parent_chunk_words: Number(value("parent_chunk_words").value), child_chunk_words: Number(value("child_chunk_words").value), agentic_max_chunks: Number(value("agentic_max_chunks").value), query_aware_max_words: Number(value("query_aware_max_words").value), contextual_chunk_headers: value("contextual_chunk_headers").checked },
    retrieval: { default_mode: value("default_mode").value, databases: retrievalDatabases, top_k: Number(value("top_k").value), max_agent_steps: Number(value("max_agent_steps").value), memory_messages: Number(value("memory_messages").value), graph_expansion: value("graph_expansion").value, micro_query: value("micro_query").checked, source_max_chars: Number(value("source_max_chars").value), metadata_embedding_fallback: value("metadata_embedding_fallback").checked, search_scope: value("search_scope").value, fusion: value("fusion").value, rrf_k: Number(value("rrf_k").value), query_transform: value("query_transform").value, multi_query_count: Number(value("multi_query_count").value), context_expansion: value("context_expansion").value, reranker: value("reranker").value, mmr_lambda: Number(value("mmr_lambda").value), reranker_model: value("reranker_model").value, reranker_candidate_pool: Number(value("reranker_candidate_pool").value), reranker_max_tokens: Number(value("reranker_max_tokens").value), reranker_temperature: Number(value("reranker_temperature").value) },
  };
  const save = $("#settings-save");
  save.setAttribute("aria-busy", "true"); save.disabled = true;
  try { state.settings = await api("/api/settings", { method: "PATCH", body: payload }); say("Settings saved"); form.querySelector(".savebar").hidden = true; }
  catch (error) { say(error.message); }
  finally { save.removeAttribute("aria-busy"); save.disabled = false; }
}


boot();
loadServices();
loadBenchLink();
setInterval(() => { if (!document.hidden) loadServices(); }, 30000);
