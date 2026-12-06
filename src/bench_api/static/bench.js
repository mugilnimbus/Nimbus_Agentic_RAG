// The test bench web app: navigation, the top bar chips, and the links to the RAG app. The screens live in testbench.js.
import { $, api, failure, node } from "/shared.js?v=12";
import { activate, renderView, skeleton, viewInfo } from "/testbench.js?v=11";

const hashView = () => (viewInfo[location.hash.slice(1)] ? location.hash.slice(1) : "experiments");
let nav = 0;

async function setView(view) {
  const token = ++nav;
  activate(view);
  document.querySelectorAll("#dashboard-nav [data-view]").forEach((item) => {
    const on = item.dataset.view === view;
    item.classList.toggle("sel", on);
    if (on) item.setAttribute("aria-current", "true"); else item.removeAttribute("aria-current");
  });
  const settings = view === "settings";
  if (settings) { $("#rail-settings").setAttribute("aria-current", "page"); $("#rail-bench").removeAttribute("aria-current"); }
  else { $("#rail-bench").setAttribute("aria-current", "page"); $("#rail-settings").removeAttribute("aria-current"); }
  const [title, help, group] = viewInfo[view];
  document.title = `Nimbus · ${title}`;
  $("#view-title").textContent = title;
  $("#view-crumb").textContent = group;
  $("#view-subtitle").textContent = help;
  $("#header-actions").replaceChildren();
  $("#dashboard-main").scrollTop = 0;
  $("#dashboard-view").replaceChildren(skeleton(view));
  try { await renderView(view); }
  catch (error) { if (token === nav) $("#dashboard-view").replaceChildren(failure(title, () => setView(view), error.message)); }
}

// The chips at the top: whether the evaluation stores answer and whether an experiment runs.
const SERVICE_NAMES = { postgres: "PostgreSQL", neo4j: "Neo4j", minio: "MinIO", qdrant: "Qdrant" };
async function loadChips() {
  const services = $("#services-chip");
  const run = $("#run-chip");
  const template = $("#tpl-services");
  try {
    const health = await api("/api/health");
    const rows = Object.entries(health.services || {}).map(([key, info]) => ({ name: SERVICE_NAMES[key] || key, info }));
    const ready = rows.filter((row) => ["ready", "empty"].includes(row.info?.status)).length;
    const all = ready === rows.length;
    services.className = `chip${all ? "" : " warn"}`;
    services.replaceChildren(node("span", { class: `mark ${all ? "ok" : "warn"}` }), "Services ", node("b", { text: `${ready}/${rows.length}` }));
    template.content.replaceChildren(node("div", { class: "list lines" }, ...rows.map((row) => node("div", { class: "item" },
      node("span", { class: "name", text: row.name }), node("span", { class: "meta", text: row.info?.url || row.info?.endpoint || row.info?.database || "" }),
      node("span", { class: "end", text: row.info?.status || "unknown" })))));
    run.className = "chip";
    run.replaceChildren(node("span", { class: `mark ${health.experiment_running ? "run" : "idle"}` }), "Experiment ", node("b", { text: health.experiment_running ? "running" : "idle" }));
    $("#rail-chat").href = `${health.app_url}/`;
    $("#rail-dashboard").href = `${health.app_url}/dashboard`;
    $("#cmd-chat").dataset.cmd = `Chat|page|${health.app_url}/`;
    $("#cmd-dashboard").dataset.cmd = `Dashboard|page|${health.app_url}/dashboard`;
  } catch (_error) {
    services.className = "chip bad";
    services.replaceChildren(node("span", { class: "mark bad" }), "Services ", node("b", { text: "unreachable" }));
    template.content.replaceChildren(node("p", { class: "muted small", text: "The test bench did not answer. Check that it is running." }));
  }
}

window.addEventListener("hashchange", () => setView(hashView()));
document.addEventListener("bench:changed", loadChips);
setView(hashView());
loadChips();
setInterval(() => { if (!document.hidden) loadChips(); }, 30000);
