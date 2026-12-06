// Read-only pipeline diagram of one recipe. buildGraph is a pure function (recipe in, nodes and edges out).
// renderPipeline draws it with Cytoscape.js, loaded only from the local vendor folder.
const LIBRARY = "/vendor/cytoscape-3.35.0.min.js";
const COLUMN = 170;
const ROW = 112;
const SEARCH_DATABASES = ["vector", "graph", "sql"];
const MODEL_ID_LIMIT = 21;

// Which graph node time (from stage_ms) each diagram node shows.
export const TIME_KEYS = {
  ingestion: { source: "resolve", extraction: "extract", cleaning: "clean", chunking: "chunk", summary: "model", keywords: "model", questions: "model", embedded_text: "compose", embedding: "index" },
  retrieval: { transform: "transform", fusion: "fuse", graph_expansion: "expand", cutoff: "cutoff", context: "context", answer: "answer" },
};

const titleCase = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const full = (entry) => (entry && entry.model ? `${entry.model.connection}/${entry.model.model}` : "");

// The model id without its connection, shortened with an ellipsis.
export function shortModel(entry, limit = MODEL_ID_LIMIT) {
  const id = entry && entry.model ? String(entry.model.model || "") : "";
  return id.length > limit ? `${id.slice(0, limit - 1)}…` : id;
}

export function formatMs(ms) {
  if (typeof ms !== "number") return "";
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms`;
}

function timeFor(kind, id, times) {
  if (!times) return undefined;
  if (kind === "retrieval" && (id.startsWith("search_") || id.startsWith("rerank_"))) return times[id.startsWith("search_") ? "search" : "rerank"];
  return times[TIME_KEYS[kind][id]];
}

// recipe: {kind, stages}. times: optional {node: mean ms} for this kind. Returns {nodes, edges}.
export function buildGraph(recipe, times = null) {
  const s = recipe.stages;
  const kind = recipe.kind;
  const nodes = [];
  const edges = [];
  let column = 0;
  const add = (id, stage, option, row = 0, entry = null, off = false) => {
    const ms = timeFor(kind, id, times);
    const short = shortModel(entry);
    nodes.push({
      data: { id, stage, option: String(option), model: full(entry), short, off: off ? 1 : 0, uses: entry && entry.model ? 1 : 0, ms: ms ?? null,
              label: [stage, option, short, formatMs(ms)].filter(Boolean).join("\n") },
      position: { x: column * COLUMN, y: row * ROW },
    });
    return id;
  };
  const link = (from, to) => edges.push({ data: { id: `${from}-${to}`, source: from, target: to } });
  const next = () => { column += 1; };
  const none = (entry) => entry.option === "none";

  if (kind === "ingestion") {
    let last = add("source", "Source", "file");
    for (const [id, name] of [["extraction", "Extraction"], ["cleaning", "Cleaning"], ["chunking", "Chunking"]]) {
      next();
      const node = add(id, name, s[id].option, 0, s[id], id === "cleaning" && none(s[id]));
      link(last, node);
      last = node;
    }
    next();
    const enrich = ["summary", "keywords", "questions"].map((id, row) => add(id, titleCase(id), s[id].option, row - 1, s[id], none(s[id])));
    enrich.forEach((id) => link(last, id));
    next();
    const compose = add("embedded_text", "Embedded text", s.embedded_text.option.replaceAll("_", " "));
    enrich.forEach((id) => link(id, compose));
    next();
    const embed = add("embedding", "Embedding", "model", 0, s.embedding);
    link(compose, embed);
    next();
    const dbs = s.stores.databases;
    dbs.forEach((db, row) => link(embed, add(`store_${db}`, "Store", db, row - (dbs.length - 1) / 2)));
  } else {
    let last = add("question", "Question", s.policy.option.replaceAll("_", " "));
    next();
    const mode = add("mode", "Agent mode", s.mode.option);
    link(last, mode);
    next();
    const transform = add("transform", "Transform", s.transform.option.replaceAll("_", "-"), 0, s.transform, none(s.transform));
    link(mode, transform);
    next();
    const branches = [...s.search.databases.filter((db) => SEARCH_DATABASES.includes(db)), ...(s.search.bm25 ? ["bm25"] : [])];
    const ids = branches.map((db, row) => add(`search_${db}`, "Search", db === "bm25" ? "bm25 · lexical" : `${db} · ${s.search.scope}`, row - (branches.length - 1) / 2));
    ids.forEach((id) => link(transform, id));
    next();
    const fusion = add("fusion", "Fusion", s.fusion.option);
    ids.forEach((id) => link(id, fusion));
    next();
    const expand = add("graph_expansion", "Graph expansion", s.graph_expansion.option, 0, null, s.graph_expansion.option === "off");
    link(fusion, expand);
    last = expand;
    s.rerankers.forEach((entry, index) => {
      next();
      const id = add(`rerank_${index}`, `Rerank ${index + 1}`, entry.option, 0, entry);
      link(last, id);
      last = id;
    });
    next();
    const minScore = s.cutoff.min_score || 0;
    const cutoff = add("cutoff", "Cutoff", minScore ? `≥ ${minScore} of top` : "off", 0, null, !minScore);
    link(last, cutoff);
    next();
    const context = add("context", "Context", `top ${s.context.top_k} · ${s.context.expansion}`);
    link(cutoff, context);
    next();
    const answer = add("answer", "Answer", s.answer.option === "model" ? "model" : "none", 0, s.answer, s.answer.option !== "model");
    link(context, answer);
    if (s.judge && s.judge.option === "model") {
      next();
      link(answer, add("judge", "Judge", "model", 0, s.judge));
    }
  }
  return { nodes, edges };
}

// The line shown when a node is clicked.
export function describeNode(data) {
  const parts = [data.stage, data.option];
  if (data.model) parts.push(`model ${data.model}`);
  if (data.off) parts.push("turned off");
  if (typeof data.ms === "number") parts.push(`mean time ${formatMs(data.ms)}`);
  return parts.join(" · ");
}

let loading = null;
function loadLibrary() {
  if (window.cytoscape) return Promise.resolve(window.cytoscape);
  loading ||= new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = LIBRARY;
    script.onload = () => resolve(window.cytoscape);
    script.onerror = () => { loading = null; reject(new Error("The diagram library did not load.")); };
    document.head.append(script);
  });
  return loading;
}

// The diagram reads the colours of the UI kit theme that is active when it draws.
function diagramStyle() {
  const css = getComputedStyle(document.documentElement);
  const token = (name) => css.getPropertyValue(name).trim();
  return [
    { selector: "node", style: { shape: "round-rectangle", width: 160, height: 96, "background-color": token("--surface"), "border-width": 1, "border-color": token("--border"),
      label: "data(label)", color: token("--text"), "font-size": 16, "text-wrap": "wrap", "text-max-width": 148, "text-valign": "center", "font-family": token("--font") } },
    { selector: "node[uses = 1]", style: { "border-color": token("--accent"), "border-width": 2 } },
    { selector: "node[off = 1]", style: { opacity: 0.45 } },
    { selector: "node:selected", style: { "border-color": token("--accent-text"), "border-width": 3 } },
    { selector: "edge", style: { width: 1.5, "line-color": token("--control"), "target-arrow-color": token("--control"), "target-arrow-shape": "triangle", "curve-style": "bezier" } },
  ];
}

// Draws one recipe into container. options.times: {node: mean ms}. Returns {destroy}.
export async function renderPipeline(container, recipe, options = {}) {
  container.replaceChildren();
  const canvas = Object.assign(document.createElement("div"), { className: "diagram-canvas" });
  const detail = Object.assign(document.createElement("p"), { className: "diagram-detail", textContent: "Click a stage to see its details. Drag to move the view. Scroll to zoom." });
  container.append(canvas, detail);
  let cytoscape;
  try { cytoscape = await loadLibrary(); } catch (error) { detail.textContent = error.message; return { destroy() {} }; }
  const { nodes, edges } = buildGraph(recipe, options.times || null);
  const cy = cytoscape({
    container: canvas, elements: [...nodes, ...edges], layout: { name: "preset", fit: true, padding: 24 }, style: diagramStyle(),
    autoungrabify: true, boxSelectionEnabled: false, userZoomingEnabled: true, userPanningEnabled: true, minZoom: 0.2, maxZoom: 3,
  });
  // On a narrow screen a fitted diagram is too small to read: start at a readable zoom at the left edge, and let the person drag.
  const READABLE = 0.6;
  if (cy.zoom() < READABLE) { cy.zoom(READABLE); cy.pan({ x: 110, y: canvas.clientHeight / 2 }); }
  cy.on("mouseover", "node", (event) => { canvas.title = describeNode(event.target.data()); });
  cy.on("mouseout", "node", () => { canvas.removeAttribute("title"); });
  cy.on("tap", "node", (event) => { detail.textContent = describeNode(event.target.data()); });
  // Restyle when the theme or the palette changes, so the diagram never keeps old colours.
  const watcher = new MutationObserver(() => {
    if (!canvas.isConnected) { watcher.disconnect(); cy.destroy(); return; }  // the drawer closed or the box was redrawn
    cy.style(diagramStyle());
  });
  watcher.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "data-palette"] });
  return { destroy() { watcher.disconnect(); cy.destroy(); } };
}
