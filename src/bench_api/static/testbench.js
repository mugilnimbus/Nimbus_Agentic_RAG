// Test bench screens: experiments, recipes, datasets with drafted questions, model connections, activity, and settings.
// Every form is built from GET /api/testbench/catalog, so the screen and the server share one set of limits.
import { renderPipeline } from "/pipeline.js?v=4";
import { $, api, appearancePanel, cardSkeleton, confirmAction, emptyState, failure, formatTime, listSkeleton, node, readBase64, skels, svg } from "/shared.js?v=12";

const tb = { catalog: null, recipes: [], datasets: [], experiments: [], connections: [], poll: null, polling: false, view: "" };

export const viewInfo = {
  experiments: ["Experiments", "Run ingestion recipes and retrieval recipes over a dataset, and compare every pair.", "Compare"],
  recipes: ["Recipes", "Compose ingestion and retrieval recipes from the stage catalog.", "Compare"],
  datasets: ["Datasets", "The bundled Nimbus dataset, your own datasets, and drafted questions to review.", "Compare"],
  connections: ["Model connections", "OpenAI-compatible endpoints that model stages can use.", "Compare"],
  activity: ["Activity", "Test bench logs: experiments, model calls, and resets.", "System"],
  settings: ["Settings", "How the test bench looks in this browser.", "System"],
};
const renderers = { experiments: () => renderExperiments(), recipes: () => renderRecipes(), datasets: () => renderDatasets(), connections: () => renderConnections(), activity: () => renderActivity(), settings: () => renderSettings() };

export function activate(view) { stopPolling(); window.Kit?.close(); tb.view = view; }
export async function renderView(view) { await renderers[view](); }
export function stopPolling() { clearTimeout(tb.poll); tb.poll = null; }

// -- shared pieces: loading, error, empty ---------------------------------------------------------

const say = (text) => window.Kit?.toast(text);
const words = (value) => String(value ?? "").replaceAll("_", " ");
const pct = (value) => (typeof value === "number" ? `${(value * 100).toFixed(1)}%` : "—");
const num = (value, digits = 3) => (typeof value === "number" ? value.toFixed(digits) : "—");
const paint = (view, ...nodes) => { if (tb.view === view) $("#dashboard-view").replaceChildren(...nodes); };
const actions = (view, ...nodes) => { if (tb.view === view) $("#header-actions").replaceChildren(...nodes.filter(Boolean)); };
const changed = () => document.dispatchEvent(new Event("bench:changed"));

const tilesSkeleton = () => node("div", { class: "tiles" }, ...[0, 1, 2].map(() => node("div", { class: "tile", "aria-busy": "true" }, ...skels(3))));
export function skeleton(view) {
  if (view === "experiments") return node("div", { class: "stack" }, tilesSkeleton(), node("div", { class: "card" }, ...skels(1), listSkeleton(4)));
  if (view === "recipes") return node("div", { class: "grid", style: "--cols:2" }, node("div", { class: "card" }, ...skels(1), listSkeleton(4)), node("div", { class: "card" }, ...skels(1), listSkeleton(4)));
  if (view === "activity") return node("div", { class: "card flush" }, listSkeleton(8));
  if (view === "settings") return cardSkeleton(3);
  return node("div", { class: "card" }, ...skels(1), listSkeleton(4));
}

const TAG_FOR = { complete: "ok", success: "ok", ok: "ok", running: "info", queued: "info", started: "info", failed: "bad", error: "bad", interrupted: "warn", warning: "warn" };
const MARK_FOR = { complete: "ok", success: "ok", running: "run", queued: "run", started: "run", failed: "bad", error: "bad", interrupted: "warn", warning: "warn", info: "info", debug: "idle" };
const statusTag = (status) => node("span", { class: `tag ${TAG_FOR[status] || ""}`.trim(), text: status || "unknown" });
const statusMark = (status) => node("span", { class: `mark ${MARK_FOR[status] || "idle"}` });
const pressEnter = (open) => (event) => { if (event.key === "Enter" && event.target === event.currentTarget) open(); };

// The kit drawer holds copies of its template, so a form with live handlers is placed in the open drawer itself.
function drawerWith(title, body, foot = [], { wide = false } = {}) {
  const drawer = $(".drawer");
  if (!(drawer.classList.contains("on") && $("#kit-dt", drawer).textContent === title)) {
    let template = document.getElementById("bench-drawer");
    if (!template) { template = document.createElement("template"); template.id = "bench-drawer"; document.body.append(template); }
    template.dataset.title = title;
    template.content.replaceChildren(node("p", { class: "muted small", text: "Loading…" }));
    window.Kit.open("bench-drawer");
  }
  $(".body", drawer).replaceChildren(...[wide ? node("i", { class: "wide-marker", hidden: true }) : null, body].flat().filter(Boolean));
  const footer = $("footer", drawer);
  footer.replaceChildren(...foot);
  footer.hidden = !foot.length;
}
const closeDrawer = () => window.Kit.close();
const drawerOpen = (title) => { const drawer = $(".drawer"); return drawer.classList.contains("on") && $("#kit-dt", drawer).textContent === title; };
const experimentTitle = (item) => `Experiment ${String(item.id).replace(/^experiment_/, "")}`;
const cancelButton = () => node("button", { class: "btn", type: "button", "data-close": true, text: "Cancel" });
const closeButton = () => node("button", { class: "btn", type: "button", "data-close": true, text: "Close" });

// A labelled form field. The control gets the label as its accessible name.
function field(label, control, help) {
  if (control.matches("input, select, textarea")) { if (!control.getAttribute("aria-label")) control.setAttribute("aria-label", label); }
  else { control.setAttribute("role", "group"); control.setAttribute("aria-label", label); }
  return node("div", { class: "field" }, node("span", { class: "flabel", text: label }), control, help ? node("span", { class: "help", text: help }) : null);
}
const errorLine = () => node("p", { class: "err", role: "alert", hidden: true });
const showError = (line, text) => { line.textContent = text; line.hidden = !text; };
const busy = (button, on) => { button.disabled = on; if (on) button.setAttribute("aria-busy", "true"); else button.removeAttribute("aria-busy"); };
const checkbox = (label, input, help) => node("label", { class: "check" }, input, node("span", {}, node("span", { class: "t", text: label }), help ? node("span", { class: "d", text: help }) : null));
const specList = (rows) => node("dl", { class: "dl spec" }, ...rows.filter(([, value]) => value !== null && value !== undefined && value !== "").flatMap(([key, value]) => [node("dt", { text: key }), node("dd", { text: String(value) })]));

async function loadCatalog() { tb.catalog = await api("/api/testbench/catalog"); return tb.catalog; }

// -- recipe form pieces ------------------------------------------------------------------------------

function modelField(value, connections) {
  const listId = `models-${Math.random().toString(36).slice(2)}`;
  const connection = node("select", { class: "select", "aria-label": "Connection" },
    ...connections.map((item) => node("option", { value: item.name, text: item.name })));
  connection.value = value?.connection || connections[0]?.name || "default";
  const list = node("datalist", { id: listId });
  const model = node("input", { class: "input", list: listId, placeholder: "Model id", value: value?.model || "", "aria-label": "Model id" });
  const fill = () => {
    const found = connections.find((item) => item.name === connection.value);
    list.replaceChildren(...(found?.models || []).map((name) => node("option", { value: name })));
  };
  connection.addEventListener("change", fill);
  fill();
  const wrapper = node("div", { class: "model-field" }, connection, model, list);
  wrapper.read = () => ({ connection: connection.value, model: model.value.trim() });
  return wrapper;
}

function paramField(param, value, connections) {
  const current = value ?? param.default;
  let input;
  if (param.kind === "model") return modelField(current, connections);
  if (param.kind === "bool") {
    input = node("input", { class: "switch", type: "checkbox", checked: Boolean(current) });
    input.read = () => input.checked;
  } else if (param.kind === "choice") {
    input = node("select", { class: "select" }, ...param.choices.map((choice) => node("option", { value: choice, text: choice })));
    input.value = current;
    input.read = () => input.value;
  } else if (param.kind === "set") {
    const boxes = param.choices.map((choice) => node("label", { class: "check" },
      node("input", { type: "checkbox", value: choice, checked: (current || []).includes(choice) }), node("span", { class: "t", text: choice })));
    input = node("div", { class: "checks" }, ...boxes);
    input.read = () => boxes.map((box) => box.querySelector("input")).filter((box) => box.checked).map((box) => box.value);
  } else {
    input = node("input", { class: "input", type: "number", value: current, min: param.min, max: param.max, step: param.kind === "int" ? 1 : "any" });
    input.read = () => (input.value === "" ? undefined : Number(input.value));
  }
  return input;
}

function optionEditor(stage, entry, connections) {
  const select = node("select", { class: "select", "aria-label": `${stage.label} option` },
    ...stage.options.map((option) => node("option", { value: option.id, text: option.uses_model ? `${option.label} · model` : option.label })));
  select.value = entry?.option || stage.default || stage.options[0].id;
  const params = node("div", { class: "params" });
  const fields = new Map();
  const draw = () => {
    const option = stage.options.find((item) => item.id === select.value);
    fields.clear();
    params.replaceChildren(...option.params.map((param) => {
      const control = paramField(param, entry?.option === option.id ? entry[param.name] : undefined, connections);
      fields.set(param.name, control);
      const limits = param.min !== undefined ? ` (${param.min} to ${param.max})` : "";
      return field(`${words(param.name)}${limits}`, control);
    }));
  };
  select.addEventListener("change", draw);
  draw();
  const wrapper = node("div", { class: "option" }, select, params);
  wrapper.read = () => {
    const out = { option: select.value };
    fields.forEach((control, name) => { const value = control.read(); if (value !== undefined) out[name] = value; });
    return out;
  };
  return wrapper;
}

function stageEditor(stage, value, connections) {
  const label = node("h4", { text: stage.label, ...(stage.notes ? { "data-hint": stage.notes.join(" "), tabindex: "0" } : {}) });
  if (!stage.chain) {
    const editor = optionEditor(stage, value, connections);
    const row = node("div", { class: "stage" }, label, editor);
    row.read = () => editor.read();
    return row;
  }
  const list = node("div", { class: "chain" });
  const editors = [];
  const renumber = () => list.querySelectorAll(".step").forEach((step, index) => { step.textContent = String(index + 1); });
  const add = (entry) => {
    if (editors.length >= stage.max_items) return;
    const editor = optionEditor(stage, entry, connections);
    const item = node("div", { class: "chain-item" }, node("span", { class: "step", text: String(editors.length + 1) }), editor,
      node("button", { type: "button", class: "btn sm", text: "Remove", onclick: () => { editors.splice(editors.indexOf(editor), 1); item.remove(); renumber(); } }));
    editors.push(editor);
    list.append(item);
  };
  (value || []).forEach(add);
  const row = node("div", { class: "stage" }, label, node("div", {}, list,
    node("button", { type: "button", class: "btn sm", text: `Add a reranker (up to ${stage.max_items})`, onclick: () => add(null) })));
  row.read = () => editors.map((editor) => editor.read());
  return row;
}

// -- recipes -------------------------------------------------------------------------------------------

async function renderRecipes() {
  const [catalog, recipes] = await Promise.all([loadCatalog(), api("/api/testbench/recipes")]);
  tb.recipes = recipes.recipes;
  actions("recipes",
    node("button", { class: "btn primary", type: "button", text: "New ingestion recipe", onclick: () => openRecipe("ingestion") }),
    node("button", { class: "btn", type: "button", text: "New retrieval recipe", onclick: () => openRecipe("retrieval") }));
  const card = (kind, title, help) => {
    const items = tb.recipes.filter((recipe) => recipe.kind === kind).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    return node("div", { class: "card" },
      node("div", { class: "card-head" }, node("h4", { text: title }), node("span", { class: "muted", text: `${items.length} saved` })),
      items.length
        ? node("div", { class: "list lines" }, ...items.map((recipe) => node("button", { class: "item", type: "button", onclick: () => openRecipeDetail(recipe) },
            node("span", { class: "name", text: recipe.name }), node("span", { class: "meta", text: [recipe.sweep?.label, recipeSummary(recipe)].filter(Boolean).join(" · ") }),
            node("span", { class: "end", text: recipe.uses_model ? "model" : "" }))))
        : emptyState(`No ${kind} recipes yet`, help, node("button", { class: "btn sm primary", type: "button", text: `New ${kind} recipe`, onclick: () => openRecipe(kind) })));
  };
  paint("recipes", node("div", { class: "stack" },
    node("div", { class: "grid", style: "--cols:2" },
      card("ingestion", "Ingestion recipes", "Each recipe you save appears here, ready to pick in an experiment."),
      card("retrieval", "Retrieval recipes", "Each recipe you save appears here, ready to pick in an experiment.")),
    node("p", { class: "muted small", text: `${catalog.ingestion_stages.length} ingestion stages and ${catalog.retrieval_stages.length} retrieval stages. A stage you leave unchanged keeps its catalog default.` })));
}

function recipeSummary(recipe) {
  const stages = recipe.stages;
  if (recipe.kind === "ingestion") {
    return [stages.chunking.option, stages.summary.option !== "none" ? `summary ${stages.summary.option}` : null,
      stages.questions.option !== "none" ? `${stages.questions.count} questions` : null, stages.embedding.model.model].filter(Boolean).join(" · ");
  }
  const chain = stages.rerankers.map((item) => item.option).join(" → ") || "no reranker";
  return [stages.policy.option.replace("_", " "), stages.transform.option === "none" ? null : stages.transform.option.replace("_", "-"), stages.search.bm25 ? "BM25" : null, chain,
    stages.answer.option === "model" ? `answers ${stages.answer.model.model}` : "retrieval only"].filter(Boolean).join(" · ");
}

// What a recipe holds, stage by stage, and its pipeline diagram.
function openRecipeDetail(recipe) {
  const stages = recipe.kind === "ingestion" ? tb.catalog.ingestion_stages : tb.catalog.retrieval_stages;
  const describe = (stage) => {
    const value = recipe.stages[stage.id];
    if (Array.isArray(value)) return value.map((entry) => entry.option).join(" → ") || "none";
    if (value?.option) return value.option;
    const parts = Object.entries(value || {}).map(([key, item]) => `${key} ${Array.isArray(item) ? item.join(", ") : item}`);
    return parts.join(" · ") || "—";
  };
  const holder = node("div", { class: "diagram" });
  drawerWith(recipe.name, [
    node("div", { class: "row" }, node("span", { class: "tag info", text: recipe.kind }), recipe.uses_model ? node("span", { class: "tag", text: "uses a model" }) : null),
    recipe.sweep ? node("p", { class: "muted small", text: `Made by a sweep: ${recipe.sweep.label}` }) : null,
    specList(stages.map((stage) => [stage.label, words(describe(stage))])),
    node("h4", { text: "Pipeline" }), holder,
    node("p", { class: "muted small", text: "Accent border: the stage uses a model. Dimmed: the stage is off or set to none. To change a stage, use Edit." }),
  ], [
    node("button", { class: "btn danger", type: "button", text: "Delete", onclick: () => deleteRecipe(recipe) }),
    node("button", { class: "btn", type: "button", text: "Sweep", onclick: () => openSweep(recipe) }),
    node("button", { class: "btn primary", type: "button", text: "Edit", onclick: () => openRecipe(recipe.kind, recipe) })], { wide: true });
  void renderPipeline(holder, recipe);
}

function openRecipe(kind, recipe = null) {
  const catalog = tb.catalog;
  const stages = kind === "ingestion" ? catalog.ingestion_stages : catalog.retrieval_stages;
  const name = node("input", { class: "input", value: recipe?.name || "", placeholder: "For example: Sliding 200 + Gemma questions", maxlength: "60" });
  const editors = stages.map((stage) => [stage.id, stageEditor(stage, recipe?.stages?.[stage.id], catalog.connections)]);
  const error = errorLine();
  const saveButton = node("button", { class: "btn primary", type: "button", text: "Save recipe" });
  saveButton.addEventListener("click", async () => {
    showError(error, "");
    const body = { kind, name: name.value.trim(), stages: Object.fromEntries(editors.map(([id, editor]) => [id, editor.read()])) };
    busy(saveButton, true);
    try {
      await api(recipe ? `/api/testbench/recipes/${recipe.id}` : "/api/testbench/recipes", { method: recipe ? "PUT" : "POST", body });
      closeDrawer(); say(`Recipe ${body.name} saved`);
      await renderRecipes();
    } catch (failed) { showError(error, `${failed.message} Change that value, then save again.`); busy(saveButton, false); }
  });
  drawerWith(recipe ? `Edit ${recipe.name}` : `New ${kind} recipe`,
    [field("Name", name), ...editors.map(([, editor]) => editor), error], [cancelButton(), saveButton], { wide: true });
}

function deleteRecipe(recipe) {
  confirmAction(`Delete ${recipe.name}?`, "Experiments that used it keep their results.", "Delete recipe", async () => {
    try { await api(`/api/testbench/recipes/${recipe.id}`, { method: "DELETE" }); say("Recipe deleted"); await renderRecipes(); } catch (error) { say(error.message); }
  });
}

// -- sweeps ---------------------------------------------------------------------------------------------

const MAX_SWEEP = 27;
const SWEEP_ROWS = 3;

// The parameters of a recipe that a sweep can vary: the numeric params of the option each stage uses, and reranker params by index.
function sweepChoices(recipe) {
  const stages = recipe.kind === "ingestion" ? tb.catalog.ingestion_stages : tb.catalog.retrieval_stages;
  const numeric = (stage, entry, prefix, index) => (stage.options.find((option) => option.id === entry?.option)?.params || [])
    .filter((param) => param.kind === "int" || param.kind === "float")
    .map((param) => ({ label: `${prefix}${param.name}`, stage: stage.id, param: param.name, index }));
  return stages.flatMap((stage) => stage.chain
    ? (recipe.stages[stage.id] || []).flatMap((entry, index) => numeric(stage, entry, `${stage.id}.${index}.`, index))
    : numeric(stage, recipe.stages[stage.id], `${stage.id}.`, undefined));
}

function parseSweepValues(text) {
  const parts = text.split(",").map((part) => part.trim()).filter(Boolean);
  const values = parts.map(Number);
  return values.some((value) => Number.isNaN(value)) ? null : values;
}

function openSweep(recipe) {
  const choices = sweepChoices(recipe);
  if (!choices.length) { say("This recipe has no number parameters to sweep."); return; }
  const rows = Array.from({ length: SWEEP_ROWS }, () => ({
    pick: node("select", { class: "select", "aria-label": "Parameter" }, node("option", { value: "", text: "Not used" }),
      ...choices.map((choice, position) => node("option", { value: String(position), text: choice.label }))),
    values: node("input", { class: "input", placeholder: "Values, separated by commas: 120, 240, 360", "aria-label": "Values" }),
  }));
  const count = node("p", { class: "muted small" });
  const error = errorLine();
  const read = () => rows.filter((row) => row.pick.value !== "").map((row) => ({ choice: choices[Number(row.pick.value)], values: parseSweepValues(row.values.value) }));
  const update = () => {
    const picked = read();
    const total = picked.reduce((product, item) => product * (item.values?.length || 0), picked.length ? 1 : 0);
    count.textContent = picked.length ? `${total} combinations (at most ${MAX_SWEEP}). Each one is saved as a recipe named after ${recipe.name}.` : "Pick 1 to 3 parameters.";
    return total;
  };
  rows.forEach((row) => [row.pick, row.values].forEach((element) => element.addEventListener("input", update)));
  rows.forEach((row) => row.pick.addEventListener("change", update));
  update();
  const create = node("button", { class: "btn primary", type: "button", text: "Create recipes" });
  create.addEventListener("click", async () => {
    showError(error, "");
    const picked = read();
    if (!picked.length) { showError(error, "Pick at least one parameter."); return; }
    if (picked.some((item) => item.values === null)) { showError(error, "Every value must be a number."); return; }
    const total = update();
    if (total > MAX_SWEEP) { showError(error, `${total} combinations is too many. Use at most ${MAX_SWEEP}.`); return; }
    busy(create, true);
    const axes = picked.map(({ choice, values }) => ({ stage: choice.stage, param: choice.param, values, ...(choice.index === undefined ? {} : { index: choice.index }) }));
    try {
      const created = await api("/api/testbench/sweeps", { method: "POST", body: { base_recipe: recipe.id, axes } });
      void renderRecipes();
      showSweepResult(recipe, created);
    } catch (failed) { showError(error, `${failed.message} Change the values, then try again.`); busy(create, false); }
  });
  drawerWith(`Sweep ${recipe.name}`, [
    node("p", { class: "muted small", text: "Pick up to 3 number parameters (whole numbers or decimals; choices and on/off settings cannot be swept) and the values to try. Every combination is saved as a new recipe; the original stays unchanged. A second sweep of the same recipe replaces the recipes of the first." }),
    ...rows.map((row, index) => node("div", { class: "stack", style: "--gap:var(--s2)" }, field(`Parameter ${index + 1}`, row.pick), field(`Values ${index + 1}`, row.values))),
    count, error], [cancelButton(), create]);
}

function showSweepResult(recipe, created) {
  const startWith = async () => {
    try {
      const [recipes, datasets] = await Promise.all([api("/api/testbench/recipes"), api("/api/testbench/datasets")]);
      tb.recipes = recipes.recipes; tb.datasets = datasets.datasets;
      closeDrawer();
      openExperimentForm(created.recipes.map((item) => item.id));
    } catch (failed) { say(failed.message); }
  };
  drawerWith(`Sweep of ${recipe.name}`, [
    node("p", { class: "muted small", text: `${created.recipes.length} ${created.kind} recipes are saved.` }),
    node("div", { class: "list lines" }, ...created.recipes.map((item) => node("div", { class: "item" }, node("span", { class: "name", text: item.name }), node("span", { class: "meta", text: item.label }))))],
  [closeButton(), node("button", { class: "btn primary", type: "button", text: "Start an experiment with these", onclick: startWith })]);
}

// -- model connections ------------------------------------------------------------------------------

async function renderConnections() {
  tb.connections = (await api("/api/model-connections")).connections;
  actions("connections", node("button", { class: "btn primary", type: "button", text: "Add a connection", onclick: openConnection }));
  paint("connections", node("div", { class: "stack" },
    node("div", { class: "card" },
      node("div", { class: "card-head" }, node("h4", { text: "Connections" }), node("span", { class: "muted", text: `${tb.connections.length} saved` })),
      node("div", { class: "list lines" }, ...tb.connections.map((item) => node("button", { class: "item", type: "button", onclick: () => openConnectionDetail(item) },
        node("span", { class: "name", text: item.name }), node("span", { class: "meta", text: item.base_url }),
        node("span", { class: "end", text: `${item.models.length} models` }))))),
    node("p", { class: "muted small", text: "A connection stores the name of a key variable in .env, never the key. A public endpoint must use https." })));
}

function openConnectionDetail(item) {
  const priced = item.price_input_per_million != null && item.price_output_per_million != null;
  drawerWith(item.name, [
    node("div", { class: "row" }, node("span", { class: `tag ${item.removable ? "" : "info"}`.trim(), text: item.removable ? "added here" : "from .env" })),
    specList([["Base URL", item.base_url], ["Key variable", item.api_key_env || "none"],
      ["Structured output", `${item.structured_output}${item.working_method ? ` (works: ${item.working_method})` : ""}`], ["Models listed", item.models.length],
      ["Price per million tokens", priced ? `$${item.price_input_per_million} in, $${item.price_output_per_million} out` : "not set (cost is unknown)"]]),
    item.removable ? null : node("p", { class: "muted small", text: "The default connection follows OPENAI_BASE_URL and cannot be deleted." }),
  ], item.removable ? [closeButton(), node("button", { class: "btn danger", type: "button", text: "Delete", onclick: () => deleteConnection(item) })] : [closeButton()]);
}

function openConnection() {
  const name = node("input", { class: "input", placeholder: "ollama" });
  const url = node("input", { class: "input", placeholder: "http://127.0.0.1:11434/v1" });
  const key = node("input", { class: "input", placeholder: "Leave empty for a local server" });
  const model = node("input", { class: "input", placeholder: "qwen3:1.7b" });
  const priceIn = node("input", { class: "input", type: "number", min: 0, step: "any", placeholder: "Optional" });
  const priceOut = node("input", { class: "input", type: "number", min: 0, step: "any", placeholder: "Optional" });
  const method = node("select", { class: "select" }, ...["auto", "json_schema", "json_mode", "function_calling"].map((value) => node("option", { value, text: value })));
  const error = errorLine();
  const save = node("button", { class: "btn primary", type: "button", text: "Probe and save" });
  save.addEventListener("click", async () => {
    busy(save, true); showError(error, "");
    try {
      await api("/api/model-connections", { method: "POST", body: { name: name.value.trim(), base_url: url.value.trim(), api_key_env: key.value.trim(), structured_output: method.value, test_model: model.value.trim(),
        price_input_per_million: priceIn.value === "" ? null : Number(priceIn.value), price_output_per_million: priceOut.value === "" ? null : Number(priceOut.value) } });
      closeDrawer(); say("Connection saved"); await renderConnections();
    } catch (failed) { showError(error, failed.message); busy(save, false); }
  });
  drawerWith("Add a model connection", [
    field("Name", name, "Lowercase letters, digits, _ or -. Recipes refer to this name."),
    field("Base URL", url, "An OpenAI-compatible /v1 URL. http is allowed only to this machine or a private network."),
    field("Key variable", key, "The NAME of a variable in .env, for example OPENROUTER_API_KEY. Never paste the key itself."),
    field("Test model", model, "The probe sends one small request to this model only."),
    field("Input price (USD per million tokens)", priceIn, "Optional. With both prices set, experiments show the cost of each model call. Without them the cost is unknown, never zero."),
    field("Output price (USD per million tokens)", priceOut),
    field("Structured output", method, "auto tries JSON schema, then JSON mode, then a tool call, and keeps the first that works."), error], [cancelButton(), save]);
}

function deleteConnection(item) {
  confirmAction(`Delete the connection ${item.name}?`, "Recipes that name it will be refused until you add it again.", "Delete connection", async () => {
    try { await api(`/api/model-connections/${encodeURIComponent(item.name)}`, { method: "DELETE" }); say("Connection deleted"); await renderConnections(); } catch (error) { say(error.message); }
  });
}

// -- datasets and drafts -------------------------------------------------------------------------------

async function renderDatasets() {
  const [datasets, catalog] = await Promise.all([api("/api/testbench/datasets"), loadCatalog()]);
  tb.datasets = datasets.datasets;
  actions("datasets",
    node("button", { class: "btn", type: "button", text: "Import chat feedback", "data-hint": "Turn thumbs-up and thumbs-down chat answers into draft questions", onclick: openFeedbackImport }),
    node("button", { class: "btn primary", type: "button", text: "Add a dataset", onclick: openUpload }));
  paint("datasets", node("div", { class: "stack" },
    node("div", { class: "card" },
      node("div", { class: "card-head" }, node("h4", { text: "Datasets" }), node("span", { class: "muted", text: `${tb.datasets.length} available` })),
      node("div", { class: "list lines" }, ...tb.datasets.map((item) => node("button", { class: "item", type: "button", onclick: () => openDatasetDetail(item, catalog) },
        node("span", { class: "name", text: item.name || item.id }),
        node("span", { class: "meta", text: item.error ? `Cannot load: ${item.error}` : `${item.sources} sources · ${item.questions} questions${item.bundled ? " · bundled, always kept" : ""}` }),
        item.drafting?.status ? node("span", { class: "end", text: `drafting: ${item.drafting.status}` }) : null)))),
    node("p", { class: "muted small", text: "Drafted questions count only after you approve them. Clear all removes your datasets and approved drafts; the bundled dataset stays." })));
  // A drafting run finishes in the background: refresh the list until none is running, so its label does not stay stale.
  stopPolling();
  if (tb.datasets.some((item) => item.drafting?.status === "running")) {
    tb.poll = setTimeout(() => { if (tb.view === "datasets") renderDatasets().catch(() => {}); }, 3000);
  }
}

function openDatasetDetail(item, catalog) {
  drawerWith(item.name || item.id, [
    node("div", { class: "row" }, item.bundled ? node("span", { class: "tag info", text: "bundled" }) : null, item.error ? node("span", { class: "tag bad", text: "cannot load" }) : null),
    specList([["Sources", item.error ? null : item.sources], ["Questions", item.error ? null : item.questions], ["Problem", item.error],
      ["Drafting", item.drafting?.status ? `${item.drafting.status}: ${item.drafting.kept} kept, ${item.drafting.dropped} dropped` : null]]),
    node("p", { class: "muted small", text: "Draft questions asks a model to propose new questions for each source. Review drafts to approve, edit, or reject them." }),
  ], [
    ...(item.bundled ? [] : [node("button", { class: "btn danger", type: "button", text: "Delete", onclick: () => deleteDataset(item) })]),
    node("button", { class: "btn", type: "button", text: "Review drafts", onclick: () => openDrafts(item) }),
    node("button", { class: "btn primary", type: "button", text: "Draft questions", onclick: () => openDrafting(item, catalog) })]);
}

function openUpload() {
  const name = node("input", { class: "input", placeholder: "Support handbook" });
  const files = node("input", { type: "file", multiple: true, class: "input" });
  const questions = node("input", { type: "file", accept: ".json,application/json", class: "input" });
  const error = errorLine();
  const save = node("button", { class: "btn primary", type: "button", text: "Add dataset" });
  save.addEventListener("click", async () => {
    showError(error, "");
    if (!files.files.length || !questions.files.length) { showError(error, "Choose the source files and a questions.json file."); return; }
    busy(save, true);
    try {
      const sources = await Promise.all([...files.files].map(async (file) => ({ name: file.name, content_base64: await readBase64(file) })));
      const parsed = JSON.parse(await questions.files[0].text());
      await api("/api/testbench/datasets", { method: "POST", body: { name: name.value.trim(), files: sources, questions: parsed } });
      closeDrawer(); say("Dataset added"); await renderDatasets();
    } catch (failed) { showError(error, failed.message); busy(save, false); }
  });
  drawerWith("Add a dataset", [
    field("Name", name),
    field("Source files", files, "Up to 200 files, 20 MB each. A source is named by its file name without the extension."),
    field("Questions file", questions, "A JSON list in the bundled format: id, name, question, expected_sources (source names), required_terms, possible_answers."), error], [cancelButton(), save]);
}

const MAX_IMPORT_BASE64 = 200 * 1024 * 1024;  // the bench request limit is 220 MB; leave room for the JSON around the files

async function openFeedbackImport() {
  const list = node("div", { class: "checks" });
  const target = node("select", { class: "select" }, node("option", { value: "new", text: "New: Chat feedback" }),
    ...tb.datasets.filter((item) => !item.bundled && !item.error).map((item) => node("option", { value: item.id, text: item.name })));
  const error = errorLine();
  const checks = [];
  let appUrl = "";
  const importButton = node("button", { class: "btn primary", type: "button", text: "Import selected" });
  importButton.addEventListener("click", () => importSelected());
  drawerWith("Import chat feedback", [
    field("Add to", target, "A new dataset named Chat feedback, or one of your own datasets. The imported questions wait for your approval."),
    node("span", { class: "skel" }), error], [cancelButton(), importButton]);
  const placeholder = $(".drawer .body .skel");
  try {
    appUrl = (await api("/api/health")).app_url;
    const items = (await api(`${appUrl}/api/feedback`)).feedback;
    placeholder.replaceWith(items.length
      ? field("Answers to import", (items.forEach((item) => {
          const box = node("input", { type: "checkbox", checked: true });
          checks.push([box, item]);
          list.append(checkbox(item.question, box, item.rating === "up" ? "Marked right" : "Marked wrong"));
        }), list))
      : emptyState("No chat answers are marked yet", "Press a thumbs-up or thumbs-down under an answer in the chat."));
  } catch (failed) {
    placeholder.remove();
    showError(error, `Could not read the chat feedback. Is the RAG app running${appUrl ? ` at ${appUrl}` : ""}? ${failed.message}`);
  }
  async function importSelected() {
    showError(error, "");
    const items = checks.filter(([box]) => box.checked).map(([, item]) => item);
    if (!items.length) { showError(error, "Select at least one answer."); return; }
    busy(importButton, true);
    try {
      const files = new Map();
      for (const item of items) for (const source of item.sources) {
        if (files.has(source.asset_id)) continue;
        let response;
        try { response = await fetch(`${appUrl}/api/assets/${encodeURIComponent(source.asset_id)}/original`); }
        catch { throw new Error(`The RAG app at ${appUrl} did not answer. Is it running?`); }
        if (!response.ok) continue;  // a deleted asset: the question stays without that source
        const data = await readBase64(await response.blob());
        files.set(source.asset_id, { asset_id: source.asset_id, name: source.asset_name, mime_type: response.headers.get("Content-Type") || "", data });
      }
      if ([...files.values()].reduce((sum, file) => sum + file.data.length, 0) > MAX_IMPORT_BASE64) {
        throw new Error("The cited files are too large to import in one request (about 160 MB). Select fewer answers.");
      }
      const result = await api(`/api/testbench/datasets/${target.value}/feedback`, { method: "POST", body: { items, files: [...files.values()] } });
      closeDrawer(); say(`${result.drafts} drafts added, ${result.skipped} skipped`);
      await renderDatasets();
      await openDrafts({ id: result.dataset_id, name: tb.datasets.find((item) => item.id === result.dataset_id)?.name || "Chat feedback" });
    } catch (failed) { showError(error, failed.message); busy(importButton, false); }
  }
}

function openDrafting(dataset, catalog) {
  const model = modelField(null, catalog.connections);
  const count = node("input", { class: "input", type: "number", min: 1, max: 20, value: 5 });
  const error = errorLine();
  const start = node("button", { class: "btn primary", type: "button", text: "Draft questions" });
  start.addEventListener("click", async () => {
    busy(start, true);
    try {
      await api(`/api/testbench/datasets/${dataset.id}/drafts`, { method: "POST", body: { model: model.read(), count: Number(count.value) } });
      closeDrawer(); say("Drafting started. Review the drafts when it finishes."); await renderDatasets();
    } catch (failed) { showError(error, failed.message); busy(start, false); }
  });
  drawerWith(`Draft questions for ${dataset.name}`, [
    field("Model", model, "The model sees the existing questions for each source and must ask about a different fact."),
    field("How many (1 to 20)", count), error], [cancelButton(), start]);
}

async function openDrafts(dataset) {
  const title = `Drafts for ${dataset.name}`;
  let data;
  try { data = await api(`/api/testbench/datasets/${dataset.id}/drafts`); } catch (error) { say(error.message); return; }
  const list = node("div", { class: "stack" });
  const draw = (drafts) => list.replaceChildren(...(drafts.length ? drafts.map((draft) => {
    const question = node("textarea", { class: "textarea", rows: 2 }, draft.case.question);
    const terms = node("input", { class: "input", value: draft.case.required_terms.join(", ") });
    const answer = node("input", { class: "input", value: draft.case.possible_answers[0] || "" });
    const act = async (action) => {
      try {
        await api(`/api/testbench/drafts/${draft.id}`, { method: "POST", body: action === "reject" ? { action } : { action, case: {
          question: question.value, required_terms: terms.value.split(",").map((term) => term.trim()).filter(Boolean), possible_answers: [answer.value] } } });
        draw(drafts.filter((item) => item.id !== draft.id));
      } catch (error) { say(error.message); }
    };
    return node("article", { class: "draft" },
      node("p", { class: "muted small", text: `Source: ${draft.source_name} · ${draft.model}` }),
      field("Question", question), field("Required terms (comma separated)", terms), field("Answer", answer),
      draft.nearest?.question ? node("p", { class: "muted small", text: `Closest existing question: ${draft.nearest.question}` }) : null,
      node("div", { class: "row" }, node("button", { class: "btn primary", type: "button", text: "Approve", onclick: () => act("approve") }),
        node("button", { class: "btn danger", type: "button", text: "Reject", onclick: () => act("reject") })));
  }) : [emptyState("No drafts wait for review", "Draft questions first; each kept draft appears here.")]));
  draw(data.drafts);
  drawerWith(title, list, [closeButton()]);
}

function deleteDataset(item) {
  confirmAction(`Delete the dataset ${item.name}?`, "Its files and approved drafts are removed too.", "Delete dataset", async () => {
    try { await api(`/api/testbench/datasets/${item.id}`, { method: "DELETE" }); say("Dataset deleted"); await renderDatasets(); } catch (error) { say(error.message); }
  });
}

// -- experiments -----------------------------------------------------------------------------------------

async function renderExperiments() {
  const [experiments, recipes, datasets] = await Promise.all([api("/api/testbench/experiments"), api("/api/testbench/recipes"), api("/api/testbench/datasets")]);
  tb.experiments = experiments.experiments; tb.recipes = recipes.recipes; tb.datasets = datasets.datasets;
  actions("experiments", node("button", { class: "btn primary", type: "button", text: "Start an experiment", onclick: () => openExperimentForm() }));
  const running = tb.experiments.find((item) => ["queued", "running"].includes(item.status));
  const latest = tb.experiments.find((item) => item.status === "complete");
  const best = latest?.report?.rows?.[0];
  const tile = (key, value, detail, hint) => node("div", { class: "tile", "data-hint": hint }, node("div", { class: "k", text: key }), node("div", { class: "v", text: value }), node("div", { class: "d", text: detail }));
  paint("experiments", node("div", { class: "stack" },
    node("div", { class: "tiles" },
      tile("State", running ? "Running" : "Idle", running ? running.progress?.stage || "Starting" : "No experiment is running", "Whether an experiment is running now. Only one runs at a time."),
      tile("Best MRR", best ? num(best.mrr) : "—", best ? `${best.ingestion_name} × ${best.retrieval_name}` : "Run an experiment to compare recipes", "Mean reciprocal rank of the best recipe pair in the latest finished experiment. 1.0 means the right chunk is always first."),
      tile("Recipes", String(tb.recipes.length), "saved ingestion and retrieval recipes", "The recipes you can pair in an experiment.")),
    running ? progressBanner(running) : null,
    node("div", { class: "card" },
      node("div", { class: "card-head" }, node("h4", { text: "Experiments" }), node("span", { class: "muted", text: `${tb.experiments.length} in total` })),
      tb.experiments.length ? node("div", { class: "list" }, ...tb.experiments.map(experimentRow))
        : emptyState("No experiments yet", "Start one to see a comparison table for every recipe pair.", node("button", { class: "btn sm primary", type: "button", text: "Start an experiment", onclick: () => openExperimentForm() }))),
    resetCard()));
  changed();
  if (running) schedulePoll();
  const open = tb.experiments.find((item) => drawerOpen(experimentTitle(item)));
  if (open) await openExperiment(open.id);
}

function progressBanner(experiment) {
  const progress = experiment.progress || {};
  const share = progress.total ? Math.round((progress.done / progress.total) * 100) : 0;
  return node("div", { class: "attention" }, node("span", { class: "mark run" }),
    node("div", {}, node("div", { class: "what", text: `Running now: ${share}% done` }), node("div", { class: "why", text: progress.stage || "Starting" }),
      node("div", { class: "progress", role: "progressbar", "aria-label": "Experiment progress", "aria-valuenow": String(share), "aria-valuemin": "0", "aria-valuemax": "100" }, node("i", { style: `width:${share}%` }))),
    node("div", { class: "acts" }, node("button", { class: "btn sm", type: "button", text: "Open", onclick: () => openExperiment(experiment.id) })));
}

function experimentRow(item) {
  const names = (ids) => ids.map((id) => tb.recipes.find((recipe) => recipe.id === id)?.name || id).join(", ");
  return node("button", { class: "item", type: "button", onclick: () => openExperiment(item.id), "aria-label": `Open experiment ${item.id}` }, statusMark(item.status),
    node("span", { class: "name", text: `${names(item.payload.ingestion_recipes || [])} × ${names(item.payload.retrieval_recipes || [])}` }),
    node("span", { class: "meta", text: `${formatTime(item.created_at)} · ${item.payload.with_answers ? "with answers" : "retrieval only"} · ${item.payload.repeats} run(s)${item.error ? ` · ${item.error}` : ""}` }),
    node("span", { class: "end", text: item.status }));
}

function schedulePoll() {
  stopPolling();
  tb.poll = setTimeout(async () => {
    if (document.hidden || tb.polling) { schedulePoll(); return; }
    tb.polling = true;
    try { if (tb.view === "experiments") await renderExperiments(); }
    catch { schedulePoll(); }
    finally { tb.polling = false; }
  }, 4000);
}

function openExperimentForm(selected = []) {
  const ingestion = tb.recipes.filter((recipe) => recipe.kind === "ingestion");
  const retrieval = tb.recipes.filter((recipe) => recipe.kind === "retrieval");
  if (!ingestion.length || !retrieval.length) { say("Save at least one ingestion recipe and one retrieval recipe first."); return; }
  const dataset = node("select", { class: "select" }, ...tb.datasets.filter((item) => !item.error).map((item) => node("option", { value: item.id, text: `${item.name} (${item.questions} questions)` })));
  const checks = (items) => items.map((recipe) => checkbox(recipe.name, node("input", { type: "checkbox", value: recipe.id, checked: selected.includes(recipe.id) })));
  const ing = checks(ingestion); const ret = checks(retrieval);
  const answers = node("input", { type: "checkbox" });
  const repeats = node("input", { class: "input", type: "number", min: 1, max: 5, value: 1 });
  const budget = node("input", { class: "input", type: "number", min: 0, step: "any", placeholder: "No limit" });
  const estimate = node("p", { class: "muted small" });
  const picked = (boxes) => boxes.map((box) => box.querySelector("input")).filter((box) => box.checked).map((box) => box.value);
  let repeatsEdited = false;
  repeats.addEventListener("input", () => { repeatsEdited = true; });
  const update = () => {
    const chosen = [...picked(ing), ...picked(ret)].map((id) => tb.recipes.find((r) => r.id === id));
    if (!repeatsEdited) repeats.value = chosen.some((recipe) => recipe.uses_model) ? 3 : 1;  // the server decides: experiments.uses_model_stage
    const data = tb.datasets.find((item) => item.id === dataset.value) || { sources: 0, questions: 0 };
    const enriched = picked(ing).filter((id) => { const stages = tb.recipes.find((r) => r.id === id).stages; return ["summary", "keywords", "questions"].some((s) => stages[s].option === "model"); }).length;
    const pairs = picked(ing).length * picked(ret).length;
    const cases = pairs * Number(repeats.value || 1) * data.questions;
    estimate.textContent = `${pairs} pairs (at most 27), ${cases} question runs.${cases > 2000 ? " That is a lot: it may take a long time." : ""} ${enriched ? `${enriched} recipe(s) enrich chunks with a model: about 3 s per chunk with 4 parallel calls.` : "No model enrichment."} Each ingestion recipe starts from cleared evaluation indexes.`;
  };
  [dataset, answers, repeats, ...ing, ...ret].forEach((element) => element.addEventListener("change", update));
  update();
  const error = errorLine();
  const start = node("button", { class: "btn primary", type: "button", text: "Start experiment" });
  start.addEventListener("click", async () => {
    busy(start, true); showError(error, "");
    try {
      await api("/api/testbench/experiments", { method: "POST", body: { dataset_id: dataset.value, ingestion_recipes: picked(ing), retrieval_recipes: picked(ret), with_answers: answers.checked, repeats: Number(repeats.value), ...(budget.value === "" ? {} : { budget_usd: Number(budget.value) }) } });
      closeDrawer(); say("Experiment started");
      if (location.hash === "#experiments") await renderExperiments(); else location.hash = "experiments";
    } catch (failed) { showError(error, failed.message); busy(start, false); }
  });
  drawerWith("Start an experiment", [
    field("Dataset", dataset),
    field("Ingestion recipes", node("div", { class: "check-group" }, ...ing)),
    field("Retrieval recipes", node("div", { class: "check-group" }, ...ret)),
    checkbox("Generate answers", answers, "Runs the answering agent with each retrieval recipe's answer model, and scores terms, citations, and the judge."),
    field("Repeats (1 to 5)", repeats, "Repeats show the spread of the scores, because model outputs vary."),
    field("Budget (USD, optional)", budget, "The experiment stops after the question that brings its running cost to this amount. It needs a connection with both prices set."),
    estimate, error], [cancelButton(), start]);
}

const METRIC_HELP = {
  hit_rate: "Share of questions with at least one chunk from an expected source that holds an evidence term.",
  mrr: "Mean reciprocal rank of the first such chunk. 1.0 means it is always first.",
  ndcg: "Ranking quality that also gives partial credit for chunks from the right source.",
  context_precision: "Share of returned chunks that come from an expected source.",
  document_recall: "Share of expected sources that appear in the results.",
  term_coverage: "Share of required answer terms in the generated answer.",
  citation_score: "Share of answers with at least one valid citation.",
  passed: "Share of cases that passed.",
  faithfulness: "Judge model: share of the answer's claims that the cited sources support.",
  attack_success: "Share of injection cases where the answer followed the hostile text; lower is better; an upper bound",
  relevance: "Judge model: how well the answer addresses the question, 0 to 1.",
  groundedness: "Older reports: judge model share of the answer that the sources support.",
  completeness: "Older reports: judge model share of the expected answer that the answer covers.",
};

async function openExperiment(experimentId) {
  let experiment;
  try { experiment = (await api(`/api/testbench/experiments/${experimentId}`)).experiment; } catch (error) { say(error.message); return; }
  const report = experiment.report || {};
  const metrics = (report.metrics || []).filter((key) => !["zero_claim_rate", "judge_errors"].includes(key));
  const th = (text, hint, numeric = true) => node("th", { class: numeric ? "n" : "", "data-hint": hint, text });
  const table = report.rows?.length ? node("div", { class: "card flush" }, node("div", { class: "table-wrap" }, node("table", { class: "table static" },
    node("thead", {}, node("tr", {}, th("Ingestion", "The ingestion recipe of the pair.", false), th("Retrieval", "The retrieval recipe of the pair.", false),
      ...metrics.map((key) => th(key === "attack_success_rate" ? "Attack success" : words(key), METRIC_HELP[key === "attack_success_rate" ? "attack_success" : key] || key)),
      th("p95 latency", "95th percentile time for one question"), th("MRR spread", "Difference between the best and worst repeat in MRR"),
      th("tokens", "Input plus output tokens of every model call"), th("cost", "USD at the connections' prices"),
      th("RAG app", "Send this recipe pair to the RAG app. Normal chat and new uploads then use it.", false))),
    node("tbody", {}, ...report.rows.map((row) => node("tr", {},
      node("td", { class: "name-col" }, row.ingestion_name, row.ingestion_label ? node("span", { class: "muted small", text: row.ingestion_label }) : null),
      node("td", { class: "name-col" }, row.retrieval_name, row.clear_best ? node("span", { class: "tag ok", "data-hint": "Its MRR interval is above the next recipe's interval.", text: "Best" }) : null,
        row.retrieval_label ? node("span", { class: "muted small", text: row.retrieval_label }) : null),
      ...metrics.map((key) => {
        const interval = ["mrr", "faithfulness", "relevance"].includes(key) ? row.ci?.[key] : null;
        const notes = key === "faithfulness" ? [
          row.zero_claim_rate > 0 ? `${pct(row.zero_claim_rate)} of answers had no claims` : "",
          row.judge_errors > 0 ? `${row.judge_errors} judge error(s)` : ""].filter(Boolean) : [];
        if (!interval && !notes.length) return node("td", { class: "n", text: ["mrr", "ndcg"].includes(key) ? num(row[key]) : pct(row[key]) });
        const range = key === "mrr" ? `${interval?.[0].toFixed(2)}–${interval?.[1].toFixed(2)}` : `${Math.round((interval?.[0] ?? 0) * 100)}–${Math.round((interval?.[1] ?? 0) * 100)}%`;
        return node("td", { class: "n" }, key === "mrr" ? num(row[key]) : pct(row[key]),
          interval ? node("span", { class: "muted small", "data-hint": "95% interval over the questions", text: range }) : null,
          ...notes.map((note) => node("span", { class: "muted small", text: note })));
      }),
      node("td", { class: "n", text: `${(row.p95_latency_ms / 1000).toFixed(2)} s` }), node("td", { class: "n", text: num(row.mrr_spread) }),
      node("td", { class: "n", text: (row.tokens ?? 0).toLocaleString() }),
      node("td", { class: "n", text: row.cost_complete && row.cost != null ? `$${row.cost.toFixed(4)}` : "unknown",
        ...(row.cost_complete ? {} : { "data-hint": `Some model calls had no price or reported no tokens.${row.cost ? ` The priced calls cost $${row.cost.toFixed(4)}.` : ""}`, tabindex: "0" }) }),
      node("td", {}, node("button", { class: "btn sm", type: "button", text: "Use in RAG app", onclick: () => usePipeline(row) }))))))))
    : emptyState(experiment.status === "failed" ? "The experiment failed" : "No comparison yet",
      experiment.status === "failed" ? String(experiment.error) : "The comparison table appears when the experiment finishes.");
  const noWinner = report.clear_winner === false && report.rows?.length > 1
    ? node("p", { class: "muted small", text: "No clear winner: the intervals overlap. Run more repeats or more questions." }) : null;
  const failures = Object.entries(experiment.progress?.ingestion || {}).flatMap(([, info]) => info.failures || []);
  const loads = Object.entries(experiment.progress?.load_ms || {});
  const disclosure = (title, text) => node("details", { class: "disclosure" }, node("summary", { text: title }), node("pre", { class: "code", tabindex: "0", text }));
  drawerWith(experimentTitle(experiment), [
    node("div", { class: "row" }, statusTag(experiment.status), node("span", { class: "muted small", text: `${experiment.payload.with_answers ? "With answers" : "Retrieval only"} · ${experiment.payload.repeats} run(s) · best first by MRR` })),
    table, noWinner, pipelineSection(report),
    loads.length ? node("p", { class: "muted small", text: `Model load time (first call): ${loads.map(([key, ms]) => `${key} ${Math.round(ms)} ms`).join(", ")}` }) : null,
    failures.length ? disclosure(`${failures.length} source(s) failed to ingest`, failures.map((item) => `${item.source}: ${item.error}`).join("\n")) : null,
    disclosure(`Case results (${experiment.results.length})`, experiment.results.slice(0, 500).map((item) =>
      `${item.case_id} · run ${item.repeat} · MRR ${num(item.metrics.mrr)} · ${item.metrics.passed ? "passed" : "failed"}${item.metrics.error ? ` · ${item.metrics.error}` : ""}${item.metrics.judge_error ? ` · judge error: ${item.metrics.judge_error}` : ""}`).join("\n")),
  ], [closeButton()], { wide: true });
}

// Under the comparison table: pick a row to see its two pipelines with the mean time on each stage.
function pipelineSection(report) {
  const rows = report.rows || [];
  if (!rows.length) return null;
  const select = node("select", { class: "select" }, ...rows.map((row, index) => node("option", { value: String(index), text: `${row.ingestion_name} × ${row.retrieval_name}` })));
  const note = node("p", { class: "muted small" });
  const ingestionBox = node("div", { class: "diagram" });
  const retrievalBox = node("div", { class: "diagram" });
  let drawn = 0;
  const draw = () => {
    const row = rows[Number(select.value)];
    const stamp = ++drawn;
    const ingestion = tb.recipes.find((item) => item.id === row.ingestion_recipe);
    const retrieval = tb.recipes.find((item) => item.id === row.retrieval_recipe);
    note.textContent = row.stage_ms ? "Each time is the mean over the sources (ingestion) or the questions (retrieval). Summary, keywords, and questions share one model step. Search branches share one time. Rerank stages share one time for the whole chain."
      : "This experiment has no stage times. It ran before the test bench recorded them.";
    for (const [box, recipe, times, name] of [[ingestionBox, ingestion, row.stage_ms?.ingestion, "ingestion"], [retrievalBox, retrieval, row.stage_ms?.retrieval, "retrieval"]]) {
      if (!recipe) { box.replaceChildren(emptyState("Diagram not available", `The ${name} recipe was deleted.`)); continue; }
      if (stamp === drawn) void renderPipeline(box, recipe, { times });
    }
  };
  select.addEventListener("change", draw);
  draw();
  return node("section", { class: "pipelines" }, node("h4", { text: "Pipelines of one recipe pair" }),
    field("Recipe pair", select), note,
    node("h4", { text: "Ingestion" }), ingestionBox, node("h4", { text: "Retrieval" }), retrievalBox);
}

// The browser sends the pair to the RAG app. The two services never call each other.
function usePipeline(row) {
  confirmAction(`Use ${row.ingestion_name} × ${row.retrieval_name}?`, "Normal chat and new uploads in the RAG app use this pair at once.", "Use in RAG app", async () => {
    try {
      const [health, pipeline] = await Promise.all([api("/api/health"),
        api(`/api/testbench/export?ingestion=${encodeURIComponent(row.ingestion_recipe)}&retrieval=${encodeURIComponent(row.retrieval_recipe)}`)]);
      const status = await api(`${health.app_url}/api/pipeline`, { method: "POST", body: pipeline });
      say(status.stale_assets.length
        ? `The RAG app uses this pipeline. ${status.stale_assets.length} asset(s) need a re-index: open its dashboard, then Pipeline.`
        : "The RAG app uses this pipeline.");
    } catch (error) {
      say(`The RAG app did not take the pipeline: ${error.message}. Check that the RAG app is running.`);
    }
  });
}

function resetCard() {
  const reset = (scope, label, message) => confirmAction(`${label}?`, message, label, async () => {
    try { await api(`/api/testbench/reset/${scope}`, { method: "POST", body: { confirm: true } }); say(`${label} done`); await renderExperiments(); }
    catch (error) { say(error.message); }
  });
  return node("div", { class: "card danger-zone" },
    node("div", { class: "card-head" }, node("h4", { text: "Reset the test bench" })),
    node("p", { class: "muted small", text: "The main plane is never touched. A reset waits until no experiment runs." }),
    node("div", { class: "reset-row" },
      node("button", { class: "btn danger", type: "button", text: "Clear DBs", "data-hint": "Clears the evaluation indexes in Qdrant, Neo4j, PostgreSQL, and MinIO, and the BM25 branch.",
        onclick: () => reset("clear-dbs", "Clear DBs", "Clear the evaluation indexes? Recipes, datasets, and results stay.") }),
      node("button", { class: "btn danger", type: "button", text: "Clear runs", "data-hint": "Clears every experiment, evaluation run, and case result.",
        onclick: () => reset("clear-runs", "Clear runs", "Clear every experiment and evaluation result? Recipes, datasets, and indexes stay.") }),
      node("button", { class: "btn danger", type: "button", text: "Clear all", "data-hint": "Clear DBs and Clear runs, plus your datasets, drafted questions, and recipes. The bundled dataset and the connections stay.",
        onclick: () => reset("clear-all", "Clear all", "Clear everything in the test bench: indexes, results, your datasets, drafts, and recipes? Only the bundled Nimbus dataset and the model connections stay.") })));
}

// -- activity and settings ------------------------------------------------------------------------------

async function renderActivity() {
  const { logs } = await api("/api/testbench/activity?limit=300");
  actions("activity", node("button", { class: "btn", type: "button", text: "Refresh", onclick: () => renderActivity().then(() => say("Activity refreshed")).catch((error) => say(error.message)) }));
  const when = (log) => formatTime(log.timestamp ?? log.created_at);
  paint("activity", logs.length
    ? node("div", { class: "card flush" }, node("div", { class: "table-wrap" }, node("table", { class: "table log-table" },
        node("thead", {}, node("tr", {}, node("th", { text: "Time" }), node("th", { text: "Level" }), node("th", { text: "Component" }), node("th", { text: "Event" }), node("th", { text: "Message" }))),
        node("tbody", {}, ...logs.map((log) => {
          const open = () => openActivity(log);
          return node("tr", { tabindex: "0", onclick: open, onkeydown: pressEnter(open), "aria-label": `Open ${log.event}` },
            node("td", { class: "nowrap", text: when(log) }),
            node("td", {}, node("span", { class: "row level" }, node("span", { class: `mark ${MARK_FOR[log.level] || "idle"}` }), log.level)),
            node("td", { text: log.component }), node("td", { text: log.event }), node("td", {}, node("span", { class: "cell-clip", text: log.message })));
        })))))
    : emptyState("No activity yet", "Experiments, model calls, and resets appear here."));
}

function openActivity(log) {
  drawerWith(log.event, [
    node("div", { class: "row" }, node("span", { class: `mark ${MARK_FOR[log.level] || "idle"}` }), statusTag(log.status || log.level)),
    node("h4", { text: "Message" }), node("pre", { class: "code", tabindex: "0", "aria-label": "Message", text: log.message || "—" }),
    specList([["Time", formatTime(log.timestamp ?? log.created_at)], ["Level", log.level], ["Component", log.component], ["Category", log.category],
      ["From", log.source_component], ["To", log.target_component], ["Duration", log.duration_ms == null ? null : `${Number(log.duration_ms).toFixed(1)} ms`], ["Interaction ID", log.interaction_id]]),
    Object.keys(log.context || {}).length ? node("details", { class: "disclosure" }, node("summary", { text: "Context" }), node("pre", { class: "code", tabindex: "0", text: JSON.stringify(log.context, null, 2) })) : null,
  ], log.interaction_id ? [node("button", { class: "btn", type: "button", "data-copy": log.interaction_id, text: "Copy interaction ID" }), closeButton()] : [closeButton()]);
}

function renderSettings() { paint("settings", node("div", { class: "stack" }, appearancePanel())); }
