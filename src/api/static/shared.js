export const $ = (selector, root = document) => root.querySelector(selector);

export function node(tag, attrs = {}, ...children) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") element.className = value;
    else if (key === "text") element.textContent = value;
    // A hover title becomes a UI kit hint, which also shows on keyboard focus.
    else if (key === "title" && value) element.setAttribute("data-hint", value);
    else if (key.startsWith("on") && typeof value === "function") element.addEventListener(key.slice(2).toLowerCase(), value);
    else if (key === "checked") element.checked = Boolean(value);
    else if (value === false) continue;
    else if (value === true) element.setAttribute(key, "");
    else if (value !== undefined && value !== null) element.setAttribute(key, value);
  }
  children.flat().filter((child) => child !== null && child !== undefined && child !== false)
    .forEach((child) => element.append(child.nodeType ? child : document.createTextNode(String(child))));
  return element;
}

export async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

// A theme or palette chosen in another tab of the same web app applies here too.
if (typeof window !== "undefined" && typeof window.addEventListener === "function") window.addEventListener("storage", (event) => {
  if (event.key !== "kit.theme" && event.key !== "kit.palette") return;
  const root = document.documentElement;
  const theme = localStorage.getItem("kit.theme") || "auto";
  root.dataset.theme = theme === "auto" ? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light") : theme;
  root.dataset.palette = localStorage.getItem("kit.palette") || root.dataset.palette || "violet";
  document.querySelectorAll("[data-kit-theme]").forEach((select) => { select.value = theme; });
  document.querySelectorAll("[data-kit-palette]").forEach((select) => { select.value = root.dataset.palette; });
});

// Appearance: the theme and palette selects of the kit. kit.js saves the choice in this browser.
const PALETTE_NAMES = ["violet", "graphite", "slate", "stone", "amber", "lime", "yellow"];

export function appearancePanel() {
  const stored = (key, fallback) => { try { return localStorage.getItem(`kit.${key}`) || fallback; } catch (error) { return fallback; } };
  const theme = node("select", { class: "select", "data-kit-theme": true, "aria-label": "Theme" },
    node("option", { value: "auto", text: "System" }), node("option", { value: "light", text: "Light" }), node("option", { value: "dark", text: "Dark" }));
  const palette = node("select", { class: "select", "data-kit-palette": true, "aria-label": "Palette" },
    ...PALETTE_NAMES.map((id) => node("option", { value: id, text: id[0].toUpperCase() + id.slice(1) })));
  theme.value = stored("theme", "auto");
  palette.value = stored("palette", document.documentElement.dataset.palette || "violet");
  const row = (label, help, control) => node("div", { class: "form-row" },
    node("div", { class: "about" }, node("h4", { text: label }), node("p", { text: help })), node("div", { class: "field" }, control));
  return node("div", { class: "card appearance" },
    node("div", { class: "card-head" }, node("h4", { text: "Appearance" })),
    row("Theme", "Light or dark, or follow the system setting.", theme),
    row("Palette", "The accent colour and its matching neutrals.", palette));
}

// Screen states: an icon, an error with Retry, an empty state, and skeletons in the final shape.
export const svg = (path) => { const el = document.createElement("span"); el.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`; return el.firstChild; };
// `retry` is a function, or data attributes such as { "data-act": "history" } for content shown in a drawer.
export function failure(what, retry, detail) {
  return node("div", { class: "empty fail" },
    node("span", { class: "ic" }, svg('<path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="9"/>')),
    node("b", { text: `${what} did not load` }),
    node("p", { text: `${detail ? `${detail}. ` : ""}Check that the service and its data stores are running, then try again.` }),
    node("div", { class: "row" }, node("button", { class: "btn sm primary", type: "button", text: "Retry", ...(typeof retry === "function" ? { onclick: retry } : retry) })));
}
export function emptyState(title, text, ...actions) {
  return node("div", { class: "empty" },
    node("span", { class: "ic" }, svg('<path d="M12 5v14M5 12h14"/>')),
    node("b", { text: title }), node("p", { text }),
    actions.length ? node("div", { class: "row" }, ...actions) : null);
}
export const skels = (count, className = "") => Array.from({ length: count }, () => node("span", { class: `skel ${className}`.trim() }));
export const listSkeleton = (count) => node("div", { class: "list skel-list", "aria-busy": "true" },
  ...Array.from({ length: count }, () => node("div", { class: "item" }, node("span", { class: "skel" }), node("span", { class: "skel" }))));
export const cardSkeleton = (lines = 4) => node("div", { class: "card stack", "aria-busy": "true" }, ...skels(lines));

// Opens the kit drawer with content built in code. `body` is a node or an array of nodes.
export function openDrawer(title, body, opener) {
  let template = document.getElementById("app-drawer");
  if (!template) { template = document.createElement("template"); template.id = "app-drawer"; document.body.append(template); }
  template.dataset.title = title;
  template.content.replaceChildren(...[body].flat().filter(Boolean));
  window.Kit.open("app-drawer", opener);
}

// The kit has a confirm dialog only for markup. This opens it from code and runs `run` when the person agrees.
let confirmRun = null;
let confirmReady = false;
export function confirmAction(title, text, label, run) {
  if (!confirmReady) { document.addEventListener("click", runConfirmed); confirmReady = true; }
  let template = document.getElementById("app-confirm-shared");
  if (!template) { template = document.createElement("template"); template.id = "app-confirm-shared"; document.body.append(template); }
  template.content.replaceChildren(node("h3", { text: title }), node("p", { text }),
    node("div", { class: "row" },
      node("button", { class: "btn", type: "button", "data-close": true, "data-autofocus": true, text: "Cancel" }),
      node("button", { class: "btn danger solid", type: "button", "data-close": true, "data-act": "shared-confirmed", text: label })));
  confirmRun = run;
  const trigger = node("button", { type: "button", hidden: true, "data-confirm": "app-confirm-shared" });
  document.body.append(trigger); trigger.click(); trigger.remove();
}
function runConfirmed(event) {
  if (!event.target.closest('[data-act="shared-confirmed"]')) return;
  const run = confirmRun; confirmRun = null; run?.();
}

export function renderMarkdown(text) {
  const root = node("div", { class: "markdown" });
  const lines = String(text || "").replace(/\r/g, "").split("\n");
  let code = null;
  let list = null;
  let listType = null;
  let paragraph = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    root.append(inlineContainer("p", paragraph.join(" ").trim()));
    paragraph = [];
  };
  const flushList = () => {
    if (!list) return;
    root.append(list);
    list = null;
    listType = null;
  };
  const appendListItem = (type, value, start) => {
    flushParagraph();
    if (list && listType !== type) flushList();
    if (!list) {
      listType = type;
      list = node(type, type === "ol" && start ? { start } : {});
    }
    list.append(inlineContainer("li", value));
  };

  for (const line of lines) {
    const fence = line.match(/^\s*```([^`]*)$/);
    if (fence) {
      flushParagraph(); flushList();
      if (code) { root.append(code); code = null; }
      else {
        const language = fence[1].trim().replace(/[^a-z0-9_-]/gi, "").toLowerCase();
        code = node("pre", {}, node("code", language ? { class: `language-${language}` } : {}));
      }
      continue;
    }
    if (code) {
      code.firstChild.textContent += `${line}\n`;
      continue;
    }
    const heading = line.match(/^(#{1,3})\s+(.+)/);
    if (heading) {
      flushParagraph(); flushList();
      root.append(inlineContainer(`h${heading[1].length + 1}`, heading[2]));
      continue;
    }
    const bullet = line.match(/^\s*[-+*]\s+(.+)/);
    if (bullet) {
      appendListItem("ul", bullet[1]);
      continue;
    }
    const ordered = line.match(/^\s*(\d+)[.)]\s+(.+)/);
    if (ordered) {
      appendListItem("ol", ordered[2], ordered[1]);
      continue;
    }
    const quote = line.match(/^\s*>\s?(.*)/);
    if (quote) {
      flushParagraph(); flushList();
      root.append(inlineContainer("blockquote", quote[1]));
      continue;
    }
    if (/^\s*(?:---+|___+|\*\*\*+)\s*$/.test(line)) {
      flushParagraph(); flushList();
      root.append(node("hr"));
      continue;
    }
    if (!line.trim()) { flushParagraph(); flushList(); }
    else paragraph.push(line.trim());
  }
  flushParagraph(); flushList();
  if (code) root.append(code);
  return root;
}

function inlineContainer(tag, text) {
  const element = node(tag);
  appendInlineMarkdown(element, String(text || ""));
  return element;
}

function appendInlineMarkdown(parent, text) {
  let cursor = 0;
  let plain = "";
  const flushPlain = () => {
    if (!plain) return;
    parent.append(document.createTextNode(plain));
    plain = "";
  };
  const appendWrapped = (tag, value, attrs = {}) => {
    flushPlain();
    const element = node(tag, attrs);
    appendInlineMarkdown(element, value);
    parent.append(element);
  };

  while (cursor < text.length) {
    if (text[cursor] === "\\" && cursor + 1 < text.length && "\\`*_[]()~".includes(text[cursor + 1])) {
      plain += text[cursor + 1];
      cursor += 2;
      continue;
    }

    if (text[cursor] === "`") {
      const end = text.indexOf("`", cursor + 1);
      if (end > cursor + 1) {
        flushPlain();
        parent.append(node("code", { text: text.slice(cursor + 1, end) }));
        cursor = end + 1;
        continue;
      }
    }

    const strongMarker = text.startsWith("**", cursor) ? "**" : text.startsWith("__", cursor) ? "__" : "";
    if (strongMarker) {
      const end = text.indexOf(strongMarker, cursor + 2);
      if (end > cursor + 2) {
        appendWrapped("strong", text.slice(cursor + 2, end));
        cursor = end + 2;
        continue;
      }
    }

    if (text.startsWith("~~", cursor)) {
      const end = text.indexOf("~~", cursor + 2);
      if (end > cursor + 2) {
        appendWrapped("del", text.slice(cursor + 2, end));
        cursor = end + 2;
        continue;
      }
    }

    if (text[cursor] === "*" || text[cursor] === "_") {
      const marker = text[cursor];
      const end = text.indexOf(marker, cursor + 1);
      const insideWord = marker === "_" && cursor > 0 && /[a-z0-9]/i.test(text[cursor - 1]);
      if (!insideWord && end > cursor + 1) {
        appendWrapped("em", text.slice(cursor + 1, end));
        cursor = end + 1;
        continue;
      }
    }

    if (text[cursor] === "[") {
      const labelEnd = text.indexOf("]", cursor + 1);
      if (labelEnd > cursor + 1 && text[labelEnd + 1] === "(") {
        const urlEnd = text.indexOf(")", labelEnd + 2);
        if (urlEnd > labelEnd + 2) {
          const href = safeMarkdownUrl(text.slice(labelEnd + 2, urlEnd).trim());
          if (href) {
            flushPlain();
            const link = node("a", { href, target: "_blank", rel: "noopener noreferrer" });
            appendInlineMarkdown(link, text.slice(cursor + 1, labelEnd));
            parent.append(link);
            cursor = urlEnd + 1;
            continue;
          }
        }
      }
    }

    plain += text[cursor];
    cursor += 1;
  }
  flushPlain();
}

function safeMarkdownUrl(value) {
  try {
    const url = new URL(value, window.location.origin);
    return ["http:", "https:", "mailto:"].includes(url.protocol) ? url.href : "";
  } catch (_error) {
    return "";
  }
}

export function formatTime(timestamp) {
  if (!timestamp) return "—";
  return new Date(Number(timestamp) * 1000).toLocaleString();
}

export function readBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",")[1] || "");
    reader.onerror = () => reject(new Error("Could not read the selected file."));
    reader.readAsDataURL(file);
  });
}

export function classifyFile(file) {
  const extension = file.name.split(".").pop().toLowerCase();
  if (extension === "pdf") return "pdf";
  if (extension === "docx") return "docx";
  if (file.type.startsWith("image/")) return "image";
  if (file.type.startsWith("audio/")) return "audio";
  return "text";
}

export function cleanLocalPath(value) {
  let result = String(value || "").trim();
  for (let index = 0; index < 2; index += 1) {
    if (result.length > 1 && result[0] === result[result.length - 1] && ['"', "'"].includes(result[0])) {
      result = result.slice(1, -1).trim();
    }
  }
  return result;
}

// The shared frame: the services chip (with its drawer) and the test bench link, on every page.
const SERVICE_NAMES = { postgres: "PostgreSQL", neo4j: "Neo4j", minio: "MinIO", qdrant: "Qdrant" };
const SERVICE_ROLES = { postgres: "SQL records and metadata", neo4j: "Knowledge graph", minio: "Original files", qdrant: "Vector search" };
export const readyStatus = (info) => ["ready", "empty"].includes(info?.status);

// Every service the app depends on: the data stores, both vector collections, and the model endpoint.
export function serviceRows(system) {
  const health = system.health;
  return [
    ...Object.entries(health.services || {}).map(([key, info]) => ({ name: SERVICE_NAMES[key] || key, role: SERVICE_ROLES[key] || "Service", info })),
    { name: "Metadata vectors", role: "Search over asset summaries", info: health.metadata?.vector },
    { name: "Detail vectors", role: "Search over chunk text", info: health.metadata?.detail_vector },
    { name: "Model endpoint", role: `${system.llm?.models ?? 0} models available`, info: system.llm },
  ];
}

export async function loadServices() {
  const chip = $("#services-chip");
  const template = $("#tpl-services");
  try {
    const rows = serviceRows(await api("/api/system"));
    const ready = rows.filter((row) => readyStatus(row.info)).length;
    const all = ready === rows.length;
    chip.className = `chip${all ? "" : " warn"}`;
    chip.replaceChildren(node("span", { class: `mark ${all ? "ok" : "warn"}` }), "Services ", node("b", { text: `${ready}/${rows.length}` }));
    template.content.replaceChildren(node("div", { class: "list" }, ...rows.map((row) => node("div", { class: "item" },
      node("span", { class: `mark ${readyStatus(row.info) ? "ok" : "bad"}` }),
      node("span", { class: "name", text: row.name }),
      node("span", { class: "meta", text: row.role }),
      node("span", { class: "end", text: row.info?.status || "unknown" })))));
  } catch (_error) {
    chip.className = "chip bad";
    chip.replaceChildren(node("span", { class: "mark bad" }), "Services ", node("b", { text: "unreachable" }));
    template.content.replaceChildren(node("p", { class: "muted small", text: "The app did not answer. Check that it is running." }));
  }
}

export async function loadBenchLink() {
  let url = `${location.protocol}//${location.hostname}:8102`;
  try { url = (await api("/api/pipeline")).bench_url || url; } catch (_error) { /* keep the default address */ }
  $("#bench-link").href = url;
  $("#cmd-bench").dataset.cmd = `Test bench|page|${url}`;
}
