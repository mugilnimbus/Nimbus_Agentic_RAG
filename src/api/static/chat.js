import { $, api, loadBenchLink, loadServices, node, openDrawer, readBase64, renderMarkdown } from "/shared.js?v=12";

const state = { sessions: [], active: null, sending: false, attachment: null, mode: "balanced" };
const say = (text) => window.Kit?.toast(text);
const svg = (path) => { const el = document.createElement("span"); el.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`; return el.firstChild; };

function ago(seconds) {
  if (!seconds) return "";
  const gap = Math.max(0, Date.now() / 1000 - Number(seconds));
  if (gap < 60) return "now";
  if (gap < 3600) return `${Math.floor(gap / 60)} min`;
  if (gap < 86400) return `${Math.floor(gap / 3600)} h`;
  return `${Math.floor(gap / 86400)} d`;
}

function failure(what, retry) {
  return node("div", { class: "empty" },
    node("span", { class: "ic" }, svg('<path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="9"/>')),
    node("b", { text: `${what} did not load` }),
    node("p", { text: "The app could not be reached. Check that it is running, then try again." }),
    node("div", { class: "row" }, node("button", { class: "btn sm primary", type: "button", text: "Retry", onclick: retry })));
}

async function boot() {
  $("#sessions").setAttribute("aria-busy", "true");
  renderMessageSkeleton();
  try {
    const [sessions, settings] = await Promise.all([api("/api/sessions"), api("/api/settings")]);
    state.mode = settings.retrieval?.default_mode || "balanced";
    $("#agent-mode").value = state.mode;
    window.Kit?.syncSelect($("#agent-mode"));
    state.sessions = sessions.sessions;
    state.active = state.sessions[0]?.id || (await createSession()).id;
    renderSessions();
    await loadMessages();
  } catch (error) {
    $("#sessions").replaceChildren(failure("Sessions", boot));
    $("#sessions").removeAttribute("aria-busy");
    $("#messages").replaceChildren();
    say(error.message);
  }
}

function renderMessageSkeleton() {
  $("#messages").replaceChildren(...[0, 1].map(() => node("div", { class: "message" },
    node("span", { class: "skel avatar-skel" }), node("div", { class: "message-body" }, node("span", { class: "skel" }), node("span", { class: "skel short" })))));
}

async function createSession() {
  const result = await api("/api/sessions", { method: "POST", body: { title: "New session" } });
  state.sessions.unshift(result.session);
  state.active = result.session.id;
  renderSessions();
  renderMessages([]);
  return result.session;
}

function renderSessions() {
  const list = $("#sessions");
  list.removeAttribute("aria-busy");
  list.replaceChildren(...state.sessions.map((session) => {
    const current = session.id === state.active;
    return node("div", {
      class: `item${current ? " sel" : ""}`, tabindex: "0", "data-select": true, "aria-current": current ? "true" : false,
      "data-hint": "Click to open. Double-click to rename.",
      onclick: async (event) => {
        if (event.target.closest(".quick")) return;
        state.active = session.id; renderSessions(); await loadMessages();
      },
      ondblclick: (event) => { if (!event.target.closest(".quick")) rename(session); },
    },
      node("span", { class: "name", text: session.title }),
      node("span", { class: "meta", text: `${session.message_count || 0} ${session.message_count === 1 ? "message" : "messages"}` }),
      node("span", { class: "end", text: ago(session.updated_at) }),
      node("span", { class: "quick" },
        node("button", { class: "btn icon sm ghost", type: "button", "aria-label": `Rename ${session.title}`, "data-hint": "Rename this session.", onclick: () => rename(session) },
          svg('<path d="M4 20h4L19 9l-4-4L4 16z"/>')),
        node("button", { class: "btn icon sm ghost danger", type: "button", "aria-label": `Delete ${session.title}`, "data-hint": "Delete this session and its messages.", "data-confirm": "tpl-delete",
          onclick: () => prepareDelete(session) }, svg('<path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/>'))));
  }));
  const active = state.sessions.find((session) => session.id === state.active);
  $("#session-title").textContent = active?.title || "New session";
  document.title = `${active?.title || "New session"} · Nimbus`;
}

async function rename(session) {
  const title = prompt("Rename session", session.title)?.trim();
  if (!title) return;
  try {
    await api(`/api/sessions/${session.id}`, { method: "PATCH", body: { title } });
    await loadSessions();
  } catch (error) { say(error.message); }
}

// The kit clones the confirm template into its dialog, so the buttons find the session through data-session.
function prepareDelete(session) {
  let template = $("#tpl-delete");
  if (!template) { template = document.createElement("template"); template.id = "tpl-delete"; document.body.append(template); }
  template.content.replaceChildren(
    node("h3", { text: `Delete "${session.title}"?` }),
    node("p", { text: `This deletes the session and its ${session.message_count || 0} messages. You cannot undo it.` }),
    node("div", { class: "row" },
      node("button", { class: "btn", type: "button", "data-close": true, "data-autofocus": true, text: "Keep it" }),
      node("button", { class: "btn danger solid", type: "button", "data-close": true, "data-delete-session": session.id, text: "Delete session" })));
}

document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-delete-session]");
  if (!button) return;
  const id = button.dataset.deleteSession;
  try {
    await api(`/api/sessions/${id}`, { method: "DELETE" });
    state.sessions = state.sessions.filter((item) => item.id !== id);
    if (state.active === id) state.active = state.sessions[0]?.id || (await createSession()).id;
    renderSessions();
    await loadMessages();
    say("Session deleted");
  } catch (error) { say(error.message); }
});

async function loadSessions() {
  state.sessions = (await api("/api/sessions")).sessions;
  renderSessions();
}

async function loadMessages() {
  if (!state.active) return;
  try {
    const result = await api(`/api/sessions/${state.active}/messages`);
    renderMessages(result.messages);
  } catch (error) {
    $("#messages").replaceChildren(failure("Messages", loadMessages));
  }
}

function renderMessages(messages) {
  const stream = $("#messages");
  if (!messages.length) {
    stream.replaceChildren(node("div", { class: "empty" },
      node("span", { class: "ic" }, svg('<path d="M5 5h14a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1h-7l-4 4v-4H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1z"/>')),
      node("b", { text: "No messages yet" }),
      node("p", { text: "Ask a question about your files. The answer appears here with the sources it used." }),
      node("div", { class: "row" }, node("button", { class: "btn sm primary", type: "button", text: "Write a question", onclick: () => $("#message-input").focus() }))));
    return;
  }
  stream.replaceChildren(...messages.map(renderMessage));
  const main = $("#chat-main");
  main.scrollTop = main.scrollHeight;
}

function renderMessage(message) {
  const assistant = message.role === "assistant";
  const metadata = message.metadata || {};
  return node("article", { class: `message ${message.role}` },
    node("span", { class: "avatar", "aria-hidden": "true", text: assistant ? "N" : "U" }),
    node("div", { class: "message-body" },
      node("div", { class: "message-role", text: assistant ? "Nimbus" : "You" }),
      !assistant && metadata.attachment?.kind === "image" ? node("img", {
        class: "message-image", alt: metadata.attachment.name || "Attached query image",
        src: `data:${metadata.attachment.mime_type};base64,${metadata.attachment.data}`,
      }) : null,
      message.content ? renderMarkdown(message.content) : assistant && metadata.live ? node("p", { class: "muted", text: "Working…" }) : renderMarkdown(""),
      assistant && metadata.live ? renderLiveTrace(metadata.live_events || []) : null,
      assistant && (metadata.sources?.length || metadata.agent_trace?.length) ? node("div", { class: "disclosures" },
        metadata.sources?.length ? renderSources(metadata.sources) : null,
        metadata.agent_trace?.length ? renderTrace(metadata.agent_trace, metadata.usage) : null
      ) : null,
      assistant && message.id && !metadata.live ? renderFeedback(message.id, message.rating) : null
    )
  );
}

const THUMB_UP = '<path d="M7 11v9H4v-9zM7 11l4-7c1.5 0 2.5 1 2.5 2.5V9H19a2 2 0 0 1 2 2.3l-1 6.5a2 2 0 0 1-2 1.7H7"/>';
const THUMB_DOWN = '<path d="M7 13V4H4v9zM7 13l4 7c1.5 0 2.5-1 2.5-2.5V15H19a2 2 0 0 0 2-2.3l-1-6.5A2 2 0 0 0 18 4.5H7"/>';

function renderFeedback(messageId, saved) {
  const buttons = {};
  const press = async (rating) => {
    try {
      await api(`/api/messages/${messageId}/feedback`, { method: "POST", body: { rating } });
      for (const [key, button] of Object.entries(buttons)) button.setAttribute("aria-pressed", String(key === rating));
      say("Feedback saved");
    } catch (error) { say(error.message); }
  };
  const make = (rating, icon, hint) => {
    const button = node("button", { class: "btn icon sm ghost", type: "button", "aria-pressed": "false", "aria-label": hint, title: hint, onclick: () => press(rating) }, svg(icon));
    buttons[rating] = button;
    return button;
  };
  const row = node("div", { class: "feedback-row" }, make("up", THUMB_UP, "Mark this answer as right"), make("down", THUMB_DOWN, "Mark this answer as wrong"));
  if (saved && buttons[saved]) buttons[saved].setAttribute("aria-pressed", "true");
  return row;
}

function renderLiveTrace(events) {
  return node("div", { class: "live-trace", "aria-live": "polite" },
    node("div", { class: "small muted", text: "Live agent activity" }),
    node("div", { class: "list" }, ...events.map((event) => node("div", { class: "item" },
      node("span", { class: `mark ${event.status === "error" ? "bad" : event.type === "turn.completed" ? "ok" : "run"}` }),
      node("span", { class: "name", text: traceLabel(event) }),
      node("span", { class: "meta", text: [traceDetail(event), `${Number(event.elapsed_ms || 0).toFixed(0)} ms${event.duration_ms != null ? ` · step ${Number(event.duration_ms).toFixed(0)} ms` : ""}`].filter(Boolean).join(" · ") })
    )))
  );
}

function traceLabel(event) {
  const labels = {
    "turn.started": `Agent started in ${event.mode || "balanced"} mode`,
    "tool.started": `Calling ${event.tool}`,
    "tool.completed": `${event.tool} ${event.status === "error" ? "failed" : "completed"}`,
    "model.finalization_retry": "The model gave no answer; asking once more without tools",
    "model.retry": "Model server busy; retrying",
    "tool.refused": "A tool call was refused",
    "turn.completed": "Agent turn completed",
  };
  return labels[event.type] || event.type.replaceAll(".", " ");
}

function traceDetail(event) {
  if (event.type === "tool.started") return JSON.stringify(event.arguments || {});
  if (event.type === "tool.completed") return event.job_id ? `job #${event.job_id}` : `${event.results || 0} sources`;
  if (event.type === "model.retry") return `attempt ${event.attempt}, waiting ${event.wait_seconds} s`;
  if (event.type === "turn.completed") return `${event.sources || 0} sources · ${(event.tools || []).join(", ") || "direct answer"}`;
  return "";
}

function renderSources(sources) {
  return node("details", { class: "disclosure" },
    node("summary", { text: `Sources · ${sources.length}` }),
    node("div", { class: "list" }, ...sources.map((source, index) => {
      const item = node("button", { class: "item", type: "button", "data-hint": "Open the full text of this source.",
        onclick: (event) => openDrawer(`[${index + 1}] ${source.asset_name}`, [
          node("div", { class: "small muted", text: `${source.chunking_strategy} · ${source.unit_type} · score ${source.score}` }),
          node("p", { class: "source-text", text: source.text }),
        ], event.currentTarget) },
        node("span", { class: "avatar sm", text: String(index + 1) }),
        node("span", { class: "name", text: source.asset_name }),
        node("span", { class: "meta", text: `${source.chunking_strategy} · ${source.unit_type} · score ${source.score}` }));
      return item;
    }))
  );
}

function usageNote(usage) {
  if (!usage) return null;
  const total = `${(usage.input_tokens + usage.output_tokens).toLocaleString()} tokens (${usage.input_tokens.toLocaleString()} in, ${usage.output_tokens.toLocaleString()} out)`;
  return node("p", { class: "small muted", text: usage.known ? total : "Tokens not reported by the model server" });
}

function renderTrace(trace, usage) {
  return node("details", { class: "disclosure" },
    node("summary", { text: `Agent trace · ${trace.length}` }),
    node("ol", { class: "trace-list" }, ...trace.map((step) => node("li", {},
      node("strong", { text: step.action || traceLabel(step) || "step" }),
      node("code", { text: JSON.stringify(step) })
    ))),
    usageNote(usage)
  );
}

async function sendMessage() {
  const input = $("#message-input");
  const message = input.value.trim();
  if ((!message && !state.attachment) || state.sending) return;
  if (!state.active) await createSession();
  state.sending = true;
  const attachment = state.attachment;
  state.mode = $("#agent-mode").value || state.mode;
  const outgoingText = message || "Analyze this image using the indexed knowledge.";
  input.value = "";
  growInput();
  state.attachment = null;
  renderImagePreview();
  setSending(true);
  try {
    const existing = await api(`/api/sessions/${state.active}/messages`);
    const live = { role: "assistant", content: "", metadata: { live: true, live_events: [] } };
    const liveMessages = [...existing.messages, { role: "user", content: outgoingText, metadata: attachment ? { attachment } : {} }, live];
    renderMessages(liveMessages);
    await streamChat(`/api/sessions/${state.active}/chat/stream`, {
      message: outgoingText,
      image_data: attachment?.data || null, image_mime: attachment?.mime_type || null,
      image_name: attachment?.name || null, mode: state.mode,
    }, (event) => {
      if (event.type === "assistant.delta") live.content += event.delta || "";
      else if (!event.type.startsWith("stream.")) live.metadata.live_events.push(event);
      if (event.type === "stream.error") throw new Error(event.error || "Agent stream failed.");
      renderMessages(liveMessages);
    });
    await Promise.all([loadMessages(), loadSessions()]);
  } catch (error) {
    state.attachment = attachment;
    if (!input.value && message) { input.value = message; growInput(); }
    renderImagePreview();
    say(error.message);
    await loadMessages();
  } finally {
    state.sending = false;
    setSending(false);
    input.focus();
  }
}

async function streamChat(path, body, onEvent) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Accept": "text/event-stream" },
    body: JSON.stringify(body),
  });
  if (!response.ok || !response.body) {
    let message = `Request failed (${response.status})`;
    try { message = (await response.json()).error || message; } catch (_) { /* ignore */ }
    throw new Error(message);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const data = frame.split("\n").filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart()).join("\n");
      if (data) onEvent(JSON.parse(data));
    }
    if (done) break;
  }
}

async function selectImage(event) {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;
  if (!file.type.startsWith("image/")) return say("Choose an image file.");
  if (file.size > 10 * 1024 * 1024) return say("Image must be 10 MB or smaller.");
  try {
    state.attachment = { kind: "image", name: file.name, mime_type: file.type, data: await readBase64(file) };
    renderImagePreview();
    $("#message-input").focus();
  } catch (error) { say(error.message); }
}

function renderImagePreview() {
  const preview = $("#image-preview");
  if (!state.attachment) { preview.hidden = true; preview.replaceChildren(); return; }
  preview.hidden = false;
  preview.replaceChildren(
    node("img", { src: `data:${state.attachment.mime_type};base64,${state.attachment.data}`, alt: "Query preview" }),
    node("div", { class: "image-name" }, node("b", { text: state.attachment.name }), node("span", { class: "small muted", text: "Image will guide retrieval" })),
    node("button", { type: "button", class: "btn icon sm ghost", "aria-label": "Remove attached image", onclick: () => { state.attachment = null; renderImagePreview(); } }, svg('<path d="M6 6l12 12M18 6L6 18"/>'))
  );
}

function setSending(on) {
  const button = $("#send");
  button.disabled = on;
  button.setAttribute("aria-busy", String(on));
}

function growInput() {
  const input = $("#message-input");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight + 2, window.innerHeight * 0.35)}px`;
}

$("#new-session").addEventListener("click", createSession);
$("#send").addEventListener("click", sendMessage);
$("#attach-image").addEventListener("click", () => $("#image-input").click());
$("#image-input").addEventListener("change", selectImage);
$("#agent-mode").addEventListener("change", (event) => { state.mode = event.target.value; });
$("#message-input").addEventListener("input", growInput);
$("#message-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); sendMessage(); }
});

boot();
loadServices();
loadBenchLink();
setInterval(() => { if (!document.hidden) loadServices(); }, 30000);
