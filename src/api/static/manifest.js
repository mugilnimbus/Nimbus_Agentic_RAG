import { $, api, loadBenchLink, loadServices, node } from "/shared.js?v=12";

const assetId = new URLSearchParams(location.search).get("asset") || "";
let manifest = null;
const say = (text) => window.Kit?.toast(text);
const svg = (path) => { const el = document.createElement("span"); el.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${path}</svg>`; return el.firstChild; };

function notice(title, text, retry) {
  return node("div", { class: "empty" },
    node("span", { class: "ic" }, svg('<path d="M12 8v5M12 17h.01"/><circle cx="12" cy="12" r="9"/>')),
    node("b", { text: title }), node("p", { text }),
    retry ? node("div", { class: "row" }, node("button", { class: "btn sm primary", type: "button", text: "Retry", onclick: retry })) : null);
}

function skeleton() {
  $("#manifest-body").replaceChildren(
    node("div", { class: "card stack", "aria-busy": "true" }, ...[0, 1, 2, 3, 4].map(() => node("span", { class: "skel" }))),
    node("div", { class: "card" }, node("span", { class: "skel code-skel" })));
}

async function boot() {
  $("#copy-manifest").disabled = true;
  if (!assetId.startsWith("asset_")) {
    $("#manifest-body").replaceChildren(notice("No asset chosen", "Open a manifest from an asset in the Assets list."));
    return;
  }
  skeleton();
  try {
    manifest = await api(`/api/assets/${encodeURIComponent(assetId)}/manifest`);
  } catch (error) {
    $("#manifest-title").textContent = "Manifest unavailable";
    $("#manifest-body").replaceChildren(notice("The manifest did not load", error.message, boot));
    return;
  }
  document.title = `${manifest.name || "Manifest"} · Nimbus`;
  $("#manifest-title").textContent = manifest.name || "Asset manifest";
  const strategy = manifest.chunking_strategy || "unknown";
  $("#manifest-subtitle").textContent = `The durable record of how this asset was ingested. ${manifest.asset_id}`;
  const rows = [
    ["Version", manifest.version_id, "The version of the asset this manifest describes."],
    ["Chunking strategy", strategy.replaceAll("_", " "), "How the original was cut into knowledge units."],
    ["Databases", (manifest.databases || []).join(", ") || "unknown", "The stores that hold the chunks."],
    ["Knowledge units", String(manifest.units?.length ?? 0), "Retrieval chunks created from the original."],
    ["Extracted", manifest.extraction?.extracted_at || "—", "When the text was read from the original."],
  ];
  $("#manifest-body").replaceChildren(
    node("div", { class: "card" }, node("div", { class: "card-head" }, node("h4", { text: "Summary" })),
      node("dl", { class: "dl" }, ...rows.flatMap(([term, value, hint]) => [node("dt", { text: term, "data-hint": hint }), node("dd", { text: value })]))),
    node("div", { class: "card" }, node("div", { class: "card-head" }, node("h4", { text: "Manifest JSON" }), node("span", { class: "muted", text: "read only" })),
      node("pre", { class: "code", tabindex: "0", "aria-label": "Manifest JSON", text: JSON.stringify(manifest, null, 2) })));
  $("#copy-manifest").disabled = false;
}

$("#copy-manifest").addEventListener("click", async () => {
  if (!manifest) return;
  try { await navigator.clipboard.writeText(JSON.stringify(manifest, null, 2)); say("Manifest copied"); }
  catch { say("Could not copy the manifest"); }
});

boot();
loadServices();
loadBenchLink();
setInterval(() => { if (!document.hidden) loadServices(); }, 30000);
