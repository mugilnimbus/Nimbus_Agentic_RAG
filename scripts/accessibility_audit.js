function listViews() { return [...document.querySelectorAll("#dashboard-nav [data-view]")].map(b => b.dataset.view); }
function clickView(v) { document.querySelector(`#dashboard-nav [data-view="${v}"]`)?.click(); return 1; }
function audit() {
  const visible = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 0 && r.height > 0 && s.visibility !== "hidden" && s.display !== "none"; };
  const desc = el => (el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.className && typeof el.className === "string" ? "." + el.className.trim().split(/\s+/).slice(0, 2).join(".") : "") + ` "${(el.textContent || el.value || "").trim().slice(0, 30)}"`);
  const name = el => {
    if (el.getAttribute("aria-label")?.trim()) return true;
    const lb = el.getAttribute("aria-labelledby"); if (lb && lb.split(/\s+/).some(id => document.getElementById(id)?.textContent.trim())) return true;
    if (["input", "select", "textarea"].includes(el.tagName.toLowerCase())) {
      if (el.type === "hidden") return true;
      if (el.labels && [...el.labels].some(l => l.textContent.trim())) return true;
      if (["button", "submit", "reset"].includes(el.type) && el.value) return true;
      return !!el.getAttribute("title")?.trim();
    }
    if (el.textContent.trim()) return true;
    if ([...el.querySelectorAll("img")].some(i => i.alt?.trim())) return true;
    if ([...el.querySelectorAll("svg title")].some(t => t.textContent.trim())) return true;
    return !!el.getAttribute("title")?.trim();
  };
  const out = { unnamed: [], unlabeled: [], noalt: [], contrast: [], focus: [], dupids: [], lang: document.documentElement.lang || "MISSING" };
  document.querySelectorAll("button, a[href], [role=button], [role=tab], [role=switch], summary").forEach(el => { if (visible(el) && !name(el)) out.unnamed.push(desc(el) + " " + el.outerHTML.slice(0, 120)); });
  document.querySelectorAll("input, select, textarea").forEach(el => { if (visible(el) && !name(el)) out.unlabeled.push(desc(el) + " " + el.outerHTML.slice(0, 120)); });
  document.querySelectorAll("img").forEach(el => { if (!el.hasAttribute("alt")) out.noalt.push(el.src.slice(-40)); });
  const ids = {}; document.querySelectorAll("[id]").forEach(el => ids[el.id] = (ids[el.id] || 0) + 1);
  out.dupids = Object.entries(ids).filter(([, n]) => n > 1).map(([id]) => id);
  const parse = c => { const m = c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const p = m[1].split(/[,\s/]+/).filter(Boolean).map(Number); return [p[0], p[1], p[2], p.length > 3 ? p[3] : 1]; };
  const lum = ([r, g, b]) => { const f = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const blend = (top, bottom) => { const a = top[3]; return [top[0] * a + bottom[0] * (1 - a), top[1] * a + bottom[1] * (1 - a), top[2] * a + bottom[2] * (1 - a), 1]; };
  const bgOf = el => { const layers = []; for (let e = el; e; e = e.parentElement) { const s = getComputedStyle(e); if (s.backgroundImage !== "none" && !s.backgroundImage.startsWith("linear")) return null; const c = parse(s.backgroundColor); if (c && c[3] > 0) { layers.push(c); if (c[3] >= 1) break; } } let bg = [255, 255, 255, 1]; if (!layers.length || layers[layers.length - 1][3] < 1) bg = parse(getComputedStyle(document.body).backgroundColor) || bg; for (const l of layers.reverse()) bg = blend(l, bg); return bg; };
  const seen = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const t = walker.currentNode; if (!t.textContent.trim()) continue;
    const el = t.parentElement; if (!el || !visible(el) || seen.has(el)) continue; seen.add(el);
    if (el.closest("[aria-hidden=true], [disabled], .disabled") || el.matches("option")) continue;
    const s = getComputedStyle(el); let fg = parse(s.color); if (!fg) continue; const bg = bgOf(el); if (!bg) continue;
    fg = blend([fg[0], fg[1], fg[2], fg[3] * Number(s.opacity)], bg);
    const L1 = lum(fg), L2 = lum(bg), ratio = (Math.max(L1, L2) + 0.05) / (Math.min(L1, L2) + 0.05);
    const size = parseFloat(s.fontSize), bold = Number(s.fontWeight) >= 700, large = size >= 24 || (bold && size >= 18.66);
    if (ratio < (large ? 3 : 4.5)) out.contrast.push(`${ratio.toFixed(2)} ${desc(el)} fg=${s.color} size=${size}`);
  }
  const focusables = [...document.querySelectorAll("button, a[href], input, select, textarea, [tabindex]:not([tabindex='-1'])")].filter(visible).slice(0, 40);
  for (const el of focusables) {
    const before = getComputedStyle(el); const b = [before.outlineStyle, before.outlineWidth, before.boxShadow, before.borderColor, before.backgroundColor].join("|");
    el.focus({ focusVisible: true }); const after = getComputedStyle(el);
    const a = [after.outlineStyle, after.outlineWidth, after.boxShadow, after.borderColor, after.backgroundColor].join("|");
    if (document.activeElement === el && a === b) out.focus.push(desc(el)); el.blur();
  }
  out.contrast = out.contrast.slice(0, 25);
  return out;
}
