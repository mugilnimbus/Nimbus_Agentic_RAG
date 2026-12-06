/* Claude UI kit behaviour. Plain JavaScript, no build step. Include once, at the end of <body>.
   Everything is driven by attributes, so pages need no script of their own:
     data-hint="text"            hover / focus guide
     data-open="id"              opens <template id="id" data-title="..."> in the side drawer
     data-confirm="id"           opens <template id="id"> as a confirm dialog
     data-menu                   toggles the next .menu sibling
     data-toast="text"           shows a short message (data-undo adds an Undo link)
     data-tabs / [role=tab]      tab group; aria-controls names the panel
     .segmented                  one pressed button at a time
     data-cmd="label|hint|url"   entries for the Ctrl K command palette
     data-chart='{...}'          line or bar chart with a readout under the pointer
     data-pane-tabs              phone pane switcher for .shell
     select.select               becomes a kit dropdown; the native select stays for forms and change events
   Kit.toast(text), Kit.open(id), Kit.close(), Kit.syncSelect(select) are available for real apps. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const store = { get: k => { try { return localStorage.getItem('kit.' + k); } catch { return null; } }, set: (k, v) => { try { localStorage.setItem('kit.' + k, v); } catch {} } };
  const root = document.documentElement;

  // ---------------------------------------------------------------- theme and palette
  const palettes = ['violet', 'graphite', 'slate', 'stone', 'amber', 'lime', 'yellow'];
  const dark = matchMedia('(prefers-color-scheme: dark)');
  const applyTheme = () => {
    const pick = store.get('theme') || 'auto';
    root.dataset.theme = pick === 'auto' ? (dark.matches ? 'dark' : 'light') : pick;
    root.dataset.palette = store.get('palette') || root.dataset.palette || 'violet';
    $$('[data-kit-theme]').forEach(s => { s.value = pick; const w = s.closest('.dd'); if (w && w.kitSync) w.kitSync(); });
    $$('[data-kit-palette]').forEach(s => { s.value = root.dataset.palette; const w = s.closest('.dd'); if (w && w.kitSync) w.kitSync(); });
  };
  dark.addEventListener('change', applyTheme);
  applyTheme();
  const themeSelect = () => `<select class="select" data-kit-theme aria-label="Theme"><option value="auto">Auto</option><option value="light">Light</option><option value="dark">Dark</option></select>`;
  const paletteSelect = () => `<select class="select" data-kit-palette aria-label="Palette">${palettes.map(p => `<option value="${p}">${p[0].toUpperCase() + p.slice(1)}</option>`).join('')}</select>`;
  document.addEventListener('change', e => {
    if (e.target.matches('[data-kit-theme]')) { store.set('theme', e.target.value); applyTheme(); }
    if (e.target.matches('[data-kit-palette]')) { store.set('palette', e.target.value); root.dataset.palette = e.target.value; applyTheme(); }
  });

  // Kit pages get a top bar; sample screens get a small floating bar.
  const here = location.pathname.split('/').pop() || 'index.html';
  const pages = [['index.html', 'Standard'], ['components.html', 'Components'], ['content.html', 'Content'], ['samples.html', 'Samples']];
  const kitBar = $('[data-kit-bar]');
  if (kitBar) {
    kitBar.className = 'kit-bar';
    kitBar.innerHTML = `<a class="brand" href="index.html"><span class="logo">C</span>Claude UI kit</a><nav aria-label="Kit pages">${pages.map(([h, t]) => `<a href="${h}"${h === here ? ' aria-current="page"' : ''}>${t}</a>`).join('')}</nav><div class="controls">${paletteSelect()}${themeSelect()}</div>`;
  }
  const float = $('[data-kit-float]');
  if (float) {
    float.className = 'kit-float';
    float.innerHTML = `<a href="samples.html" data-hint="Back to all samples">← Samples</a>${paletteSelect()}${themeSelect()}`;
  }
  applyTheme();

  // ---------------------------------------------------------------- hover layer
  const hint = document.createElement('div');
  hint.className = 'kit-hint'; document.body.appendChild(hint);   // role="tooltip" only while it shows text
  let hintFor = null, hintTimer = 0;
  const showHint = el => {
    hint.textContent = el.dataset.hint;
    const key = el.dataset.key; if (key) { const k = document.createElement('kbd'); k.textContent = key; hint.appendChild(k); }
    hint.setAttribute('role', 'tooltip'); hint.classList.add('on');
    const r = el.getBoundingClientRect(), w = hint.offsetWidth, h = hint.offsetHeight;
    let top = r.bottom + 8; if (top + h > innerHeight - 8) top = r.top - h - 8;
    hint.style.left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), innerWidth - w - 8) + 'px';
    hint.style.top = Math.max(8, top) + 'px';
  };
  const hideHint = () => { clearTimeout(hintTimer); hint.classList.remove('on'); hint.removeAttribute('role'); hintFor = null; };
  document.addEventListener('pointerover', e => {
    const el = e.target.closest('[data-hint]');
    if (el === hintFor) return;
    hideHint();
    if (el && e.pointerType !== 'touch') { hintFor = el; hintTimer = setTimeout(() => showHint(el), 250); }
  });
  document.addEventListener('focusin', e => { const el = e.target.closest('[data-hint]'); if (el && e.target.matches(':focus-visible')) { hintFor = el; showHint(el); } });
  document.addEventListener('focusout', hideHint);
  addEventListener('scroll', hideHint, { passive: true, capture: true });

  // ---------------------------------------------------------------- click layer: drawer and dialog
  const scrim = document.createElement('div'); scrim.className = 'kit-scrim'; document.body.appendChild(scrim);
  const drawer = document.createElement('aside');
  drawer.className = 'drawer'; drawer.setAttribute('role', 'dialog'); drawer.setAttribute('aria-modal', 'true'); drawer.setAttribute('aria-labelledby', 'kit-dt');
  drawer.innerHTML = `<header><h3 id="kit-dt"></h3><button class="btn icon sm ghost" data-close aria-label="Close" data-hint="Close" data-key="Esc"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button></header><div class="body"></div><footer hidden></footer>`;
  document.body.appendChild(drawer);
  const dialog = document.createElement('div');
  dialog.className = 'dialog'; dialog.setAttribute('role', 'alertdialog'); dialog.setAttribute('aria-modal', 'true');
  document.body.appendChild(dialog);
  let opener = null, openEl = null;
  const trap = e => {
    if (e.key !== 'Tab' || !openEl) return;
    const f = $$('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])', openEl).filter(x => !x.disabled && x.offsetParent !== null);
    if (!f.length) return;
    if (e.shiftKey && document.activeElement === f[0]) { e.preventDefault(); f[f.length - 1].focus(); }
    else if (!e.shiftKey && document.activeElement === f[f.length - 1]) { e.preventDefault(); f[0].focus(); }
  };
  const open = (id, from) => {
    const t = document.getElementById(id); if (!t) return;
    close(true); opener = from || document.activeElement; hideHint();
    $('#kit-dt', drawer).textContent = t.dataset.title || '';
    $('.body', drawer).replaceChildren(t.content.cloneNode(true));
    const foot = $('footer', drawer), ft = t.content.querySelector('[data-foot]');
    foot.hidden = !ft; foot.replaceChildren(); if (ft) { $('.body [data-foot]', drawer).remove(); foot.appendChild(ft.cloneNode(true)); }
    drawer.classList.add('on'); scrim.classList.add('on'); openEl = drawer;
    setTimeout(() => $('[data-close]', drawer).focus(), 30);
    initCharts(drawer);
  };
  const confirmDialog = (id, from) => {
    const t = document.getElementById(id); if (!t) return;
    close(true); opener = from;
    dialog.replaceChildren(t.content.cloneNode(true));
    dialog.classList.add('on'); scrim.classList.add('on'); openEl = dialog;
    setTimeout(() => ($('[data-autofocus]', dialog) || $('button', dialog)).focus(), 30);
  };
  function close(silent) {
    if (!openEl) return;
    drawer.classList.remove('on'); dialog.classList.remove('on'); scrim.classList.remove('on'); openEl = null;
    if (!silent && opener && document.contains(opener)) opener.focus();
  }
  scrim.addEventListener('click', () => close());
  document.addEventListener('keydown', e => { if (e.key === 'Escape') { if (cmd.classList.contains('on')) closeCmd(); else close(); closeMenus(); } trap(e); });

  // ---------------------------------------------------------------- menus
  const closeMenus = except => $$('.menu.on').forEach(m => { if (m !== except) { m.classList.remove('on'); const b = m.previousElementSibling; if (b) b.setAttribute('aria-expanded', 'false'); } });

  // ---------------------------------------------------------------- toasts
  let toastBox = null;
  const toast = (text, undo) => {
    if (!toastBox) { toastBox = document.createElement('div'); toastBox.className = 'toasts'; toastBox.setAttribute('aria-live', 'polite'); document.body.appendChild(toastBox); }
    const t = document.createElement('div'); t.className = 'toast'; t.textContent = text;
    if (undo) { const u = document.createElement('button'); u.className = 'link'; u.textContent = 'Undo'; u.onclick = () => { t.remove(); toast('Undone'); }; t.appendChild(u); }
    toastBox.appendChild(t); setTimeout(() => t.remove(), undo ? 6000 : 3200);
  };

  // ---------------------------------------------------------------- command palette (Ctrl K)
  const cmd = document.createElement('div');
  cmd.className = 'cmd'; cmd.setAttribute('role', 'dialog'); cmd.setAttribute('aria-label', 'Command palette');
  cmd.innerHTML = `<input type="text" placeholder="Type a command or a page" aria-label="Search commands"><ul role="listbox" aria-label="Commands"></ul>`;
  document.body.appendChild(cmd);
  const entries = () => $$('[data-cmd]').map(el => { const [label, hintText, url] = el.dataset.cmd.split('|'); return { label, hint: hintText || '', url, el }; });
  let sel = 0, shown = [];
  const renderCmd = q => {
    q = q.trim().toLowerCase();
    shown = entries().filter(x => !q || x.label.toLowerCase().includes(q) || x.hint.toLowerCase().includes(q)).slice(0, 12);
    sel = Math.min(sel, Math.max(0, shown.length - 1));
    $('ul', cmd).innerHTML = shown.length ? shown.map((x, i) => `<li role="option" aria-selected="${i === sel}" data-i="${i}"><span>${x.label}</span><span>${x.hint}</span></li>`).join('') : '<div class="none">Nothing matches. Try a shorter word.</div>';
  };
  const openCmd = () => { close(true); hideHint(); cmd.classList.add('on'); scrim.classList.add('on'); const i = $('input', cmd); i.value = ''; sel = 0; renderCmd(''); setTimeout(() => i.focus(), 20); };
  const closeCmd = () => { cmd.classList.remove('on'); scrim.classList.remove('on'); };
  const runCmd = x => { closeCmd(); if (!x) return; if (x.url) location.href = x.url; else x.el.click(); };
  $('input', cmd).addEventListener('input', e => { sel = 0; renderCmd(e.target.value); });
  $('input', cmd).addEventListener('keydown', e => {
    if (e.key === 'ArrowDown') { sel = Math.min(sel + 1, shown.length - 1); renderCmd(e.target.value); e.preventDefault(); }
    if (e.key === 'ArrowUp') { sel = Math.max(sel - 1, 0); renderCmd(e.target.value); e.preventDefault(); }
    if (e.key === 'Enter') runCmd(shown[sel]);
  });
  $('ul', cmd).addEventListener('click', e => { const li = e.target.closest('li'); if (li) runCmd(shown[+li.dataset.i]); });
  scrim.addEventListener('click', closeCmd);
  document.addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); cmd.classList.contains('on') ? closeCmd() : openCmd(); } });

  // ---------------------------------------------------------------- one click handler for every action
  document.addEventListener('click', e => {
    const t = e.target;
    if (t.closest('[data-close]')) return close();
    const m = t.closest('[data-menu]');
    if (m) { const menu = m.nextElementSibling; const on = !menu.classList.contains('on'); closeMenus(); menu.classList.toggle('on', on); m.setAttribute('aria-expanded', String(on)); if (on) { const first = $('button', menu); first && first.focus(); } return; }
    if (!t.closest('.menu')) closeMenus();
    else setTimeout(() => closeMenus(), 0);
    const toastEl = t.closest('[data-toast]');
    if (toastEl) { toast(toastEl.dataset.toast, toastEl.hasAttribute('data-undo')); if (openEl) close(); }
    if (t.closest('.quick') && !t.closest('[data-open],[data-confirm]')) return;
    const c = t.closest('[data-confirm]'); if (c) return confirmDialog(c.dataset.confirm, c);
    const o = t.closest('[data-open]'); if (o) return open(o.dataset.open, o);
    if (t.closest('[data-cmd-open], .search')) return openCmd();
    const seg = t.closest('.segmented button');
    if (seg) $$('button', seg.parentElement).forEach(b => b.setAttribute('aria-pressed', String(b === seg)));
    const chipToggle = t.closest('[data-filter]');
    if (chipToggle) $$('[data-filter]', chipToggle.parentElement).forEach(b => b.setAttribute('aria-pressed', String(b === chipToggle)));
    const tab = t.closest('[role="tab"]');
    if (tab && tab.closest('[data-tabs]')) {
      const list = tab.closest('[data-tabs]');
      $$('[role="tab"]', list).forEach(b => { const on = b === tab; b.setAttribute('aria-selected', String(on)); const p = document.getElementById(b.getAttribute('aria-controls')); if (p) p.hidden = !on; });
    }
    const pane = t.closest('[data-pane-tabs] button');
    if (pane) { const shell = $('.shell'); shell.dataset.pane = pane.dataset.pane; $$('button', pane.parentElement).forEach(b => b.setAttribute('aria-selected', String(b === pane))); }
    const item = t.closest('.item[data-select]');
    if (item) { $$('.item[data-select]', item.parentElement.closest('.list') || document).forEach(i => i.classList.toggle('sel', i === item)); const shell = $('.shell'); if (shell && matchMedia('(max-width: 680px)').matches) { shell.dataset.pane = 'main'; $$('[data-pane-tabs] button').forEach(b => b.setAttribute('aria-selected', String(b.dataset.pane === 'main'))); } }
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Enter' && e.target.matches('.item[tabindex], tr[tabindex]')) e.target.click();
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const menu = e.target.closest('.menu.on'); if (!menu) return;
      const b = $$('button', menu), i = b.indexOf(document.activeElement); e.preventDefault();
      b[(i + (e.key === 'ArrowDown' ? 1 : -1) + b.length) % b.length].focus();
    }
  });

  // ---------------------------------------------------------------- charts: data-chart='{"type":"line","values":[...],"labels":[...],"limit":1200,"limitLabel":"...","unit":"..."}'
  function drawChart(el) {
    const o = JSON.parse(el.dataset.chart), vals = o.values, second = o.second || null, n = vals.length;
    const L = 44, R = 12, T = 16, B = 28, H = o.height || 220;
    const W = Math.max(el.clientWidth || 600, L + R + 60);   // a hidden or narrow box must not give a negative plot width
    const all = vals.concat(second || [], o.limit != null ? [o.limit] : []);
    let lo = o.min != null ? o.min : Math.min(...all), hi = Math.max(...all);
    if (o.type === 'bar') lo = 0;
    // Round axis steps: 1, 2, 2.5 or 5 times a power of ten, about three steps from bottom to top.
    const rough = (hi - lo || Math.abs(hi) || 1) / 3, mag = Math.pow(10, Math.floor(Math.log10(rough)));
    const stepN = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= rough);
    if (o.min == null) lo = Math.floor(lo / stepN) * stepN;
    hi = Math.ceil(hi / stepN) * stepN; if (hi === Math.max(...all)) hi += stepN;
    const x = i => o.type === 'bar' ? L + (i + 0.5) * (W - L - R) / n : L + i * (W - L - R) / Math.max(1, n - 1);
    const y = v => T + (hi - v) * (H - T - B) / (hi - lo);
    const fmt = v => (o.decimals != null ? v.toFixed(o.decimals) : Math.abs(v) < 10 && v % 1 ? v.toFixed(1) : Math.round(v).toLocaleString());
    const ticks = Math.round((hi - lo) / stepN), step = stepN;
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.label || 'Chart'}"><defs><linearGradient id="kfade${el.dataset.cid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--accent)" stop-opacity=".22"/><stop offset="1" stop-color="var(--accent)" stop-opacity="0"/></linearGradient></defs>`;
    for (let k = 0; k <= ticks; k++) { const v = lo + step * k; s += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text class="axis" x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${fmt(v)}</text>`; }
    if (o.type === 'bar') {
      const bw = Math.max(4, (W - L - R) / n * 0.62);
      vals.forEach((v, i) => { s += `<rect class="barrect" x="${x(i) - bw / 2}" y="${y(v)}" width="${bw}" height="${y(lo) - y(v)}" rx="3"/>`; });
    } else {
      const path = a => a.map((v, i) => `${i ? 'L' : 'M'}${x(i)},${y(v)}`).join(' ');
      s += `<path d="${path(vals)} L${x(n - 1)},${y(lo)} L${x(0)},${y(lo)} Z" fill="url(#kfade${el.dataset.cid})"/><path class="line" d="${path(vals)}"/>`;
      if (second) s += `<path class="line second" d="${path(second)}"/>`;
      s += `<circle class="end" cx="${x(n - 1)}" cy="${y(vals[n - 1])}" r="4.5"/>`;
    }
    if (o.limit != null) s += `<line class="limit" x1="${L}" x2="${W - R}" y1="${y(o.limit)}" y2="${y(o.limit)}"/><text class="limit-t" x="${L + 6}" y="${y(o.limit) - 6}">${o.limitLabel || 'Limit'}</text>`;
    const labels = o.labels || [], every = Math.max(1, Math.ceil(labels.length / (W < 480 ? 4 : 7)));
    labels.forEach((t, i) => { if (i % every === 0 || i === labels.length - 1) s += `<text class="axis" x="${x(i)}" y="${H - 6}" text-anchor="middle">${t}</text>`; });
    s += `<line class="cross" y1="${T}" y2="${H - B}"/><circle class="hdot" r="5"/><rect class="hit" x="${L}" y="${T}" width="${W - L - R}" height="${H - T - B}" fill="transparent"/></svg><div class="readout"><span></span><b></b></div>`;
    el.innerHTML = s;
    const hit = $('.hit', el), cross = $('.cross', el), dot = $('.hdot', el), ro = $('.readout', el);
    const at = e => { const r = el.getBoundingClientRect(), sx = e.clientX - r.left; return Math.max(0, Math.min(n - 1, o.type === 'bar' ? Math.floor((sx - L) / ((W - L - R) / n)) : Math.round((sx - L) / ((W - L - R) / Math.max(1, n - 1))))); };
    hit.addEventListener('pointermove', e => {
      const i = at(e);
      cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.style.opacity = 1;
      dot.setAttribute('cx', x(i)); dot.setAttribute('cy', y(vals[i])); dot.style.opacity = o.type === 'bar' ? 0 : 1;
      $('span', ro).textContent = labels[i] || ''; $('b', ro).textContent = fmt(vals[i]) + (o.unit ? ' ' + o.unit : '') + (second ? ` · ${fmt(second[i])}` : '');
      ro.style.left = Math.min(x(i) + 12, W - ro.offsetWidth - 4) + 'px'; ro.style.top = Math.max(0, y(vals[i]) - 58) + 'px'; ro.style.opacity = 1;
    });
    hit.addEventListener('pointerleave', () => { cross.style.opacity = 0; dot.style.opacity = 0; ro.style.opacity = 0; });
  }
  let cid = 0;
  function initCharts(scope) { $$('[data-chart]', scope).forEach(el => { if (!el.dataset.cid) el.dataset.cid = ++cid; drawChart(el); }); }
  initCharts(document);
  // Phone pane switcher: buttons with aria-selected are tabs, so give them the tab roles.
  $$('[data-pane-tabs]').forEach(n => { n.setAttribute('role', 'tablist'); $$('button', n).forEach(b => b.setAttribute('role', 'tab')); });
  let rt = 0; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => initCharts(document), 150); });

  // Copy buttons: data-copy="text"
  document.addEventListener('click', e => { const b = e.target.closest('[data-copy]'); if (!b) return; (navigator.clipboard ? navigator.clipboard.writeText(b.dataset.copy) : Promise.reject()).then(() => toast('Copied'), () => toast('Select the text and copy it')); });

  // ---------------------------------------------------------------- dropdowns: select.select becomes a button and a list
  // The native select stays in the page (hidden), so forms, values and change listeners keep working.
  const chev = '<svg viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>';
  const esc = t => t.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  function dropdown(sel) {
    if (sel.closest('.dd') || sel.multiple) return;
    const wrap = document.createElement('span'); wrap.className = 'dd';
    sel.parentNode.insertBefore(wrap, sel); wrap.appendChild(sel); sel.tabIndex = -1; sel.setAttribute('aria-hidden', 'true');
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = sel.className + ' dd-btn';
    btn.setAttribute('aria-haspopup', 'listbox'); btn.setAttribute('aria-expanded', 'false');
    const lab = sel.getAttribute('aria-label'); if (lab) btn.setAttribute('aria-label', lab);
    const name = lab || (sel.labels && sel.labels[0] ? sel.labels[0].textContent.trim() : '') || 'Options';
    if (sel.id) { const id = sel.id; sel.removeAttribute('id'); btn.id = id; }
    const list = document.createElement('ul'); list.className = 'dd-list'; list.setAttribute('role', 'listbox'); list.setAttribute('aria-label', name);
    wrap.append(btn, list);
    let act = -1;
    const opts = () => [...sel.options];
    const label = () => { const o = sel.options[sel.selectedIndex]; btn.innerHTML = `<span>${o ? esc(o.textContent) : ''}</span>${chev}`; };
    const paint = () => { list.innerHTML = opts().map((o, i) => `<li role="option" data-i="${i}" aria-selected="${i === sel.selectedIndex}"${o.disabled ? ' aria-disabled="true"' : ''}${i === act ? ' class="act"' : ''}>${esc(o.textContent)}</li>`).join(''); const a = $('.act', list); if (a) a.scrollIntoView({ block: 'nearest' }); };
    const isOpen = () => list.classList.contains('on');
    const show = () => { closeDropdowns(wrap); act = sel.selectedIndex; const r = btn.getBoundingClientRect(), below = innerHeight - r.bottom; list.classList.toggle('up', below < 300 && r.top > below); list.classList.add('on'); paint(); btn.setAttribute('aria-expanded', 'true'); };
    const hide = () => { list.classList.remove('on'); btn.setAttribute('aria-expanded', 'false'); };
    const pick = i => { const o = sel.options[i]; if (!o || o.disabled) return; if (i !== sel.selectedIndex) { sel.selectedIndex = i; sel.dispatchEvent(new Event('change', { bubbles: true })); } label(); hide(); btn.focus(); };
    const move = d => { const o = opts(); let i = act; do { i += d; } while (o[i] && o[i].disabled); if (o[i]) { act = i; paint(); } };
    btn.addEventListener('click', () => isOpen() ? hide() : show());
    list.addEventListener('mousedown', e => e.preventDefault());
    list.addEventListener('click', e => { const li = e.target.closest('li'); if (li) pick(+li.dataset.i); });
    list.addEventListener('mousemove', e => { const li = e.target.closest('li'); if (li && +li.dataset.i !== act) { act = +li.dataset.i; $$('li', list).forEach(x => x.classList.toggle('act', x === li)); } });
    btn.addEventListener('keydown', e => {
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); if (!isOpen()) show(); else move(e.key === 'ArrowDown' ? 1 : -1); }
      else if ((e.key === 'Enter' || e.key === ' ') && isOpen()) { e.preventDefault(); pick(act); }
      else if (e.key === 'Escape' && isOpen()) { e.stopPropagation(); hide(); }
      else if (e.key === 'Tab') hide();
      else if (e.key.length === 1 && /\S/.test(e.key)) { const i = opts().findIndex(o => !o.disabled && o.textContent.trim().toLowerCase().startsWith(e.key.toLowerCase())); if (i >= 0) { if (isOpen()) { act = i; paint(); } else pick(i); } }
    });
    btn.addEventListener('blur', () => setTimeout(() => { if (!wrap.contains(document.activeElement)) hide(); }, 0));
    sel.addEventListener('change', label);
    wrap.kitSync = label; label();
  }
  const closeDropdowns = except => $$('.dd').forEach(w => { if (w !== except) { const l = $('.dd-list', w), b = $('.dd-btn', w); if (l) l.classList.remove('on'); if (b) b.setAttribute('aria-expanded', 'false'); } });
  document.addEventListener('click', e => { if (!e.target.closest('.dd')) closeDropdowns(); });
  const initDropdowns = scope => $$('select.select', scope).forEach(dropdown);
  initDropdowns(document);
  // A select added later (a drawer, app code) becomes a dropdown too.
  new MutationObserver(ms => ms.forEach(m => m.addedNodes.forEach(n => { if (n.nodeType !== 1) return; if (n.matches('select.select')) dropdown(n); else initDropdowns(n); }))).observe(document.body, { childList: true, subtree: true });

  window.Kit = { toast, open, close, openCmd, syncSelect: sel => { const w = sel.closest('.dd'); if (w && w.kitSync) w.kitSync(); } };
})();
