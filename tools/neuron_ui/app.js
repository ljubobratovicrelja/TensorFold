/* Neuron Activation Explorer — vanilla JS, no build step.
 *
 * Reads a normalized capture: an array of runs, each an array of records:
 *   {position, token_id, phase, text, layers:[{layer, picks[], weights[],
 *    act_norm[], shared_share, router_entropy}, ... up to 40 layers]}
 *
 * Extension point: NeuronUI.registerView(id, {label, render(host, ctx)})
 * adds a left-pane view; NeuronUI.registerGrouper(id, {label, key(text)})
 * adds a way to bucket tokens for the frequency + mean view.
 */
'use strict';

(function () {
  const PHASES = ['PRE_THINK', 'THINK', 'POST_THINK'];
  const PHASE_COLOR = { PRE_THINK: '#7c9cff', THINK: '#f2a65a', POST_THINK: '#4fd1b0' };
  const PHASE_SHORT = { PRE_THINK: 'pre-think', THINK: 'think', POST_THINK: 'post-think' };
  const SVGNS = 'http://www.w3.org/2000/svg';

  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
  const num = (v) => (typeof v === 'number' && isFinite(v) ? v : 0);
  const fmt = (v, d) => (v == null || !isFinite(v) ? '–' : Number(v).toFixed(d == null ? 3 : d));
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

  function visibleText(t) {
    // whitespace made legible, everything else untouched
    return String(t).replace(/\t/g, '⇥').replace(/\n/g, '⏎').replace(/ /g, '␣');
  }
  function labelOf(t) {
    const s = String(t);
    if (s.trim() === '') return s.replace(/\n/g, '⏎').replace(/\t/g, '⇥').replace(/ /g, '␣');
    return s.trim().replace(/\s+/g, ' ');
  }

  /* ------------------------------------------------------------------ */
  /* registry                                                            */
  /* ------------------------------------------------------------------ */

  const App = {
    version: '1.0.0',
    dataset: null,
    runs: [],
    layerCount: 0,
    state: initialState(),
    views: new Map(),
    groupers: new Map(),
    scales: { weight: 1, act: 1, entropy: 2.08, share: 0.45 },
    groupCache: null,
    lastPosByRun: Object.create(null),
    _listeners: [],

    /** Register a left-pane visualization. def: {label, render(host, ctx)} */
    registerView(id, def) {
      if (!id || typeof def.render !== 'function') throw new Error('registerView needs {render}');
      this.views.set(id, { id, label: def.label || id, render: def.render });
      renderViewTabs();
      return this;
    },
    /** Register a token-bucketing strategy. def: {label, key(text)} */
    registerGrouper(id, def) {
      if (!id || typeof def.key !== 'function') throw new Error('registerGrouper needs {key}');
      this.groupers.set(id, { id, label: def.label || id, key: def.key });
      if (this.dataset) { syncGrouperSelect(); invalidateGroups(); }
      return this;
    },
    /** Merge a patch into state and re-render. */
    setState(patch) {
      Object.assign(this.state, patch);
      this.renderAll();
      return this;
    },
    onChange(fn) { this._listeners.push(fn); },
    getSelection,
    selectToken,
    selectGroup,
    groupsForRun,
    selfTest: runSelfTest,
  };
  window.NeuronUI = App;

  function initialState() {
    return {
      schemaVersion: 1,
      runIndex: 0,
      view: 'fingerprint',
      mode: 'token',            // 'token' | 'group'
      selectedPos: null,        // position of the anchor token
      groupKey: null,           // key in the active grouper's bucket map
      colorBy: 'weight',        // 'weight' | 'act' | 'expert'
      showStd: true,
      phaseVisible: { PRE_THINK: true, THINK: true, POST_THINK: true },
      tokenDisplay: 'chips',    // 'chips' | 'prose'
      wordsHideWhitespace: true,
      wordsQuery: '',
      rightTab: 'text',         // 'text' | 'words'
      grouper: 'trim',
      profLayer: null,          // 'profile' view: layer index, null = aggregate all
      profArm: 'compare',       // 'compare' (logic vs knowledge) | 'run' (current run)
      profSort: 'usage',        // 'usage' | 'sep' (how profile view's expert list is ordered)
      profNormShared: true,     // scale the shared expert so it doesn't dominate the histogram
    };
  }

  /* ------------------------------------------------------------------ */
  /* color ramps                                                         */
  /* ------------------------------------------------------------------ */

  const MAGMA = [[0,0,4],[20,14,54],[62,15,95],[103,25,124],[147,38,131],[190,60,121],[229,92,104],[248,132,97],[251,175,120],[252,215,155],[252,253,191]];
  const SEQUOIA = [[8,16,28],[12,38,62],[17,68,102],[22,104,140],[36,146,160],[80,184,160],[150,214,143],[214,236,160],[250,250,200]];

  function ramp(stops, t) {
    t = clamp(t, 0, 1) * (stops.length - 1);
    const i = Math.min(stops.length - 2, Math.floor(t));
    const f = t - i, a = stops[i], b = stops[i + 1];
    return 'rgb(' + Math.round(a[0] + (b[0] - a[0]) * f) + ',' +
      Math.round(a[1] + (b[1] - a[1]) * f) + ',' +
      Math.round(a[2] + (b[2] - a[2]) * f) + ')';
  }
  // qwen3.6-35B-A3B layout: 40 layers = 10 x (3 Gated DeltaNet + 1 gated attention).
  // In each group of 4 the layer with index % 4 == 3 is the gated-attention (MHA)
  // block; the other three are Gated DeltaNet ("linear_attn" in the checkpoint).
  function layerName(i) {
    const group = Math.floor(i / 4), kind = i % 4 === 3 ? 'attn' : 'gdn';
    return 'L' + i + ' ' + kind + '·' + group;
  }
  function layerShort(i) {
    return i % 4 === 3 ? 'attn' : 'gdn';
  }

  const weightColor = (w) => ramp(MAGMA, Math.sqrt(clamp(w / (App.scales.weight || 1), 0, 1)));
  const actColor = (a) => ramp(SEQUOIA, Math.sqrt(clamp(a / (App.scales.act || 1), 0, 1)));
  function expertColor(id) {
    const h = (num(id) * 137.508) % 360;
    return 'hsl(' + h.toFixed(1) + ',58%,54%)';
  }
  function colorFor(kind, v) {
    if (kind === 'expert') return expertColor(v);
    if (kind === 'act') return actColor(v);
    return weightColor(v);
  }

  /* ------------------------------------------------------------------ */
  /* loading                                                             */
  /* ------------------------------------------------------------------ */

  function normalizeRecord(raw) {
    const layers = new Array(App.layerCount).fill(null);
    const src = Array.isArray(raw.layers) ? raw.layers : [];
    for (let i = 0; i < src.length; i++) {
      const l = src[i];
      if (!l) continue;
      const li = Number.isInteger(l.layer) ? l.layer : i;
      if (li < 0 || li >= App.layerCount) continue;
      layers[li] = {
        layer: li,
        picks: Array.isArray(l.picks) ? l.picks : [],
        weights: Array.isArray(l.weights) ? l.weights.map(num) : [],
        act_norm: Array.isArray(l.act_norm) ? l.act_norm.map(num) : [],
        shared_share: num(l.shared_share),
        router_entropy: num(l.router_entropy),
      };
    }
    return {
      position: Number.isFinite(raw.position) ? raw.position : 0,
      token_id: raw.token_id,
      phase: typeof raw.phase === 'string' ? raw.phase : 'PRE_THINK',
      text: typeof raw.text === 'string' ? raw.text : '',
      layers,
    };
  }

  function ingest(raw) {
    const src = Array.isArray(raw) ? raw : raw && Array.isArray(raw.runs) ? raw.runs : null;
    if (!src || !src.length) throw new Error('Expected a non-empty array of runs (or {runs:[...]}).');
    const arms = Array.isArray(raw && raw.arms) ? raw.arms : null;
    const prompts = Array.isArray(raw && raw.prompts) ? raw.prompts : null;

    // First pass decides the global layer count so every run shares one axis.
    let layerCount = 0;
    let maxLayers = 0;
    for (const run of src) {
      if (!Array.isArray(run)) throw new Error('Each run must be an array of token records.');
      for (const rec of run) {
        const ls = rec && rec.layers;
        if (!Array.isArray(ls)) continue;
        maxLayers = Math.max(maxLayers, ls.length);
        for (const l of ls) if (l && Number.isInteger(l.layer)) layerCount = Math.max(layerCount, l.layer + 1);
      }
    }
    App.layerCount = Math.max(layerCount, maxLayers, 1);
    App.dataset = src;

    const runs = [];
    src.forEach((run, ri) => {
      if (!Array.isArray(run) || !run.length) throw new Error('Run ' + (ri + 1) + ' is empty.');
      const records = run.filter((r) => r && Array.isArray(r.layers))
        .map(normalizeRecord)
        .sort((a, b) => a.position - b.position);
      if (!records.length) throw new Error('Run ' + (ri + 1) + ' has no records with layers.');
      const byPos = new Map(records.map((r) => [r.position, r]));
      const text = records.map((r) => r.text).join('');
      runs.push({ index: ri, records, byPos, text, label: shortLabel(text),
        arm: arms ? arms[ri] : null, prompt: prompts ? prompts[ri] : null });
    });
    App.runs = runs;

    // Global scales (stable across runs / selections).
    let wMax = 0, aMax = 0, eMax = 0, sMax = 0;
    for (const run of runs) for (const r of run.records) for (const l of r.layers) {
      if (!l) continue;
      eMax = Math.max(eMax, l.router_entropy);
      sMax = Math.max(sMax, l.shared_share);
      for (const w of l.weights) wMax = Math.max(wMax, w);
      for (const a of l.act_norm) aMax = Math.max(aMax, a);
    }
    App.scales = {
      weight: Math.max(wMax, 0.01),
      act: Math.max(aMax, 0.01),
      entropy: niceMax(eMax || 1),
      share: niceMax(sMax || 0.1),
    };

    App.groupCache = null;
    App.lastPosByRun = Object.create(null);
    App.state = Object.assign(initialState(), { grouper: App.state.grouper, view: App.views.has(App.state.view) ? App.state.view : 'fingerprint' });
    if (!App.runs.length) throw new Error('No runs found in dataset.');
    if (!App.groupers.has(App.state.grouper)) App.state.grouper = Array.from(App.groupers.keys())[0];
    restoreHash();
    const run = currentRun();
    if (!run.byPos.has(App.state.selectedPos)) App.state.selectedPos = run.records[0].position;
    if (App.state.mode === 'group') {
      ensureGroups();
      const g = App.groupCache.byKey.get(App.state.groupKey);
      if (!g) { App.state.mode = 'token'; App.state.groupKey = null; }
      else App.state.selectedPos = g.positions[0];
    }
  }

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    const n = v / p;
    const m = n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10;
    return m * p;
  }

  function shortLabel(text) {
    const t = text.replace(/\s+/g, ' ').trim();
    if (!t) return '(empty)';
    return t.length > 64 ? t.slice(0, 64) + '…' : t;
  }

  function xhrText(url) {
    // fetch() refuses file:// outright; XHR is the only same-folder read there
    // (allowed by Firefox and by Chrome with --allow-file-access-from-files).
    return new Promise((resolve, reject) => {
      const x = new XMLHttpRequest();
      x.open('GET', url, true);
      x.responseType = 'text';
      x.onload = () => {
        if (x.status === 0 && x.responseText) return resolve(x.responseText); // file:// quirk
        if (x.status >= 200 && x.status < 300) return resolve(x.responseText);
        reject(new Error('HTTP ' + x.status));
      };
      x.onerror = () => reject(new Error('XHR failed'));
      x.ontimeout = () => reject(new Error('XHR timeout'));
      try { x.send(); } catch (e) { reject(e); }
    });
  }

  async function loadDataset() {
    const params = new URLSearchParams(location.search);
    const candidates = [];
    if (params.get('data')) candidates.push(params.get('data'));
    candidates.push('dataset.json', '../dataset.json');
    const errors = [];
    for (const url of candidates) {
      let text = null;
      try {
        const res = await fetch(url, { cache: 'no-store' });
        if (res.ok) text = await res.text();
        else errors.push(url + ' → HTTP ' + res.status);
      } catch (e) {
        try { text = await xhrText(url); }
        catch (e2) { errors.push(url + ' → ' + (e2 && e2.message ? e2.message : 'unreachable')); }
      }
      if (text == null) continue;
      try { return JSON.parse(text); }
      catch (e) { errors.push(url + ' → invalid JSON'); }
    }
    const err = new Error('Could not fetch dataset.json next to index.html.');
    err.attempts = errors;
    throw err;
  }

  function showError(err) {
    const screen = $('#errorScreen');
    screen.hidden = false;
    $('#errorMsg').textContent = (err && err.message) || 'Unknown error.';
    const hints = $('#errorHints');
    hints.innerHTML = '';
    const lines = [
      'Serve the tool over http (file:// blocks fetch): <code>python3 tools/neuron_ui/serve.py</code>',
      'Or drop <code>dataset.json</code> beside <code>index.html</code>.',
      'Or use <code>index.html?data=&lt;url&gt;</code> and click Load dataset… as a fallback.',
    ];
    if (err && err.attempts && err.attempts.length) lines.push('Tried: <code>' + esc(err.attempts.join(' · ')) + '</code>');
    for (const l of lines) {
      const li = document.createElement('li');
      li.innerHTML = l;
      hints.appendChild(li);
    }
  }

  function hideError() { $('#errorScreen').hidden = true; }

  /* ------------------------------------------------------------------ */
  /* selection + grouping                                                */
  /* ------------------------------------------------------------------ */

  function currentRun() { return App.runs[App.state.runIndex]; }

  function invalidateGroups() {
    App.groupCache = null;
    if (App.state.mode === 'group') { App.state.mode = 'token'; App.state.groupKey = null; }
    if (App.dataset) { ensureGroups(); renderAll(); }
  }

  function grouper() {
    return App.groupers.get(App.state.grouper) || App.groupers.get('trim') || { key: (t) => t, id: 'exact' };
  }

  function ensureGroups() {
    const run = currentRun();
    const g = grouper();
    if (App.groupCache && App.groupCache.runIndex === run.index && App.groupCache.grouper === g.id) return App.groupCache;
    const byKey = new Map();
    for (const rec of run.records) {
      const key = g.key(rec.text);
      let bucket = byKey.get(key);
      if (!bucket) {
        bucket = { key, label: labelOf(rec.text), count: 0, positions: [], records: [], firstText: rec.text };
        byKey.set(key, bucket);
      }
      bucket.count++;
      bucket.positions.push(rec.position);
      bucket.records.push(rec);
    }
    const groups = Array.from(byKey.values()).sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
    App.groupCache = { runIndex: run.index, grouper: g.id, byKey, groups };
    return App.groupCache;
  }

  function groupsForRun() { return ensureGroups().groups; }

  function selectToken(pos) {
    const run = currentRun();
    if (!run.byPos.has(pos)) return;
    App.state.mode = 'token';
    App.state.groupKey = null;
    App.state.selectedPos = pos;
    App.lastPosByRun[App.state.runIndex] = pos;
    App.renderAll();
  }

  function selectGroup(key) {
    const cache = ensureGroups();
    const g = cache.byKey.get(key);
    if (!g) return;
    App.state.mode = 'group';
    App.state.groupKey = key;
    App.state.selectedPos = g.positions[0];
    App.lastPosByRun[App.state.runIndex] = g.positions[0];
    App.renderAll();
  }

  function getSelection() {
    if (!App.runs.length) return null;
    const run = currentRun();
    if (App.state.mode === 'group' && App.state.groupKey != null) {
      const cache = ensureGroups();
      const g = cache.byKey.get(App.state.groupKey);
      if (g) {
        return { kind: 'group', records: g.records, anchor: g.records[0], label: g.label,
          count: g.count, positions: g.positions, key: g.key };
      }
    }
    const rec = run.byPos.get(App.state.selectedPos) || run.records[0];
    return { kind: 'token', records: [rec], anchor: rec, label: visibleText(rec.text), count: 1, positions: [rec.position] };
  }

  /* ------------------------------------------------------------------ */
  /* aggregation (mean ± std over a set of records)                      */
  /* ------------------------------------------------------------------ */

  function modeOf(values) {
    const m = new Map();
    let best = null, bestN = 0;
    for (const v of values) {
      const n = (m.get(v) || 0) + 1;
      m.set(v, n);
      if (n > bestN) { bestN = n; best = v; }
    }
    return best;
  }

  function layerStats(records) {
    const n = records.length;
    const mean = (a) => { if (!a.length) return 0; let s = 0; for (const v of a) s += v; return s / a.length; };
    const sd = (a, m) => { if (a.length < 2) return 0; let s = 0; for (const v of a) s += (v - m) * (v - m); return Math.sqrt(s / a.length); };
    const out = [];
    for (let li = 0; li < App.layerCount; li++) {
      const ls = [];
      for (const r of records) { const l = r.layers[li]; if (l) ls.push(l); }
      if (!ls.length) { out.push(null); continue; }
      const ent = ls.map((l) => l.router_entropy);
      const sh = ls.map((l) => l.shared_share);
      const k = Math.max.apply(null, ls.map((l) => l.weights.length));
      const weights = [], act = [];
      for (let j = 0; j < k; j++) {
        const wv = ls.map((l) => num(l.weights[j]));
        const av = ls.map((l) => num(l.act_norm[j]));
        const wm = mean(wv), am = mean(av);
        weights.push({ m: wm, s: sd(wv, wm), expert: modeOf(ls.map((l) => l.picks[j])) });
        act.push({ m: am, s: sd(av, am) });
      }
      const em = mean(ent), sm = mean(sh);
      out.push({ layer: ls[0].layer, entropy: { m: em, s: sd(ent, em) }, share: { m: sm, s: sd(sh, sm) }, weights, act });
    }
    return { n, layers: out };
  }

  /* ------------------------------------------------------------------ */
  /* fingerprint view                                                    */
  /* ------------------------------------------------------------------ */

  function svgEl(name, attrs) {
    const e = document.createElementNS(SVGNS, name);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }

  function renderFingerprint(host, ctx) {
    const stats = ctx.stats;
    const sel = ctx.selection;
    const isGroup = sel.kind === 'group' && sel.count > 1;
    const nL = App.layerCount;
    const W = Math.max(440, host.clientWidth || 640);
    const availH = Math.max(340, host.clientHeight || 620);

    const padL = 40, padR = 12, padT = 40, padB = 62, gutter = 16;
    const entW = clamp(W * 0.15, 64, 170);
    const shareW = clamp(W * 0.10, 46, 120);
    const weightW = Math.max(150, W - padL - padR - entW - shareW - gutter * 2);
    const cellW = weightW / 9;
    const rowH = clamp((availH - padT - padB) / nL, 7.5, 20);
    const H = Math.ceil(padT + rowH * nL + padB);
    const y0 = padT;
    const xEnt = padL;
    const xShare = xEnt + entW + gutter;
    const xW = xShare + shareW + gutter;

    const svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img',
      'aria-label': 'Per-layer router fingerprint' });
    svg.style.width = '100%';

    const defs = svgEl('defs');
    svg.appendChild(defs);

    const gEnt = svgEl('g');
    const gShare = svgEl('g');
    const gW = svgEl('g');
    svg.appendChild(gEnt); svg.appendChild(gShare); svg.appendChild(gW);

    // column headers
    const heads = [
      { x: xEnt, text: 'router entropy (nats)', max: App.scales.entropy },
      { x: xShare, text: 'shared share', max: App.scales.share },
      { x: xW, text: 'expert slots — weight-ranked 1–8, then shared' },
    ];
    for (const h of heads) {
      const t = svgEl('text', { x: h.x, y: 16, class: 'axistxt hd' });
      t.textContent = h.text;
      svg.appendChild(t);
      const r = svgEl('text', { x: h.x, y: 30, class: 'axistxt' });
      r.textContent = h.max != null ? '0 – ' + h.max.toFixed(h.max < 1 ? 2 : 1) : 'colour encodes the selected channel';
      svg.appendChild(r);
    }

    const rowEnd = y0 + rowH * nL;
    // grid: vertical guides + baseline
    for (const x of [xEnt, xShare, xW]) {
      svg.appendChild(svgEl('line', { x1: x, x2: x, y1: y0, y2: rowEnd, class: 'gridline' }));
    }
    for (const frac of [0.5, 1]) {
      svg.appendChild(svgEl('line', { x1: xEnt, x2: xEnt + entW * frac, y1: y0, y2: rowEnd, class: 'gridline', opacity: 0.55 }));
      svg.appendChild(svgEl('line', { x1: xShare, x2: xShare + shareW * frac, y1: y0, y2: rowEnd, class: 'gridline', opacity: 0.55 }));
    }
    svg.appendChild(svgEl('line', { x1: padL - 4, x2: W - padR, y1: rowEnd, y2: rowEnd, class: 'gridline' }));

    // bottom ticks for entropy / share
    for (const [x, w, max, d] of [[xEnt, entW, App.scales.entropy, 2], [xShare, shareW, App.scales.share, 2]]) {
      [0, 0.5, 1].forEach((f) => {
        const t = svgEl('text', { x: x + w * f, y: rowEnd + 13, class: 'axistxt', 'text-anchor': f === 0 ? 'start' : f === 1 ? 'end' : 'middle' });
        t.textContent = (max * f).toFixed(d);
        svg.appendChild(t);
      });
    }

    const colorBy = App.state.colorBy;
    const labelStep = rowH >= 13 ? 1 : rowH >= 9 ? 2 : 5;

    for (let i = 0; i < nL; i++) {
      const L = stats.layers[i];
      const y = y0 + i * rowH;
      const g = svgEl('g', { class: 'lrow', 'data-layer': i });
      g.appendChild(svgEl('rect', { x: 0, y: y, width: W, height: rowH, class: 'rowbg' }));

      if (i % labelStep === 0 || i === nL - 1) {
        const lbl = svgEl('text', { x: padL - 8, y: y + rowH / 2 + 3.4, class: 'lbl' + (layerShort(i) === 'attn' ? ' attn' : ''), 'text-anchor': 'end' });
        lbl.textContent = 'L' + i + (layerShort(i) === 'attn' ? '★' : '');
        g.appendChild(lbl);
      }
      if (!L) { svg.appendChild(g); continue; }

      const bh = Math.max(1.4, rowH - 2.2);

      // entropy bar
      const ew = clamp(L.entropy.m / App.scales.entropy, 0, 1) * entW;
      g.appendChild(svgEl('rect', { x: xEnt, y: y + (rowH - bh) / 2, width: Math.max(0.6, ew), height: bh,
        fill: '#3c7c95', opacity: 0.92,
        'data-tip': 'L' + i + ' · entropy ' + fmt(L.entropy.m, 4) + (isGroup ? ' ± ' + fmt(L.entropy.s, 4) : '') }));
      if (isGroup && App.state.showStd) {
        const x1 = xEnt + clamp((L.entropy.m - L.entropy.s) / App.scales.entropy, 0, 1) * entW;
        const x2 = xEnt + clamp((L.entropy.m + L.entropy.s) / App.scales.entropy, 0, 1) * entW;
        const my = y + rowH / 2;
        g.appendChild(svgEl('line', { x1: x1, x2: x2, y1: my, y2: my, stroke: '#ffd9a8', 'stroke-width': 1.4, opacity: 0.95 }));
        g.appendChild(svgEl('line', { x1: x2, x2: x2, y1: my - 3, y2: my + 3, stroke: '#ffd9a8', 'stroke-width': 1.4, opacity: 0.95 }));
        g.appendChild(svgEl('line', { x1: x1, x2: x1, y1: my - 3, y2: my + 3, stroke: '#ffd9a8', 'stroke-width': 1.4, opacity: 0.95 }));
      }

      // shared-share bar
      const sw = clamp(L.share.m / App.scales.share, 0, 1) * shareW;
      g.appendChild(svgEl('rect', { x: xShare, y: y + (rowH - bh) / 2, width: Math.max(0.6, sw), height: bh,
        fill: '#96587c', opacity: 0.92,
        'data-tip': 'L' + i + ' · shared_share ' + fmt(L.share.m, 4) + (isGroup ? ' ± ' + fmt(L.share.s, 4) : '') }));
      if (isGroup && App.state.showStd) {
        const x1 = xShare + clamp((L.share.m - L.share.s) / App.scales.share, 0, 1) * shareW;
        const x2 = xShare + clamp((L.share.m + L.share.s) / App.scales.share, 0, 1) * shareW;
        const my = y + rowH / 2;
        g.appendChild(svgEl('line', { x1: x1, x2: x2, y1: my, y2: my, stroke: '#ffd9a8', 'stroke-width': 1.4, opacity: 0.95 }));
        g.appendChild(svgEl('line', { x1: x2, x2: x2, y1: my - 3, y2: my + 3, stroke: '#ffd9a8', 'stroke-width': 1.4, opacity: 0.95 }));
      }

      // weight cells
      const wm = Math.min(9, L.weights.length);
      for (let j = 0; j < wm; j++) {
        const cw = L.weights[j];
        const cx = xW + j * cellW;
        const value = colorBy === 'expert' ? cw.expert : colorBy === 'act' ? (L.act[j] ? L.act[j].m : 0) : cw.m;
        const fill = colorFor(colorBy, value);
        const tip = 'L' + i + ' · slot ' + (j + 1) + (j === 8 ? ' (shared)' : '') +
          (cw.expert != null ? ' · expert ' + cw.expert : '') +
          '\nweight ' + fmt(cw.m, 4) + (isGroup ? ' ± ' + fmt(cw.s, 4) : '') +
          (L.act[j] ? '\nact ' + fmt(L.act[j].m, 3) + (isGroup ? ' ± ' + fmt(L.act[j].s, 3) : '') : '');
        const rect = svgEl('rect', {
          x: cx, y: y + 1, width: Math.max(1, cellW - 1.4), height: Math.max(1.4, rowH - 2),
          fill, class: 'cell', 'data-tip': tip,
        });
        g.appendChild(rect);
        if (isGroup && App.state.showStd && colorBy === 'weight') {
          const scale = App.scales.weight;
          const a = cx + clamp((cw.m - cw.s) / scale, 0, 1) * cellW;
          const b = cx + clamp((cw.m + cw.s) / scale, 0, 1) * cellW;
          if (b - a > 0.8) {
            g.appendChild(svgEl('line', { x1: a, x2: b, y1: y + rowH / 2, y2: y + rowH / 2,
              stroke: '#fff', 'stroke-width': 1.6, opacity: 0.8 }));
          }
        }
      }
      svg.appendChild(g);
    }

    // legend
    const ly = H - 26;
    const grad = svgEl('linearGradient', { id: 'legendGrad', x1: '0', x2: '1', y1: '0', y2: '0' });
    const stops = colorBy === 'expert' ? 10 : 12;
    for (let i = 0; i <= stops; i++) {
      const t = i / stops;
      const c = colorBy === 'expert' ? expertColor(t * 300) : colorBy === 'act' ? actColor(t * App.scales.act) : weightColor(t * App.scales.weight);
      grad.appendChild(svgEl('stop', { offset: String(t), 'stop-color': c }));
    }
    defs.appendChild(grad);
    const lx = padL, lw = Math.min(240, W * 0.4);
    svg.appendChild(svgEl('rect', { x: lx, y: ly, width: lw, height: 9, fill: 'url(#legendGrad)', stroke: '#222c3d' }));
    const lgLabels = colorBy === 'expert' ? ['0', 'expert id', '~300'] : ['0', (colorBy === 'act' ? App.scales.act : App.scales.weight).toFixed(2), ''];
    lgLabels.forEach((txt, i) => {
      if (!txt) return;
      const t = svgEl('text', { x: lx + lw * (i / (lgLabels.length - 1)), y: ly + 21, class: 'axistxt',
        'text-anchor': i === 0 ? 'start' : i === lgLabels.length - 1 ? 'end' : 'middle' });
      t.textContent = txt;
      svg.appendChild(t);
    });
    const note = svgEl('text', { x: W - padR, y: ly + 8, class: 'axistxt', 'text-anchor': 'end' });
    note.textContent = colorBy === 'expert' ? 'hue = expert id (arbitrary)' : 'colour = ' + (colorBy === 'act' ? 'mean activation norm' : 'router weight');
    svg.appendChild(note);

    host.innerHTML = '';
    host.appendChild(svg);
    attachTooltips(svg);
  }

  let tipEl = null;
  function attachTooltips(root) {
    if (!tipEl) tipEl = $('#tooltip');
    root.addEventListener('mousemove', (e) => {
      const t = e.target.closest ? e.target.closest('[data-tip]') : null;
      if (!t) { tipEl.hidden = true; return; }
      tipEl.hidden = false;
      tipEl.textContent = t.getAttribute('data-tip') || '';
      const pad = 14;
      const w = tipEl.offsetWidth, h = tipEl.offsetHeight;
      let x = e.clientX + pad, y = e.clientY + pad;
      if (x + w > window.innerWidth - 8) x = e.clientX - w - pad;
      if (y + h > window.innerHeight - 8) y = e.clientY - h - pad;
      tipEl.style.left = x + 'px';
      tipEl.style.top = y + 'px';
    });
    root.addEventListener('mouseleave', () => { if (tipEl) tipEl.hidden = true; });
  }

  App.registerView('fingerprint', {
    label: 'Fingerprint',
    render(host, ctx) { renderFingerprint(host, ctx); },
  });

  /* ------------------------------------------------------------------ */
  /* response profile view — whole-response expert usage, arm compare    */
  /* ------------------------------------------------------------------ */

  const N_EXPERTS = 257; // 256 routed + shared expert (id 256)

  function profLayersSel() {
    // returns [] for "all layers" or [li] for a single selected layer
    return App.state.profLayer == null || !Number.isInteger(App.state.profLayer)
      ? null : [App.state.profLayer];
  }

  function expertUsageFor(run, layerSel) {
    // per-expert aggregated router weight mass + pick counts across a run
    const acc = new Map(); let n = 0;
    const layers = layerSel || null; // null = all
    for (const rec of run.records) {
      let ls;
      if (layers) {
        const l = rec.layers[layers[0]];
        ls = l ? [l] : [];
      } else {
        ls = rec.layers.filter(Boolean);
      }
      for (const l of ls) {
        const np = Math.min(l.picks.length, l.weights.length);
        for (let j = 0; j < np; j++) {
          const e = l.picks[j];
          let b = acc.get(e);
          if (!b) { b = { mass: 0, picks: 0 }; acc.set(e, b); }
          b.mass += l.weights[j];
          b.picks++;
        }
      }
      if (ls.length) n++;
    }
    return { acc, n };
  }

  // The shared expert (id 256) is picked on every token, while each routed expert
  // is only active on the subset of tokens its id won. Left un-scaled its mass
  // (~0.14 * n_tokens) dwarfs a typical routed expert (~0.1 * ~3% of tokens),
  // so with profNormShared the shared bar is scaled to the pick frequency of a
  // typical routed expert: (8 routed picks/token) / (256 routed experts).
  const SHARED_SCALE = 8 / 256;

  function profToVector(usage) {
    // per-expert mean mass per token; fills expert 0..256
    const v = new Array(N_EXPERTS).fill(0);
    const n = usage.n || 1;
    for (const [e, b] of usage.acc) if (e >= 0 && e < N_EXPERTS) v[e] = b.mass / n;
    if (App.state.profNormShared) v[256] *= SHARED_SCALE;
    return v;
  }

  function profArmStats(armLabel, layerSel) {
    // mean ± std of the per-expert per-token mass across the arm's runs
    const runIdx = App.runs.map((r, i) => (r.arm === armLabel ? i : -1)).filter((i) => i >= 0);
    if (!runIdx.length) return null;
    const vecs = runIdx.map((i) => profToVector(expertUsageFor(App.runs[i], layerSel)));
    const out = [];
    for (let e = 0; e < N_EXPERTS; e++) {
      let s = 0;
      for (const v of vecs) s += v[e];
      const m = s / vecs.length;
      let sd = 0;
      for (const v of vecs) sd += (v[e] - m) * (v[e] - m);
      sd = Math.sqrt(sd / vecs.length);
      out.push({ expert: e, m, s: sd });
    }
    return out;
  }

  function profSeparation() {
    // per-layer distance between the two arms' mean usage vectors; needs 2 arms
    const arms = Array.from(new Set(App.runs.map((r) => r.arm).filter(Boolean)));
    if (arms.length < 2) return null;
    const [a, b] = arms;
    return App.layerCount > 0 ? Array.from({ length: App.layerCount }, (_, li) => {
      const aStats = profArmStats(a, [li]);
      const bStats = profArmStats(b, [li]);
      if (!aStats || !bStats) return { layer: li, gap: 0 };
      const va = aStats.map((x) => x.m);
      const vb = bStats.map((x) => x.m);
      return { layer: li, gap: cosine(va, vb) };
    }) : [];
  }

  function cosine(va, vb) {
    let dp = 0, sa = 0, sb = 0;
    for (let i = 0; i < va.length; i++) { dp += va[i] * vb[i]; sa += va[i] * va[i]; sb += vb[i] * vb[i]; }
    return sa && sb ? dp / Math.sqrt(sa * sb) : 0;
  }

  function renderProfile(host, ctx) {
    const run = ctx.run;
    const layerSel = profLayersSel();
    const mode = App.state.profArm;
    const arms = Array.from(new Set(App.runs.map((r) => r.arm).filter(Boolean)));
    const compare = mode === 'compare' && arms.length >= 2;

    // controls bar (rebuilt each render, state lives in App.state)
    const bar = document.createElement('div');
    bar.className = 'profbar';
    const lsel = document.createElement('select');
    lsel.className = 'proflayer';
    const oAll = document.createElement('option');
    oAll.value = 'all'; oAll.textContent = 'all layers';
    lsel.appendChild(oAll);
    for (let li = 0; li < App.layerCount; li++) {
      const o = document.createElement('option');
      o.value = String(li); o.textContent = layerName(li);
      lsel.appendChild(o);
    }
    lsel.value = layerSel ? String(layerSel[0]) : 'all';
    lsel.addEventListener('change', () => {
      App.state.profLayer = lsel.value === 'all' ? null : parseInt(lsel.value, 10);
      App.renderAll();
    });
    const msel = document.createElement('select');
    msel.className = 'profmode';
    if (arms.length >= 2) {
      const oPref = document.createElement('option');
      oPref.value = 'compare'; oPref.textContent = 'compare arms: ' + arms.join(' vs ');
      msel.appendChild(oPref);
    }
    const oRun = document.createElement('option');
    oRun.value = 'run'; oRun.textContent = 'current run';
    msel.appendChild(oRun);
    msel.value = compare ? 'compare' : 'run';
    msel.addEventListener('change', () => {
      App.state.profArm = msel.value;
      App.renderAll();
    });
    const ssel = document.createElement('select');
    ssel.className = 'profsort';
    const s1 = document.createElement('option');
    s1.value = 'usage'; s1.textContent = 'sort: expert usage';
    ssel.appendChild(s1);
    const s2 = document.createElement('option');
    s2.value = 'sep'; s2.textContent = 'sort: arm separation';
    ssel.appendChild(s2);
    ssel.value = App.state.profSort;
    ssel.addEventListener('change', () => { App.state.profSort = ssel.value; App.renderAll(); });
    const nsLab = document.createElement('label');
    nsLab.className = 'chk' + (App.state.profNormShared ? '' : ' off');
    const ns = document.createElement('input');
    ns.type = 'checkbox';
    ns.checked = App.state.profNormShared;
    ns.addEventListener('change', () => { App.state.profNormShared = ns.checked; App.renderAll(); });
    nsLab.append(ns, document.createTextNode(' norm shared'));
    const p = document.createElement('span');
    p.className = 'proftxt';
    p.textContent = run.arm ? (run.arm + ' · ' + (run.prompt || '')) : 'run ' + (run.index + 1);
    bar.append(p, lsel, msel, ssel, nsLab);
    host.innerHTML = '';
    host.appendChild(bar);

    const W = Math.max(440, host.clientWidth || 640);
    const H = Math.max(400, host.clientHeight || 620);
    const padL = 46, padR = 14, padT = 34, padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const svg = svgEl('svg', { width: W, height: H, viewBox: '0 0 ' + W + ' ' + H, role: 'img',
      'aria-label': 'Response profile: expert usage histogram' });
    svg.style.width = '100%';

    // per-expert series
    let seriesA = null, seriesB = null, armA = null, armB = null;
    if (compare) {
      armA = arms[0]; armB = arms[1];
      seriesA = profArmStats(armA, layerSel);
      seriesB = profArmStats(armB, layerSel);
      if (!seriesA || !seriesB) { host.innerHTML = ''; host.appendChild(svg); return; }
    } else {
      const u = expertUsageFor(run, layerSel);
      armA = 'current run';
      seriesA = [];
      for (let e = 0; e < N_EXPERTS; e++) { seriesA.push({ expert: e, m: 0, s: 0 }); }
      if (u.n) {
        const v = profToVector(u);
        for (let e = 0; e < N_EXPERTS; e++) seriesA[e].m = v[e];
      }
    }

    const ARMA_COLOR = '#7c9cff', ARMB_COLOR = '#f2a65a';
    const isShared = (e) => e === 256;

    // sort experts for display
    let order;
    if (App.state.profSort === 'sep' && compare) {
      order = seriesA.map((x, i) => i).sort((x, y) => Math.abs(seriesA[y].m - seriesB[y].m) - Math.abs(seriesA[x].m - seriesB[x].m));
    } else {
      const key = (e) => compare ? Math.max(seriesA[e].m, seriesB[e].m) : seriesA[e].m;
      order = seriesA.map((x, i) => i).sort((x, y) => key(y) - key(x));
    }

    // scale: log1p so the long tail stays visible
    let maxV = 0;
    for (let i = 0; i < N_EXPERTS; i++) {
      const va = seriesA[i] && seriesA[i].m || 0;
      const vb = seriesB && seriesB[i].m || 0;
      maxV = Math.max(maxV, va, vb);
    }
    const logScale = (x) => Math.log1p(x) / Math.log1p(maxV || 0.01);
    const barW = Math.max(1, plotW / N_EXPERTS * 0.9);
    const step = plotW / N_EXPERTS;

    // title
    const t = svgEl('text', { x: padL, y: 14, class: 'axistxt hd' });
    t.textContent = compare
      ? 'expert usage per token — ' + armA + ' vs ' + armB + (layerSel ? ' · ' + layerName(layerSel[0]) : ' · all layers')
      : 'expert usage per token — ' + (run.arm ? run.arm : 'run ' + (run.index + 1)) + (layerSel ? ' · ' + layerName(layerSel[0]) : ' · all layers');
    svg.appendChild(t);

    // legend
    if (compare) {
      [['rgb(124,156,255)', armA], ['rgb(242,166,90)', armB]].forEach(([c, name], k) => {
        const ly = 14;
        const sw = svgEl('rect', { x: W - padR - 220 + k * 110, y: ly - 9, width: 10, height: 10, fill: c, opacity: 0.85 });
        svg.appendChild(sw);
        const lt = svgEl('text', { x: W - padR - 208 + k * 110, y: ly - 1, class: 'axistxt' });
        lt.textContent = name;
        svg.appendChild(lt);
      });
    }

    // base line
    svg.appendChild(svgEl('line', { x1: padL, y1: padT + plotH, x2: W - padR, y2: padT + plotH, class: 'gridline' }));

    // bars (in compare mode the two arms sit side by side per expert)
    const nOrder = order.length;
    const barW2 = barW / 2;
    for (let oi = 0; oi < nOrder; oi++) {
      const e = order[oi];
      const x = padL + oi * step;
      const bhA = logScale(seriesA[e].m) * plotH;
      const bhB = compare ? logScale(seriesB[e].m) * plotH : 0;
      const yBase = padT + plotH;
      if (compare) {
        // arm B on the left half, arm A on the right half
        if (bhB > 0.01) {
          const r = svgEl('rect', { x: x - barW2 / 2, y: yBase - bhB, width: Math.max(0.6, barW2), height: bhB,
            fill: ARMB_COLOR, opacity: 0.7, class: 'cell',
            'data-tip': (isShared(e) ? 'shared expert · ' : 'expert ' + e + ' · ') +
              armB + ' mean ' + fmt(seriesB[e].m, 5) + ' ± ' + fmt(seriesB[e].s, 5) });
          svg.appendChild(r);
        }
        if (bhA > 0.01) {
          const r = svgEl('rect', { x: x + barW2 / 2, y: yBase - bhA, width: Math.max(0.6, barW2), height: bhA,
            fill: ARMA_COLOR, opacity: 0.7, class: 'cell',
            'data-tip': (isShared(e) ? 'shared expert · ' : 'expert ' + e + ' · ') +
              armA + ' mean ' + fmt(seriesA[e].m, 5) + ' ± ' + fmt(seriesA[e].s, 5) });
          svg.appendChild(r);
        }
      } else {
        if (bhA > 0.01) {
          const r = svgEl('rect', { x, y: yBase - bhA, width: Math.max(0.6, barW), height: bhA,
            fill: ARMA_COLOR, opacity: 0.85, class: 'cell',
            'data-tip': (isShared(e) ? 'shared expert · ' : 'expert ' + e + ' · ') + 'mean ' + fmt(seriesA[e].m, 5) });
          svg.appendChild(r);
        }
      }
    }

    // axis labels: sparse expert ids under the bars
    const labelEvery = Math.max(1, Math.ceil(N_EXPERTS / 24));
    for (let oi = 0; oi < nOrder; oi += labelEvery) {
      const e = order[oi];
      const x = padL + oi * step;
      const lt = svgEl('text', { x, y: padT + plotH + 14, class: 'axistxt', 'text-anchor': 'middle' });
      lt.textContent = e === 256 ? 'S' : String(e);
      svg.appendChild(lt);
    }

    // y axis ticks (log-ish buckets)
    for (const frac of [0.25, 0.5, 0.75, 1]) {
      const y = padT + plotH - frac * plotH;
      svg.appendChild(svgEl('line', { x1: padL - 3, x2: padL, y1: y, y2: y, stroke: '#38445c', 'stroke-width': 1 }));
      const val = Math.log1p(frac * maxV) / Math.log1p(maxV || 1) * maxV - 0 * maxV; // deco only
      const lt = svgEl('text', { x: padL - 6, y: y + 3, class: 'axistxt', 'text-anchor': 'end' });
      lt.textContent = (frac === 1 ? 'max' : (frac * 100) + '%');
      svg.appendChild(lt);
    }

    // separation strip (when comparing)
    if (compare) {
      const sep = profSeparation();
      if (sep && sep.length) {
        const stripY = H - 46, stripH = 26, stripX = padL, stripW = plotW;
        const st = svgEl('text', { x: stripX, y: stripY - 26, class: 'axistxt' });
        st.textContent = 'per-layer arm distance  (1 − cosine; higher = more distinct)';
        svg.appendChild(st);
        // layer of max separation (min cosine)
        let best = 0;
        for (let i = 1; i < sep.length; i++) if (sep[i].gap < sep[best].gap) best = i;
        // map gap to [0,1] height: distance d = 1 - gap, y grows downward
        let gmin = Infinity, gmax = -Infinity;
        for (const s of sep) { gmin = Math.min(gmin, s.gap); gmax = Math.max(gmax, s.gap); }
        const span = (gmax - gmin) || 1;
        let d = 'M';
        for (let i = 0; i < sep.length; i++) {
          const x = stripX + (i / Math.max(1, sep.length - 1)) * stripW;
          const d1 = (gmax - sep[i].gap) / span; // 1 at most distinct
          const y = stripY + (1 - d1) * stripH;
          d += (i === 0 ? '' : ' L') + x.toFixed(1) + ' ' + y.toFixed(1);
        }
        svg.appendChild(svgEl('path', { d, fill: 'none', stroke: '#7c9cff', 'stroke-width': 1.6 }));
        const bx = stripX + (best / Math.max(1, sep.length - 1)) * stripW;
        const bd = (gmax - sep[best].gap) / span;
        svg.appendChild(svgEl('circle', { cx: bx, cy: stripY + (1 - bd) * stripH, r: 3, fill: '#ffd9a8' }));
        const mt = svgEl('text', { x: bx, y: stripY - 8, class: 'axistxt', 'text-anchor': 'middle' });
        mt.textContent = 'most distinct at L' + best + ' (cos ' + fmt(sep[best].gap, 3) + ')';
        svg.appendChild(mt);
      }
    }

    // NOTE: the controls bar was appended before the SVG; only the svg belongs below
    host.appendChild(svg);
    attachTooltips(svg);
  }

  App.registerView('profile', {
    label: 'Response profile',
    render(host, ctx) { renderProfile(host, ctx); },
  });

  /* ------------------------------------------------------------------ */
  /* right pane                                                          */
  /* ------------------------------------------------------------------ */

  function renderTokenStream(sel) {
    const host = $('#tokenStream');
    const run = currentRun();
    const g = grouper();
    const groupSel = App.state.mode === 'group';
    const frag = document.createDocumentFragment();
    for (const rec of run.records) {
      const span = document.createElement('span');
      span.className = 'tok';
      span.dataset.pos = String(rec.position);
      span.style.setProperty('--ph', PHASE_COLOR[rec.phase] || '#33405a');
      if (/^\s+$/.test(rec.text)) span.classList.add('ws');
      if (!App.state.phaseVisible[rec.phase]) span.classList.add('dim');
      if (rec.position === App.state.selectedPos) span.classList.add('sel');
      if (groupSel && g.key(rec.text) === App.state.groupKey) span.classList.add('member');
      const isProse = App.state.tokenDisplay === 'prose';
      span.textContent = isProse ? rec.text : visibleText(rec.text);
      span.title = 'pos ' + rec.position + ' · id ' + rec.token_id + ' · ' + rec.phase;
      frag.appendChild(span);
      if (!isProse && rec.text.includes('\n')) frag.appendChild(document.createElement('br'));
    }
    host.innerHTML = '';
    host.classList.toggle('chips', App.state.tokenDisplay !== 'prose');
    host.appendChild(frag);
    $('#textFoot').textContent = run.records.length + ' tokens · ' +
      run.text.length.toLocaleString() + ' chars · click a token to inspect it';
  }

  function renderWords() {
    const host = $('#wordList');
    const run = currentRun();
    const groups = ensureGroups().groups;
    const q = App.state.wordsQuery.trim().toLowerCase();
    const hideWs = App.state.wordsHideWhitespace;
    let max = 1;
    for (const g of groups) {
      if ((hideWs && g.label.trim() === '') || (q && !g.label.toLowerCase().includes(q))) continue;
      if (g.count > max || max === 1) max = Math.max(max, g.count);
    }
    const frag = document.createDocumentFragment();
    let shown = 0, hiddenWs = 0;
    for (const g of groups) {
      const isWs = g.label.trim() === '';
      if (hideWs && isWs) { hiddenWs++; continue; }
      if (q && !g.label.toLowerCase().includes(q)) continue;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'wrow' + (App.state.mode === 'group' && App.state.groupKey === g.key ? ' sel' : '');
      btn.dataset.key = g.key;
      const lab = document.createElement('span');
      lab.className = 'wlabel';
      if (isWs) { lab.classList.add('ws'); lab.textContent = g.label; }
      else lab.textContent = g.label;
      const bar = document.createElement('span');
      bar.className = 'wbar';
      const fill = document.createElement('i');
      fill.style.width = Math.max(2, (g.count / max) * 100) + '%';
      bar.appendChild(fill);
      const cnt = document.createElement('span');
      cnt.className = 'wcount';
      cnt.textContent = String(g.count);
      btn.append(lab, bar, cnt);
      btn.title = g.count + ' instance' + (g.count === 1 ? '' : 's') + ' in run ' + (run.index + 1);
      frag.appendChild(btn);
      shown++;
    }
    host.innerHTML = '';
    if (!shown) {
      const p = document.createElement('div');
      p.className = 'hint';
      p.textContent = 'No words match the filter.';
      host.appendChild(p);
    } else {
      host.appendChild(frag);
    }
    $('#wordFoot').textContent = groups.length + ' distinct token strings · showing ' + shown +
      (hideWs && hiddenWs ? ' · ' + hiddenWs + ' whitespace buckets hidden' : '') +
      ' · click a word for mean ± std over its instances';
  }

  function renderLegend() {
    const run = currentRun();
    const counts = { PRE_THINK: 0, THINK: 0, POST_THINK: 0 };
    for (const r of run.records) if (counts[r.phase] != null) counts[r.phase]++;
    const host = $('#phaseLegend');
    host.innerHTML = '';
    for (const ph of PHASES) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = App.state.phaseVisible[ph] ? '' : 'off';
      b.title = (App.state.phaseVisible[ph] ? 'Hide ' : 'Show ') + ph + ' tokens';
      const sw = document.createElement('span');
      sw.className = 'sw';
      sw.style.background = PHASE_COLOR[ph];
      const name = document.createElement('span');
      name.textContent = PHASE_SHORT[ph];
      const n = document.createElement('span');
      n.className = 'n';
      n.textContent = String(counts[ph]);
      b.append(sw, name, n);
      b.addEventListener('click', () => {
        App.state.phaseVisible[ph] = !App.state.phaseVisible[ph];
        App.renderAll();
      });
      host.appendChild(b);
    }
  }

  function renderRunSelect() {
    const sel = $('#runSelect');
    sel.innerHTML = '';
    App.runs.forEach((run) => {
      const o = document.createElement('option');
      o.value = String(run.index);
      o.textContent = 'Run ' + (run.index + 1) + (run.arm ? ' · ' + run.arm : '') + ' · ' + run.records.length + ' tok · ' + run.label;
      sel.appendChild(o);
    });
    sel.value = String(App.state.runIndex);
  }

  function renderViewTabs() {
    const host = $('#viewTabs');
    if (!host) return;
    host.innerHTML = '';
    for (const v of App.views.values()) {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'viewtab' + (App.state.view === v.id ? ' active' : '');
      b.textContent = v.label;
      b.dataset.view = v.id;
      b.addEventListener('click', () => App.setState({ view: v.id }));
      host.appendChild(b);
    }
  }

  function syncGrouperSelect() {
    const sel = $('#grouperSelect');
    if (!sel) return;
    sel.innerHTML = '';
    for (const g of App.groupers.values()) {
      const o = document.createElement('option');
      o.value = g.id;
      o.textContent = 'group by: ' + g.label;
      sel.appendChild(o);
    }
    sel.value = App.state.grouper;
  }

  function phaseBadge(rec) {
    const span = document.createElement('span');
    span.className = 'badge';
    span.textContent = PHASE_SHORT[rec.phase] || rec.phase;
    span.style.color = PHASE_COLOR[rec.phase] || '#8a97ad';
    return span;
  }

  function renderSelectionHeader(sel, stats) {
    const host = $('#selectionHeader');
    host.innerHTML = '';

    const big = document.createElement('div');
    big.className = 'tokbig';
    const q = document.createElement('span');
    q.className = 'q';
    q.textContent = '"';
    big.append(q, document.createTextNode(sel.kind === 'group' ? sel.label : visibleText(sel.anchor.text)), q.cloneNode(false));

    const meta = document.createElement('div');
    meta.className = 'tokmeta';
    if (sel.kind === 'group') {
      const b = document.createElement('span');
      b.className = 'badge';
      b.style.color = '#f2a65a';
      b.textContent = '×' + sel.count + ' instances';
      meta.appendChild(b);
      const pos = document.createElement('span');
      pos.textContent = 'positions ' + sel.positions.slice().sort((a, b) => a - b).join(', ');
      meta.appendChild(pos);
    } else {
      meta.appendChild(phaseBadge(sel.anchor));
      const s = document.createElement('span');
      s.className = 'sep';
      s.textContent = '·';
      const a = document.createElement('span');
      a.textContent = 'pos ' + sel.anchor.position;
      const b = document.createElement('span');
      b.textContent = 'token ' + sel.anchor.token_id;
      meta.append(s, a, document.createTextNode(' · '), b);
    }

    // summary stats over all recorded layers
    let ent = 0, sh = 0, cnt = 0, top = null;
    for (let i = 0; i < stats.layers.length; i++) {
      const L = stats.layers[i];
      if (!L) continue;
      ent += L.entropy.m; sh += L.share.m; cnt++;
      for (let j = 0; j < L.weights.length; j++) {
        const w = L.weights[j];
        if (j < 8 && w.expert != null && (!top || w.m > top.w)) top = { w: w.m, expert: w.expert, layer: i, slot: j + 1 };
      }
    }
    const statsEl = document.createElement('div');
    statsEl.className = 'tokstats';
    statsEl.innerHTML =
      'mean H <b>' + (cnt ? (ent / cnt).toFixed(3) : '–') + '</b>' +
      '<span>shared <b>' + (cnt ? (sh / cnt).toFixed(3) : '–') + '</b></span>' +
      (top ? '<span>top expert <b>' + top.expert + '</b> · L' + top.layer + '</span>' : '');

    host.append(big, meta, statsEl);
  }

  function renderVizHint(sel, stats) {
    const host = $('#vizHint');
    if (App.state.view === 'profile') {
      host.innerHTML = 'Whole-response view: each bar is one expert (0–256; <b>S</b> = shared). Height = mean router mass per token. <b>Compare arms</b> overlays the arm means; tooltips show ±σ. <b>■ norm shared</b>: the shared expert fires on every token and dominates the scale, so unchecked scales it down to a typical routed expert\'s pick rate. Layers are named <b>gdn·<i>group</i></b> / <b>attn·<i>group</i></b> (index % 4 == 3 is gated attention; ★ marks it in the fingerprint). The strip below shows per-layer arm separation (1 − cosine of the two arms\' usage vectors). Expert ids are per-layer — "all layers" sums the same id across different FFNs, so prefer a single named layer.';
      return;
    }
    const colorBy = App.state.colorBy;
    const cells = colorBy === 'expert' ? 'hue = expert id' : colorBy === 'act' ? 'cells = mean activation norm' : 'cells = router weight';
    if (sel.kind === 'group') {
      host.innerHTML = 'Foreground: <b>mean over ' + stats.n + ' instances</b> · whiskers = ±1σ · ' + cells +
        ' · slots 1–8 are aligned by within-layer weight rank (not by expert identity), slot 9 is the shared expert.';
    } else {
      host.innerHTML = 'Single token · <b>' + stats.layers.filter(Boolean).length + ' layers</b> · ' + cells +
        ' · layers run top→bottom in engine order; slot 9 is the shared expert.';
    }
  }

  function renderRightTabs() {
    $$('.tab').forEach((b) => {
      const on = b.dataset.tab === App.state.rightTab;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    $('#textPanel').hidden = App.state.rightTab !== 'text';
    $('#wordsPanel').hidden = App.state.rightTab !== 'words';
  }

  /* ------------------------------------------------------------------ */
  /* master render                                                       */
  /* ------------------------------------------------------------------ */

  App.renderAll = function renderAll() {
    if (!App.runs.length) return;
    const run = currentRun();
    if (!run.byPos.has(App.state.selectedPos)) App.state.selectedPos = run.records[0].position;

    // keep dependent UI in sync
    const runSel = $('#runSelect');
    if (runSel.value !== String(App.state.runIndex)) runSel.value = String(App.state.runIndex);
    $('#colorBy').value = App.state.colorBy;
    $('#proseToggle').checked = App.state.tokenDisplay === 'prose';
    $('#hideWs').checked = App.state.wordsHideWhitespace;
    if ($('#wordQuery').value !== App.state.wordsQuery) $('#wordQuery').value = App.state.wordsQuery;
    $('#grouperSelect').value = App.state.grouper;

    renderLegend();
    renderViewTabs();
    renderRightTabs();

    const sel = getSelection();
    const stats = layerStats(sel.records);
    renderSelectionHeader(sel, stats);
    renderVizHint(sel, stats);
    renderTokenStream(sel);
    if (App.state.rightTab === 'words') renderWords();

    const view = App.views.get(App.state.view) || App.views.values().next().value;
    const host = $('#vizHost');
    try {
      view.render(host, { selection: sel, stats, state: App.state, run });
    } catch (e) {
      host.innerHTML = '';
      const p = document.createElement('div');
      p.className = 'hint';
      p.textContent = 'View "' + view.id + '" failed: ' + e.message;
      host.appendChild(p);
      console.error(e);
    }

    writeHash();
  };

  /* ------------------------------------------------------------------ */
  /* url hash (shareable state)                                          */
  /* ------------------------------------------------------------------ */

  let hashTimer = null;
  function writeHash() {
    if (hashTimer) return;
    hashTimer = setTimeout(() => {
      hashTimer = null;
      const parts = ['run=' + App.state.runIndex, 'pos=' + App.state.selectedPos];
      if (App.state.mode === 'group' && App.state.groupKey != null) {
        parts.push('mode=group', 'key=' + encodeURIComponent(App.state.groupKey), 'g=' + encodeURIComponent(App.state.grouper));
      }
      try { history.replaceState(null, '', '#' + parts.join('&')); } catch (e) { /* file:// may refuse */ }
    }, 120);
  }

  function restoreHash() {
    if (!location.hash || location.hash.length < 2) return;
    const p = new URLSearchParams(location.hash.slice(1));
    const run = parseInt(p.get('run'), 10);
    if (Number.isInteger(run) && run >= 0 && run < App.runs.length) App.state.runIndex = run;
    if (p.get('g') && App.groupers.has(p.get('g'))) App.state.grouper = p.get('g');
    const pos = parseInt(p.get('pos'), 10);
    if (Number.isInteger(pos) && currentRun().byPos.has(pos)) App.state.selectedPos = pos;
    if (p.get('mode') === 'group' && p.get('key')) {
      App.state.mode = 'group';
      App.state.groupKey = p.get('key');
    }
  }

  /* ------------------------------------------------------------------ */
  /* events                                                              */
  /* ------------------------------------------------------------------ */

  function wireUI() {
    $('#runSelect').addEventListener('change', (e) => {
      const idx = parseInt(e.target.value, 10);
      if (!Number.isInteger(idx) || !App.runs[idx]) return;
      const prev = App.state.selectedPos;
      App.state.runIndex = idx;
      App.state.mode = 'token';
      App.state.groupKey = null;
      const remembered = App.lastPosByRun[idx];
      App.state.selectedPos = App.runs[idx].byPos.has(remembered) ? remembered
        : App.runs[idx].byPos.has(prev) ? prev : App.runs[idx].records[0].position;
      App.renderAll();
    });

    $('#colorBy').addEventListener('change', (e) => App.setState({ colorBy: e.target.value }));

    $('#tokenStream').addEventListener('click', (e) => {
      const t = e.target.closest('.tok');
      if (!t) return;
      selectToken(parseInt(t.dataset.pos, 10));
    });

    $$('.tab').forEach((b) => b.addEventListener('click', () => {
      App.state.rightTab = b.dataset.tab;
      App.renderAll();
      if (b.dataset.tab === 'words') renderWords();
    }));

    $('#proseToggle').addEventListener('change', (e) => App.setState({ tokenDisplay: e.target.checked ? 'prose' : 'chips' }));

    $('#wordQuery').addEventListener('input', (e) => { App.state.wordsQuery = e.target.value; renderWords(); });

    $('#hideWs').addEventListener('change', (e) => { App.state.wordsHideWhitespace = e.target.checked; renderWords(); });

    $('#grouperSelect').addEventListener('change', (e) => {
      App.state.grouper = e.target.value;
      App.state.mode = 'token';
      App.state.groupKey = null;
      App.groupCache = null;
      ensureGroups();
      App.renderAll();
    });

    $('#wordList').addEventListener('click', (e) => {
      const row = e.target.closest('.wrow');
      if (!row) return;
      const key = row.dataset.key;
      if (App.state.mode === 'group' && App.state.groupKey === key) selectToken(App.state.selectedPos);
      else selectGroup(key);
    });

    $('#loadBtn').addEventListener('click', () => $('#fileInput').click());
    $('#pickBtn').addEventListener('click', () => $('#fileInput').click());

    $('#fileInput').addEventListener('change', async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      try {
        const text = await file.text();
        const json = JSON.parse(text);
        ingest(json);
        hideError();
        App.renderAll();
      } catch (err) {
        showError(err);
      } finally {
        e.target.value = '';
      }
    });

    $('#retryBtn').addEventListener('click', async () => {
      try {
        const json = await loadDataset();
        ingest(json);
        hideError();
        App.renderAll();
      } catch (err) { showError(err); }
    });

    const debounceResize = (fn) => {
      let raf = 0;
      return () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(fn); };
    };
    const onResize = debounceResize(() => { if (App.runs.length) App.renderAll(); });
    window.addEventListener('resize', onResize);
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(debounceResize(() => {
        if (App.runs.length) {
          const host = $('#vizHost');
          const view = App.views.get(App.state.view);
          if (view) view.render(host, { selection: getSelection(), stats: layerStats(getSelection().records), state: App.state, run: currentRun() });
        }
      }));
      ro.observe($('#vizHost'));
    }

    document.addEventListener('keydown', (e) => {
      const tag = (e.target.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
      if (!App.runs.length) return;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft' || e.key === 'Home' || e.key === 'End') {
        const run = currentRun();
        let i = run.records.findIndex((r) => r.position === App.state.selectedPos);
        if (i < 0) i = 0;
        if (e.key === 'ArrowRight') i = Math.min(run.records.length - 1, i + 1);
        else if (e.key === 'ArrowLeft') i = Math.max(0, i - 1);
        else if (e.key === 'Home') i = 0;
        else i = run.records.length - 1;
        e.preventDefault();
        selectToken(run.records[i].position);
      }
    });
  }

  /* ------------------------------------------------------------------ */
  /* boot + self test                                                    */
  /* ------------------------------------------------------------------ */

  App.registerGrouper('trim', { label: 'trimmed token', key: (t) => { const s = t.trim(); return s === '' ? '\u0000ws\u0000' + t : s; } });
  App.registerGrouper('exact', { label: 'exact token', key: (t) => t });
  App.registerGrouper('lower', { label: 'lowercase word', key: (t) => { const s = t.trim(); return s === '' ? '\u0000ws\u0000' + t : s.toLowerCase(); } });

  function runSelfTest() {
    const out = { ok: true, checks: [] };
    const add = (name, pass, extra) => {
      out.checks.push(Object.assign({ name, pass: !!pass }, extra ? { extra } : {}));
      if (!pass) out.ok = false;
    };
    try {
      const run = currentRun();
      add('runs>=1', App.runs.length >= 1, { runs: App.runs.length });
      add('records>0', run.records.length > 0, { n: run.records.length });
      add('layerCount=40', App.layerCount === 40, { n: App.layerCount });
      add('arms labeled', App.runs.every((r) => typeof r.arm === 'string' && r.arm.length), { arms: App.runs.map((r) => r.arm) });

      selectToken(run.records[3].position);
      const rects = document.querySelectorAll('#vizHost svg rect.cell').length;
      add('heatmap cells rendered', rects >= 360, { rects });
      add('selected span', !!document.querySelector('.tok.sel'));

      const groups = groupsForRun();
      const g = groups.find((x) => x.count > 1 && /[A-Za-z]/.test(x.label)) || groups[0];
      selectGroup(g.key);
      const sel = getSelection();
      const stats = layerStats(sel.records);
      let anySd = false, anyMean = false;
      for (const L of stats.layers) {
        if (!L) continue;
        if (L.entropy.s > 0) anySd = true;
        if (L.entropy.m > 0) anyMean = true;
      }
      add('group selection covers all instances', sel.count === g.count && sel.records.length === g.count, { count: sel.count });
      add('mean+std computed', anySd && anyMean);
      add('members highlighted', document.querySelectorAll('.tok.member').length === g.count, { members: document.querySelectorAll('.tok.member').length });
      add('tooltip nodes present', document.querySelectorAll('[data-tip]').length > 0);

      // Response-profile view renders (toggling back)
      App.setState({ view: 'profile' });
      const profControls = document.querySelectorAll('.profbar select, .profbar .chk').length;
      add('profile controls present', profControls >= 3, { controls: profControls });
      add('profile layer named', !!Array.from(document.querySelectorAll('.proflayer option')).find((o) => /^L\d+ (gdn|attn)/.test(o.textContent || '')), {});
      const bars = document.querySelectorAll('#vizHost svg rect.cell').length;
      add('profile histogram bars', bars > 0, { bars });
      App.setState({ view: 'fingerprint' });
    } catch (e) {
      out.ok = false;
      out.error = String(e && e.stack || e);
    }
    return out;
  }

  async function boot() {
    wireUI();
    syncGrouperSelect();
    try {
      const json = await loadDataset();
      ingest(json);
      hideError();
      App.renderAll();
      const pre = document.createElement('pre');
      pre.id = 'selftest';
      pre.hidden = true;
      document.body.appendChild(pre);
      if (new URLSearchParams(location.search).get('selftest') === '1') {
        const res = runSelfTest();
        pre.textContent = JSON.stringify(res);
        pre.hidden = false;
        const tag = document.createElement('div');
        tag.id = 'selftest-banner';
        tag.textContent = 'selftest: ' + (res.ok ? 'PASS' : 'FAIL');
        tag.style.cssText = 'position:fixed;bottom:0;left:0;background:#142;padding:2px 6px;font:11px monospace;z-index:99';
        document.body.appendChild(tag);
      }
    } catch (err) {
      showError(err);
      console.error(err);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
  else boot();
})();
