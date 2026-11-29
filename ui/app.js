"use strict";
// No framework, no build: state in one object, draw functions read it, canvas for anything dense.

const $ = (s) => document.querySelector(s);
const css = getComputedStyle(document.documentElement);
const tok = (v) => css.getPropertyValue(v).trim();
const hex = (v) => { const h = tok(v).slice(1); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const C = Object.fromEntries(["bg", "panel", "zero", "pos", "neg", "ink", "ink-2", "ink-3", "line", "line-2"].map((k) => [k, hex("--" + k)]));
const MONO = tok("--mono"), SERIF = tok("--serif");
const rgb = (c, a = 1) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;
const mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const div = (v) => mix(C.zero, v < 0 ? C.neg : C.pos, Math.min(1, Math.abs(v)) ** 0.75); // the one diverging scale
const gray = (v) => mix(C.zero, C.ink, clamp(v));

const st = {
  config: null, status: null, snap: null, fields: [], weights: [], history: [], lastId: 0, session: null,
  view: "train", fieldLayer: 0, fieldDelta: true, input: null, pred: null, evClass: null, evPinned: false, model: null,
  hits: {}, hover: {}, geo: {}, saved: undefined,
};

// ---------- small helpers ----------
const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const signed = (s) => { const b = bytes(s), f = new Float32Array(b.length); for (let i = 0; i < b.length; i++) f[i] = (b[i] - 128) / 127; return f; };
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const sci = (v) => (v > 0 ? v.toExponential(1).replace("e", "e") : "0");
const post = (url, body) => fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
  .then(async (r) => { const d = await r.json(); if (!r.ok) throw new Error(d.error || r.statusText); return d; });

function fit(cv, h) {
  const dpr = window.devicePixelRatio || 1;
  if (h != null) cv.style.height = h + "px";
  const w = cv.clientWidth; h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}

function paint28(cv, vals, map, off = 0) {
  cv.width = cv.height = 28;
  const ctx = cv.getContext("2d"), im = ctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const c = map(vals[off + i]); im.data.set([c[0], c[1], c[2], 255], i * 4); }
  ctx.putImageData(im, 0, 0);
  return cv;
}
const img28 = (vals, map, off) => paint28(document.createElement("canvas"), vals, map, off);
function blit(ctx, src, x, y, s) { ctx.imageSmoothingEnabled = false; ctx.drawImage(src, x, y, s, s); }

let toastTimer;
function toast(msg) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), 2800);
}

function tip(e, html, img) {
  const t = $("#tip");
  if (!html) { t.hidden = true; return; }
  t.innerHTML = html; t.hidden = false;
  if (img) t.prepend(img);
  const r = t.getBoundingClientRect();
  t.style.left = Math.min(e.clientX + 16, innerWidth - r.width - 8) + "px";
  t.style.top = Math.min(e.clientY + 16, innerHeight - r.height - 8) + "px";
}

// ---------- radial network: pixels at the centre, each layer a ring, the ten digits on the rim ----------
function radial(layers, size) {
  const L = layers.length - 1, c = size / 2, R = c - 58, side = size * 0.16, r0 = side * 0.74;
  const rings = layers.map((n, i) => {
    if (!i) return null;
    const out = i === L, r = L === 1 ? R : r0 + 44 + (i - 1) * (R - r0 - 44) / (L - 1);
    return { n, r, out, t: out ? 14 : clamp(600 / n, 5, 10), span: (2 * Math.PI / n) * (out ? 0.84 : n > 96 ? 0.6 : 0.7),
             a: (j) => -Math.PI / 2 + 2 * Math.PI * (j + 0.5) / n };
  });
  return { L, c, R, side, r0, rings };
}
const polar = (g, r, a) => [g.c + r * Math.cos(a), g.c + r * Math.sin(a)];

function segment(ctx, g, k, j, color, width = k.t, r = k.r) {
  const a = k.a(j);
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "butt";
  ctx.beginPath(); ctx.arc(g.c, g.c, r, a - k.span / 2, a + k.span / 2); ctx.stroke();
}

// ring i neuron f -> ring i+1 neuron t: leaves and lands radially, sweeps the short way round
function thread(ctx, g, i, f, t) {
  const A = g.rings[i], B = g.rings[i + 1], r1 = A.r + A.t / 2 + 2, r2 = B.r - B.t / 2 - 2, a1 = A.a(f);
  const d = ((B.a(t) - a1 + 3 * Math.PI) % (2 * Math.PI)) - Math.PI;
  ctx.beginPath();
  for (let s = 0; s <= 18; s++) {
    const u = s / 18, e = u * u * (3 - 2 * u), [x, y] = polar(g, r1 + (r2 - r1) * u, a1 + d * e);
    s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.stroke();
}

function hub(ctx, g, img, caption) {
  ctx.strokeStyle = rgb(C["line-2"]); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.arc(g.c, g.c, g.r0, 0, 2 * Math.PI); ctx.stroke();
  blit(ctx, img, g.c - g.side / 2, g.c - g.side / 2, g.side);
  ctx.fillStyle = rgb(C["ink-3"]); ctx.font = `10px ${MONO}`; ctx.textAlign = "center";
  ctx.fillText(caption, g.c, g.c + g.side / 2 + 14);
}

function spokes(ctx, g, alpha) {
  const k = g.rings[1];
  ctx.lineWidth = 1;
  for (let j = 0; j < k.n; j++) {
    const al = alpha(j); if (al <= 0) continue;
    const [x1, y1] = polar(g, g.r0 + 3, k.a(j)), [x2, y2] = polar(g, k.r - k.t / 2 - 2, k.a(j));
    ctx.strokeStyle = rgb(C["ink-3"], al); ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
}

function rim(ctx, g, sub, bright) {
  const k = g.rings[g.L];
  ctx.textAlign = "center";
  for (let j = 0; j < k.n; j++) {
    const r = k.r + k.t / 2 + 17, [x, y] = polar(g, r, k.a(j)), [sx, sy] = polar(g, r + 16, k.a(j));
    ctx.font = `${bright(j) ? 22 : 18}px ${SERIF}`; ctx.fillStyle = rgb(bright(j) ? C.pos : C.ink);
    ctx.fillText(j, x, y + 6);
    ctx.font = `9.5px ${MONO}`; ctx.fillStyle = rgb(C["ink-3"]);
    ctx.fillText(sub(j), sx, sy + 4);
  }
}

function legendLine(ctx, layers) {
  ctx.font = `10px ${MONO}`; ctx.fillStyle = rgb(C["ink-3"]); ctx.textAlign = "left";
  ctx.fillText(`centre → rim   ${layers.join(" → ")}`, 0, 10);
}

function radialHit(g, e) {
  const b = e.target.getBoundingClientRect(), x = e.clientX - b.left - g.c, y = e.clientY - b.top - g.c, r = Math.hypot(x, y);
  if (Math.abs(x) <= g.side / 2 && Math.abs(y) <= g.side / 2) return { kind: "looks" };
  const a = (((Math.atan2(y, x) + Math.PI / 2) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  for (let i = 1; i <= g.L; i++) {
    const k = g.rings[i], hi = k.r + k.t / 2 + (k.out ? 42 : 5);
    if (r >= k.r - k.t / 2 - 5 && r <= hi) return { kind: "neuron", ring: i, l: i - 1, j: Math.floor(a / (2 * Math.PI) * k.n) % k.n, out: k.out };
  }
}

// strongest k incoming weights per target neuron, as [from, to, w], weakest first so strong ones draw on top
function topEdges(W, k) {
  const [rows, cols] = W.shape, out = [];
  for (let t = 0; t < rows; t++) {
    const idx = Array.from({ length: cols }, (_, i) => i).sort((a, b) => Math.abs(W.data[t * cols + b]) - Math.abs(W.data[t * cols + a]));
    for (let i = 0; i < Math.min(k, cols); i++) out.push([idx[i], t, W.data[t * cols + idx[i]]]);
  }
  return out.sort((a, b) => Math.abs(a[2]) - Math.abs(b[2]));
}

// every connection in or out of the hovered neuron, strongest 16
function focusEdges(W, ring, hv) {
  const [rows, cols] = W.shape, out = [];
  if (hv.ring === ring + 1) for (let f = 0; f < cols; f++) out.push([f, hv.j, W.data[hv.j * cols + f]]);
  if (hv.ring === ring) for (let t = 0; t < rows; t++) out.push([hv.j, t, W.data[t * cols + hv.j]]);
  return out.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2])).slice(0, 16).reverse();
}

const recallOf = (conf) => conf.map((r, i) => r[i] / Math.max(1, r.reduce((x, y) => x + y, 0)));
const looksImg = (s) => img28(bytes(s.looks), (v) => mix(C.zero, C.pos, (v / 255) ** 0.8));

// ---------- train view ----------
function drawNet() {
  const s = st.snap; if (!s) return;
  const [ctx, w] = fit($("#net")), g = (st.geo.net = radial(s.layers, w)), hv = st.hover.net;
  const on = (ring, j) => hv && hv.ring === ring && hv.j === j, recall = recallOf(s.conf);
  legendLine(ctx, s.layers);
  hub(ctx, g, looksImg(s), "where layer 1 looks");
  spokes(ctx, g, (j) => (hv && !on(1, j) ? 0.03 : 0.05 + 0.3 * (s.hidden[0] ? s.hidden[0].mean[j] : 0.5)));

  st.weights.forEach((W, k) => {
    const edges = topEdges(W, Math.max(1, Math.floor(130 / W.shape[0]))), max = Math.abs(edges.at(-1)?.[2] || 1);
    for (const [f, t, v] of edges) {
      const m = (Math.abs(v) / max) ** 1.5;
      ctx.strokeStyle = rgb(v < 0 ? C.neg : C.pos, hv ? 0.03 : 0.06 + 0.55 * m); ctx.lineWidth = 0.5 + 2 * m;
      thread(ctx, g, k + 1, f, t);
    }
    if (!hv) return;
    const focus = focusEdges(W, k + 1, hv), fmax = Math.abs(focus.at(-1)?.[2] || 1);
    for (const [f, t, v] of focus) {
      const m = Math.abs(v) / fmax;
      ctx.strokeStyle = rgb(v < 0 ? C.neg : C.pos, 0.2 + 0.8 * m); ctx.lineWidth = 0.6 + 2.2 * m;
      thread(ctx, g, k + 1, f, t);
    }
  });

  for (let i = 1; i <= g.L; i++) {
    const k = g.rings[i], dim = hv ? 0.5 : 1;
    for (let j = 0; j < k.n; j++) {
      const a = on(i, j) ? 1 : dim;
      if (k.out) segment(ctx, g, k, j, rgb(mix(C.zero, C.pos, 0.15 + 0.85 * recall[j]), a));
      else if (s.hidden[i - 1].dead[j]) segment(ctx, g, k, j, rgb(C.neg, 0.5 * a), 2);
      else segment(ctx, g, k, j, rgb(gray(0.15 + 0.85 * s.hidden[i - 1].mean[j]), a));
    }
  }
  if (hv) { const k = g.rings[hv.ring]; segment(ctx, g, k, hv.j, rgb(C.ink), 2, k.r + k.t / 2 + 5); }
  rim(ctx, g, (j) => pct(recall[j], 0), (j) => hv && on(g.L, j));
}

function neuronTip(e, hit) {
  const s = st.snap;
  if (hit.kind === "looks") return tip(e, `<b>Where layer 1 looks</b><br><span class="k">How much training has changed layer 1's weights for each pixel, summed over all ${s.layers[1]} neurons. Dark pixels are ones the network has learned to ignore.</span>`, looksImg(s));
  const F = st.fieldDelta ? st.deltas : st.fields, img = img28(F[hit.l], div, hit.j * 784), b = s.bias[hit.l][hit.j];
  const what = st.fieldDelta ? "learned Δ" : "weights";
  if (hit.out) return tip(e, `<b>Digit ${hit.j}</b> <span class="k">template, ${what}</span><br><span class="k">recall</span> <span class="mono">${pct(recallOf(s.conf)[hit.j])}</span> · <span class="k">bias</span> <span class="mono">${b.toFixed(3)}</span>`, img);
  const hd = s.hidden[hit.l];
  tip(e, `<b>Hidden ${hit.l + 1}, neuron ${hit.j}</b> <span class="k">${what}</span><br><span class="k">activity</span> <span class="mono">${pct(hd.mean[hit.j], 0)}</span> <span class="k">of layer max · bias</span> <span class="mono">${b.toFixed(3)}</span>${hd.dead[hit.j] ? '<br><span style="color:var(--neg)">dead: never fires on the test set</span>' : ""}`, img);
}

function drawFields() {
  const s = st.snap; if (!s) return;
  const L = s.fields.length, k = Math.min(st.fieldLayer, L - 1), n = s.fields[k].n, out = k === L - 1;
  const cv = $("#fields"), w = cv.clientWidth, gap = out ? 10 : 6;
  const tile = out ? Math.min(92, Math.floor((w - 9 * gap) / 10)) : n <= 16 ? 72 : n <= 64 ? 52 : n <= 160 ? 42 : 30;
  const cols = Math.max(1, Math.floor((w + gap) / (tile + gap))), rows = Math.ceil(n / cols);
  const [ctx] = fit(cv, rows * (tile + gap) + (out ? 14 : 0));
  const src = document.createElement("canvas"); src.width = 28 * n; src.height = 28;
  const sctx = src.getContext("2d"), im = sctx.createImageData(28 * n, 28), F = (st.fieldDelta ? st.deltas : st.fields)[k];
  for (let t = 0; t < n; t++) for (let p = 0; p < 784; p++) {
    const c = div(F[t * 784 + p]), o = ((p / 28 | 0) * 28 * n + t * 28 + (p % 28)) * 4;
    im.data[o] = c[0]; im.data[o + 1] = c[1]; im.data[o + 2] = c[2]; im.data[o + 3] = 255;
  }
  sctx.putImageData(im, 0, 0);
  ctx.imageSmoothingEnabled = false;
  const hits = (st.hits.fields = []), dead = s.hidden[k]?.dead;
  for (let t = 0; t < n; t++) {
    const x = (t % cols) * (tile + gap), y = Math.floor(t / cols) * (tile + gap);
    ctx.globalAlpha = dead?.[t] ? 0.3 : 1;
    ctx.drawImage(src, t * 28, 0, 28, 28, x, y, tile, tile);
    if (out) { ctx.globalAlpha = 1; ctx.fillStyle = rgb(C["ink-2"]); ctx.font = `11px ${MONO}`; ctx.textAlign = "center"; ctx.fillText(t, x + tile / 2, y + tile + 13); }
    hits.push({ x, y, w: tile, h: tile, kind: "neuron", l: k, j: t, out });
  }
  ctx.globalAlpha = 1;
}

function chartSeries(key) {
  const runs = new Map();
  for (const p of st.history) {
    if (!runs.has(p.run)) runs.set(p.run, []);
    runs.get(p.run).push(p);
  }
  const scores = st.status?.runScores || [], done = st.status?.mode === "done";
  const focus = done && scores.length ? scores.indexOf(Math.min(...scores)) : st.status?.run ?? 0;
  const pick = key === "loss" ? [(p) => p.testLoss, (p) => p.trainLoss] : [(p) => 1 - p.testAcc, (p) => 1 - p.trainAcc];
  return { runs, focus, pick };
}

function drawChart(id, key) {
  const cv = $(id), [ctx, w, h] = fit(cv);
  const { runs, focus, pick } = chartSeries(key);
  const vals = st.history.flatMap((p) => pick.map((f) => f(p))).filter((v) => v > 0);
  if (!vals.length) return;
  const lo = Math.log10(Math.max(1e-4, Math.min(...vals) * 0.8)), hi = Math.log10(Math.max(...vals) * 1.15);
  const ep = st.config?.training.epochs || 1, padL = 40, padB = 16;
  const X = (x) => padL + (x / ep) * (w - padL - 8), Y = (v) => (h - padB) - ((Math.log10(Math.max(v, 1e-4)) - lo) / (hi - lo || 1)) * (h - padB - 6);

  ctx.font = `10px ${MONO}`; ctx.lineWidth = 1;
  for (let d = Math.floor(lo); d <= Math.ceil(hi); d++) for (const m of [1, 2, 5]) {
    const v = m * 10 ** d, lv = Math.log10(v);
    if (lv < lo || lv > hi) continue;
    ctx.strokeStyle = rgb(C.line, m === 1 ? 1 : 0.5); ctx.beginPath(); ctx.moveTo(padL, Y(v)); ctx.lineTo(w - 8, Y(v)); ctx.stroke();
    ctx.fillStyle = rgb(C["ink-3"]); ctx.textAlign = "right";
    ctx.fillText(key === "loss" ? +v.toPrecision(1) : (v * 100 >= 1 ? +(v * 100).toPrecision(1) : (v * 100).toPrecision(1)) + "%", padL - 6, Y(v) + 3);
  }
  ctx.textAlign = "center";
  const every = Math.ceil(ep / 10);
  for (let e = 0; e <= ep; e += every) ctx.fillText(e, X(e), h - 3);

  const line = (pts, f, color, width, dash = []) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(X(p.x), Y(f(p))) : ctx.moveTo(X(p.x), Y(f(p)))));
    ctx.stroke(); ctx.setLineDash([]);
  };
  for (const [r, pts] of runs) if (r !== focus) line(pts, pick[0], rgb(C["line-2"]), 1);
  const cur = runs.get(focus) || [];
  if (cur.length > 1) {
    const grad = ctx.createLinearGradient(0, 0, 0, h - padB);
    grad.addColorStop(0, rgb(C.ink, 0.10)); grad.addColorStop(1, rgb(C.ink, 0));
    ctx.fillStyle = grad; ctx.beginPath(); ctx.moveTo(X(cur[0].x), h - padB);
    cur.forEach((p) => ctx.lineTo(X(p.x), Y(pick[0](p)))); ctx.lineTo(X(cur.at(-1).x), h - padB); ctx.fill();
  }
  // learning-rate changes made mid-run
  ctx.font = `9.5px ${MONO}`; ctx.textAlign = "left";
  cur.forEach((p, i) => {
    if (!i || p.lr === cur[i - 1].lr) return;
    ctx.strokeStyle = rgb(C.pos, 0.7); ctx.setLineDash([1, 3]); ctx.beginPath(); ctx.moveTo(X(p.x), 4); ctx.lineTo(X(p.x), h - padB); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = rgb(C.pos); ctx.fillText(`lr ${p.lr}`, X(p.x) + 4, 12);
  });
  line(cur, pick[1], rgb(C["ink-3"]), 1.2, [3, 3]);
  line(cur, pick[0], rgb(C.ink), 1.6);
  const last = cur.at(-1);
  if (last) { ctx.fillStyle = rgb(C.ink); ctx.beginPath(); ctx.arc(X(last.x), Y(pick[0](last)), 2.5, 0, 7); ctx.fill(); }

  const hx = st.hover[id];
  if (hx != null && cur.length) {
    const p = cur.reduce((a, b) => (Math.abs(X(b.x) - hx) < Math.abs(X(a.x) - hx) ? b : a));
    ctx.strokeStyle = rgb(C["ink-3"], 0.6); ctx.beginPath(); ctx.moveTo(X(p.x), 4); ctx.lineTo(X(p.x), h - padB); ctx.stroke();
    for (const [f, c] of [[pick[0], C.ink], [pick[1], C["ink-3"]]]) { ctx.fillStyle = rgb(c); ctx.beginPath(); ctx.arc(X(p.x), Y(f(p)), 3, 0, 7); ctx.fill(); }
    st.hits[id] = p;
  }
}

// one small chart per digit, same log scale so they compare: which digits learn first, which lag
function drawDigits() {
  const [ctx, w, h] = fit($("#digits")), { runs, focus } = chartSeries("err");
  const cur = (runs.get(focus) || []).filter((p) => p.recall);
  if (!cur.length) return;
  const err = (p, d) => Math.max(1e-3, 1 - p.recall[d]), all = cur.flatMap((p) => p.recall.map((_, d) => err(p, d)));
  const lo = Math.log10(Math.min(...all)) - 0.05, hi = Math.log10(Math.max(...all)) + 0.05;
  const now = cur.at(-1), worst = now.recall.indexOf(Math.min(...now.recall)), best = now.recall.indexOf(Math.max(...now.recall));
  const ep = st.config.training.epochs, cw = w / 5, ch = h / 2;
  for (let d = 0; d < 10; d++) {
    const x0 = (d % 5) * cw, y0 = Math.floor(d / 5) * ch, ax = x0 + 34, aw = cw - 46, ay = y0 + 10, ah = ch - 24;
    const X = (x) => ax + (x / ep) * aw, Y = (v) => ay + ah * (1 - (Math.log10(v) - lo) / (hi - lo || 1));
    const tone = d === worst ? C.neg : d === best ? C.pos : C.ink;
    ctx.textAlign = "left"; ctx.font = `20px ${SERIF}`; ctx.fillStyle = rgb(tone); ctx.fillText(d, x0, y0 + 28);
    ctx.font = `9.5px ${MONO}`; ctx.fillStyle = rgb(C["ink-3"]); ctx.fillText(pct(1 - now.recall[d], 1), x0, y0 + 44);
    ctx.strokeStyle = rgb(C.line); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(ax, ay + ah); ctx.lineTo(ax + aw, ay + ah); ctx.stroke();
    ctx.strokeStyle = rgb(tone, d === worst || d === best ? 1 : 0.75); ctx.lineWidth = 1.3; ctx.beginPath();
    cur.forEach((p, i) => (i ? ctx.lineTo(X(p.x), Y(err(p, d))) : ctx.moveTo(X(p.x), Y(err(p, d)))));
    ctx.stroke();
  }
}

function drawConfusion() {
  const s = st.snap; if (!s) return;
  const [ctx, w] = fit($("#confusion")), m = 20, cell = (w - m) / 10, hits = (st.hits.conf = []);
  ctx.font = `10px ${MONO}`; ctx.textAlign = "center"; ctx.fillStyle = rgb(C["ink-3"]);
  for (let i = 0; i < 10; i++) { ctx.fillText(i, m + cell * (i + 0.5), 12); ctx.fillText(i, 8, m + cell * (i + 0.5) + 4); }
  s.conf.forEach((row, t) => {
    const total = Math.max(1, row.reduce((a, b) => a + b, 0));
    row.forEach((n, p) => {
      const x = m + p * cell, y = m + t * cell, r = n / total;
      ctx.fillStyle = rgb(t === p ? mix(C.zero, C.pos, r) : n ? mix(C.zero, C.neg, clamp(0.12 + Math.sqrt(r * 2.5))) : C.zero);
      ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      if (cell > 26 && (n || t === p)) {
        ctx.fillStyle = rgb(t === p && r > 0.45 ? C.bg : C.ink, t === p ? 1 : 0.85);
        ctx.fillText(t === p ? Math.round(r * 100) : n, x + cell / 2, y + cell / 2 + 3.5);
      }
      hits.push({ x, y, w: cell, h: cell, t, p, n, r });
    });
  });
}

const health = { rows: [] };
function drawHealth() {
  const s = st.snap; if (!s) return;
  const el = $("#health"), L = s.hist.length;
  if (health.rows.length !== L) {
    el.innerHTML = ["Layer", "Weight distribution", "σ", "Update ratio", "now", "dead"].map((t) => `<div class="h">${t}</div>`).join("");
    health.rows = s.hist.map((_, l) => {
      const mk = (tag, cls) => { const e = document.createElement(tag); if (cls) e.className = cls; el.append(e); return e; };
      return { name: mk("div", "name"), hist: mk("canvas"), sd: mk("div", "n"), spark: mk("canvas"), now: mk("div", "n"), dead: mk("div", "n") };
    });
  }
  const pts = st.history.filter((p) => p.run === (st.status?.run ?? 0));
  s.hist.forEach((hst, l) => {
    const r = health.rows[l];
    r.name.innerHTML = `${l === L - 1 ? "Output" : "Hidden " + (l + 1)}<small>${s.layers[l]}→${s.layers[l + 1]}</small>`;
    r.sd.textContent = hst.std.toFixed(3);
    const ratio = pts.at(-1)?.ratios[l] || 0;
    r.now.textContent = sci(ratio);
    const dead = s.hidden[l]?.dead;
    r.dead.textContent = dead ? pct(dead.filter(Boolean).length / dead.length, 0) : "–";
    r.dead.style.color = dead && dead.some(Boolean) ? "var(--neg)" : "";

    let [ctx, w, h] = fit(r.hist);
    const max = Math.max(...hst.counts), bw = w / hst.counts.length;
    hst.counts.forEach((c, i) => {
      const center = ((i + 0.5) / hst.counts.length) * 2 - 1, bh = Math.sqrt(c / max) * (h - 2);
      ctx.fillStyle = rgb(div(center * 1.4)); ctx.fillRect(i * bw + 0.5, h - bh, bw - 1, bh);
    });
    ctx.fillStyle = rgb(C["ink-3"]); ctx.fillRect(w / 2 - 0.5, 0, 1, h);

    [ctx, w, h] = fit(r.spark);
    const ps = pts.filter((p) => p.ratios[l] > 0), logs = ps.map((p) => Math.log10(p.ratios[l]));
    // log axis fitted to the data, at least one decade tall, always showing the 1e-3 reference
    let lo = Math.min(-3.2, ...logs), hi = Math.max(-2.8, ...logs);
    if (hi - lo < 1) { const m = (hi + lo) / 2; lo = m - 0.5; hi = m + 0.5; }
    const Y = (v) => 2 + (h - 4) * (1 - (Math.log10(Math.max(v, 1e-9)) - lo) / (hi - lo));
    ctx.fillStyle = rgb(C.pos, 0.05); ctx.fillRect(0, Y(10 ** -2.5), w, Y(10 ** -3.5) - Y(10 ** -2.5));
    ctx.strokeStyle = rgb(C.line); ctx.beginPath(); ctx.moveTo(0, Y(1e-3)); ctx.lineTo(w, Y(1e-3)); ctx.stroke();
    if (ps.length > 1) {
      ctx.strokeStyle = rgb(C["ink-2"]); ctx.lineWidth = 1.2; ctx.beginPath();
      ps.forEach((p, i) => { const x = (i / (ps.length - 1)) * (w - 4) + 2; i ? ctx.lineTo(x, Y(p.ratios[l])) : ctx.moveTo(x, Y(p.ratios[l])); });
      ctx.stroke();
      ctx.fillStyle = rgb(C.ink); ctx.beginPath(); ctx.arc(w - 2, clamp(Y(ratio), 2, h - 2), 2.5, 0, 7); ctx.fill();
    }
  });
}

const mistakeTiles = [];
function drawMistakes() {
  const s = st.snap; if (!s) return;
  const el = $("#mistakes");
  while (mistakeTiles.length < s.mistakes.length) {
    const b = document.createElement("button"); b.className = "tile";
    b.innerHTML = "<canvas></canvas><span></span>";
    b.onclick = () => { const m = b._m; useSample(Array.from(bytes(m.img), (v) => v / 255), `test #${m.i} · labelled ${m.y}`); showView("test"); };
    mistakeTiles.push(b); el.append(b);
  }
  mistakeTiles.forEach((b, i) => {
    const m = s.mistakes[i]; b.hidden = !m; if (!m) return;
    b._m = m;
    paint28(b.firstChild, bytes(m.img), (v) => gray(v / 255));
    b.lastChild.innerHTML = `<span class="y">${m.y}</span> → <span class="bad">${m.p}</span><br>${pct(m.c, 0)} sure`;
    b.title = `Test image #${m.i}: labelled ${m.y}, predicted ${m.p} with ${pct(m.c)} confidence`;
  });
}

function drawKpis() {
  const p = st.history.at(-1); if (!p) return;
  $("#k-acc").innerHTML = (p.testAcc * 100).toFixed(2) + "<small>%</small>";
  $("#k-test").textContent = p.testLoss.toFixed(3);
  $("#k-train").textContent = p.trainLoss.toFixed(3);
  const gap = p.testLoss - p.trainLoss;
  $("#k-gap").textContent = (gap >= 0 ? "+" : "") + gap.toFixed(3);
  $("#k-gap").title = "test loss minus train loss: growing means overfitting";
  const scores = st.status.runScores, best = scores.indexOf(Math.min(...scores));
  $("#runs").innerHTML = scores.length ? `<span class="k">finished runs, test loss</span>` +
    scores.map((v, i) => `<span class="${i === best ? "best" : ""}">#${i + 1} ${v.toFixed(3)}</span>`).join("") : "";
}

// ---------- test view ----------
const pad = $("#pad"), pctx = pad.getContext("2d", { willReadFrequently: true });
let drawing = false, lastPt = null, processQueued = false;

function padPos(e) { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * 280, (e.clientY - r.top) / r.height * 280]; }
pad.addEventListener("pointerdown", (e) => {
  drawing = true; lastPt = padPos(e); pad.setPointerCapture(e.pointerId);
  $("#pad-hint").hidden = true; stroke(lastPt, lastPt);
});
pad.addEventListener("pointermove", (e) => { if (!drawing) return; const p = padPos(e); stroke(lastPt, p); lastPt = p; });
pad.addEventListener("pointerup", () => { drawing = false; processPad(); });
function stroke(a, b) {
  Object.assign(pctx, { lineCap: "round", lineJoin: "round", lineWidth: 22, strokeStyle: "#fff" });
  pctx.beginPath(); pctx.moveTo(a[0], a[1]); pctx.lineTo(b[0], b[1]); pctx.stroke();
  if (!processQueued) { processQueued = true; requestAnimationFrame(() => { processQueued = false; processPad(); }); }
}

// MNIST preprocessing: fit the ink into a 20x20 box, then shift so its centre of mass sits at (14, 14)
function processPad() {
  const d = pctx.getImageData(0, 0, 280, 280).data;
  let x0 = 280, y0 = 280, x1 = -1, y1 = -1;
  for (let y = 0; y < 280; y++) for (let x = 0; x < 280; x++) if (d[(y * 280 + x) * 4 + 3] > 20) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) return;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, sc = 20 / Math.max(bw, bh);
  const t = document.createElement("canvas"); t.width = t.height = 28;
  const tctx = t.getContext("2d"); tctx.imageSmoothingQuality = "high";
  tctx.drawImage(pad, x0, y0, bw, bh, (28 - bw * sc) / 2, (28 - bh * sc) / 2, bw * sc, bh * sc);
  const a = tctx.getImageData(0, 0, 28, 28).data;
  let sum = 0, cx = 0, cy = 0;
  for (let i = 0; i < 784; i++) { const v = a[i * 4 + 3] / 255; sum += v; cx += v * (i % 28 + 0.5); cy += v * ((i / 28 | 0) + 0.5); }
  const dx = Math.round(14 - cx / sum), dy = Math.round(14 - cy / sum), px = new Array(784).fill(0);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const sx = x - dx, sy = y - dy;
    if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) px[y * 28 + x] = a[(sy * 28 + sx) * 4 + 3] / 255;
  }
  st.input = px; st.source = "your drawing";
  predict();
}

function useSample(px, label) {
  st.input = px; st.source = label; st.evPinned = false;
  pctx.clearRect(0, 0, 280, 280);
  const t = img28(px, () => [255, 255, 255]), tctx = t.getContext("2d"), im = tctx.getImageData(0, 0, 28, 28);
  px.forEach((v, i) => (im.data[i * 4 + 3] = v * 255));
  tctx.putImageData(im, 0, 0);
  pctx.imageSmoothingEnabled = true; pctx.drawImage(t, 0, 0, 280, 280);
  $("#pad-hint").hidden = true;
  predict();
}

$("#clear").onclick = () => {
  pctx.clearRect(0, 0, 280, 280); st.input = st.pred = null; st.evPinned = false;
  $("#pad-hint").hidden = false; drawTest();
};

let inflight = false, again = false;
async function predict() {
  if (!st.input || !st.model) { st.pred = null; return drawTest(); }
  if (inflight) { again = true; return; }
  inflight = true;
  try {
    st.pred = await post("/api/predict", { pixels: st.input, model: st.model });
    const top = st.pred.probs.indexOf(Math.max(...st.pred.probs));
    if (!st.evPinned) st.evClass = top;
    drawTest();
  } catch (err) { toast(err.message); }
  inflight = false;
  if (again) { again = false; predict(); }
}

function drawFlow() {
  const p = st.pred, [ctx, w, h] = fit($("#flow"));
  if (!p || !st.input) {
    ctx.fillStyle = rgb(C["ink-3"]); ctx.font = `italic 18px ${SERIF}`; ctx.textAlign = "center";
    ctx.fillText(st.model ? "draw a digit, or pick a sample" : "no trained models yet: finish a training run first", w / 2, h / 2); return;
  }
  const g = radial(p.layers, w), top = p.probs.indexOf(Math.max(...p.probs));
  const norm = p.acts.map((a) => { const m = Math.max(...a, 1e-9); return a.map((v) => v / m); });
  legendLine(ctx, p.layers);
  hub(ctx, g, img28(st.input, gray), st.source || "");
  spokes(ctx, g, (j) => { const a = g.L === 1 ? p.probs[j] : norm[0][j]; return a > 0.02 ? 0.04 + 0.45 * a : 0; });
  p.flows.forEach((f, k) => {
    const order = f.c.map((_, i) => i).sort((i, j) => Math.abs(f.c[i]) - Math.abs(f.c[j]));
    for (const i of order) {
      const m = Math.abs(f.c[i]);
      ctx.strokeStyle = rgb(f.c[i] < 0 ? C.neg : C.pos, 0.05 + 0.8 * m); ctx.lineWidth = 0.5 + 2.4 * m;
      thread(ctx, g, k + 1, f.from[i], f.to[i]);
    }
  });
  for (let i = 1; i <= g.L; i++) {
    const k = g.rings[i];
    for (let j = 0; j < k.n; j++)
      segment(ctx, g, k, j, rgb(k.out ? mix(C.zero, C.pos, 0.1 + 0.9 * Math.sqrt(p.probs[j])) : gray(0.08 + 0.92 * norm[i - 1][j])));
  }
  rim(ctx, g, (j) => pct(p.probs[j], 0), (j) => j === top);
}

const probRows = [], evTiles = [];
function drawTest() {
  drawFlow();
  const p = st.pred;
  if (!probRows.length) for (let d = 0; d < 10; d++) {
    const b = document.createElement("button"); b.className = "prob";
    b.innerHTML = `<span>${d}</span><span class="track"><i></i></span><span class="p">–</span>`;
    b.onclick = () => { st.evClass = d; st.evPinned = true; drawTest(); };
    probRows.push(b); $("#probs").append(b);
    const e = document.createElement("button");
    e.innerHTML = `<canvas></canvas>${d}`; e.setAttribute("aria-label", `Evidence for ${d}`);
    e.onclick = b.onclick; evTiles.push(e); $("#evrow").append(e);
  }
  const top = p ? p.probs.indexOf(Math.max(...p.probs)) : -1;
  $("#p-digit").textContent = p ? top : "–";
  $("#p-conf").textContent = p ? pct(p.probs[top]) + " sure" : "";
  $("#ev-class").textContent = p ? st.evClass : "–";
  probRows.forEach((b, d) => {
    b.classList.toggle("top", d === top);
    b.setAttribute("aria-pressed", p && d === st.evClass);
    b.querySelector("i").style.width = p ? pct(p.probs[d]) : "0";
    b.querySelector(".p").textContent = p ? pct(p.probs[d]) : "–";
  });
  const ev = $("#evidence");
  if (p) paint28(ev, p.evidence[st.evClass], div); else ev.getContext("2d").clearRect(0, 0, 28, 28);
  evTiles.forEach((e, d) => {
    e.setAttribute("aria-pressed", p && d === st.evClass);
    const cv = e.firstChild;
    if (p) paint28(cv, p.evidence[d], div); else cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
  });
}

async function loadSamples() {
  const list = await (await fetch("/api/samples?n=24")).json(), el = $("#samples");
  el.innerHTML = "";
  for (const s of list) {
    const b = document.createElement("button"), px = Array.from(bytes(s.img), (v) => v / 255);
    b.className = "tile"; b.title = `Test image #${s.i}, labelled ${s.y}`;
    b.append(paint28(document.createElement("canvas"), px, gray));
    b.onclick = () => useSample(px, `test #${s.i} · labelled ${s.y}`);
    el.append(b);
  }
}
$("#shuffle").onclick = loadSamples;
[...$("#field-mode").children].forEach((b, i) => (b.onclick = () => {
  st.fieldDelta = i === 1;
  [...$("#field-mode").children].forEach((x, j) => x.setAttribute("aria-pressed", j === i));
  drawFields();
}));

async function loadModels() {
  const list = await (await fetch("/api/models")).json(), sel = $("#model-pick");
  sel.innerHTML = list.length ? list.map((m) => `<option value="${m.name}">${m.name.slice(6, 14)}… · ${new Date(m.time * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</option>`).join("")
    : `<option value="">none in trained-models/ yet</option>`;
  sel.disabled = !list.length;
  st.model = list.some((m) => m.name === st.model) ? st.model : list[0]?.name ?? null;
  sel.value = st.model ?? "";
  predict();
}
$("#model-pick").onchange = (e) => { st.model = e.target.value; predict(); };

// ---------- controls + config ----------
const LR = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1];
const BS = [1, 10, 20, 32, 50, 64, 100, 128, 200, 256, 500, 1000];
const getKey = (k) => k.split(".").reduce((o, p) => o[p], st.config);

function renderControls() {
  const s = st.status, cfg = st.config, busy = s.mode === "running" || s.mode === "paused";
  $("#play-icon").setAttribute("d", s.mode === "running" ? "M7 5h4v14H7zM13 5h4v14h-4z" : "M8 5v14l11-7z");
  $("#play").setAttribute("aria-label", s.mode === "running" ? "Pause" : "Train");
  $("#play").classList.toggle("on", s.mode === "running");
  const total = s.runs * s.epochs * s.batches, doneB = s.mode === "done" ? total : (s.run * s.epochs + s.epoch) * s.batches + s.batch;
  $("#s-run").innerHTML = `${s.run + 1}<span class="of">/${s.runs}</span>`;
  $("#s-epoch").innerHTML = `${s.epoch + 1}<span class="of">/${s.epochs}</span>`;
  $("#s-batch").innerHTML = `${String(s.batch).padStart(String(s.batches).length, "0")}<span class="of">/${s.batches}</span>`;
  $("#s-bar").style.width = pct(doneB / total);
  $("#s-sps").innerHTML = s.mode === "running" && s.sps ? `${(s.sps / 1000).toFixed(1)}k<span class="of"> img/s</span>` : "–";
  const eta = s.eta;
  $("#s-eta").textContent = s.mode === "done" ? "done" : s.mode === "paused" ? "paused" : eta ? (eta > 3600 ? `${(eta / 3600).toFixed(1)}h` : eta > 60 ? `${Math.floor(eta / 60)}m ${Math.round(eta % 60)}s` : `${Math.round(eta)}s`) + " left" : "images / sec";

  for (const el of document.querySelectorAll("[data-key]")) {
    const v = getKey(el.dataset.key);
    if (el.tagName === "SELECT") {
      const opts = [...new Set([...(el.id === "c-lr" ? LR : BS), v])].sort((a, b) => a - b);
      if (el.options.length !== opts.length || ![...el.options].every((o, i) => +o.value === opts[i]))
        el.innerHTML = opts.map((o) => `<option value="${o}">${o}</option>`).join("");
    }
    if (document.activeElement !== el) el.value = v;
    el.disabled = busy && el.dataset.key !== "training.learning_rate";
    el.title = el.disabled ? "Locked while training. Reset to change." : "";
  }

  const layers = cfg.model.hidden_layers, key = JSON.stringify(layers) + busy, arch = $("#arch");
  if (arch.dataset.key !== key) {
    arch.dataset.key = key;
    arch.innerHTML = `<span class="fixed" title="input pixels">784</span>`;
    layers.forEach((n, i) => {
      const el = document.createElement("span"); el.className = "layer";
      el.innerHTML = `<input type="number" min="1" max="1024" value="${n}" aria-label="Neurons in hidden layer ${i + 1}" ${busy ? "disabled" : ""}><button class="x" aria-label="Remove hidden layer ${i + 1}" ${busy ? "disabled" : ""}>×</button>`;
      el.querySelector("input").onchange = (e) => setLayers(layers.map((m, j) => (j === i ? Math.round(+e.target.value) : m)));
      el.querySelector("button").onclick = () => setLayers(layers.filter((_, j) => j !== i));
      arch.insertAdjacentHTML("beforeend", `<span class="arrow">→</span>`); arch.append(el);
    });
    arch.insertAdjacentHTML("beforeend", `<span class="arrow">→</span><span class="fixed" title="digits">10</span>`);
    const add = document.createElement("button"); add.className = "add"; add.textContent = "+ layer"; add.disabled = busy || layers.length >= 6;
    add.title = busy ? "Locked while training. Reset to change." : "Add a hidden layer";
    add.onclick = () => setLayers([...layers, layers.at(-1) ? Math.max(8, layers.at(-1) >> 1) : 64]);
    arch.append(add);
  }

  const k = st.snap ? st.snap.fields.length : 0, seg = $("#field-layers");
  if (seg.childElementCount !== k) {
    seg.innerHTML = "";
    for (let i = 0; i < k; i++) {
      const b = document.createElement("button"); b.textContent = i === k - 1 ? "Output" : `Hidden ${i + 1}`;
      b.onclick = () => { st.fieldLayer = i; renderControls(); drawFields(); };
      seg.append(b);
    }
  }
  st.fieldLayer = Math.min(st.fieldLayer, k - 1);
  [...seg.children].forEach((b, i) => b.setAttribute("aria-pressed", i === st.fieldLayer));
}

function setLayers(layers) { sendConfig({ model: { hidden_layers: layers } }); }
async function sendConfig(patch) {
  try { st.config = await post("/api/config", patch); }
  catch (err) { toast(err.message); }
  renderControls();
}
for (const el of document.querySelectorAll("[data-key]")) {
  el.addEventListener("change", () => {
    const [sec, key] = el.dataset.key.split("."), v = +el.value;
    if (!Number.isFinite(v)) return renderControls();
    sendConfig({ [sec]: { [key]: v } });
  });
}

const control = (action) => post("/api/control", { action }).catch((err) => toast(err.message));
$("#play").onclick = () => control(st.status?.mode === "running" ? "pause" : "play");
$("#step").onclick = () => control("step");
$("#reset").onclick = () => {
  const s = st.status, progress = (s.mode === "running" || s.mode === "paused") && (s.run || s.epoch || s.batch);
  if (progress && !confirm("Throw away the current training and start from new random weights?")) return;
  control("reset");
};
addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea")) return;
  if (e.code === "Space") { e.preventDefault(); $("#play").click(); }
  if (e.code === "ArrowRight") { e.preventDefault(); control("step"); }
});

function showView(v) {
  st.view = v;
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", b.dataset.view === v);
  $("#view-train").hidden = v !== "train"; $("#view-test").hidden = v !== "test";
  tip(null);
  draw();
  if (v === "test") loadModels();  // re-read trained-models/ every time the tab opens
}
for (const b of document.querySelectorAll(".tabs button")) b.onclick = () => showView(b.dataset.view);

// ---------- hover ----------
function hitAt(list, e) {
  const r = e.target.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  return list?.find((h) => x >= h.x && x <= h.x + h.w && y >= h.y && y <= h.y + h.h);
}
$("#net").addEventListener("mousemove", (e) => {
  const h = st.geo.net && radialHit(st.geo.net, e), hv = h?.kind === "neuron" ? h : null;
  if ((hv && hv.ring + ":" + hv.j) !== (st.hover.net && st.hover.net.ring + ":" + st.hover.net.j)) { st.hover.net = hv; drawNet(); }
  h ? neuronTip(e, h) : tip(e);
});
$("#net").addEventListener("mouseleave", () => { st.hover.net = null; drawNet(); });
$("#fields").addEventListener("mousemove", (e) => { const h = hitAt(st.hits.fields, e); h ? neuronTip(e, h) : tip(e); });
$("#confusion").addEventListener("mousemove", (e) => {
  const h = hitAt(st.hits.conf, e);
  if (!h) return tip(e);
  tip(e, h.t === h.p ? `<b>${h.t}</b> recognised correctly<br><span class="mono">${h.n}</span> <span class="k">times ·</span> <span class="mono">${pct(h.r)}</span> <span class="k">recall</span>`
    : `<b>${h.t}</b> <span class="k">mistaken for</span> <b style="color:var(--neg)">${h.p}</b><br><span class="mono">${h.n}</span> <span class="k">times ·</span> <span class="mono">${pct(h.r)}</span> <span class="k">of all ${h.t}s</span>`);
});
for (const [id, key] of [["#chart-loss", "loss"], ["#chart-err", "err"]]) {
  const cv = $(id);
  cv.addEventListener("mousemove", (e) => {
    st.hover[id] = e.clientX - cv.getBoundingClientRect().left; drawChart(id, key);
    const p = st.hits[id]; if (!p) return;
    tip(e, `<span class="k">epoch</span> <span class="mono">${p.x.toFixed(2)}</span> · <span class="k">run</span> <span class="mono">${p.run + 1}</span><br>` +
      (key === "loss" ? `test <span class="mono">${p.testLoss.toFixed(4)}</span> · train <span class="mono">${p.trainLoss.toFixed(4)}</span>`
        : `test <span class="mono">${pct(1 - p.testAcc, 2)}</span> · train <span class="mono">${pct(1 - p.trainAcc, 2)}</span> error`) +
      `<br><span class="k">lr</span> <span class="mono">${p.lr}</span>`);
  });
  cv.addEventListener("mouseleave", () => { st.hover[id] = null; drawChart(id, key); tip(); });
}
for (const id of ["#net", "#fields", "#confusion"]) $(id).addEventListener("mouseleave", () => tip());

// ---------- render + live stream ----------
let frame = 0;
function draw() {
  if (frame) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    if (!st.snap) return;
    if (st.view === "train") { drawNet(); drawFields(); drawConfusion(); drawHealth(); drawMistakes(); drawKpis(); drawChart("#chart-loss", "loss"); drawChart("#chart-err", "err"); drawDigits(); }
    else drawTest();
  });
}

function apply(m) {
  st.config = m.config; st.status = m.status;
  if (m.status.session !== st.session) { st.session = m.status.session; st.history = []; st.lastId = 0; }
  if (m.point.id > st.lastId) { st.history.push(m.point); st.lastId = m.point.id; }
  st.snap = m.snap;
  st.fields = m.snap.fields.map((f) => signed(f.data));
  st.deltas = m.snap.fields.map((f) => signed(f.delta));
  st.weights = m.snap.weights.map((w) => ({ shape: w.shape, data: signed(w.data) }));
  if (m.status.saved && m.status.saved !== st.saved) {
    if (st.saved !== undefined) toast(`Best of ${m.status.runScores.length} runs saved to trained-models/${m.status.saved}`);
    loadModels();
  }
  st.saved = m.status.saved;
  renderControls();
  draw();
}

async function connect() {
  const d = await (await fetch("/api/state")).json();
  st.session = d.msg.status.session; st.saved = d.msg.status.saved; st.history = d.history; st.lastId = d.history.at(-1)?.id || 0;
  apply(d.msg);
  const es = new EventSource("/api/stream");
  es.onopen = () => { $("#conn").classList.add("live"); $("#conn-label").textContent = "live"; };
  es.onerror = () => { $("#conn").classList.remove("live"); $("#conn-label").textContent = "reconnecting"; };
  es.onmessage = (e) => apply(JSON.parse(e.data));
}

addEventListener("resize", draw);
connect().catch(() => toast("Can't reach the server. Is `python app.py` running?"));
loadSamples();
loadModels();
drawTest();
