// Slide deck logic: number rendering from data.json, tables, maps, animations, reveal setup.
// All numbers on slides come from DATA / CFG (no hand-typed results).
(() => {
"use strict";
// ---- presentation-only tuning constants: layout/animation/colour parameters, NOT results or thresholds.
// Deliberate exception to the "constants live in src/config.py" rule (they affect only how the slides look). ----
const UI = {
  STEP_COUNT: 20,        // key presses to run animation 1 to the end (batch = total / this)
  PLAY_MS: 6000,         // auto-play duration of animation 1
  ZOOM_DIVERGE_M: 800,   // anim-routes: a route cell counts as "diverged" beyond this distance (m) from the dir route
  ZOOM_PAD_M: 4000,      // anim-routes: padding around the diverging stretch (m)
  ARROW_MIN_STRENGTH: 0.5, // anim-routes: draw direction arrows only where direction strength s >= this
  ARROW_MIN_FREQ: 0.12,    // ... and frequency f >= this
  GRID_ARROW_STRIDE: 4,  // s-grid overview map: draw an arrow every N cells (rows and cols)
  GRID_ARROW_MIN_STRENGTH: 0.7, // s-grid: s threshold for arrows
  RAMP: [[253, 224, 170], [240, 140, 90], [190, 60, 100], [110, 30, 110], [30, 10, 60]], // f 0..1, readable on white
  GRID_ZOOM_FRAC: 0.4,   // s-grid inset: lower fraction of the anim-routes corridor crop (bigger arrows)
  SENS_COLORS: { "S->N": "#0072B2", "N->S": "#009E73", "WEST": "#D55E00", "ALL": "#111111" }, // s-sens chart lines
  CLOSED_FILL: "#f4cf86", FRONTIER_FILL: "#c4440b", WATER_FILL: "#dce9f2",
};
const GROUP_LABEL = { "S->N": "S→N", "N->S": "N→S", "WEST": "WEST", "ALL": "Tümü" };
const METHOD_LABEL = { astar: "A*", astar_freq: "A* + frekans", astar_freq_dir: "A* + frekans + yön" };
const METHOD_SHORT = { astar: "A*", astar_freq: "A*+f", astar_freq_dir: "A*+f+y" };
const METHOD_CLASS = { astar: "astar", astar_freq: "freq", astar_freq_dir: "dir" };
const MONTHS_SHORT = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"];
const MONTHS_LONG = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"];
const COLOR = CFG.METHOD_COLORS;
const GROUPS = ["S->N", "N->S", "WEST"];

// ------------------------------------------------------------------ formatting (Turkish)
const dec = (v, d) => v.toFixed(d).replace(".", ",");
function intTr(v) {
  const s = String(Math.round(v));
  return s.length > 4 ? s.replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f") : s;
}
function pTr(p) {
  if (p >= 0.01) return dec(Number(p.toPrecision(2)), p >= 0.1 ? 2 : 3);
  const [m, e] = p.toExponential(1).split("e");
  return `${m.replace(".", ",")}·10<sup>−${Math.abs(parseInt(e, 10))}</sup>`;
}
const parseDay = s => { const [y, m, d] = s.slice(0, 10).split("-").map(Number); return { y, m, d }; };
function fmt(v, f) {
  switch (f) {
    case "d0": return dec(v, 0);
    case "d1": return dec(v, 1);
    case "d2": return dec(v, 2);
    case "d3": return dec(v, 3);
    case "int": return intTr(v);
    case "mil": return dec(v / 1e6, 1);
    case "mil2": return dec(v / 1e6, 2);
    case "pct": return String(Math.round(v * 100));
    case "p": return pTr(v);
    case "dd": return String(parseDay(v).d);
    case "dm": { const t = parseDay(v); return `${t.d} ${MONTHS_SHORT[t.m - 1]}`; }
    case "dmy": { const t = parseDay(v); return `${t.d} ${MONTHS_LONG[t.m - 1]} ${t.y}`; }
    default: return String(v);
  }
}

// ------------------------------------------------------------------ data lookup
const H = (g, m) => DATA.holdout_by_group.find(r => r.group === g && r.method === m);
const dayKey = s => s.slice(0, 10);
function resolve(path) {
  const a = path.split(":");
  switch (a[0]) {
    case "h": return H(a[1], a[2])[a[3]];
    case "meta": return DATA.holdout_meta[a[1]];
    case "cand": return DATA.holdout_meta.candidates[a[1]];
    case "cnt": return a[1] === "n_pairs" ? DATA.holdout_counts.n_pairs : DATA.holdout_counts.per_group[a[1]];
    case "water": return a[1] === "train" ? DATA.water_cells_train : a[1] === "full" ? DATA.water_cells_full : DATA.water_cells_full - DATA.water_cells_train;
    case "fun": return DATA.funnel.find(r => r.step === a[1])[a[2]];
    case "raw": return DATA.ingest.reduce((s, r) => s + r.raw_rows, 0);
    case "sum": return DATA.summary.find(r => r.method === a[1])[a[2]];
    case "drop": { const b = H(a[1], "astar").frechet_km_median; return (b - H(a[1], a[2]).frechet_km_median) / b; }
    case "pathup": { const b = H(a[1], "astar").path_km_median; return (H(a[1], a[2]).path_km_median - b) / b; }
    case "ex": return DATA.holdout_example.m[a[1]][a[2]];
    case "hand": return DATA.hand_calc[+a[1]][a[2]];
    case "sens": return DATA.holdout_sens.find(r => r.group === a[1] && r.alpha_dir === +a[2])[a[3]];
    case "cfg": { let v = CFG; for (const k of a.slice(1)) v = v[k]; return v; }
    case "day": {
      if (a[1] === "n_days") return DATA.ingest.length;
      const ds = DATA.ingest.map(r => r.date);
      if (a[1] === "train_start") return ds[0];
      if (a[1] === "train_end") return dayKey(DATA.holdout_meta.train_end);
      if (a[1] === "data_start") return CFG.START_DATE;
      if (a[1] === "data_end") return CFG.END_DATE;
      if (a[1] === "test_days") return ds.filter(d => d >= dayKey(DATA.holdout_meta.test_start)).length;
      if (a[1] === "train_days") return ds.filter(d => d <= dayKey(DATA.holdout_meta.train_end)).length;
      break;
    }
  }
  throw new Error("bad data-num path " + path);
}
const N = (path, f) => `<span data-num="${path}" data-fmt="${f}"></span>`;
const RAW = (text, raw) => `<span data-raw="${raw}">${text}</span>`;
function fillNumbers(root) {
  root.querySelectorAll("[data-num]").forEach(el => {
    const v = resolve(el.dataset.num);
    el.dataset.raw = String(v);
    el.innerHTML = fmt(v, el.dataset.fmt);
  });
}
const wlt = (g, m) => ["wins", "ties", "losses"].map(k => N(`h:${g}:${m}:${k}`, "int")).join("–");
const wltRaw = (g, m) => ["wins", "ties", "losses"].map(k => H(g, m)[k]).join("/");
const dot = m => `<span class="dot" style="background:${COLOR[m]}"></span>`;

// ------------------------------------------------------------------ tables
function buildTables() {
  // hand calculation (s-cost) + Core.edgeCost check
  const LAB = { "dense same direction": "yoğun, aynı yön", "dense opposite": "yoğun, ters yön", "sparse": "seyrek" };
  let rows = "";
  DATA.hand_calc.forEach((r, i) => {
    const dth = Math.acos(1 - 2 * r.pen) * 180 / Math.PI;
    const c = Core.edgeCost(r.step, r.freq, 1, 0, dth, r.alpha_freq, r.alpha_dir);
    if (Math.abs(c - r.cost) > 1e-6 * r.cost) console.error("hand_calc mismatch", r, c);
    rows += `<tr><td>${LAB[r.label] || r.label}</td><td>${N(`hand:${i}:freq`, "d1")}</td><td>${N(`hand:${i}:pen`, "d1")}</td><td class="m">${N(`hand:${i}:cost`, "d0")}</td></tr>`;
  });
  document.getElementById("tbl-hand").innerHTML =
    `<tr><th>durum</th><th>f</th><th>p</th><th>maliyet c (m)</th></tr>${rows}`;

  // main result (s-result)
  let r8 = `<tr><th rowspan="2">grup</th><th colspan="2">medyan Fréchet (km)</th><th rowspan="2">K–B–Y</th><th rowspan="2">p</th></tr>
    <tr><th>${dot("astar")}A*</th><th>${dot("astar_freq_dir")}A*+f+y</th></tr>`;
  for (const g of [...GROUPS, "ALL"]) {
    const m = "astar_freq_dir", p = H(g, m).wilcoxon_p;
    r8 += `<tr class="${g === "ALL" ? "total" : ""}"><td>${GROUP_LABEL[g]}</td>
      <td>${N(`h:${g}:astar:frechet_km_median`, "d2")}</td><td>${N(`h:${g}:${m}:frechet_km_median`, "d2")}</td>
      <td data-raw="${wltRaw(g, m)}">${wlt(g, m)}</td><td>${N(`h:${g}:${m}:wilcoxon_p`, "p")}</td></tr>`;
  }
  document.getElementById("tbl-result").innerHTML = r8;
  document.getElementById("insample-line").innerHTML =
    `in-sample (eski ${N("sum:astar:n_pairs", "int")} çift, grid test izlerini de içeriyordu) referans: medyan ${N("sum:astar:frechet_km_median", "d2")} → ${N("sum:astar_freq_dir:frechet_km_median", "d2")} km (A* → A* + frekans + yön)`;

  // frequency only (s-freq)
  let r9 = `<tr><th>grup</th><th>${dot("astar")}A*</th><th>${dot("astar_freq")}A* + frekans</th><th>fark (km)</th><th>K–B–Y</th><th>p</th></tr>`;
  for (const g of [...GROUPS, "ALL"]) {
    const b = H(g, "astar").frechet_km_median, f = H(g, "astar_freq").frechet_km_median, df = f - b;
    const cls = df > 0 ? "bad" : "good";
    r9 += `<tr class="${g === "ALL" ? "total" : ""}"><td>${GROUP_LABEL[g]}</td>
      <td>${N(`h:${g}:astar:frechet_km_median`, "d2")}</td><td>${N(`h:${g}:astar_freq:frechet_km_median`, "d2")}</td>
      <td class="${cls}" data-raw="${df}">${df > 0 ? "+" : "−"}${dec(Math.abs(df), 2)}</td>
      <td data-raw="${wltRaw(g, "astar_freq")}">${wlt(g, "astar_freq")}</td><td>${N(`h:${g}:astar_freq:wilcoxon_p`, "p")}</td></tr>`;
  }
  document.getElementById("tbl-freq").innerHTML = r9;
  const word = g => H(g, "astar_freq").frechet_km_median > H(g, "astar").frechet_km_median
    ? `<b>kötüleşti</b>` : `<b class="g">iyileşti</b>`;
  document.getElementById("freq-callout").innerHTML =
    `${GROUP_LABEL["S->N"]}: ${N("h:S->N:astar:frechet_km_median", "d2")} → ${N("h:S->N:astar_freq:frechet_km_median", "d2")} km, ${word("S->N")} (p = ${N("h:S->N:astar_freq:wilcoxon_p", "p")}) · ` +
    `WEST: ${N("h:WEST:astar:frechet_km_median", "d2")} → ${N("h:WEST:astar_freq:frechet_km_median", "d2")} km, ${word("WEST")}`;

  // timeline + chips (s-split)
  const trainEnd = dayKey(DATA.holdout_meta.train_end), days = DATA.ingest.map(r => r.date);
  const nTrain = days.filter(d => d <= trainEnd).length, nTest = days.length - nTrain;
  const tl = document.getElementById("timeline");
  tl.innerHTML = days.map(d => `<div class="day ${d <= trainEnd ? "train" : "test"}" data-raw="${d}">${fmt(d, "dm")}</div>`).join("") +
    `<div class="brk train" style="grid-column:1 / span ${nTrain}">eğitim (grid)</div>` +
    `<div class="brk test" style="grid-column:${nTrain + 1} / span ${nTest}">test (çiftler)</div>`;
  document.getElementById("group-chips").innerHTML = GROUPS.map(g =>
    `<span class="chip">${GROUP_LABEL[g]}: ${N("cand:" + g, "int")} aday → ${N("cnt:" + g, "int")}</span>`).join("");
}

// ------------------------------------------------------------------ maps
const grid = Core.buildGrid(DATA.holdout_grid);
const EX = DATA.holdout_example;
const gridBounds = [0, 0, grid.nCols * grid.cell, grid.nRows * grid.cell];

function fitBounds(b, aspect) {
  let [x0, y0, x1, y1] = b; const w = x1 - x0, h = y1 - y0, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  let nw = w, nh = h;
  if (w / h < aspect) nw = h * aspect; else nh = w / aspect;
  return [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2];
}
class MapView {
  constructor(canvas, bounds) {
    this.cv = canvas; this.ctx = canvas.getContext("2d");
    this.b = fitBounds(bounds, canvas.width / canvas.height);
    this.s = canvas.width / (this.b[2] - this.b[0]);
    this.k = canvas.width / parseFloat(getComputedStyle(canvas).width) || 2;
  }
  X(x) { return (x - this.b[0]) * this.s; }
  Y(y) { return this.cv.height - (y - this.b[1]) * this.s; }
  clear() { this.ctx.fillStyle = "#fff"; this.ctx.fillRect(0, 0, this.cv.width, this.cv.height); }
  cell(k, fill) {
    const c = grid.cell, col = k % grid.nCols, row = Math.floor(k / grid.nCols);
    const x0 = col * c, y0 = row * c;
    if (x0 + c < this.b[0] || x0 > this.b[2] || y0 + c < this.b[1] || y0 > this.b[3]) return;
    this.ctx.fillStyle = fill;
    this.ctx.fillRect(this.X(x0), this.Y(y0 + c), c * this.s + 0.6, c * this.s + 0.6);
  }
  water(shade) {
    for (let i = 0; i < DATA.holdout_grid.w_idx.length; i++) {
      const k = DATA.holdout_grid.w_idx[i];
      let fill = UI.WATER_FILL;
      if (shade) { const f = Math.min(1, DATA.holdout_grid.w_freq[i]); fill = mix([230, 238, 244], [120, 156, 184], f); }
      this.cell(k, fill);
    }
  }
  line(pts, color, w, halo) {
    const ctx = this.ctx; ctx.lineJoin = "round"; ctx.lineCap = "round";
    const trace = () => { ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(this.X(p[0]), this.Y(p[1])) : ctx.moveTo(this.X(p[0]), this.Y(p[1])))); };
    if (halo) { trace(); ctx.strokeStyle = "#fff"; ctx.lineWidth = (w + 5) * this.k; ctx.stroke(); }
    trace(); ctx.strokeStyle = color; ctx.lineWidth = w * this.k; ctx.stroke();
  }
  dot(p, r, fill, stroke) {
    const ctx = this.ctx; ctx.beginPath(); ctx.arc(this.X(p[0]), this.Y(p[1]), r * this.k, 0, 7);
    ctx.fillStyle = fill; ctx.fill(); ctx.lineWidth = 3 * this.k; ctx.strokeStyle = stroke; ctx.stroke();
  }
  label(text, p, dx, dy) {
    const ctx = this.ctx; ctx.font = `600 ${24 * this.k}px 'Source Sans Pro', sans-serif`;
    ctx.lineWidth = 6 * this.k; ctx.strokeStyle = "#fff"; ctx.fillStyle = "#111";
    ctx.strokeText(text, this.X(p[0]) + dx * this.k, this.Y(p[1]) + dy * this.k);
    ctx.fillText(text, this.X(p[0]) + dx * this.k, this.Y(p[1]) + dy * this.k);
  }
  arrows(o = {}) {
    // o: minS, minF, stride (cells), maxPx (css px), width (css px), halo (white outline), color
    const G = DATA.holdout_grid, ctx = this.ctx, nc = grid.nCols;
    const minS = o.minS ?? UI.ARROW_MIN_STRENGTH, minF = o.minF ?? UI.ARROW_MIN_FREQ, stride = o.stride || 1;
    const L = Math.min(grid.cell * this.s * 0.8, (o.maxPx || 22) * this.k), col = o.color || "rgba(20,35,50,0.55)";
    const draw = (x0, y0, x1, y1, ux, uy, hl) => {
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - hl * (ux * 0.87 - uy * 0.5), y1 - hl * (uy * 0.87 + ux * 0.5));
      ctx.lineTo(x1 - hl * (ux * 0.87 + uy * 0.5), y1 - hl * (uy * 0.87 - ux * 0.5));
      ctx.closePath(); ctx.fill();
    };
    const items = [];
    for (let i = 0; i < G.w_idx.length; i++) {
      if (G.w_dir[i] === null || G.w_str[i] < minS || G.w_freq[i] < minF) continue;
      const k = G.w_idx[i];
      if (stride > 1 && (k % nc % stride || Math.floor(k / nc) % stride)) continue;
      const [cx, cy] = Core.cellCenter(grid, k);
      if (cx < this.b[0] || cx > this.b[2] || cy < this.b[1] || cy > this.b[3]) continue;
      const th = G.w_dir[i] * Math.PI / 180, ux = Math.sin(th), uy = -Math.cos(th); // canvas y down
      const px = this.X(cx), py = this.Y(cy);
      items.push([px - ux * L / 2, py - uy * L / 2, px + ux * L / 2, py + uy * L / 2, ux, uy]);
    }
    const passes = o.halo ? [["#fff", (o.width || 2) + 3.5], [col, o.width || 2]] : [[col, o.width || 2]];
    for (const [c, w] of passes) {
      ctx.strokeStyle = c; ctx.fillStyle = c; ctx.lineWidth = w * this.k; ctx.lineJoin = "round";
      for (const it of items) draw(it[0], it[1], it[2], it[3], it[4], it[5], L * (c === "#fff" ? 0.5 : 0.4));
    }
  }
  waterFreq() {
    const G = DATA.holdout_grid;
    for (let i = 0; i < G.w_idx.length; i++) this.cell(G.w_idx[i], rampColor(G.w_freq[i]));
  }
  rect(b, color, w) {
    const ctx = this.ctx; ctx.strokeStyle = color; ctx.lineWidth = w * this.k;
    ctx.strokeRect(this.X(b[0]), this.Y(b[3]), (b[2] - b[0]) * this.s, (b[3] - b[1]) * this.s);
  }
}
function rampColor(f) {
  const R = UI.RAMP, x = Math.min(Math.max(f, 0), 1) * (R.length - 1), i = Math.min(Math.floor(x), R.length - 2);
  return mix(R[i], R[i + 1], x - i);
}
const mix = (a, b, t) => `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
const cellsToPts = cells => [EX.start, ...cells.map(k => Core.cellCenter(grid, k)), EX.end];
const ROUTE_COLOR = { astar: COLOR.astar, astar_freq: COLOR.astar_freq, astar_freq_dir: COLOR.astar_freq_dir };

function drawEndpoints(v) {
  v.dot(EX.start, 9, "#111", "#fff"); v.dot(EX.end, 9, "#fff", "#111");
  v.label("başlangıç", EX.start, 18, 6); v.label("hedef", EX.end, 18, 6);
}

// s-ais: region inset (train-grid water cells)
function drawRegion() {
  const v = new MapView(document.getElementById("cv-region"), gridBounds);
  v.clear(); v.water(false);
}

// s-sens: alpha_d sensitivity chart (median Frechet vs alpha_d), canvas drawn with the web font
function drawSens() {
  const cv = document.getElementById("cv-sens"), ctx = cv.getContext("2d"), k = cv.width / 1100;
  const groups = [...GROUPS, "ALL"], alphas = [...new Set(DATA.holdout_sens.map(r => r.alpha_dir))].sort((a, b) => a - b);
  const val = (g, al) => DATA.holdout_sens.find(r => r.group === g && r.alpha_dir === al).frechet_km_median;
  const ymax = Math.ceil(Math.max(...groups.flatMap(g => alphas.map(al => val(g, al)))) * 2) / 2;
  const L = 110 * k, R = cv.width - 30 * k, T = 24 * k, B = cv.height - 100 * k;
  const amax = Math.max(...alphas), X = (i, al = alphas[i]) => L + (R - L) * (0.04 + 0.92 * al / amax), Y = v => B - (B - T) * v / ymax;
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.font = `${24 * k}px 'Source Sans Pro', sans-serif`; ctx.fillStyle = "#222"; ctx.strokeStyle = "#c3ccd3"; ctx.lineWidth = 1.5 * k;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let v = 0; v <= ymax + 1e-9; v += 0.5) { ctx.beginPath(); ctx.moveTo(L, Y(v)); ctx.lineTo(R, Y(v)); ctx.stroke(); ctx.fillText(dec(v, 1), L - 14 * k, Y(v)); }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  alphas.forEach((al, i) => ctx.fillText(dec(al, 1), X(i), B + 14 * k));
  ctx.fillText("α_d (yön ağırlığı)", (L + R) / 2, B + 56 * k);
  ctx.save(); ctx.translate(26 * k, (T + B) / 2); ctx.rotate(-Math.PI / 2); ctx.textBaseline = "middle"; ctx.fillText("medyan Fréchet (km)", 0, 0); ctx.restore();
  for (const g of groups) {
    const col = UI.SENS_COLORS[g]; ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = (g === "ALL" ? 6 : 3.5) * k; ctx.lineJoin = "round";
    ctx.beginPath(); alphas.forEach((al, i) => (i ? ctx.lineTo(X(i), Y(val(g, al))) : ctx.moveTo(X(i), Y(val(g, al))))); ctx.stroke();
    alphas.forEach((al, i) => { ctx.beginPath(); ctx.arc(X(i), Y(val(g, al)), (g === "ALL" ? 9 : 7) * k, 0, 7); ctx.fill(); });
  }
}
document.getElementById("sens-legend").innerHTML = [...GROUPS, "ALL"].map(g =>
  `<li><span class="line" style="background:${UI.SENS_COLORS[g]}"></span>${GROUP_LABEL[g]}</li>`).join("");

// s-problem
function drawProblem() {
  const v = new MapView(document.getElementById("cv-problem"), gridBounds);
  v.clear(); v.water(false);
  v.line(EX.real, "#111", 4.5, true);
  v.line(cellsToPts(EX.routes.astar), ROUTE_COLOR.astar, 6, true);
  drawEndpoints(v);
}

// ------------------------------------------------------------------ anim-astar: step-wise A* (mirrors Core.astar)
class MinHeap {
  constructor() { this.a = []; }
  lt(x, y) { return x[0] < y[0] || (x[0] === y[0] && (x[1] < y[1] || (x[1] === y[1] && x[2] < y[2]))); }
  push(v) { const a = this.a; a.push(v); let i = a.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (!this.lt(a[i], a[p])) break; [a[i], a[p]] = [a[p], a[i]]; i = p; } }
  pop() { const a = this.a, top = a[0], last = a.pop();
    if (a.length) { a[0] = last; let i = 0;
      for (;;) { const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < a.length && this.lt(a[l], a[m])) m = l; if (r < a.length && this.lt(a[r], a[m])) m = r;
        if (m === i) break; [a[i], a[m]] = [a[m], a[i]]; i = m; } }
    return top; }
  get size() { return this.a.length; }
}
const NB = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];
class StepAstar {
  constructor(g, start, goal, af, ad) {
    this.g = g; this.goal = goal; this.af = af; this.ad = ad;
    const D2R = Math.PI / 180, C = g.cell;
    this.moves = NB.map(([dr, dc]) => [dr, dc, C * Math.hypot(dr, dc), ((Math.atan2(dc, dr) / D2R) % 360 + 360) % 360]);
    this.gr = Math.floor(goal / g.nCols); this.gc = goal % g.nCols;
    this.best = new Float64Array(g.n).fill(Infinity); this.parent = new Int32Array(g.n).fill(-1);
    this.closed = new Uint8Array(g.n); this.open = new Uint8Array(g.n);
    this.order = []; this.heap = new MinHeap(); this.done = false; this.path = null; this.cur = -1;
    this.best[start] = 0; this.open[start] = 1;
    this.heap.push([this.h(Math.floor(start / g.nCols), start % g.nCols), 0, start]);
  }
  h(r, c) { return this.g.cell * Math.hypot(r - this.gr, c - this.gc); }
  step() { // expand one node; returns false when finished
    const g = this.g, nc = g.nCols, nr = g.nRows;
    while (this.heap.size) {
      const [, gv, cur] = this.heap.pop();
      if (this.closed[cur]) continue;
      this.closed[cur] = 1; this.open[cur] = 0; this.order.push(cur); this.cur = cur;
      if (cur === this.goal) {
        const path = [cur]; while (this.parent[path[path.length - 1]] >= 0) path.push(this.parent[path[path.length - 1]]);
        this.path = path.reverse(); this.done = true; return false;
      }
      const r = Math.floor(cur / nc), c = cur % nc;
      for (const [dr, dc, dist, bear] of this.moves) {
        const rr = r + dr, cc = c + dc;
        if (rr < 0 || rr >= nr || cc < 0 || cc >= nc) continue;
        const nx = rr * nc + cc;
        if (!g.water[nx] || this.closed[nx]) continue;
        const ng = gv + Core.edgeCost(dist, g.freq[nx], g.str[nx], g.mdir[nx], bear, this.af, this.ad);
        if (ng < this.best[nx]) { this.best[nx] = ng; this.parent[nx] = cur; this.open[nx] = 1; this.heap.push([ng + this.h(rr, cc), ng, nx]); }
      }
      return true;
    }
    this.done = true; return false;
  }
}

const A1 = {
  view: null, sa: null, total: 0, batch: 1, playing: false, raf: 0, last: 0, acc: 0, active: false,
  start: EX.routes.astar[0], goal: EX.routes.astar[EX.routes.astar.length - 1],
  init() {
    const ref = Core.astar(grid, this.start, this.goal, 0, 0);
    const sa = new StepAstar(grid, this.start, this.goal, 0, 0); while (sa.step());
    if (JSON.stringify(sa.path) !== JSON.stringify(ref.path) || JSON.stringify(sa.order) !== JSON.stringify(ref.order))
      console.error("StepAstar differs from Core.astar");
    this.total = ref.expanded; this.batch = Math.ceil(this.total / UI.STEP_COUNT);
    const tot = document.getElementById("anim-total"); tot.textContent = String(this.total); tot.dataset.raw = String(this.total);
    this.view = new MapView(document.getElementById("cv-anim"), gridBounds);
    document.getElementById("cv-anim").addEventListener("click", () => this.toggle());
    this.reset();
  },
  get done() { return this.sa.done; },
  reset(finished) {
    this.pause(); this.sa = new StepAstar(grid, this.start, this.goal, 0, 0);
    if (finished) while (this.sa.step());
    this.draw();
  },
  advance(n) { for (let i = 0; i < n && !this.sa.done; i++) this.sa.step(); this.draw(); },
  stepBatch() { this.pause(); this.advance(this.batch); },
  toggle() {
    if (this.playing) return this.pause();
    if (this.sa.done) this.reset(false);
    this.playing = true; this.last = null; this.acc = 0;
    const tick = t => {
      if (!this.playing) return;
      if (this.last === null) this.last = t;
      this.acc += this.total * (t - this.last) / UI.PLAY_MS; this.last = t;
      const n = Math.floor(this.acc); this.acc -= n;
      if (n) this.advance(n);
      if (this.sa.done) this.playing = false; else this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  },
  pause() { this.playing = false; cancelAnimationFrame(this.raf); },
  draw() {
    const v = this.view, sa = this.sa; v.clear(); v.water(false);
    for (const k of sa.order) v.cell(k, UI.CLOSED_FILL);
    const w = DATA.holdout_grid.w_idx;
    for (let i = 0; i < w.length; i++) if (sa.open[w[i]]) v.cell(w[i], UI.FRONTIER_FILL);
    if (sa.path) v.line(sa.path.map(k => Core.cellCenter(grid, k)), COLOR.astar, 7, true);
    else if (sa.cur >= 0) v.dot(Core.cellCenter(grid, sa.cur), 7, "#111", "#fff");
    v.dot(Core.cellCenter(grid, this.start), 9, "#111", "#fff"); v.dot(Core.cellCenter(grid, this.goal), 9, "#fff", "#111");
    const c = document.getElementById("anim-count"); c.textContent = String(sa.order.length); c.dataset.raw = String(sa.order.length);
  },
  enter(returning) { this.active = true; this.reset(returning); }, // returning: came back from the next slide -> finished state
  leave() { this.active = false; this.pause(); },
};

// ------------------------------------------------------------------ anim-routes: three routes as fragments
// corridor crop where plain-frequency routing leaves the dir route (two opposite lanes); shared by s-grid and anim-routes
function zoomBounds() {
  const dir = EX.routes.astar_freq_dir.map(k => Core.cellCenter(grid, k));
  const far = EX.routes.astar_freq.map(k => Core.cellCenter(grid, k))
    .filter(p => Math.min(...dir.map(q => Math.hypot(p[0] - q[0], p[1] - q[1]))) > UI.ZOOM_DIVERGE_M);
  if (!far.length) return gridBounds;
  const pad = UI.ZOOM_PAD_M, xs = far.map(p => p[0]), ys = far.map(p => p[1]);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) + pad, Math.max(...ys) + pad];
}

// s-grid: train-grid frequency map + zoomed corridor with large direction arrows
const GridSlide = {
  draw() {
    const main = new MapView(document.getElementById("cv-grid"), gridBounds);
    main.clear(); main.waterFreq();
    main.arrows({ minS: UI.GRID_ARROW_MIN_STRENGTH, minF: UI.ARROW_MIN_FREQ, stride: UI.GRID_ARROW_STRIDE, maxPx: 12, width: 1.6, halo: true, color: "#111" });
    const full = zoomBounds(), zb = [full[0], full[1], full[2], full[1] + (full[3] - full[1]) * UI.GRID_ZOOM_FRAC];
    const zoom = new MapView(document.getElementById("cv-grid-zoom"), zb);
    main.rect(zoom.b, "#0b4f6c", 3.5);
    zoom.clear(); zoom.waterFreq();
    zoom.arrows({ minS: UI.GRID_ARROW_MIN_STRENGTH, minF: UI.ARROW_MIN_FREQ, maxPx: 40, width: 2.6, halo: true, color: "#111" });
    const r = document.getElementById("cv-ramp"), x = r.getContext("2d");
    for (let i = 0; i < r.width; i++) { x.fillStyle = rampColor(i / (r.width - 1)); x.fillRect(i, 0, 1, r.height); }
  },
};

const A2 = {
  view: null, sec: null,
  init() {
    this.sec = document.getElementById("anim-routes");
    const b = zoomBounds();
    this.view = new MapView(document.getElementById("cv-routes"), b);
    this.draw();
  },
  count() { return Reveal.isPrintView() ? 3 : this.sec.querySelectorAll(".fragment.visible").length; },
  draw() {
    const v = this.view, n = this.count(); v.clear(); v.water(true); v.arrows();
    v.line(EX.real, "#111", 5, true);
    ["astar", "astar_freq", "astar_freq_dir"].slice(0, n).forEach(m => v.line(cellsToPts(EX.routes[m]), ROUTE_COLOR[m], 7, true));
  },
};

// ------------------------------------------------------------------ boot
fillNumbers(document);
buildTables();
fillNumbers(document); // numbers inside generated tables
A1.init(); // after fill so anim-total keeps its own value

const onAnim = () => { const s = Reveal.getCurrentSlide(); return s && s.id === "anim-astar"; };
Reveal.initialize({
  width: 1920, height: 1080, margin: 0, center: false, hash: true, pdfSeparateFragments: false,
  controls: true, progress: true, slideNumber: "c/t", transition: "fade", transitionSpeed: "fast",
  plugins: [RevealNotes],
});

// Keyboard: a capture-phase listener intercepts ONLY the animation keys on the animation slide.
// Everything else (every other slide, overview mode, modified keys) reaches reveal's own handler untouched.
window.addEventListener("keydown", e => {
  if (!onAnim() || Reveal.isOverview() || Reveal.isPaused() || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
  const k = e.key, step = k === "ArrowRight" || k === "PageDown" || k === " " || k === "n" || k === "N";
  let handled = true;
  if (step && !A1.done) A1.stepBatch();                    // finished -> not handled -> reveal navigates
  else if (k === "p" || k === "P") A1.toggle();            // reveal's default P (previous) is overridden only here
  else if (k === "r" || k === "R") A1.reset(false);
  else handled = false;
  if (handled) { e.preventDefault(); e.stopImmediatePropagation(); }
}, true);

let lastH = 0;
function onSlide(e) {
  const cur = e.currentSlide, h = Reveal.getIndices().h;
  if (cur && cur.id === "anim-astar") A1.enter(h < lastH); else A1.leave();
  if (cur && cur.id === "anim-routes") A2.draw();
  lastH = h;
}
const fontsReady = Promise.all([
  document.fonts.load("600 24px 'Source Sans Pro'"), document.fonts.load("400 24px 'Source Sans Pro'"),
]).then(() => document.fonts.ready).catch(() => {});
Reveal.on("ready", e => {
  A2.init();
  const printView = Reveal.isPrintView();
  if (printView) { A1.reset(true); A2.draw(); }
  else { lastH = Reveal.getIndices().h; onSlide(e); }
  drawProblem(); GridSlide.draw(); drawRegion(); drawSens();
  // canvas text needs the web font: redraw the labelled map once fonts are loaded
  fontsReady.then(() => { drawProblem(); GridSlide.draw(); drawRegion(); drawSens(); if (printView) A2.draw(); });
});
Reveal.on("slidechanged", onSlide);
Reveal.on("paused", () => A1.pause());
Reveal.on("overviewshown", () => A1.pause());
const redraw2 = () => A2.view && A2.draw();
Reveal.on("fragmentshown", redraw2);
Reveal.on("fragmenthidden", redraw2);
})();
