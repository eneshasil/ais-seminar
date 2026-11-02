// Core algorithms mirrored from src/route.py and src/trajectories.py (units: meters).
const Core = (() => {
  const NB = [[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]];
  const D2R = Math.PI / 180;

  function buildGrid(G) {
    const n = G.nRows * G.nCols;
    const water = new Uint8Array(n), main = new Uint8Array(n), count = new Uint16Array(n);
    const freq = new Float64Array(n), mdir = new Float64Array(n).fill(NaN), str = new Float64Array(n);
    G.w_idx.forEach((k, i) => {
      water[k] = 1; count[k] = G.w_count[i]; freq[k] = G.w_freq[i];
      mdir[k] = G.w_dir[i] === null ? NaN : G.w_dir[i]; str[k] = G.w_str[i];
    });
    G.one_idx.forEach(k => { count[k] = 1; });
    G.main_comp.forEach(k => { main[k] = 1; });
    return { ...G, n, water, main, count, freq, mdir, str };
  }

  function edgeCost(dist, f, s, md, mv, af, ad) {
    f = Math.min(Math.max(f, 0), 1); s = Math.min(Math.max(s, 0), 1);
    let pen = 0;
    if (!Number.isNaN(md)) pen = s * (1 - Math.cos((mv - md) * D2R)) / 2;
    return dist * (1 + af * (1 - f)) * (1 + ad * pen);
  }

  // Binary min-heap on (f, g, idx) tuples, same ordering as Python's heapq.
  class Heap {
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

  function astar(g, start, goal, af, ad) {
    const C = g.cell, nc = g.nCols, nr = g.nRows;
    const moves = NB.map(([dr, dc]) => [dr, dc, C * Math.hypot(dr, dc), ((Math.atan2(dc, dr) / D2R) % 360 + 360) % 360]);
    const gr = Math.floor(goal / nc), gc = goal % nc;
    const h = (r, c) => C * Math.hypot(r - gr, c - gc);
    const best = new Float64Array(g.n).fill(Infinity), parent = new Int32Array(g.n).fill(-1);
    const closed = new Uint8Array(g.n), order = [];
    const heap = new Heap();
    best[start] = 0; heap.push([h(Math.floor(start / nc), start % nc), 0, start]);
    const t0 = performance.now();
    while (heap.size) {
      const [, gv, cur] = heap.pop();
      if (closed[cur]) continue;
      closed[cur] = 1; order.push(cur);
      if (cur === goal) {
        const path = [cur]; while (parent[path[path.length - 1]] >= 0) path.push(parent[path[path.length - 1]]);
        path.reverse();
        let len = 0;
        for (let i = 1; i < path.length; i++) {
          const a = path[i - 1], b = path[i];
          len += C * Math.hypot(Math.floor(b / nc) - Math.floor(a / nc), (b % nc) - (a % nc));
        }
        return { path, cost: gv, length: len, expanded: order.length, order, ms: performance.now() - t0 };
      }
      const r = Math.floor(cur / nc), c = cur % nc;
      for (const [dr, dc, dist, bear] of moves) {
        const rr = r + dr, cc = c + dc;
        if (rr < 0 || rr >= nr || cc < 0 || cc >= nc) continue;
        const nx = rr * nc + cc;
        if (!g.water[nx] || closed[nx]) continue;
        const ng = gv + edgeCost(dist, g.freq[nx], g.str[nx], g.mdir[nx], bear, af, ad);
        if (ng < best[nx]) { best[nx] = ng; parent[nx] = cur; heap.push([ng + h(rr, cc), ng, nx]); }
      }
    }
    return null;
  }

  function cellCenter(g, k) { return [(k % g.nCols + 0.5) * g.cell, (Math.floor(k / g.nCols) + 0.5) * g.cell]; }

  function resample(pts, step) {
    if (pts.length <= 1) return pts.slice();
    const cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
    const total = cum[cum.length - 1];
    if (total === 0) return [pts[0], pts[pts.length - 1]];
    const n = Math.ceil(total / step) + 1, out = [];
    let j = 0;
    for (let i = 0; i < n; i++) {
      const s = i === n - 1 ? total : (total * i) / (n - 1);
      while (j < cum.length - 2 && cum[j + 1] < s) j++;
      const seg = cum[j + 1] - cum[j], t = seg > 0 ? (s - cum[j]) / seg : 0;
      out.push([pts[j][0] + t * (pts[j + 1][0] - pts[j][0]), pts[j][1] + t * (pts[j + 1][1] - pts[j][1])]);
    }
    return out;
  }

  // Discrete Frechet distance (m), iterative DP.
  function frechet(a, b) {
    const m = b.length; let prev = new Float64Array(m), cur = new Float64Array(m);
    const d = (i, j) => Math.hypot(a[i][0] - b[j][0], a[i][1] - b[j][1]);
    for (let i = 0; i < a.length; i++) {
      for (let j = 0; j < m; j++) {
        const dd = d(i, j);
        if (i === 0 && j === 0) cur[j] = dd;
        else if (i === 0) cur[j] = Math.max(cur[j - 1], dd);
        else if (j === 0) cur[j] = Math.max(prev[j], dd);
        else cur[j] = Math.max(Math.min(prev[j], prev[j - 1], cur[j - 1]), dd);
      }
      [prev, cur] = [cur, prev];
    }
    return prev[m - 1];
  }

  function routeFrechetKm(g, path, startXY, endXY, realResampled) {
    const curve = [startXY, ...path.map(k => cellCenter(g, k)), endXY];
    return frechet(realResampled, resample(curve, 250)) / 1000;
  }

  // Douglas-Peucker (iterative), returns kept indices.
  function douglasPeucker(xs, ys, tol) {
    const n = xs.length, keep = new Uint8Array(n);
    keep[0] = keep[n - 1] = 1;
    const stack = [[0, n - 1]];
    while (stack.length) {
      const [s, e] = stack.pop();
      const ax = xs[s], ay = ys[s], dx = xs[e] - ax, dy = ys[e] - ay, L2 = dx * dx + dy * dy;
      let maxD = -1, idx = -1;
      for (let i = s + 1; i < e; i++) {
        let dist;
        if (L2 === 0) dist = Math.hypot(xs[i] - ax, ys[i] - ay);
        else {
          let t = ((xs[i] - ax) * dx + (ys[i] - ay) * dy) / L2; t = Math.max(0, Math.min(1, t));
          dist = Math.hypot(xs[i] - (ax + t * dx), ys[i] - (ay + t * dy));
        }
        if (dist > maxD) { maxD = dist; idx = i; }
      }
      if (maxD > tol) { keep[idx] = 1; stack.push([s, idx], [idx, e]); }
    }
    return keep;
  }

  return { buildGrid, astar, edgeCost, cellCenter, resample, frechet, routeFrechetKm, douglasPeucker };
})();
if (typeof module !== "undefined") module.exports = Core;
