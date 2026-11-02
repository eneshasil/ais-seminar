const Core = require(process.argv[2] + "/core.js");
const D = require(process.argv[2] + "/data.json");
const g = Core.buildGrid(D.grid);
const M = { astar: [0, 0], astar_freq: [2, 0], astar_freq_dir: [2, 1] };
let same = 0, tot = 0, maxFr = 0, maxPath = 0;
for (const p of D.pairs) for (const [m, [af, ad]] of Object.entries(M)) {
  const ref = p.routes[m], r = Core.astar(g, ref[0], ref[ref.length - 1], af, ad);
  tot++; if (r.path.join() === ref.join()) same++;
  const fr = Core.routeFrechetKm(g, r.path, p.start, p.end, p.real);
  maxFr = Math.max(maxFr, Math.abs(fr - p.m[m].fr)); maxPath = Math.max(maxPath, Math.abs(r.length / 1000 - p.m[m].path));
  if (r.expanded !== p.m[m].exp) console.log("exp diff", p.id, m, r.expanded, p.m[m].exp);
}
console.log({ same, tot, maxFr, maxPath });
const keep = Core.douglasPeucker(D.dp.x, D.dp.y, 50);
console.log("dp kept", keep.reduce((a, b) => a + b, 0), "python", D.dp.kept.reduce((a, b) => a + b, 0),
  "mismatch", D.dp.kept.filter((k, i) => k !== keep[i]).length);
