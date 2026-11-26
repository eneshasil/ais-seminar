// Headless-Chrome (raw CDP) exporter for outputs/slides.html.
//   node presentation/record.js pdf [in.html] [out.pdf]
//   node presentation/record.js mp4 [in.html] [out.mp4]
// No npm deps: Node >= 22 (WebSocket/fetch built in), Chrome, ffmpeg (mp4 mode only).
// Env overrides: CHROME_BIN, FFMPEG_BIN.
const { spawn, spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

const W = 1920, H = 1080, FPS = 25;
const root = path.resolve(__dirname, "..");
const sleep = ms => new Promise(r => setTimeout(r, ms));

function findBin(envName, candidates, label) {
  const list = process.env[envName] ? [process.env[envName]] : candidates;
  const hit = list.find(p => p && fs.existsSync(p));
  if (!hit) throw new Error(`${label} not found (tried: ${list.join(", ")}); set ${envName}=/path/to/binary`);
  return hit;
}

// Synchronous cleanups, also run on SIGINT/SIGTERM.
const cleanups = new Set();
const runCleanups = () => { for (const f of [...cleanups]) { try { f(); } catch {} cleanups.delete(f); } };
for (const sig of ["SIGINT", "SIGTERM"]) process.on(sig, () => { runCleanups(); process.exit(130); });
const rmDir = d => { try { fs.rmSync(d, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 }); } catch {} };

async function waitFor(c, expr, timeoutMs, what) {
  const t0 = Date.now(); let last, lastErr;
  while (Date.now() - t0 < timeoutMs) {
    try { last = await c.evaluate(expr); if (last) return last; } catch (e) { lastErr = e; }
    await sleep(100);
  }
  throw new Error(`timeout (${timeoutMs} ms) waiting for: ${what}` + (lastErr ? ` (last evaluate error: ${lastErr.message || lastErr})` : ""));
}

async function launch() {
  const chromeBin = findBin("CHROME_BIN", ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"], "Chrome");
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "rec-prof-"));
  const killProfile = () => rmDir(profile);
  cleanups.add(killProfile);
  const chrome = spawn(chromeBin, ["--headless=new", "--remote-debugging-port=0", `--window-size=${W},${H}`,
    "--hide-scrollbars", "--force-device-scale-factor=1", "--no-first-run", `--user-data-dir=${profile}`, "about:blank"],
    { stdio: "ignore" });
  let spawnErr = null; chrome.on("error", e => { spawnErr = new Error(`failed to start Chrome (${chromeBin}): ${e.message}`); });
  const exited = new Promise(r => chrome.on("exit", r));
  const killChrome = () => { try { chrome.kill("SIGKILL"); } catch {} };
  cleanups.add(killChrome);
  let sock = null;
  const dispose = async () => {
    try { sock && sock.close(); } catch {}
    try { chrome.kill(); } catch {}
    await Promise.race([exited, sleep(3000)]);
    killChrome();
    killProfile();
    cleanups.delete(killChrome); cleanups.delete(killProfile);
  };
  try {
    // port 0 + DevToolsActivePort file: never attach to a stale Chrome on a fixed port
    let port = 0;
    for (let i = 0; i < 100 && !port; i++) {
      if (spawnErr) throw spawnErr;
      try { port = parseInt(fs.readFileSync(path.join(profile, "DevToolsActivePort"), "utf8").split("\n")[0], 10) || 0; } catch {}
      if (!port) await sleep(200);
    }
    if (!port) throw new Error("Chrome did not publish DevToolsActivePort");
    let wsUrl;
    for (let i = 0; i < 50 && !wsUrl; i++) {
      try { const l = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); const p = l.find(x => x.type === "page"); if (p) wsUrl = p.webSocketDebuggerUrl; } catch {}
      if (!wsUrl) await sleep(200);
    }
    if (!wsUrl) throw new Error("no CDP page target found");
    sock = new WebSocket(wsUrl);
    await new Promise((res, rej) => { sock.onopen = res; sock.onerror = () => rej(new Error("CDP websocket error")); });
    let id = 0; const pend = new Map(); const waiters = [];
    const failAll = err => { for (const p of pend.values()) p.rej(err); pend.clear(); };
    sock.onerror = () => failAll(new Error("CDP websocket error"));
    sock.onclose = () => failAll(new Error("CDP websocket closed"));
    sock.onmessage = m => { const d = JSON.parse(m.data);
      if (d.id && pend.has(d.id)) { const p = pend.get(d.id); pend.delete(d.id); d.error ? p.rej(new Error(JSON.stringify(d.error))) : p.res(d.result); }
      if (d.method) for (const w of waiters.filter(w => w.method === d.method)) w.res(d.params);
      if (d.method === "Runtime.exceptionThrown") console.log("PAGE EXC", d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text); };
    const send = (method, params = {}, timeoutMs = 60000) => new Promise((res, rej) => {
      const i = ++id; const t = setTimeout(() => { pend.delete(i); rej(new Error(`CDP timeout: ${method}`)); }, timeoutMs);
      pend.set(i, { res: v => { clearTimeout(t); res(v); }, rej: e => { clearTimeout(t); rej(e); } });
      try { sock.send(JSON.stringify({ id: i, method, params })); } catch (e) { clearTimeout(t); pend.delete(i); rej(e); } });
    const once = (method, timeoutMs) => new Promise((res, rej) => {
      const w = { method, res: v => { clearTimeout(t); res(v); } };
      const t = setTimeout(() => { waiters.splice(waiters.indexOf(w), 1); rej(new Error(`timeout waiting for ${method}`)); }, timeoutMs); waiters.push(w); });
    const evaluate = async expr => {
      const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
      if (r.exceptionDetails) throw new Error("page eval failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
      return r.result.value; };
    const key = async (k, code, vk) => {
      for (const type of ["keyDown", "keyUp"])
        await send("Input.dispatchKeyEvent", { type, key: k, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk }); };
    await send("Runtime.enable"); await send("Page.enable");
    return { send, once, evaluate, key, close: dispose };
  } catch (e) { await dispose(); throw e; }
}

async function open(c, url) {
  await c.send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  const loaded = c.once("Page.loadEventFired", 60000);
  await c.send("Page.navigate", { url });
  await loaded;
  await waitFor(c, "document.readyState === 'complete'", 30000, "document.readyState complete");
  await waitFor(c, "!!(window.Reveal && Reveal.isReady && Reveal.isReady())", 30000, "Reveal.isReady()");
  await c.evaluate("document.fonts.ready.then(() => true)");
  await waitFor(c, `document.fonts.check("600 24px 'Source Sans Pro'")`, 15000, "Source Sans Pro font loaded");
  await sleep(1500);
}

async function pdf(inHtml, outPdf) {
  const c = await launch();
  const tmpPdf = outPdf + ".tmp";
  try {
    await open(c, "file://" + inHtml + "?print-pdf");
    await waitFor(c, "document.querySelectorAll('.pdf-page').length > 0", 15000, ".pdf-page elements");
    await sleep(1500);
    const expected = await c.evaluate("document.querySelectorAll('.pdf-page').length");
    const r = await c.send("Page.printToPDF", { paperWidth: W / 96, paperHeight: H / 96, printBackground: true,
      marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0, preferCSSPageSize: true }, 180000);
    const buf = Buffer.from(r.data, "base64");
    fs.mkdirSync(path.dirname(outPdf), { recursive: true });
    fs.writeFileSync(tmpPdf, buf);
    const pages = (buf.toString("latin1").match(/\/Type\s*\/Page[^s]/g) || []).length;
    if (pages !== expected) throw new Error(`PDF page count ${pages} != deck pdf-pages ${expected}; not writing ${outPdf}`);
    fs.renameSync(tmpPdf, outPdf);
    console.log(`PDF ${outPdf}: ${pages} pages (deck pdf-pages: ${expected}), ${(buf.length / 1e6).toFixed(2)} MB`);
  } finally { try { fs.rmSync(tmpPdf, { force: true }); } catch {} await c.close(); }
}

async function mp4(inHtml, outMp4) {
  const ffmpeg = findBin("FFMPEG_BIN", ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"], "ffmpeg");
  const c = await launch();
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "rec-frames-"));
  const killTmp = () => rmDir(tmp); cleanups.add(killTmp);
  let running = false, loop = null, loopErr = null;
  const slideId = () => c.evaluate("Reveal.getCurrentSlide() && Reveal.getCurrentSlide().id");
  const frag = () => c.evaluate("(Reveal.getIndices().f ?? -1)");
  try {
    await open(c, "file://" + inHtml + "#/anim-astar");
    await waitFor(c, "Reveal.getCurrentSlide() && Reveal.getCurrentSlide().id === 'anim-astar'", 10000, "slide anim-astar current");
    const total = +(await waitFor(c, "document.getElementById('anim-total') && document.getElementById('anim-total').textContent.trim()", 10000, "#anim-total text"));
    if (!(total > 0)) throw new Error("animation total is not positive: " + total);
    const animCount = () => c.evaluate("+document.getElementById('anim-count').textContent");

    const frames = []; running = true; const t0 = Date.now();
    loop = (async () => {
      let n = 0;
      while (running) {
        const r = await c.send("Page.captureScreenshot", { format: "jpeg", quality: 90 });
        const t = Date.now() - t0; // timestamp after the screenshot returned
        const f = path.join(tmp, String(n++).padStart(5, "0") + ".jpg");
        fs.writeFileSync(f, Buffer.from(r.data, "base64"));
        frames.push({ f, t });
      }
    })().catch(e => { loopErr = e; running = false; });
    const check = () => { if (loopErr) throw loopErr; };

    await sleep(1000);
    // step animation 1 with Right presses (deterministic; headless rAF-driven play (P) proved flaky)
    for (let i = 0; i < 100 && (await animCount()) < total; i++) { await c.key("ArrowRight", "ArrowRight", 39); await sleep(300); check(); }
    if ((await animCount()) !== total) throw new Error(`animation 1 did not finish (count != ${total})`);
    check(); await sleep(1500);
    // navigate to animation 2 by id (no dependence on slide adjacency)
    await c.evaluate("location.hash = '#/anim-routes'");
    await waitFor(c, "Reveal.getCurrentSlide() && Reveal.getCurrentSlide().id === 'anim-routes'", 10000, "slide anim-routes current");
    check(); await sleep(2000);
    for (let i = 0; i < 3; i++) {
      const before = await frag();
      await c.key("ArrowRight", "ArrowRight", 39);
      await waitFor(c, `(Reveal.getIndices().f ?? -1) > ${before}`, 10000, `fragment index to pass ${before}`);
      check(); await sleep(2200);
    }
    running = false; await loop; check();
    const totalMs = Date.now() - t0;
    if (frames.length === 0) throw new Error("no frames captured");
    // concat demuxer with real timestamps, resampled to constant FPS
    let list = "";
    frames.forEach((fr, i) => { const next = i + 1 < frames.length ? frames[i + 1].t : totalMs; list += `file '${fr.f}'\nduration ${Math.max((next - fr.t) / 1000, 0.001).toFixed(4)}\n`; });
    list += `file '${frames[frames.length - 1].f}'\n`;
    const listFile = path.join(tmp, "list.txt"); fs.writeFileSync(listFile, list);
    fs.mkdirSync(path.dirname(outMp4), { recursive: true });
    const ff = spawnSync(ffmpeg, ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listFile,
      "-vf", `fps=${FPS},format=yuv420p`, "-c:v", "libx264", "-crf", "20", "-movflags", "+faststart", outMp4], { stdio: "inherit" });
    if (ff.error || ff.status !== 0) throw new Error("ffmpeg failed" + (ff.error ? ": " + ff.error.message : ""));
    console.log(`MP4 ${outMp4}: ${frames.length} captured frames in ${(totalMs / 1000).toFixed(1)} s (capture ${(frames.length / totalMs * 1000).toFixed(1)} fps), output ${FPS} fps`);
  } finally {
    running = false;
    if (loop) { try { await loop; } catch {} }
    killTmp(); cleanups.delete(killTmp);
    await c.close();
  }
}

(async () => {
  const [mode, a, b] = process.argv.slice(2);
  const inHtml = path.resolve(a || path.join(root, "outputs/slides.html"));
  if (mode === "pdf") await pdf(inHtml, path.resolve(b || path.join(root, "outputs/slides.pdf")));
  else if (mode === "mp4") await mp4(inHtml, path.resolve(b || path.join(root, "outputs/slides_anim.mp4")));
  else { console.error("usage: node presentation/record.js pdf|mp4 [in.html] [out]"); process.exitCode = 2; }
  process.exit(process.exitCode || 0);
})().catch(e => { console.error("ERROR:", e.message); runCleanups(); process.exit(1); });
