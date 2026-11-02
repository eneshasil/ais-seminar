// Minimal CDP driver: load page, collect console errors, scroll to selectors, screenshot.
const { spawn } = require("child_process");
const fs = require("fs");
const [file, outDir, ...targets] = process.argv.slice(2);
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", "--remote-debugging-port=9333", "--window-size=1600,900", "--hide-scrollbars",
  "--user-data-dir=" + outDir + "/prof", "about:blank"], { stdio: "ignore" });
const sleep = ms => new Promise(r => setTimeout(r, ms));
(async () => {
  let ws;
  for (let i = 0; i < 50; i++) { try { const l = await (await fetch("http://127.0.0.1:9333/json")).json(); const p = l.find(x => x.type === "page"); if (p) { ws = p.webSocketDebuggerUrl; break; } } catch {} await sleep(200); }
  const sock = new WebSocket(ws); await new Promise(r => sock.onopen = r);
  let id = 0; const pend = {};
  const send = (method, params = {}) => new Promise(r => { const i = ++id; pend[i] = r; sock.send(JSON.stringify({ id: i, method, params })); });
  sock.onmessage = m => { const d = JSON.parse(m.data); if (d.id && pend[d.id]) { pend[d.id](d.result || d); delete pend[d.id]; }
    if (d.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(d.params.type)) console.log("CONSOLE", d.params.type, JSON.stringify(d.params.args.map(a => a.value || a.description)));
    if (d.method === "Runtime.exceptionThrown") console.log("EXC", JSON.stringify(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text)); };
  await send("Runtime.enable"); await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1600, height: 900, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url: "file://" + file }); await sleep(2500);
  for (const t of targets) {
    // t = "name|js-expression returning scrollY"
    const [name, expr, wait] = t.split("|");
    await send("Runtime.evaluate", { expression: `window.scrollTo(0, ${expr}); 1` });
    await sleep(+(wait || 2500));
    const r = await send("Page.captureScreenshot", { format: "jpeg", quality: 70 });
    fs.writeFileSync(`${outDir}/${name}.jpg`, Buffer.from(r.data, "base64"));
  }
  sock.close(); chrome.kill(); process.exit(0);
})();
