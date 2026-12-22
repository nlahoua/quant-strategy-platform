// Browser probe for G11 (scripts/verify_m2_5.py): opens the workbench map in headless Chrome over the DevTools
// protocol (no npm dependency) and reports, as JSON lines on stdout,
//   {"event":"ready", ...}                         map rendered, the module is not on it yet
//   {"event":"appeared","t":<epoch ms>, ...}       the module's card is in the DOM, with the layout footer text
//   {"event":"timeout"} | {"event":"error", ...}
// usage: node scripts/map_probe.mjs <url> <module label> [timeout_s] [screenshot.png]
// CHROME=<path> overrides the browser; QSP_PROBE_PROFILE the throw-away profile directory.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, label, timeoutS = "30", shotPath = ""] = process.argv.slice(2);
const candidates = [process.env.CHROME, "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "/usr/bin/google-chrome", "/usr/bin/chromium",
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].filter(Boolean);
const exe = candidates.find((p) => existsSync(p));
const say = (o) => console.log(JSON.stringify(o));
if (!exe) { say({ event: "error", detail: "no Chrome/Chromium found (set CHROME)" }); process.exit(2); }
const profile = process.env.QSP_PROBE_PROFILE ?? mkdtempSync(join(tmpdir(), "qsp-map-probe-"));
const port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn(exe, ["--headless=new", "--disable-gpu", "--no-first-run", `--user-data-dir=${profile}`,
  `--remote-debugging-port=${port}`, "--window-size=1800,1250", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws;
try {
  let target;
  for (let i = 0; i < 75 && !target; i++) {
    await sleep(200);
    try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {}
  }
  if (!target) throw new Error("Chrome did not open a DevTools endpoint");
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  let id = 0;
  const waits = new Map();
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && waits.has(m.id)) { waits.get(m.id)(m); waits.delete(m.id); }
  });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; waits.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const evaluate = async (expression) => (await send("Runtime.evaluate", { expression, returnByValue: true })).result?.result?.value;
  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1800, height: 1250, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url });
  const present = `[...document.querySelectorAll('svg.map g.node')].some(g => (g.getAttribute('aria-label') || '').split(',')[0] === ${JSON.stringify(label)})`;
  const footer = "document.querySelector('.map-foot .sub')?.textContent ?? ''";
  let rendered = false;
  for (let i = 0; i < 150 && !rendered; i++) { await sleep(200); rendered = await evaluate("!!document.querySelector('svg.map g.node')"); }
  if (!rendered) throw new Error("map did not render within 30 s");
  say({ event: "ready", already_present: await evaluate(present), footer: await evaluate(footer) });
  const deadline = Date.now() + Number(timeoutS) * 1000;
  let seen = false;
  while (Date.now() < deadline && !seen) {
    await sleep(50);
    seen = await evaluate(present);
  }
  if (!seen) { say({ event: "timeout" }); process.exitCode = 1; }
  else {
    const t = Date.now();
    await sleep(600); // let the node glide in before the screenshot and the footer read-out
    if (shotPath) {
      const shot = await send("Page.captureScreenshot", { format: "png" });
      writeFileSync(shotPath, Buffer.from(shot.result.data, "base64"));
    }
    say({ event: "appeared", t, footer: await evaluate(footer),
      cards: await evaluate("document.querySelectorAll('svg.map g.node').length") });
  }
} catch (err) {
  say({ event: "error", detail: String(err?.message ?? err) });
  process.exitCode = 2;
} finally {
  ws?.close();
  chrome.kill();
}
