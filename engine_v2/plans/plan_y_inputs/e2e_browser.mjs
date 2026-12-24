// PLAN_Y — what the two end-to-end checks share: the local server on a temp COPY of the casebook (without the user's
// saved answers, so every question is open; the real casebook is never written) and headless Chrome driven over the
// DevTools protocol. Node 24, no packages. `run(name, body)` stops both and deletes the copy whatever happens; its parts
// share nothing, so a check runs them side by side: `report(await Promise.all([run(…), run(…)]))`.
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const ROOT = process.cwd(), REAL = path.join(ROOT, "engine_v2", "casebook"), SHOTS = path.join(ROOT, "artifacts", "replay", "shots");
export const PYENV = { cwd: ROOT, env: { ...process.env, PYTHONPATH: ROOT } };
export const sleep = ms => new Promise(r => setTimeout(r, ms));
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";

export async function run(name, body) {
  const TMP = fs.mkdtempSync(path.join(os.tmpdir(), "plany_e2e_")), BOOK = path.join(TMP, "casebook");
  let srv = null, chrome = null, ws = null, fails = 0; const out = [];
  const check = (ok, what, got) => { if (!ok) fails++; out.push(`${ok ? "PASS" : "FAIL"}  ${what}${got !== undefined ? "  -> " + JSON.stringify(got) : ""}`); };
  try {
    fs.cpSync(REAL, BOOK, { recursive: true, filter: p => path.basename(p) !== "feedback.jsonl" });
    fs.mkdirSync(SHOTS, { recursive: true });
    // ---- the server on the temp copy
    srv = spawn("python", ["-m", "engine_v2.replay_viewer.serve", "--port", "0", "--casebook", BOOK], PYENV);
    let BASE = null; srv.stdout.on("data", d => { const m = /at (http:\/\/127\.0\.0\.1:\d+)\//.exec(String(d)); if (m) BASE = m[1]; });
    srv.stderr.on("data", () => {});
    for (let i = 0; i < 150 && !BASE; i++) await sleep(100);
    if (!BASE) throw new Error("the server did not start");
    // ---- headless Chrome over CDP
    const DPORT = 9300 + Math.floor(Math.random() * 500);
    chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${DPORT}`, `--user-data-dir=${path.join(TMP, "prof")}`,
      "--no-first-run", "--window-size=1500,900", "about:blank"], { stdio: "ignore" });
    for (let i = 0; i < 80; i++) { try { await (await fetch(`http://127.0.0.1:${DPORT}/json/version`)).json(); break; } catch { await sleep(200); } }
    const pg = (await (await fetch(`http://127.0.0.1:${DPORT}/json/list`)).json()).find(t => t.type === "page");
    ws = new WebSocket(pg.webSocketDebuggerUrl); let mid = 0; const pend = new Map(), errors = [];
    ws.onmessage = m => { const d = JSON.parse(m.data);
      if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); }
      if (d.method === "Runtime.exceptionThrown") errors.push(d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text);
      if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error") errors.push(d.params.args.map(a => a.value).join(" ")); };
    await new Promise(r => ws.onopen = r);
    const send = (method, params = {}) => new Promise(r => { const i = ++mid; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
    const ev = async e => { const r = await send("Runtime.evaluate", { expression: e, returnByValue: true, awaitPromise: true });
      if (r.result.exceptionDetails) throw new Error(e.slice(0, 300) + " => " + JSON.stringify(r.result.exceptionDetails)); return r.result.result.value; };
    await send("Page.enable"); await send("Runtime.enable");
    // a page helper: the first point in [x0..x1] x [y0..y1] (chart coordinates) where the chart canvas itself is on top
    const FREE = `window.freePoint = (b, x0, x1, y0, y1) => { for (let y = y0; y <= y1; y += 10) for (let x = x1; x >= x0; x -= 10) {
      const el = document.elementFromPoint(b.left + x, b.top + y); if (el && el.tagName === "CANVAS") return { x: b.left + x, y: b.top + y }; } return null; }; 0`;
    // loaded = this very page ran to its last line and drew its first frame
    const READY = `document.readyState === "complete" && window.__ready === undefined && typeof labelBoxes !== "undefined" && $("about").innerHTML !== "" && Object.keys(pinAt).length >= 0 && (window.__ready = 1) === 1`;
    const open = async url => { await send("Page.navigate", { url: "about:blank" });
      await send("Page.navigate", { url });       for (let i = 0; i < 200; i++) { await sleep(50); if (await ev(READY).catch(() => false)) break; }
      if (process.env.MUTANT) { const [fn, from, to] = process.env.MUTANT.split("|||");   // a page function broken on purpose: does the check notice?
        if (!await ev(`(() => { const s = ${fn}.toString(), a = ${JSON.stringify(from)}; if (s.split(a).length !== 2) return false; (0, eval)("window.${fn} = " + s.replace(a, () => ${JSON.stringify(to)})); return ${fn} === window.${fn}; })()`)) throw new Error("BAD mutant: the text is not in " + fn + " once, or it is a constant"); }
      await sleep(250); await ev(FREE); };
    const shot = async file => { const r = await send("Page.captureScreenshot", { format: "png" }); fs.writeFileSync(path.join(SHOTS, file + ".png"), Buffer.from(r.result.data, "base64")); };
    const click = async (x, y) => { for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 }); await sleep(200); };
    const move = async (x, y) => { await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y }); await sleep(120); };
    const key = async (k, modifiers = 0) => { await send("Input.dispatchKeyEvent", { type: "keyDown", key: k, modifiers, text: k.length === 1 ? k : undefined }); await send("Input.dispatchKeyEvent", { type: "keyUp", key: k, modifiers }); await sleep(150); };
    const playUntilStop = async (speed = "32") => {   // press play at a given speed, wait for the replay to stop by itself
      await ev(`$("speed").value = "${speed}"; play(); 0`);
      for (let i = 0; i < 400; i++) { await sleep(50); if (await ev("timer === null")) break; }
      return ev("k"); };
    const state = () => ev(`({ k, clock: $("clock").textContent, cards: [...document.querySelectorAll("#cards .card")].map(c => c.querySelector(".hd").innerText.replace(/\\s+/g, " ").trim()),
      pinned: pinnedZones.size, priceLines: priceLines.length, leaders: document.querySelectorAll("#leaders line").length,
      bannerShown: $("banner").style.display === "block" })`);
    await body({ TMP, BOOK, BASE, check, ev, send, open, shot, click, move, key, playUntilStop, state });
    check(errors.length === 0, "no page errors", errors);
  } catch (e) { fails++; out.push("FAIL  the check itself stopped: " + (e.stack || e)); }
  finally {                        // only the two programs this check started
    try { ws?.close(); } catch {}
    chrome?.kill(); srv?.kill();
    await sleep(500);
    try { fs.rmSync(TMP, { recursive: true, force: true }); } catch {}
  }
  return { name, out, fails };
}
export function report(parts) {
  for (const p of parts) console.log(`== ${p.name}\n${p.out.join("\n")}\n`);
  const fails = parts.reduce((n, p) => n + p.fails, 0), n = parts.reduce((m, p) => m + p.out.length, 0);
  console.log(`${fails === 0 ? `ALL ${n} PASSED` : `${fails} OF ${n} FAILED`} — screenshots in artifacts/replay/shots/`);
  process.exit(fails ? 1 : 0);
}
