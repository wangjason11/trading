// PLAN_Y stage 1c — the end-to-end check of the market-structure lines, the zone fills and the new controls (§9.7).
//   lines    the page's corners and full / light segments = ms_lines_expected.py's (computed a second way, as of each step)
//   as of    at sampled clock steps everything the page shows (corners, marks, hovers, zone states, fills) from the full
//            tape = the same from the tape with everything after the step cut off: no look-ahead in the drawing
//   fills    a bar is filled when the zone was active at a close in it, and once; the page's zone snapshot = the server's
//   controls the boxes, the 20-candle skips, the keys after a box is ticked, the view recorded in an entry
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_ms_lines_check.mjs > engine_v2/plans/plan_y_inputs/e2e_ms_lines_check.txt
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { PYENV, report, run, sleep } from "./e2e_browser.mjs";

const C = "viewer-demo-ms-lines", eq = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const drawing = () => run("the lines, the fills, no look-ahead", async ({ TMP, BASE, check, ev, open }) => {
  const file = path.join(TMP, "expected.json"), snaps = path.join(TMP, "snaps.json");
  execFileSync("python", ["engine_v2/plans/plan_y_inputs/ms_lines_expected.py", file], PYENV);
  execFileSync("python", ["-c", `
import json, sys
from pathlib import Path
from engine_v2.replay_viewer import serve, scenario
from engine_v2.replay_viewer.export_tape import build_tape
d = serve.DEFAULT_REPLAY_TAPE; tape = build_tape(Path(d["save"]), Path(d["m15"]), None); ix = scenario.TapeIndex(tape)
steps = list(range(0, len(tape["m15"]), 41))
json.dump([[e["id"], k, ix.zone_as_of(e, k)] for e in tape["elements"] if e["type"] == "zone" for k in steps], open(sys.argv[1], "w"))`, snaps], PYENV);
  await open(`${BASE}/replay#k=3027`);
  // ---- 1. the lines
  const E = JSON.parse(fs.readFileSync(file, "utf8"));
  const got = await ev(`(${JSON.stringify(E.map(e => [e.owner, e.k, e.view]))}).map(([o, kk, view]) => { const r = msPath(MS_OF[o], kk, view);
    return r && { ended: r.ended, v: r.v.map(p => [p.kind, p.c, p.t, p.p, p.lock]), full: r.v.slice(1).map((b, i) => segFull(r.v[i], b)) }; })`);
  let bad = [], corners = 0, segs = [0, 0];
  E.forEach((e, i) => { const g = got[i];
    if (e.v === null ? g !== null : !g || !eq([g.ended, g.v, g.full], [e.ended, e.v, e.full])) bad.push([e, g]);
    if (e.v) { corners += e.v.length; for (const f of e.full) segs[+f]++; } });
  check(bad.length === 0, `every line = the second computation (${E.length} lines, ${corners} corners, ${segs[1]} full + ${segs[0]} light segments)`, bad.slice(0, 2));
  // ---- 2. the zone snapshots, the page's = the server's
  const S = JSON.parse(fs.readFileSync(snaps, "utf8"));
  const gs = await ev(`(${JSON.stringify(S.map(s => [s[0], s[1]]))}).map(([id, kk]) => { const a = zoneAsOf(BY_ID[id], kk); return a && a.as_of; })`);
  const badS = S.filter((s, i) => (s[2] === null) !== (gs[i] === null) || (s[2] && ["known", "active", "ended", "inner", "outer"].some(f => s[2][f] !== gs[i][f])));
  check(badS.length === 0, `every zone snapshot = the server's (${S.length})`, badS.slice(0, 2));
  // ---- 3. as of: the full tape against the tape cut off at the step, on both views
  const cmp = await ev(`(() => {
    const cutS = (s, kk) => ({ ...s, end_k: s.end_k !== null && s.end_k <= kk ? s.end_k : null, cycles: s.cycles.filter(c => c.bos[0] <= kk).map(c => ({ ...c,
      cts: c.cts.filter(a => a[0] <= kk), conf: c.conf && c.conf[0] <= kk ? c.conf : null, cand: c.cand.filter(a => a[0] <= kk) })) });
    const cutZ = (z, kk) => { const e = z.end_k !== null && z.end_k <= kk; return { ...z, end_k: e ? z.end_k : null, end_reason: e ? z.end_reason : null,
      steps: z.steps.filter(s => s[0] <= kk), active: z.active.filter(a => a[0] <= kk).map(a => [a[0], a[1] !== null && a[1] <= kk ? a[1] : null]) }; };
    const seeS = (s, kk, v) => { const r = msPath(s, kk, v); return r && JSON.stringify([r, r.v.map(p => p.kind === "now" ? "" : dotHtml(s, p)), r.marks.map(m => markHtml(s, m))]); };
    const seeZ = (z, kk) => { const st = zoneState(z, kk); return st && JSON.stringify([st, fillBars(z, kk), activeFrom(z), zoneAsOf(z, kk).as_of]); };
    const out = { lines: 0, zones: 0, bad: [], painted: 0, twice: [], wrong: [] }, was = [k, tf];
    for (const v of ["M15", "H1"]) { $("tf").value = v; tf = v; for (let kk = 5; kk < N; kk += v === "M15" ? 83 : 59) { render(kk, false);
      for (const s of MS) { out.lines++; if (s.known_k <= kk && seeS(s, kk, v) !== seeS(cutS(s, kk), kk, v)) out.bad.push([s.owner, kk, v]); }
      for (const z of ZONES) { if (z.known_k > kk) continue; out.zones++; if (seeZ(z, kk) !== seeZ(cutZ(z, kk), kk)) out.bad.push([z.label, kk, v]);
        // the filled bars, bar by bar: active at a close in it, or its end candle; none twice
        const n = new Map(), want = new Set(); for (const [a, b] of fillBars(z, kk)) for (let i = a; i <= b; i++) n.set(i, (n.get(i) || 0) + 1);
        for (const [a, b] of z.active) for (let j = a; j <= kk && (b === null || j < b || (j === b && b === z.end_k)); j++) want.add(idxOf(M[j][0]));
        out.painted += n.size; if ([...n.values()].some(c => c > 1)) out.twice.push([z.label, kk, v]);
        if (n.size !== want.size || [...want].some(i => !n.has(i))) out.wrong.push([z.label, kk, v]); } } }
    $("tf").value = was[1]; tf = was[1]; render(was[0], false); return out; })()`);
  check(cmp.bad.length === 0, `nothing shown changes when the tape is cut off at the step (${cmp.lines} lines, ${cmp.zones} zones)`, cmp.bad.slice(0, 5));
  check(cmp.twice.length === 0 && cmp.wrong.length === 0, `filled = exactly the bars the zone was active on, each once (${cmp.painted} bars)`, [cmp.twice.slice(0, 3), cmp.wrong.slice(0, 3)]);
  // the known cases: H1 s1 c2's POI off for two hours, and a stretch one candle long
  const known = await ev(`(() => { render(3823, false); const z = l => ZONES.find(z => z.label === l), t = (l) => fillBars(z(l), k).map(([a, b]) => [fmt(cur[a].time), fmt(cur[b].time)]);
    const a = t("H1 s1 c2 POI"), b = t("M15 sub 1 c2 POI"); return [a, b[b.length - 1]]; })()`);
  check(eq(known[0], [["2026-01-09 12:45", "2026-01-13 14:30"], ["2026-01-13 16:45", "2026-01-13 17:45"]]), "H1 s1 c2 POI: filled from 01-09 13:00, not between 01-13 15:00 and 17:00 while inactive", known[0]);
  check(known[1][0] <= known[1][1], "a one-candle stretch is filled", known[1]);
});

const controls = () => run("the boxes, the skips, the keys", async ({ BOOK, BASE, check, ev, open, shot, move, key }) => {
  const set = o => ev(`for (const [id, v] of Object.entries(${JSON.stringify(o)})) if ($(id).checked !== v) $(id).click(); new Promise(r => setTimeout(r, 120))`);
  // ---- the zone filters, parent | sub (§9.4b): all 64 settings of the six boxes, one click apart, at a moment holding every kind of
  // zone; what is drawn = the tape filtered here a second way (a CTS zone that ended or collapsed needs both its boxes)
  await open(`${BASE}/replay#k=3900&zoom=4000`);
  const ZB = ["tCtsP", "tCtsS", "tEndedP", "tEndedS", "tCollP", "tCollS"];
  const f = await ev(`(async () => { const ZB = ${JSON.stringify(ZB)}, frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
    const at0 = ZB.map(i => $(i).checked), bad = [], kinds = {}; let n = 0;
    const st = z => z.collapsed ? "Coll" : z.end_k !== null && z.end_k <= k ? "Ended" : "live";
    for (let i = 0; i < 64; i++) { const g = i ^ (i >> 1); ZB.forEach((id, j) => { if ($(id).checked !== !!(g >> j & 1)) $(id).click(); }); await frame();
      const want = ZONES.filter(z => { const x = z.layer === "H1" ? "P" : "S", s = st(z);
        return z.known_k <= k && (z.kind !== "CTS" || $("tCts" + x).checked) && (s === "live" || $("t" + s + x).checked); }).map(z => z.id).sort((a, b) => a - b);
      const got = [...new Set(rects.map(r => r.z.id))].sort((a, b) => a - b); n++;
      if (JSON.stringify(got) !== JSON.stringify(want)) bad.push([ZB.filter(b => $(b).checked), want.length, got.length]);
      if (g === 63) for (const id of got) { const z = BY_ID[id], c = roleOf(z.layer) + " " + st(z) + (z.kind === "CTS" ? " CTS" : ""); kinds[c] = (kinds[c] || 0) + 1; } }
    return { at0, bad, kinds, n }; })()`);
  check(eq(f.at0, [true, false, false, false, false, false]), "of the zone boxes only CTS zones: parent is on by default", f.at0);
  check(f.n === 64 && f.bad.length === 0 && Object.keys(f.kinds).length === 12, "each of the 64 settings of the six zone boxes draws exactly its zones, with all 12 kinds there", f.bad.length ? f.bad.slice(0, 3) : f.kinds);
  await set({ tCtsP: true, tCtsS: false }); await ev(`render(2843, false); $("bfwd").click(); 0`);
  const list = () => ev(`["changes", "live"].map(i => $(i).innerHTML.includes("M15 sub 3 c1 CTS</b> buy"))`), l0 = await list();
  await set({ tCtsS: true }); await ev(`$("bback").click(); $("bfwd").click(); 0`); const l1 = await list();
  check(eq([l0, l1], [[false, false], [true, true]]), "a sub CTS zone is in the lists on the right only with its box", [l0, l1]);
  await open(`${BASE}/replay#k=3623&zoom=2600`); await set(Object.fromEntries(ZB.map(i => [i, true])));
  // ---- how a zone is drawn (the user 2026-12-24): live = full border, solid (dotted while inactive); ended = lighter fill, lighter SOLID border
  const drawn = async kk => { await ev(`render(${kk}, false); new Promise(r => setTimeout(r, 120))`);
    return ev(`(async () => { const P = CanvasRenderingContext2D.prototype, s0 = P.stroke, f0 = P.fillRect, B = {}, F = {}, name = {};
      const norm = c => { const x = document.createElement("canvas").getContext("2d"); x.fillStyle = c; return x.fillStyle; };
      for (const s of Object.values(T.style)) { name[norm(s.line)] = "live"; name[norm(s.line_ended)] = "ended"; name[norm(s.active)] = "live"; name[norm(s.ended)] = "ended"; }
      P.stroke = function (...a) { const n = name[this.strokeStyle]; if (n) { const d = n + (this.getLineDash().length ? " broken" : " solid"); B[d] = (B[d] || 0) + 1; } return s0.apply(this, a); };
      P.fillRect = function (...a) { const n = name[this.fillStyle]; if (n) F[n] = (F[n] || 0) + 1; return f0.apply(this, a); };
      redraw(); await new Promise(r => setTimeout(r, 200)); P.stroke = s0; P.fillRect = f0;
      const st = ZONES.filter(z => shown(z) && zoneState(z, k) && onChart(z, zoneState(z, k))).map(z => zoneState(z, k));
      return { borders: B, fills: F, inactive: st.filter(s => !s.ended && !s.active).length, live: st.filter(s => !s.ended).length, ended: st.filter(s => s.ended).length }; })()`); };
  const w1 = await drawn(3623), w2 = await drawn(3812);
  check(w1.inactive === 0 && w1.live > 0 && w1.ended > 0 && w1.borders["ended solid"] % w1.ended === 0 && w1.borders["live solid"] % w1.live === 0 && !w1.borders["ended broken"] && !w1.borders["live broken"] && w1.fills.live > 0 && w1.fills.ended > 0,
    "ended zones: a solid, lighter border and the lighter fill; live ones: the full border and fill", w1);
  check(w2.inactive === 1 && w2.borders["live broken"] > 0 && !w2.borders["ended broken"], "a live zone switched off (H1 s1 c2 POI at 01-13 15:15) keeps its dotted border", w2);
  await set(Object.fromEntries(ZB.map(i => [i, i === "tCtsP"])));
  // ---- the lines' boxes, read from what the hover would find
  const dotsNow = () => ev(`dots.map(d => d.html()).map(h => ({ sub: /<b>s\\d/.test(h), mark: h.includes("confirmed here"), rev: h.includes("rev") || h.includes("Rev") }))`);
  const d0 = await dotsNow(); await set({ tEndSub: true }); const d1 = await dotsNow(); await set({ tMarks: true }); const d2 = await dotsNow();
  check(d0.length > 0 && !d0.some(d => d.mark) && d1.filter(d => d.sub).length > d0.filter(d => d.sub).length && d1.filter(d => !d.sub).length >= d0.filter(d => !d.sub).length, "ended sub lines: off by default, their box adds only subs", [d0.length, d1.length]);
  check(d2.filter(d => d.mark).length > 0, "moment marks: off by default, their box adds them", d2.filter(d => d.mark).length);
  await set({ tEv: false }); check((await dotsNow()).length === 0, "events off: no dot and no mark");
  await set({ tEv: true, tMarks: false, tEndSub: false });
  const parent = await ev(`MS.filter(s => msShown(s) && msPath(s, k, tf)).map(s => [s.owner, msPath(s, k, tf).ended])`);
  check(parent.some(([o, e]) => o === "H1 s0" && e) && !parent.some(([o, e]) => o.startsWith("M15") && e), "an ended parent's line stays, an ended sub's does not", parent);
  // ---- labels never print over each other
  let overlaps = 0, labels = 0;
  for (const [kk, z] of [[3027, 160], [3611, 330], [2829, 300], [3823, 120]]) { await open(`${BASE}/replay#k=${kk}&zoom=${z}`);
    const b = await ev("labelBoxes"); labels += b.length;
    for (let i = 0; i < b.length; i++) for (let j = 0; j < i; j++) { const p = b[i].box, q = b[j].box; if (p[0] < q[2] && p[2] > q[0] && p[1] < q[3] && p[3] > q[1]) overlaps++; } }
  check(overlaps === 0, `no label over another at four moments (${labels} labels)`, overlaps);
  // ---- the skips, both views
  await open(`${BASE}/replay#k=2992`);
  const at = () => ev("k"), sk = async (keyName, m) => { await key(keyName, m); return at(); };
  check(eq([await sk("ArrowRight", 8), await sk("ArrowLeft", 8), await sk("ArrowRight", 0)], [3012, 2992, 2993]), "M15: Shift + → 20 candles, Shift + ← back, → one", await at());
  await ev(`$("tf").value = "H1"; $("tf").dispatchEvent(new Event("change", { bubbles: true })); jump("m15:2991"); 0`);
  const h0 = await at(), h1 = await sk("ArrowRight", 8), h2 = await sk("ArrowLeft", 8);
  check(eq([h1 - h0, h2], [80, h0]) && await ev("!!CLOSES[k]"), "H1: 20 hours forward, back to the same close", [h0, h1, h2]);
  await ev(`jump("m15:2993"); 0`); const h3 = await sk("ArrowLeft", 8);
  check(h3 === 2991 - 76, "H1 from inside an hour: the first step back is the previous hour's close", h3);
  await ev(`jump("m15:0"); 0`); const lo = await sk("ArrowLeft", 8); await ev(`jump("m15:" + (N - 1)); 0`); const hi = await sk("ArrowRight", 8);
  check(eq([lo, hi], [0, await ev("N - 1")]), "both data ends hold", [lo, hi]);
  // ---- the keys still drive the replay after a box or a list was used
  await open(`${BASE}/replay#k=2992`);
  const boxAt = await ev(`(() => { const r = $("tMarks").getBoundingClientRect(); $("tMarks").focus(); $("tMarks").click(); return [$("tMarks").checked, document.activeElement === $("tMarks")]; })()`);
  await key(" "); await sleep(100); const playing = await ev("timer !== null"); await ev("stop(); 0");
  check(eq(boxAt, [true, false]) && playing && await ev(`$("tMarks").checked`), "Space after ticking a box plays, and leaves the box alone", [boxAt, playing]);
  // ---- the hover on a corner says only what is known
  const hov = async (kk, kind) => { await open(`${BASE}/replay#k=${kk}&zoom=300`);
    const p = await ev(`(() => { const b = $("chart").getBoundingClientRect(), r = msPath(MS_OF["M15 sub 3"], k, tf), q = r.v.filter(q => q.kind === "${kind}").pop();
      return [b.left + xOfIdx(idxOf(q.t)), b.top + series.priceToCoordinate(q.p)]; })()`);
    await move(p[0] - 40, p[1]); await move(p[0], p[1]); return ev(`$("hover").style.display === "none" ? "" : $("hover").innerText`); };
  const before = await hov(2843, "CTS"), after = await hov(2844, "CTS");
  check(before.includes("s3 CTS c1") && before.includes("not confirmed yet") && after.includes("locked · confirmed 2025-12-29 13:15"), "a CTS dot's hover: not confirmed yet, then locked with its moment", [before.split("\n").slice(0, 2), after.split("\n").slice(0, 2)]);
  await shot(`${C}__hover`);
  // ---- a scenario sets the four new boxes; an entry records every layer
  const scn = JSON.parse(fs.readFileSync(path.join(BOOK, C, "scenario.json"), "utf8"));
  scn.id = "e2e-boxes"; scn.view.speed = 128; scn.view.layers = { ms_lines: false, ended_sub_lines: true, moment_marks: true, collapsed_sub: true };
  fs.mkdirSync(path.join(BOOK, "e2e-boxes")); fs.writeFileSync(path.join(BOOK, "e2e-boxes", "scenario.json"), JSON.stringify(scn));
  await open(`${BASE}/case/e2e-boxes`);
  const rec = await ev(`[$("speed").value, entryBase().view.layers]`);
  check(eq(rec, ["128", { H1: true, M15: true, CTS_parent: true, CTS_sub: false, ended_parent: false, ended_sub: false, collapsed_parent: false, collapsed_sub: true, events: true, ms_lines: false, ended_sub_lines: true, moment_marks: true }]), "a scenario sets the new boxes and speed; an entry records every box", rec);
  // ---- the asked speed is the real one
  await open(`${BASE}/replay#k=2000`);
  const rates = {};
  for (const s of ["32", "64", "128"]) { await ev(`$("speed").value = "${s}"; window.t0 = [performance.now(), k]; play(); 0`); await sleep(1500);
    rates[s] = await ev(`(() => { const r = (k - t0[1]) / ((performance.now() - t0[0]) / 1000); stop(); return Math.round(r); })()`); }
  check(rates["32"] > 24 && rates["64"] > 45 && rates["128"] > 80, "candles per second at 32 / 64 / 128 (with the other parts running beside it)", rates);
});
const parts = { drawing, controls }, only = process.argv.slice(2);      // no name = both
report(await Promise.all((only.length ? only : Object.keys(parts)).map(p => parts[p]())));
