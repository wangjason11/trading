"""PLAN_Y §8.2 — a DRAFT page of the MS lines (2026-12-23), so the open points are decided on a rendered example: the
stage-1b viewer page + the lines of every S_X1 structure, a switch for the event dots (at the line's anchors / at the
moments, as stage 1b draws them) and the line widths / the unlocked opacity as inputs. Throwaway: replay_viewer/ is not
touched; stage 1c's build REPLACED it (2026-12-24): it patches the stage-1b page and no longer runs - kept as the record. The unlocked BOS candidate = the furthest pullback since the CTS confirmation.
Round 2 (the user 2026-12-24): an ended PARENT structure draws exactly like a live one, its never-locked piece in the
light shade; an ended SUB's lines behind a box (off), not faded either; a moment mark the size of its dot; smaller sub
dots; thicker parent lines. The dot sizes are inputs of their own, no longer width + 1.5.
Round 3 (the user 2026-12-24): the moment marks behind a box, off; line and dot 4 / 4 (parent), 2 / 2 (sub); darker
line colours (the candles keep theirs) - a list of shades to compare.
Round 4 (the user 2026-12-24): "darker" picked; light 0.3; speeds 64 / 128; skip 20 candles back / forward; zone borders
4 px (parent) / 2 px (sub), one outline per zone (no line between its bound steps).
Round 5 (the user 2026-12-24): parent line, dot and zone border all 5; sub zone border 1 (sub line and dot stay 2); a
POI zone's border in the KL zones' border colour of its side (sell red, buy green), its fill unchanged.

Run (repo root): PYTHONPATH=. python engine_v2/plans/plan_y_inputs/ms_lines_draft.py -> artifacts/replay/ms_lines_draft.html
Links: #t=2025-12-24 00:45&tf=H1&zoom=170&sub=0 (sub=0 hides the subs, marks=1 shows the moment marks, shade=candle|dark|darker|darkest,
endsub=1 shows the ended subs' lines; wp, ws, rp, rs, light = the values)
"""
import sys, ast
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, ".")
import pandas as pd
from engine_v2.replay_viewer import export_tape as X
from engine_v2.structure import event_fields as ef
S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223"); M = Path("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")

def evs(p):
    return [NS(idx=int(r.idx), type=r.type, price=r.price, meta=ast.literal_eval(r.meta)) for r in pd.read_csv(p).itertuples()]

def structures():
    h1 = pd.read_csv(S/f"{X.RAW}_raw.csv"); h1["time"] = pd.to_datetime(h1["time"], utc=True)
    m15 = pd.read_csv(M); m15["time"] = pd.to_datetime(m15["time"], utc=True)
    clk = X.Clock(h1, m15); hour = {}
    for i, t in enumerate(m15["time"].dt.floor("h")): hour.setdefault(X._epoch(t), []).append(i)
    known = {}
    for r in pd.read_csv(S/f"{X.PRE}_kl_zones.csv").itertuples():
        m = ast.literal_eval(r.meta); k = clk.h1_to_k(m["confirmed_idx"]); known[m["structure_id"]] = min(known.get(m["structure_id"], k), k)
    out = []
    def build(layer, owner, g, f, to_k, known_k, end_k):
        def pt(i, high):
            if layer == "M15": return [X._epoch(f["time"].iloc[i])] * 2
            t = X._epoch(f["time"].iloc[i]); js = hour[t][::-1]      # a tie -> the LAST, as map_candle_to_lower_tf
            j = max(js, key=lambda a: m15["h"].iloc[a]) if high else min(js, key=lambda a: m15["l"].iloc[a])
            return [t, X._epoch(m15["time"].iloc[j])]
        sd = g[0].meta["struct_direction"]; up = sd == 1; cyc = {}
        for e in g:
            if e.type == "BOS_CONFIRMED": cyc.setdefault(e.meta["cycle_id"], dict(cts=[], conf=None))["bos"] = [to_k(e.idx), *pt(ef.bos_anchor_idx(e), not up), e.price, ]
            if e.type in ("CTS_ESTABLISHED", "CTS_UPDATED"): cyc.setdefault(e.meta["cycle_id"], dict(cts=[], conf=None))["cts"].append([to_k(ef.event_moment(e)), *pt(ef.cts_anchor_idx(e), up), e.price])
            if e.type == "CTS_CONFIRMED": c = cyc[e.meta["cycle_id"]]; c["conf"] = [to_k(e.idx), *pt(ef.cts_anchor_idx(e), up), e.price]; c["_ci"] = e.idx
        ids = sorted(cyc)
        for c in ids:
            y = cyc[c]; y["cts"].sort(key=lambda a: a[0]); y["cand"] = []; ci = y.pop("_ci", None)
            if ci is None: continue
            nxt = [e.idx for e in g if e.type == "BOS_CONFIRMED" and e.meta["cycle_id"] == c + 1]
            best = None
            for i in range(ci, nxt[0] if nxt else len(f)):
                if end_k is not None and to_k(i) > end_k: break
                p = float(f["l"].iloc[i] if up else f["h"].iloc[i])
                if best is None or (p < best if up else p > best): best = p; y["cand"].append([to_k(i), *pt(i, not up), p])
        out.append(dict(layer=layer, owner=owner, sd=sd, known_k=known_k, end_k=end_k, cycles=[dict(c=c, **cyc[c]) for c in ids]))
    H = evs(S/f"{X.PRE}_structure_events.csv")
    for sid in sorted(known):
        g = [e for e in H if e.meta.get("structure_id") == sid]
        rev = [e.idx for e in g if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
        build("H1", f"H1 s{sid}", g, h1, clk.h1_to_k, known[sid], clk.h1_to_k(rev[0]) if rev else None)
    seen = set()
    for lens in ("confluence", "counter"):
        E = evs(S/f"{X.PRE}_M15_{lens}_structure_events.csv")
        for r in pd.read_csv(S/f"{X.PRE}_M15_{lens}_subs.csv").itertuples():
            if r.sub_id in seen: continue
            seen.add(r.sub_id)
            build("M15", f"M15 sub {r.sub_id}", [e for e in E if e.meta["sub_id"] == r.sub_id], m15, int, int(r.start_idx), None if r.end_idx != r.end_idx else int(r.end_idx))
    return out

JS = r'''
// ---------------- DRAFT: the MS lines ----------------
const SHADES = { candle: { 1: "38,166,154", "-1": "239,83,80" }, dark: { 1: "0,121,107", "-1": "211,47,47" },
  darker: { 1: "0,105,92", "-1": "183,28,28" }, darkest: { 1: "0,77,64", "-1": "136,14,14" } };
function msPath(s, kk) {
  if (s.known_k > kk) return null;
  const ended = s.end_k !== null && s.end_k <= kk, K = ended ? s.end_k : kk, v = [];
  const at = (a, kind, lock, c) => ({ t: tf === "H1" ? viewTimeOf(a[1], s.layer) : a[2], p: a[3], kind, lock, c });
  const col = $("dCol").value, hide = col === "live" || (col === "charts" && s.layer === "H1" && tf === "M15");
  const moments = [];
  s.cycles.forEach((c, i) => {
    if (c.bos[0] > K) return;
    if (hide && s.cycles[i + 1] && s.cycles[i + 1].bos[0] <= s.known_k) return;   // over before the structure was known
    moments.push([c.bos[0], "BOS", c.c]); if (c.conf && c.conf[0] <= K) moments.push([c.conf[0], "CTS", c.c]);
    v.push(at(c.bos, "BOS", true, c.c));
    const u = c.cts.filter(a => a[0] <= K).pop(), lock = c.conf && c.conf[0] <= K;
    v.push(at(lock ? c.conf : u, "CTS", !!lock, c.c));
    const n = s.cycles[i + 1];
    if (lock && !(n && n.bos[0] <= K)) v.push(at(c.cand.filter(a => a[0] <= K).pop(), "PB", false, c.c));
  });
  if (!v.length) return null;
  if (!ended && idxOf(v[v.length - 1].t) !== idxOf(M[K][0])) v.push({ t: M[K][0], p: M[K][4], kind: "now", lock: false });
  return { ended, v, moments };
}
function drawMS(ctx) {
  for (const s of T.ms) {
    if ((s.layer === "H1" && !$("tH1").checked) || (s.layer === "M15" && !$("tM15").checked)) continue;
    const r = msPath(s, k); if (!r) continue;
    const parent = s.layer === "H1";
    if (r.ended && !parent && !$("dEndSub").checked) continue;
    ctx.save();
    const w = Number($(parent ? "dWH" : "dWS").value), rad = Number($(parent ? "dRH" : "dRS").value), rgb = SHADES[$("dShade").value][s.sd];
    const xy = r.v.map(q => ({ x: xOfIdx(idxOf(q.t)), y: series.priceToCoordinate(q.p), q }));
    ctx.setLineDash([]); ctx.lineCap = "round";
    for (let i = 0; i + 1 < xy.length; i++) {
      const a = xy[i], b = xy[i + 1]; if (a.x === null || b.x === null || a.y === null || b.y === null) continue;
      const full = a.q.kind === "BOS" || (a.q.lock && b.q.lock);
      ctx.strokeStyle = `rgba(${rgb},${full ? 1 : Number($("dL").value)})`; ctx.lineWidth = w;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    if (!$("tEv").checked) { ctx.restore(); continue; }
    if ($("dMarks").checked) for (const [mk, kind, c] of r.moments) {      // the confirmation's candle: a small diamond beside it
      const i = idxOf(M[mk][0]), x = xOfIdx(i); if (x === null) continue;
      const above = (kind === "CTS") === (s.sd === 1), y0 = series.priceToCoordinate(above ? cur[i].high : cur[i].low);
      const d = rad * 1.25, y = above ? y0 - d - 5 : y0 + d + 5;      // 1.25 x the radius = the same AREA as the dot
      ctx.beginPath(); ctx.moveTo(x, y - d); ctx.lineTo(x + d, y); ctx.lineTo(x, y + d); ctx.lineTo(x - d, y); ctx.closePath();
      ctx.fillStyle = `rgba(${rgb},0.9)`; ctx.fill();
      ctx.fillStyle = "#777"; ctx.font = "9px system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText((s.layer === "H1" ? "H1 " : "s" + s.owner.slice(8) + " ") + kind + " c" + c + " conf", x, above ? y - d - 3 : y + d + 9);
      ctx.textAlign = "start"; }
    for (const a of xy) { if (a.q.kind === "now" || a.x === null) continue;
      ctx.beginPath(); ctx.arc(a.x, a.y, rad, 0, 7);
      ctx.fillStyle = a.q.lock ? `rgb(${rgb})` : "#fff"; ctx.fill(); ctx.strokeStyle = `rgb(${rgb})`; ctx.lineWidth = 1.5; ctx.stroke();
      const top = (a.q.kind === "CTS") === (s.sd === 1);
      ctx.fillStyle = "#222"; ctx.font = (s.layer === "H1" ? "bold 11px" : "10px") + " system-ui, sans-serif"; ctx.textAlign = "center";
      ctx.fillText((s.layer === "H1" ? "H1 " : "s" + s.owner.slice(8) + " ") + (a.q.kind === "PB" ? "pb" : a.q.kind) + " c" + a.q.c, a.x, top ? a.y - rad - 4 : a.y + rad + 11);
      ctx.textAlign = "start"; }
    ctx.restore();
  }
}
class MSPrimitive extends ZonePrimitive { constructor() { super(); this._views = [{ zOrder: () => "top", renderer: () => ({ draw: t => t.useMediaCoordinateSpace(({ context }) => drawMS(context)) }) }]; } }
const msp = new MSPrimitive(); series.attachPrimitive(msp);
for (const id of ["dMarks", "dShade", "dWH", "dWS", "dRH", "dRS", "dL", "dCol", "dEndSub"]) $(id).onchange = () => { updateMarkers(); msp.update(); };
'''
BAR = '''<span class="grp" style="background:#ffe9c7;padding:2px 6px"><b>DRAFT</b> colours <select id="dShade"><option value="candle">the candles'</option><option value="dark">dark</option><option value="darker" selected>darker</option><option value="darkest">darkest</option></select>
line: parent <input id="dWH" size="2" value="5"> sub <input id="dWS" size="2" value="2"> dot: parent <input id="dRH" size="2" value="5"> sub <input id="dRS" size="2" value="2"> light <input id="dL" size="3" value="0.3">
past cycles of a late structure <select id="dCol"><option value="all">all drawn</option><option value="live">hidden</option><option value="charts">H1's hidden on M15 only</option></select>
<label><input type="checkbox" id="dEndSub"> ended sub lines</label> <label><input type="checkbox" id="dMarks"> moment marks</label></span>'''
tpl = (X.HERE/"viewer_template.html").read_text(encoding="utf-8")
def rep(a, b):
    global tpl
    assert tpl.count(a) == 1, (tpl.count(a), a[:60]); tpl = tpl.replace(a, b)
rep('  <span id="clock"></span>\n</div>', BAR + '  <span id="clock"></span>\n</div>')
rep("// ---------------- side panels ----------------", JS + "\n// ---------------- side panels ----------------")
rep('const ms = !$("tEv").checked ? []', 'const ms = !$("tEv").checked || true ? []')
rep('for (const id of ["tH1", "tM15", "tCTS", "tEnded", "tEv"]) $(id).onchange = () => {', 'for (const id of ["tH1", "tM15", "tCTS", "tEnded", "tEv"]) $(id).onchange = () => { msp.update();')
rep('  if (q.get("ended") === "1")', '  if (q.get("marks") === "1") $("dMarks").checked = true;\n  if (q.get("shade")) $("dShade").value = q.get("shade");\n  if (q.get("endsub") === "1") $("dEndSub").checked = true;\n  for (const [a, b] of [["wp", "dWH"], ["ws", "dWS"], ["rp", "dRH"], ["rs", "dRS"], ["light", "dL"]]) if (q.get(a)) $(b).value = q.get(a);\n  if (q.get("col")) $("dCol").value = q.get("col");\n  if (q.get("sub") === "0") $("tM15").checked = false;\n  if (q.get("h1l") === "0") $("tH1").checked = false;\n  if (q.get("ended") === "1")')
rep('<option>32</option></select>/s', '<option>32</option><option>64</option><option>128</option></select>/s')
rep('    <button id="bback"', '    <button id="bback20" title="Back 20 candles (Shift + Left arrow)">&#x25C0;20</button>\n    <button id="bback"')
rep('title="Step forward (Right arrow)">&#x25B6;|</button>', 'title="Step forward (Right arrow)">&#x25B6;|</button>\n    <button id="bfwd20" title="Forward 20 candles (Shift + Right arrow)">20&#x25B6;</button>')
rep("function stepBack() {", """function skip(dir) {              // 20 candles of the CHART's timeframe; forward stops at a pausing cue, like a step
  stop(); let kk = k;
  for (let i = 0; i < 20; i++) { kk += dir; if (tf === "H1") while (kk > 0 && kk < N - 1 && !CLOSES[kk]) kk += dir; }
  kk = Math.max(0, Math.min(N - 1, kk));
  const p = dir > 0 ? firstPauseIn(k, kk) : null;
  if (p !== null) { if (SC && p === SC.end_k) endPassed = true; kk = p; }
  render(kk, dir > 0);
}
function stepBack() {""")
rep('$("bfwd").onclick =', '$("bfwd20").onclick = () => skip(1); $("bback20").onclick = () => skip(-1);\n$("bfwd").onclick =')
rep('else if (ev.key === "ArrowRight") {', 'else if (ev.key === "ArrowRight" && ev.shiftKey) skip(1);\n  else if (ev.key === "ArrowLeft" && ev.shiftKey) skip(-1);\n  else if (ev.key === "ArrowRight") {')
i = tpl.index("      ctx.strokeStyle = sty.line;\n"); j = tpl.index("      if (pinnedZones.has(z.id))", i)
tpl = tpl[:i] + "      seg.push([x0, x1, Math.min(y0, y1), Math.max(y0, y1)]);\n" + tpl[j:]
rep("    const firstRect = rects.length;\n", "    const firstRect = rects.length, seg = [];\n")
rep("    const first = rects.length > firstRect ? rects[firstRect] : null;\n", """    if (seg.length) {                // one border around the whole zone: 5 px a parent's, 1 px a sub's
      const w = z.layer === "H1" ? 5 : 1, dash = Math.max(w, 2);
      ctx.strokeStyle = T.style["kl." + z.side].line; ctx.lineWidth = w; ctx.setLineDash(st.ended ? [3 * dash, 2 * dash] : st.active ? [] : [dash, 1.5 * dash]);
      ctx.beginPath(); ctx.moveTo(seg[0][0], seg[0][2]);
      for (const [a, b, t] of seg) { ctx.lineTo(a, t); ctx.lineTo(b, t); }
      for (const [a, b, , u] of [...seg].reverse()) { ctx.lineTo(b, u); ctx.lineTo(a, u); }
      ctx.closePath(); ctx.stroke(); ctx.setLineDash([]);
    }
    const first = rects.length > firstRect ? rects[firstRect] : null;
""")
tape = X.build_tape(S, M, None); tape["ms"] = structures()
import re
parts = {"/*__LWC__*/": (X.HERE/"vendor"/"lightweight-charts.standalone.production.js").read_text(encoding="utf-8"), "/*__TAPE__*/null": X._inline_json(tape), "/*__CTX__*/null": "null"}
out = Path("artifacts/replay/ms_lines_draft.html"); out.write_text(re.sub("|".join(map(re.escape, parts)), lambda m: parts[m.group(0)], tpl), encoding="utf-8")
print(out, out.stat().st_size, [(s["owner"], len(s["cycles"])) for s in tape["ms"]])
