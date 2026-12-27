// PLAN_Y stage 2 S8 (its landing review, 2026-12-26) — the end-to-end check of the reversal-watch marks: the page shows
// a watch's outcome ONLY from the candle that decided it (`end_k`), in headless Chrome, on the three S8 cases and on a
// case whose tape is a save from before S8.
//   per watch, at the clock steps around its opening and its deciding candle, in both chart timeframes:
//   - no mark before the watch is known;
//   - the hover says "open — not decided yet" before `end_k` and "decided … — <what happened>" from it, and names
//     neither the outcome's sentence nor the winning pattern early;
//   - the label is `rev watch` while open and `rev watch · <outcome>` from `end_k`;
//   - the dot is dark (#555) while open and grey (#999) from `end_k`;
//   - the "what changed" list has the watch's outcome line on the deciding step and on no other.
// Page mutants (the MUTANT hook of e2e_browser.mjs; each must make this check FAIL):
//   MUTANT='changesIn|||inR(Math.max(e.end_k, e.known_k)))|||inR(e.known_k))'      (the outcome line when the watch opens)
//   MUTANT='drawLines|||eventHtml(e, k)|||eventHtml(e, N)'                          (the hover reads the tape's end)
//   MUTANT='drawLines|||done ? "#999" : "#555"|||done ? "#555" : "#999"'            (the dot colours swapped)
//   MUTANT='drawLines|||done ? " · " + (trend ? TREND_OUTCOME : WATCH_OUTCOME)[e.outcome] : ""|||" · " + (trend ? TREND_OUTCOME : WATCH_OUTCOME)[e.outcome]'   (the label; the text since S9's trend-side marks)
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_watch_marks_check.mjs > engine_v2/plans/plan_y_inputs/e2e_watch_marks_check.txt
import { report, run } from "./e2e_browser.mjs";

const S8 = ["stage2-s8-watch-set", "stage2-s8-failed-breaks", "stage2-s8-h1-watch"], OLD = "stage2-watch-set";

const PAGE = `(async () => {
  const frame = () => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 15))));
  stop(); for (const id of ["tH1", "tM15", "tEndSub"]) $(id).checked = true;
  // the page's primitive holds drawLines by reference: call it by NAME, so a MUTANT of drawLines is the one that draws
  lp._views = [{ zOrder: () => "top", renderer: () => ({ draw: target => target.useMediaCoordinateSpace(({ context }) => drawLines(context)) }) }];
  // every filled circle the page draws: where and in which colour
  const P = CanvasRenderingContext2D.prototype, arc0 = P.arc, fill0 = P.fill; let last = null, arcs = [];
  P.arc = function (x, y, ...a) { last = [x, y]; return arc0.call(this, x, y, ...a); };
  P.fill = function (...a) { if (last) arcs.push([last[0], last[1], String(this.fillStyle).toLowerCase()]); last = null; return fill0.apply(this, a); };
  const W = EVENTS.filter(e => IS_WATCH[e.ev]);
  const out = { n: W.length, kinds: [...new Set(W.map(e => e.ev))], outcomes: W.map(e => e.outcome ?? null), bad: [], open: 0, done: 0,
                labelOpen: 0, labelDone: 0, dark: 0, grey: 0, logRows: 0, steps: 0 };
  const want = new Set();
  for (const e of W) { const end = e.end_k ?? e.known_k + 3;
    for (const x of [e.known_k - 1, e.known_k, e.known_k + 1, end - 1, end, end + 1]) if (x >= 0 && x < N) want.add(x); }
  for (const view of ["M15", "H1"]) {
    tf = view; $("tf").value = view;
    for (const K of [...want].sort((a, b) => a - b)) {
      arcs = []; render(K, false); await frame(); out.steps++;
      const marks = dots.map(d => ({ x: d.x, y: d.y, h: d.html() })).filter(d => d.h.includes("reversal watch") || d.h.includes("REVERSAL_CANDIDATE"));
      const labels = labelBoxes.map(l => l.text).filter(t => t.includes("rev watch"));
      for (const e of W) {
        const mine = marks.filter(d => d.h.includes("<b>" + e.label + "</b>") && d.h.includes(fmt(closeTime(e.moment_k))));
        if (e.known_k > K && mine.length) out.bad.push([view, K, e.label, "a mark before the watch is known"]);
        if (e.ev !== "REVERSAL_WATCH_START") continue;
        const should = e.end_k !== null && e.end_k !== undefined && e.end_k <= K;
        for (const d of mine) {
          const done = d.h.includes(">decided "), isOpen = d.h.includes("open — not decided yet");
          if (done !== should || isOpen === should) out.bad.push([view, K, e.label, "the hover says " + (done ? "decided" : "open") + ", end_k " + e.end_k]);
          if (!should && ((e.outcome && d.h.includes(WATCH_SAYS[e.outcome])) || (e.outcome_pattern && d.h.includes(e.outcome_pattern))))
            out.bad.push([view, K, e.label, "the hover names the outcome early"]);
          if (should && !d.h.includes(WATCH_SAYS[e.outcome])) out.bad.push([view, K, e.label, "the decided hover does not say what happened"]);
          const col = arcs.filter(a => Math.abs(a[0] - d.x) < 0.01 && Math.abs(a[1] - d.y) < 0.01).map(a => a[2]);
          const wantCol = should ? "#999999" : "#555555";
          if (!col.includes(wantCol)) out.bad.push([view, K, e.label, "the dot is " + JSON.stringify(col) + ", expected " + wantCol]);
          should ? (out.done++, out.grey += col.includes("#999999")) : (out.open++, out.dark += col.includes("#555555"));
        }
      }
      // labels (a mark outside the chart's width has a hover spot but no printed label): never more with an outcome than
      // decided marks, never more plain than open marks; when every mark has its label, exactly as many
      const decided = marks.filter(d => d.h.includes(">decided ")).length, open = marks.filter(d => d.h.includes("open — not decided yet")).length;
      const withOutcome = labels.filter(t => t.includes(" · ")).length, plain = labels.length - withOutcome;
      if (W[0] && W[0].ev === "REVERSAL_WATCH_START" && (withOutcome > decided || plain > open || (labels.length === marks.length && plain !== open)))
        out.bad.push([view, K, "", "labels: " + withOutcome + " with an outcome / " + plain + " plain; marks: " + decided + " decided / " + open + " open", labels.join(" | ")]);
      out.labelDone += withOutcome; out.labelOpen += plain;
      // the "what changed" list of this one step
      for (const s of changesIn(K - 1, K).map(x => x[1])) {
        const said = Object.values(WATCH_SAYS).find(v => s.includes(v));
        if (!said) continue;
        out.logRows++;
        if (!W.some(e => s.includes(e.label) && s.includes("opened " + fmt(closeTime(e.moment_k))) && Math.max(e.end_k, e.known_k) === K && WATCH_SAYS[e.outcome] === said))
          out.bad.push([view, K, "", "an outcome line on a step that is not the deciding one", s.replace(/<[^>]+>/g, "")]);
      }
    }
  }
  P.arc = arc0; P.fill = fill0;
  return out; })()`;

const part = ids => run(ids.join(", "), async ({ BASE, check, ev, open }) => {
  for (const c of ids) {
    await open(`${BASE}/case/${c}`);
    const r = await ev(PAGE);
    if (c === OLD) {      // a save from before S8: its candidate marks, no outcome anywhere
      check(r.n > 0 && r.kinds.join() === "REVERSAL_CANDIDATE" && r.outcomes.every(o => o === null), `${c}: an old save keeps its candidate marks, with no outcome (${r.n} marks)`, [r.kinds, r.outcomes]);
      check(r.bad.length === 0 && r.labelDone === 0 && r.logRows === 0, `${c}: no mark early, no outcome label, no outcome line (${r.steps} clock steps)`, r.bad.slice(0, 3));
      continue;
    }
    const decided = r.outcomes.filter(o => o !== null).length;
    check(r.n > 0 && r.kinds.join() === "REVERSAL_WATCH_START" && decided === r.n, `${c}: one mark per watch, each with its outcome on the tape (${r.n}: ${r.outcomes.join(", ")})`, [r.kinds, r.outcomes]);
    check(r.bad.length === 0, `${c}: nothing about a watch's outcome before its deciding candle (${r.steps} clock steps, both timeframes)`, r.bad.slice(0, 4));
    check(r.open > 0 && r.done > 0 && r.dark === r.open && r.grey === r.done, `${c}: each watch seen open (dark dot, ${r.open} views) and decided (grey dot, ${r.done} views)`, [r.open, r.dark, r.done, r.grey]);
    check(r.labelOpen > 0 && r.labelDone > 0, `${c}: the label plain while open (${r.labelOpen}) and with the outcome once decided (${r.labelDone})`);
    check(r.logRows >= decided, `${c}: an outcome line in "what changed" on each deciding step (${r.logRows} lines, both timeframes)`, r.logRows);
  }
});

report(await Promise.all([part(S8.slice(0, 2)), part([S8[2], OLD])]));
