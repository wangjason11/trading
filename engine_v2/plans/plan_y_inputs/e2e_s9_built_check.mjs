// PLAN_Y stage 2, S9 built behind a switch: the case `stage2-s9-built` (the reference window's tape made with the
// trend-side switch ON) opens in headless Chrome and plays note by note to its two questions without a page error, on
// Chart TF H1; and the trend-side watch marks read as built - `bo watch` while open, `bo watch · <outcome>` from the
// candle that decided each, never a reversal watch's words. A screenshot per cue in artifacts/replay/shots/.
// Page mutants (the MUTANT hook of e2e_browser.mjs; each must make this check FAIL):
//   MUTANT='drawLines|||eventHtml(e, k)|||eventHtml(e, N)'                          (the hover reads the tape's end)
//   MUTANT='drawLines|||${trend ? "bo" : "rev"} watch|||rev watch'                  (the trend-side label)
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_s9_built_check.mjs > engine_v2/plans/plan_y_inputs/e2e_s9_built_check.txt
import { report, run, sleep } from "./e2e_browser.mjs";

const id = "stage2-s9-built", N = 8;
// per cue: the state of H1 s0's watches opened in this stretch, once the replay has stopped on the cue
const WANT = [
  ["open"],                                        // 09:00 the 08:00 watch
  ["open", "open"],                                // 10:00 + the 09:00 watch
  ["open", "open", "failed"],                      // 12:00 the 10:00 watch has failed
  ["open", "failed", "failed"],                    // 14:00 the first has failed
  ["failed", "failed", "failed"],                  // 15:00 the attempt is over
  ["open", "failed", "failed", "failed"],          // 12-24 02:00 the 01:00 watch
  ["broke out", "failed", "failed", "failed"],     // 03:00 it is the breakout
  ["broke out", "failed", "failed", "failed"],
];
const SAYS = { "none of its patterns completed: the edge is released": "failed", "its pattern completed: the breakout": "broke out" };
report([await run(id, async ({ BASE, check, ev, open, shot, playUntilStop, state }) => {
  await open(`${BASE}/case/${id}`);
  check(await ev("tf") === "H1", "the chart timeframe is H1", await ev("tf"));
  // the page's primitive holds drawLines by reference: call it by NAME, so a MUTANT of drawLines is the one that draws
  await ev(`lp._views = [{ zOrder: () => "top", renderer: () => ({ draw: target => target.useMediaCoordinateSpace(({ context }) => drawLines(context)) }) }]`);
  const n = await ev(`EVENTS.filter(e => e.ev === "BREAKOUT_WATCH_START").length`);
  check(n > 100, "the tape holds the trend-side watches", n);
  for (let i = 0; i < N; i++) {
    await playUntilStop("16");
    const s = await state();
    check(s.cards.length === 1 && s.cards[0].startsWith("①②③④⑤⑥⑦⑧"[i]), `cue ${i + 1}: the replay stops on it (${s.clock})`, s.cards);
    if (i < 7) check(s.priceLines >= 1, `cue ${i + 1}: its price lines are drawn`, s.priceLines);
    await sleep(250);                                   // the stop's last frame is painted (the marks are rebuilt on paint)
    const hov = await ev(`dots.map(d => d.html()).filter(h => h.includes("<b>H1 s0 breakout watch</b>") && /opened 2025-12-2[34] /.test(h))`);
    const got = hov.map(h => h.includes("open — not decided yet") ? "open" : (Object.entries(SAYS).find(([say]) => h.includes(say)) ?? [0, "?"])[1]).sort();
    check(JSON.stringify(got) === JSON.stringify([...WANT[i]].sort()), `cue ${i + 1}: the watches of this stretch read as decided so far`, got);
    check(hov.every(h => h.includes("edge held at") && !h.includes("reversed")), `cue ${i + 1}: each mark's hover is a breakout watch's`, hov.length);
    const labels = await ev(`labelBoxes.map(l => l.text).filter(t => t.includes("bo watch"))`);
    check(labels.length >= WANT[i].length && labels.every(t => t.startsWith("H1 s0 bo watch")) && !(await ev(`labelBoxes.some(l => l.text.includes("M15") || /^s\\d+ bo watch/.test(l.text))`)),
          `cue ${i + 1}: the labels read 'H1 s0 bo watch', the M15 layer is off`, labels.slice(-4));
    if (i === 6) check(labels.includes("H1 s0 bo watch · broke out") , "cue 7: the winning watch's label reads 'broke out'", labels.slice(-4));
    await shot(`${id}_${i + 1}`);
  }
  const cards = await ev(`[...document.querySelectorAll("#cards .card")].map(c => c.innerText)`);
  check(/How do you want to handle it\?/.test(cards.at(-1)), "the last card is the second question", cards.at(-1).slice(0, 80));
})]);
