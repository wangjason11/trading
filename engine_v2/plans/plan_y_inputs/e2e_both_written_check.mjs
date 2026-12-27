// PLAN_Y stage 2, the S8 review's corners answered: the case `stage2-both-written` (the one real same-first-candle
// pullback + reversal, M15 2025-09-18, on the Aug-Sep window's tape) opens in headless Chrome and plays note by note
// to its question without a page error, on Chart TF M15; a screenshot per cue in artifacts/replay/shots/.
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_both_written_check.mjs > engine_v2/plans/plan_y_inputs/e2e_both_written_check.txt
import { report, run } from "./e2e_browser.mjs";

const id = "stage2-both-written", N = 3;
report([await run(id, async ({ BASE, check, ev, open, shot, playUntilStop, state }) => {
  await open(`${BASE}/case/${id}`);
  check(await ev("tf") === "M15", "the chart timeframe is M15", await ev("tf"));
  for (let i = 0; i < N; i++) {
    await playUntilStop("16");
    const s = await state();
    check(s.cards.length === 1 && s.cards[0].startsWith("①②③"[i]), `cue ${i + 1}: the replay stops on it (${s.clock})`, s.cards);
    check(s.priceLines >= 1, `cue ${i + 1}: its price lines are drawn`, s.priceLines);
    await shot(`${id}_${i + 1}`);
  }
  const q = await ev(`[...document.querySelectorAll("#cards .card")].at(-1).innerText`);
  check(/Is this what you meant\?/.test(q), "the last card is the question", q.slice(0, 80));
})]);
