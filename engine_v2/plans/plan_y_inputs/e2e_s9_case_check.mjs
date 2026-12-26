// PLAN_Y stage 2, S9 step 0: the case `stage2-s9-trend-edge` opens in headless Chrome and plays note by note to its
// question without a page error, on Chart TF H1; a screenshot per cue in artifacts/replay/shots/.
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_s9_case_check.mjs > engine_v2/plans/plan_y_inputs/e2e_s9_case_check.txt
import { report, run } from "./e2e_browser.mjs";

const id = "stage2-s9-trend-edge", N = 7;
report([await run(id, async ({ BASE, check, ev, open, shot, playUntilStop, state }) => {
  await open(`${BASE}/case/${id}`);
  check(await ev("tf") === "H1", "the chart timeframe is H1", await ev("tf"));
  for (let i = 0; i < N; i++) {
    await playUntilStop("16");
    const s = await state();
    check(s.cards.length === 1 && s.cards[0].startsWith("①②③④⑤⑥⑦"[i]), `cue ${i + 1}: the replay stops on it (${s.clock})`, s.cards);
    if (i < 6) check(s.priceLines >= 1, `cue ${i + 1}: its price lines are drawn`, s.priceLines);
    await shot(`${id}_${i + 1}`);
  }
  const q = await ev(`[...document.querySelectorAll("#cards .card")].at(-1).innerText`);
  check(/Shall I build it\?/.test(q), "the last card is the question", q.slice(0, 80));
})]);
