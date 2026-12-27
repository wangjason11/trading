// PLAN_Y stage 2, S10 step 0: the case `stage2-s10-later-candle` (notes only) opens in headless Chrome and plays note by
// note without a page error, on Chart TF M15, each note with its hand-pinned price lines; a screenshot per cue in
// artifacts/replay/shots/.
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_s10_case_check.mjs > engine_v2/plans/plan_y_inputs/e2e_s10_case_check.txt
import { report, run } from "./e2e_browser.mjs";

const id = "stage2-s10-later-candle", N = 4;
report([await run(id, async ({ BASE, check, ev, open, shot, playUntilStop, state }) => {
  await open(`${BASE}/case/${id}`);
  check(await ev("tf") === "M15", "the chart timeframe is M15", await ev("tf"));
  for (let i = 0; i < N; i++) {
    await playUntilStop("16");
    const s = await state();
    check(s.cards.length === 1 && s.cards[0].startsWith("①②③④"[i]), `cue ${i + 1}: the replay stops on it (${s.clock})`, s.cards);
    check(s.priceLines >= 1, `cue ${i + 1}: its price lines are drawn`, s.priceLines);
    await shot(`${id}_${i + 1}`);
  }
  const cards = await ev(`[...document.querySelectorAll("#cards .card")].map(c => c.innerText)`);
  check(/91 patterns ahead/.test(cards.at(-1)) && !/\?\s*$/.test(cards.at(-1).trim()), "the last card is the count, not a question", cards.at(-1).slice(0, 80));
  check((await ev(`document.querySelectorAll("#cards .card input[type=radio]").length`)) === 0, "no answer options anywhere", 0);
})]);
