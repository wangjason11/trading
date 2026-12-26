// PLAN_Y stage 2, the S8 landing review's three open-rule cases (constructed candles): each opens in headless Chrome,
// plays note by note to its question without a page error, on Chart TF H1; a screenshot per cue in artifacts/replay/shots/.
// Run from the repo root:  node engine_v2/plans/plan_y_inputs/e2e_review_cases_check.mjs > engine_v2/plans/plan_y_inputs/e2e_review_cases_check.txt
import { report, run } from "./e2e_browser.mjs";

const CASES = { "stage2-s8-review-fail-on-reversal-candle": ["rev watch", "rev watch", "rev watch · closed|rev watch · reversed"],
                "stage2-s8-review-close-break-no-pattern": ["rev watch · failed", "rev watch · failed", "rev watch · failed"],
                "stage2-s8-review-confirm-and-reverse": ["rev watch", "rev watch", "rev watch · reversed"] };
const parts = [];
const OPEN = { "stage2-s8-review-fail-on-reversal-candle": [1, 2, 0], "stage2-s8-review-close-break-no-pattern": [0, 1, 0],
               "stage2-s8-review-confirm-and-reverse": [1, 1, 0] };
for (const [id, want] of Object.entries(CASES)) parts.push(await run(id, async ({ BASE, check, ev, open, shot, playUntilStop, state }) => {
  await open(`${BASE}/case/${id}`); const open_ = OPEN[id];
  check(await ev("tf") === "H1", "the chart timeframe is H1", await ev("tf"));
  for (let i = 0; i < 3; i++) {
    await playUntilStop("16");
    const s = await state(), labels = await ev(`labelBoxes.map(l => l.text).filter(t => t.includes("rev watch"))`);
    const marks = await ev(`dots.map(d => d.html()).filter(h => h.includes("reversal watch")).map(h => h.includes(">decided ") ? "decided" : "open")`);
    check(s.cards.length === 1 && s.cards[0].startsWith("①②③"[i]), `cue ${i + 1}: the replay stops on it (${s.clock})`, s.cards);
    for (const w of want[i].split("|")) check(labels.some(l => l.endsWith(" " + w)), `cue ${i + 1}: a mark reads "${w}"`, labels);
    check(marks.filter(m => m === "open").length === open_[i], `cue ${i + 1}: ${open_[i]} watch mark(s) open`, marks);
    await shot(`${id}_${i + 1}`);
  }
  const q = await ev(`[...document.querySelectorAll("#cards .card")].at(-1).innerText`);
  check(/Which should it be\?|How should a close|should anything else be confirmed/.test(q), "the last card is the question", q.slice(0, 80));
}));
report(parts);
