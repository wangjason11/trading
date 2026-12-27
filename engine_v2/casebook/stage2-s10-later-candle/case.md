---
title: Stage 2, S10 measured: a pattern from a later candle that completes first (sub 3's history, 12-26; nothing built)
topic: viewer, no-look-ahead, market-structure, patterns, pullback, stage-2
pair: NZD_USD
tf: M15
status: provisional
chosen: the reference window's one case of S10 step 0's three (plan_y_inputs/s10_step0.txt, switch on: "EARLIER"); the other two are continuation breakouts on other windows (M15 2025-10-07 06:45 / 07:00, 2026-03-13 19:45 / 20:00)
created: 2026-12-26
---

# A later candle's pattern that completes first (PLAN_Y stage 2, S10 step 0)

**What it shows.** The saved engine (tape `plans/plan_y_inputs/tapes/s8_2025-11-15_2026-01-20/`), M15 sub 3 (SELL, cycle 0, low
0.58180 at M15 2736), a range with its pullback bound at 0.58270. M15 2749 (13:15) closes above the bound: the scan picks the
pullback `one_maru_continuous` from 2749, applied on 2752 (14:00) - `CTS_CONFIRMED` cycle 0, `pattern_anchor_idx` 2749 - and
steps 2750 / 2751 without a pattern read. Read as the watch sets would (the candle closes beyond the tracker 0.58282, `status_at`
with the candles so far): `one_maru_opposite` from 2750 succeeds on 2751 (13:45). Under the user's rule the confirmation is on
2751, from 2750. Nothing is built; the notes say what would change.

**No question.** The rule is the user's (PLAN_Y §10.6c / §10.8.10: the first success in real time wins everywhere, ties to the earliest first
candle, a success closes the others); the notes show the measured count. Sub 3 is created at M15 2829 (12-29 09:30, sub 2's reversal):
these candles are its back-dated history, so nothing of it is on the tape here - its two prices are pinned by hand. Of the three
EARLIER cases the two others are live (Oct-Nov sub 0 inside its probe, Feb-Mar sub 1), both continuation breakouts with no range.
Measured: `plans/plan_y_inputs/s10_step0.py` / `.txt` - five windows, switch on: 91 patterns picked ahead; hidden patterns from the
candles they skip: 3 EARLIER, 8 on the SAME candle, 27 LATER, 104 fail. PLAN_Y §10.8.6 "S10 step 0".

**Decisions it fed.** (none yet)

## Filed
