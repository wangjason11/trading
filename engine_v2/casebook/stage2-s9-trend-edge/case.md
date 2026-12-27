---
title: Stage 2, S9 step 0: a candle closes beyond the TREND-side edge and its breakout is still forming (measured, nothing built)
topic: viewer, market-structure, breakout-watch, stage-2
pair: NZD_USD
tf: H1
status: provisional
chosen: the H1 trend-side set with the most watches on the reference window (12-23 08:00, three watches, failed) + the hourly check's own example of the other outcome (12-24 01:00, H1 651, a breakout a candle later), both on the same CTS zone; from `plans/plan_y_inputs/s9_step0.py --list`
created: 2026-12-26
---

# The trend-side edge while a breakout forms (PLAN_Y stage 2, S9 step 0)

**What it shows.** The saved baseline (S_Y8) as it is: the H1 s0 c0 CTS zone's top on 2025-12-23. Candle 08:00 closes above the
top 0.58314; today the top moves on that candle and on each of the next five (0.58328 ... 0.58434), because the scan looked
ahead and found no breakout from them. By the user's rule (PLAN_Y §10.6, built for the reversal side as S8's watch sets) three
watches open (08:00 / 09:00 / 10:00, locks 0.58314 / 0.58328 / 0.58381), the top is held, moves to 0.58328 when the first watch
fails on 13:00 and to 0.58434 when the set fails on 14:00 (`plans/plan_y_inputs/s9_trace.txt`). Then 12-24 01:00: a close above
0.58448 whose breakout completes at 02:00 - today the top is held by the look-ahead, a run cut at that hour moves it.

**The question it asks.** Build the trend side as the mirror of the reversal watch sets? The measurement:
`plans/plan_y_inputs/s9_step0.py` / `.txt` / `s9_step0_totals.txt` - 308 sets on five windows, 0 outcomes differ, 0 failed
sets end on another edge, the edge differs on 422 candles (151 on a drawn CTS zone edge).

**Decisions it fed.** YES to the trend-side watch sets as the mirror of the reversal watches, behind a switch first - built 2026-12-26 (PLAN_Y §10.8.6 "S9 AS BUILT"; MARKET_STRUCTURE_SPEC "Trend-side watch sets"); the built engine is shown, and the default asked, in the case `stage2-s9-built`.

## Filed
- 20261227T000851Z-1 → PLAN_Y §10.8.6 "S9 the build" (the user's yes: the mirror of the reversal watches, behind a switch first) (2026-12-26)
