---
title: S8 review, open rule 2: a close beyond the edge from which no pattern can start (constructed candles)
topic: viewer, market-structure, reversal-watch, open-rule
pair: NZD_USD (constructed candles)
tf: H1
status: provisional
chosen: the S8 landing review's random search (seed 11 trial 678): the one series of 4,000 in which a set's first candle fails every pattern on itself; 0 occurrences on the five real windows
created: 2026-12-26
---

# A close beyond the edge with no possible pattern (PLAN_Y stage 2, the S8 landing review)

**What it shows.** CONSTRUCTED candles (`plans/plan_y_inputs/s8_review_cases/close_break_no_pattern_engine_dump.txt`). Candle 26, a
maru down that gapped over the edge 0.62220 and closes at 0.62272: all four patterns FAIL on it at once. Today the engine
writes `REVERSAL_WATCH_START` + `REVERSAL_WATCH_END` (`failed`) + `BOS_THRESHOLD_UPDATED` (`watch_set_failed`, to 0.62320)
on that one candle. The same candle as a LATER candle of an open set (a close beyond the tracker, no pattern possible) gets no
event at all (`market_structure._bos_barrier_step`, step 2).

**The question it asks.** Record such a candle with no watch (the user's words of 12-24: "reversal watch does not start"),
as built, or with a failed watch in both places.

**Decisions it fed.** A close beyond the edge from which no pattern can start opens no watch anywhere; on a set's first candle the set has not started and the edge moves at once with the reason `close_break_no_pattern` (built 2026-12-26, `7703cde`). The same rule on the trend side (S9, `_trend_edge_step`).

## Filed
- 20261226T235238Z-1 → MARKET_STRUCTURE_SPEC "Reversal watch sets" (no watch where no pattern can start; the set has not started; reason `close_break_no_pattern`) + PLAN_Y §10.8.5 "The three corners, answered" (2026-12-26)
