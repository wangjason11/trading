---
title: S8 review, open rule 3: a pullback confirmation and a reversal on one candle (constructed candles)
topic: viewer, market-structure, reversal-watch, pullback, open-rule
pair: NZD_USD (constructed candles)
tf: H1
status: provisional
chosen: the S8 landing review's random search (seed 12 trial 1053): a series in which a pullback CTS_CONFIRMED and the reversal land on one candle from different first candles; 0 occurrences on the five real windows
created: 2026-12-26
---

# A pullback confirmation and a reversal on one candle (PLAN_Y stage 2, the S8 landing review)

**What it shows.** CONSTRUCTED candles (`plans/plan_y_inputs/s8_review_cases/confirm_and_reverse_engine_dump.txt`). A SELL structure, edge
0.62020; the watch opens on candle 8; on candle 10 the pullback `continuous` (first candle 6) confirms cycle 0's CTS
(`CTS_CONFIRMED`, `RANGE_STARTED`, `STATE_CHANGED` to pullback) and then the watch's `one_maru_opposite` reverses the structure
(`market_structure.py`: the step's winner applies, then the barrier step reads the set - PLAN_Y §10.8.5 "One candle, two
outcomes" case (c)). The CTS zone is known and ended on the same step.

**The question it asks.** On a candle that reverses the structure, is anything else confirmed for it?

**Decisions it fed.** A pullback confirmation and a reversal on one candle are both written, whichever candles their patterns start on - the user's design rule: the pullback confirmation and the reversal watch are two separate, independent processes, neither writes over the other (built 2026-12-26, `7703cde`; shown as the case `stage2-both-written`). The rule binds S9 / S10.

## Filed
- 20261227T000420Z-1 → MARKET_STRUCTURE_SPEC "One candle, two outcomes" (b) + PLAN_Y §10.8.5 "The three corners, answered" (keep both; the same-first-candle pair writes both too — the user's two independent processes; the real case shown as `stage2-both-written`) (2026-12-26)
