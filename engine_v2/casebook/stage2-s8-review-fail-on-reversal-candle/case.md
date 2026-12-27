---
title: S8 review, open rule 1: one watch fails on the very candle another watch reverses (constructed candles)
topic: viewer, market-structure, reversal-watch, open-rule
pair: NZD_USD (constructed candles)
tf: H1
status: provisional
chosen: the S8 landing review's random search (16,000 constructed series, seed 11 trial 777): the shortest series in which the earliest open watch fails on the candle a later watch reverses; 0 occurrences on the five real windows
created: 2026-12-26
---

# One watch fails, another reverses, on one candle (PLAN_Y stage 2, the S8 landing review)

**What it shows.** CONSTRUCTED candles (not market data; `plans/plan_y_inputs/s8_review_cases/fail_on_reversal_candle_engine_dump.txt`,
one market-structure run from candle 0, the tape built by `plans/plan_y_inputs/make_constructed_tape.py`). A SELL structure;
watch A opens on candle 6 (lock 0.60207), watch B on candle 7 (lock 0.60269); on candle 8 A's only pattern fails and B's
`one_maru_opposite` succeeds. Today: A's `REVERSAL_WATCH_END` reads `closed`, the reversal's `bos_frozen` = 0.60207 (A's lock),
`winning_lock` 0.60269. The statuses candle by candle: `s8_review_cases/watch_statuses.txt`.

**The question it asks.** When a failure and a success land on one candle: release the failed lock first (barrier 0.60269,
A `failed`) or keep the edge as it stood going into the candle (as built)?

**Decisions it fed.** A watch that fails on the candle another watch reverses gives up its lock first; the reversal's barrier is the earliest lock still open (built 2026-12-26, `7703cde`; MARKET_STRUCTURE_SPEC "Reversal watch sets"). The same rule on the trend side (S9, `_trend_watch_read`).

## Filed
- 20261226T234502Z-1 → MARKET_STRUCTURE_SPEC "Reversal watch sets" step 1 + PLAN_Y §10.8.5 "The three corners, answered" (fail first: built, zero change on the reference window) (2026-12-26)
