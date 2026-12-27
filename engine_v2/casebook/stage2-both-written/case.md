---
title: Stage 2, your answer built: a pullback confirmation and a reversal from the SAME first candle, both written (the one real case, M15, 2025-09-18)
topic: viewer, market-structure, reversal-watch, pullback, stage-2
pair: NZD_USD
tf: M15
status: provisional
chosen: the ONLY same-first-candle pullback + reversal on five windows (`plans/plan_y_inputs/s8_corners_count.txt`, corner C: M15, BUY sub from 2025-09-11 12:30, first candle 09-18 06:00, both on 06:45)
created: 2026-12-26
---

# A pullback confirmation and a reversal from the same first candle, both written

**What it shows.** The engine after the user's answer to `stage2-s8-review-confirm-and-reverse` ("2 separate and independent
processes"), on the window 2025-08-01 -> 09-20 (tape `plans/plan_y_inputs/tapes/both_2025-08-01_2025-09-20`, built by
`make_window_tape.py` from the hourly check's data). M15 sub 3, a BUY structure, cycle 1: the 06:00 candle (M15 3288) opens a
reversal watch locked on 0.59054; `one_maru_opposite` from it completes on 06:45 (3291) both as the pullback pattern and as the
watch's reversal pattern. Written on 3291: `RANGE_UPDATED` (`pullback_expand`), `CTS_RECONFIRMED` 0.60076 via
`one_maru_opposite`, `STATE_CHANGED` range -> pullback, then `REVERSAL_CANDIDATE`, `REVERSAL_WATCH_END` `reversed`,
`STATE_CHANGED` pullback -> reversal. Until then: the reversal rows only (from `range`).

**The question it asks.** Is this what the user meant by "both"? Measured old engine against new on the whole window: PLAN_Y
§10.8.5 "The three corners, answered".

**Decisions it fed.** The user's YES ("Yes: this is what I meant by both"): a pullback confirmation and a reversal that complete on one candle are both written, the pullback first - the engine as built in `7703cde` stays (MARKET_STRUCTURE_SPEC "Reversal watch sets"; PLAN_Y §10.8.5 "The three corners, answered").

## Filed
- 20261227T045140Z-1 → PLAN_Y §10.8.5 "The three corners, answered" (the user's yes: this is what they meant by both; nothing to change) (2026-12-26)
