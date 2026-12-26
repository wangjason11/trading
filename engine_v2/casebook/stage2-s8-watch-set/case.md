---
title: Stage 2, S8 built: your watch set with two watches, now the engine's own (sub 0, 12-15)
topic: viewer, no-look-ahead, market-structure, reversal-watch
pair: NZD_USD
tf: M15
status: provisional
chosen: the reference window's one watch set with two watches (plan_y_inputs/s8_step0.txt, set M15 1936-1940); the same candles as stage2-watch-set, replayed on the S8 build's own output
created: 2026-12-26
---

# The watch set, built (PLAN_Y stage 2, S8)

**What it shows.** The S8 build's replay (tape `plans/plan_y_inputs/tapes/s8_2025-11-15_2026-01-20/`), 2025-12-15, M15 view,
sub 0. The engine itself now does what `stage2-watch-set` drew by hand: watch 1 opens at M15 1936 (lock 0.57877), watch 2
at 1937 (lock 0.57828), watch 2 fails at 1939 (`REVERSAL_WATCH_END` failed, nothing moves), watch 1 reverses at 1940
(`one_maru_continuous`). One `rev watch` dot per watch, dark while open, grey with its outcome from the deciding candle.
Only the tracker is pinned by hand (it is a `_final.csv` column, not on the tape). PLAN_Y §10.8.5 "The build as landed".

**Decisions it fed.** None yet (the review question is in `stage2-s8-h1-watch`).

## Filed
