---
title: Stage 2, S8 built: two breaks that fail, then the reversal (sub 1, 12-22)
topic: viewer, no-look-ahead, market-structure, reversal-watch
pair: NZD_USD
tf: M15
status: provisional
chosen: the reference window's three failed sets are on subs 1 and 2 (plan_y_inputs/s8_step0.txt); this one has two of them and a reversal in one afternoon - the same candles as stage2-watch-rule, replayed on the S8 build's own output
created: 2026-12-26
---

# Failed breaks, built (PLAN_Y stage 2, S8)

**What it shows.** The S8 build's replay, 2025-12-22, M15 view, sub 1 (selling): close-breaks at M15 2455 and 2460 open a
watch each (locks 0.57884, 0.57897) that fails one candle later - the zone's top moves on the failing candle (2456 →
0.57897, 2461 → 0.57926; `BOS_THRESHOLD_UPDATED` `watch_set_failed`), where the engine used to move it on the close-break
candle itself, knowing the next candle. Watch 3 (2465, lock 0.57926) reverses at 2470 by `continuous`, on its last candle.

**Decisions it fed.** None yet (the review question is in `stage2-s8-h1-watch`).

## Filed
