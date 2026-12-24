---
title: Stage 2: five places where the replay differs from a re-run of the engine on the candles up to that moment
topic: viewer, no-look-ahead
pair: NZD_USD
tf: M15
status: provisional
chosen: census: every difference between the played tape and 998 re-runs, one per H1 close (plan_y_inputs/cut_rerun.py, 503 moments differ) - one example of each of the four kinds that change what is drawn, every instance of the sub kind
created: 2026-12-24
---

# The replay against re-runs on cut data (PLAN_Y stage 2, step 1)

**What it shows.** On the S_X1 save, 2025-11-21 17:00 → 2026-01-12 23:00 UTC, M15 view: the five kinds of difference the
stage 2 measurement found between what the replay shows at a moment and what the engine gives when it is run on the
candles up to that moment only (`engine_v2/plans/plan_y_inputs/cut_rerun.txt`): the window's first structure, the
first_confluence subs dated back (subs 0, 2, 5), a POI picked and later replaced (sub 3), the reversal candidate mark
dated back with the BOS zone's edge moving meanwhile, and the hovers (not shown).

**The question it asks.** What the replay, and later the backtest, should show at a moment: the re-run's reading, the
finished record with late stamps, or today's.

**Decisions it fed.** None yet.

## Filed
