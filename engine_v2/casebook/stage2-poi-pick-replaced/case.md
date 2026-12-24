---
title: Stage 2, design point 3: a POI while its cycle's CTS is still extending (sub 3 cycle 2, 12-31)
topic: viewer, no-look-ahead, poi
pair: NZD_USD
tf: M15
status: provisional
chosen: census: the cut re-runs (plan_y_inputs/cut_rerun.py) found 2 changes of a POI's pick in 998 hours, both on sub 3 - this is the longer one (8 3/4 hours)
created: 2026-12-24
---

# A POI while its cycle's CTS is still extending (PLAN_Y stage 2, design point 3)

**What it shows.** On the S_X1 save, 2025-12-31, M15 view: sub 3 cycle 2. The engine run on the candles up to each hour
has a live POI at 0.58279–0.58318 (IC M15 2808) from M15 2992; at 3027 the selection, on the extended fib, gives IC 2930
(0.58096–0.58118); the fib locks at 3086 (the cycle's CTS confirmed). The finished run exports only the last pick, with
its first activation at 3027 (PLAN_Y §10.5).

**The question it asks.** What a cycle's POI is while its CTS is still extending.

**Decisions it fed.** Design point 3 (PLAN_Y §10.5): the current pick IS the POI - live and tradeable from the candle it is
picked; when the pick changes it ends there (reason: re-picked) and the new one starts; both stay on the record.

## Filed
- 20261224T183801Z-1 → PLAN_Y §10.5 (the first option) (2026-12-24)
