---
title: Stage 2, S9 built behind a switch: the trend-side edge is held by watches while a breakout forms (the same stretch as before, now the engine's own run)
topic: viewer, market-structure, breakout-watch, trend-side, stage-2
pair: NZD_USD
tf: H1
status: provisional
chosen: the SAME stretch as the case the user answered (`stage2-s9-trend-edge`, H1 2025-12-23 08:00 -> 12-24 03:00, picked there from step 0's census as a set of three watches that fails followed by a forming breakout); here on the engine's own run with the switch on
created: 2026-12-26
---

# The trend-side watch sets, built behind a switch

**What it shows.** The engine with `ENGINE_V2_TREND_WATCH_SETS=1` on the reference window (tape
`plans/plan_y_inputs/tapes/s9_switch_on_2025-11-15_2026-01-20`, built by `make_window_tape.py` from the hourly check's data).
H1 s0 cycle 0, a BUY structure: `BREAKOUT_WATCH_START` on 634 / 635 / 636 (locks 0.58314 / 0.58328 / 0.58381), the third
fails on 637, the first on 639 (the bound -> 0.58328, `watch_lock_released`), the second on 640 (-> 0.58434,
`watch_set_failed`); a wick moves the bound to 0.58448 on 650; the watch from 651 breaks out on 652 (`one_maru_opposite`,
cycle 1, `cts_frozen` 0.58448) - the saved baseline's breakout, candle for candle. The marks read `bo watch`.

**The questions it asks.** (1) Make the switch the default? (2) The one shape that is guarded, not solved (a lock released
strictly between a new cycle's CTS anchor and its apply candle: the embedded fib tracker and the downstream dispatch would
take the threshold move in different orders; 0 on five windows) - leave it for its own landing? Measured: PLAN_Y §10.8.6
"S9 AS BUILT", `plans/plan_y_inputs/s9_build_measure.txt` (423 watches, no decision row differs), `s9_build_fields.txt`,
the hourly check with the switch on `check_tape_s9_switch_on_2025-11-15_2026-01-20.txt` (315 of 998 cuts differ, 316 off;
the cut at this case's forming breakout, H1 651, is clean). Browser check: `plans/plan_y_inputs/e2e_s9_built_check.mjs`.

**Decisions it fed.** The user's YES to the first question ("Yes: make it the default"): `TREND_WATCH_SETS` becomes the default - PLAN_Y §10.8.6 "S9 the default". The second question (the guarded order shape) is NOT answered yet: the guard stays, the fix stays its own landing (register §D.3).

## Filed
- 20261227T044720Z-1 → PLAN_Y §10.8.6 "S9 the default" (the user's yes: make the trend-side watch sets the default, then the comparison, their chart review and a save) (2026-12-26)
