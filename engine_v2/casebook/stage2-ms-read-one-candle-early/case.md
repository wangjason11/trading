---
title: Stage 2, a look-ahead found: the engine's own POI read is one candle early (M15, 2026-03-18 12:00)
topic: viewer, no-look-ahead, poi, market-structure
pair: NZD_USD
tf: M15
status: provisional
chosen: census: every in-flight POI read of every market-structure run on five windows, each compared with the same read on the candles up to its moment (plan_y_inputs/s3_ms_read_variant.py) - 1 of 1,350 differs; this is it
created: 2026-12-25
---

# The engine's own POI read is one candle early (PLAN_Y stage 2, found while landing S3)

**What it shows.** On the 2026-02-01 → 03-20 window's tape (`plan_y_inputs/tapes/2026-02-01_2026-03-20`, built by
`plan_y_inputs/make_window_tape.py`), M15 view, 2026-03-18: sub 3 (selling, starts M15 3124, lifecycle start 3166),
cycle 0, fib 3124..3132. At the CTS update of M15 3132 (12:00) the market structure's in-flight read
(`poi_zones.poi_inner_for_fib`, the IC selection on the WHOLE frame) answers IC 3131 (inner 0.58499); on the candles up
to 3132 the only IC candidate is 3128 (inner 0.58568). 3131 qualifies through the imbalance c1 3131 / c2 3132 / c3 3133,
which exists from 3133's close (formed_at 3133). The read at 3133 is correct (`plan_y_inputs/s3_whole_frame_pick.txt`).

**The numbers.** Five windows, 1,350 reads with a fib, 1 differs; the variant (the read on the candles up to its
moment, the imbalances formed by it) changes 0 output tables on all five (`plan_y_inputs/s3_ms_read_variant.txt`).

**The question it asks.** Fix the read to ask as of its own candle (the c3 knowability rule), or leave it.

**Decisions it fed.** PLAN_Y §10.8.10 item 7 / §10.8.3: fix it - the read asks as of its own candle (landing S3b,
its own `/compare`).

## Filed
- 20261225T210042Z-1 → PLAN_Y §10.8.10 item 7 (yes: the read asks as of its own candle) (2026-12-25)
  - BUILT 2026-12-25 as landing S3b (PLAN_Y §10.8.3 "S3b as built"): the read is cut at its own candle and asked
    again on the first candle after the CTS anchor that uses it (without that the read would be stale at 12:30, where
    this case shows it right); 0 of 6,311 tested candles read another POI edge, 0 output tables change on five windows.
