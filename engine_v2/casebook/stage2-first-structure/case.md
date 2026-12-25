---
title: Stage 2, design point 5: the window's first structure (H1 structure 0, 11-17 to 11-26)
topic: viewer, no-look-ahead, market-structure
pair: NZD_USD
tf: H1
status: provisional
chosen: census: the cut re-runs (plan_y_inputs/cut_rerun.py) differ from the replay on H1 cuts 60-171 by the first structure; plan_y_inputs/first_structure_pick.py lists the pick hour by hour on five windows
created: 2026-12-24
---

# The window's first structure (PLAN_Y stage 2, design point 5)

**What it shows.** On the S_X1 save, 2025-11-20 to 11-26, H1 view. The replay draws H1 structure 0 as a BUY structure
from M15 step 463 (H1 115, 11-21 17:00; BOS at the 11-20 22:00 low 0.55808). `structure_engine` picks the first
structure with Scenario 1 read at the frame's LAST candle: the frame's highest high and lowest low, the start = the one
further back. A run that ends at any hour up to H1 171 picks a SELL structure from the 11-17 08:00 high 0.56892 (BOS zone
0.56586-0.56595, CTS confirmed 0.55900, a selling sub); H1 172 (11-26 02:00, high 0.56920) makes the frame's new high and
the pick becomes the BUY structure, dated back (PLAN_Y §10.7).

**The question it asks.** What a backtest's first structure should be: the engine switched on once at the window's first
candle with earlier candles behind it / today's pick with a warm-up / re-picked at every candle.

**Decisions it fed.** Design point 5 (PLAN_Y §10.7): the first-structure rule stays as it is (from the input candle, half a
year back, the earlier of the highest high / lowest low). The input candle is the last knowable candle; everything up to
it is history. Today's replay window is all history, knowingly; the backtest mode (the pull = the backtest window + half a
year before it) comes later. In the stage 2 check a re-run on cut data is given the finished run's pick.

## Filed
- 20261225T072806Z-1 → PLAN_Y §10.7 (the fourth option: keep today's rule; the backtest mode later) (2026-12-25)
