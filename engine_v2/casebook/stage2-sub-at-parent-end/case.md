---
title: Stage 2, design point 1: what the engine says about a live sub while its parent reverses (sub 5, 01-09 to 01-12)
topic: viewer, no-look-ahead, sub-lifecycle
pair: NZD_USD
tf: M15
status: provisional
chosen: census: the cut re-runs (plan_y_inputs/cut_rerun.py) found 2 subs ended at a parent boundary and brought back later (sub 2, sub 5) - this is the one at the H1 reversal, the one the user asked about
created: 2026-12-24
---

# A live sub at its parent's end (PLAN_Y stage 2, design point 1)

**What it shows.** On the S_X1 save, 2026-01-09 12:00 → 2026-01-12 23:00 UTC, M15 view: sub 5 at the H1 reversal. The
finished run has it live without a break (the user's rule: a sub persists across parents). The engine run on the
candles up to any hour in between has it ENDED (`parent_end`) with the new parent's first_confluence trigger `pending`;
it is re-attached, dated back, when the new parent's CTS is confirmed (PLAN_Y §10.2).

**The question it asks.** What the engine should say about the sub in between.

**Decisions it fed.** None yet.

## Filed
