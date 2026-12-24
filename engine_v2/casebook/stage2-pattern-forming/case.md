---
title: Stage 2, design point 4: a candle closes beyond a zone and its pattern is still forming (the H1 reversal, 01-09)
topic: viewer, no-look-ahead, market-structure, reversal-watch
pair: NZD_USD
tf: M15
status: provisional
chosen: census: the cut re-runs (plan_y_inputs/cut_rerun.py) differ at H1 897-901 (the one H1 reversal watch of the window) and at 6 single hours where a pattern was forming - this is the longest (5 H1 candles)
created: 2026-12-24
---

# A pattern still forming (PLAN_Y stage 2, design point 4)

**What it shows.** On the S_X1 save, 2026-01-09 05:00 → 15:00 UTC, M15 view: the H1 07:00 candle (H1 897) closes below
the H1 s0 c1 BOS zone (0.5736); its reversal pattern (`continuous`) completes on H1 902. The record has
`REVERSAL_CANDIDATE` at 897 (found by looking ahead) and the zone's bottom held; the re-runs cut at H1 897–901 have no
candidate and move the bottom to each low (`rv_anchor_failed`) (PLAN_Y §10.6).

**The question it asks.** What the engine says between the close beyond a zone and its pattern's outcome.

**Decisions it fed.** Design point 4 (PLAN_Y §10.6): undecided while the pattern forms - the zone's edge stays, a watch mark
from the close-break candle, the outcome stamped on the candle that decides it. The mark relabelled `rev watch`.

## Filed
- 20261224T184644Z-1 → PLAN_Y §10.6 (the first option + the user's notes in the chat) (2026-12-24)
