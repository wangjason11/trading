---
title: M15: sub 3 cycle 2's zones appear late, drawn back, while price trades into the H1 POI
topic: viewer
pair: NZD_USD
tf: M15
status: provisional
chosen: hand-picked: the first of the two walkthroughs given with the stage-1 prototype (2026-12-19), scripted as the stage-1b demo
created: 2026-12-20
---

# Zones known late, drawn back (M15)

**What it shows.** On the S_X1 save (window 2025-11-15 → 2026-01-20), 2025-12-30 22:00 → 2025-12-31 12:00 UTC: sub 3
cycle 2's sell BOS zone becomes known at 02:15 and its POI at 11:00, each drawn back to its base candle (19.5 h and
24.5 h earlier), while price trades into H1 structure 0 cycle 1's buy POI at 06:00.

**The question it asks.** Re-confirming, now that it has been played, the drawing rule agreed with the viewer plan on
2026-12-19 (PLAN_Y §2 "An element known late is drawn where it belongs"): how a zone known late is drawn.

**Decisions it fed.** Answered 2026-12-23 in words (no option picked): from the base candle, but the part before the
known moment unshaded — the fill only from the moment it became known, the charts' rule (fill = active); never-active
zones hidden, behind their own "collapsed zones" filter (separate from ended zones). Filed as PLAN_Y §8.1 items 1c-1 +
1c-2, built in stage 1c; PLAN_Y §2's drawing rule refined in place.

## Filed
- 20261223T232539Z-1 → PLAN_Y §8.1 (1c-1, 1c-2) + §2 (2026-12-23)
