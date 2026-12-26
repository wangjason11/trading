---
title: Stage 2, S8 built: the H1 reversal watch, the BOS held at 0.5736 while it is open (01-09)
topic: viewer, no-look-ahead, market-structure, reversal-watch
pair: NZD_USD
tf: M15
status: provisional
chosen: the reference window's one H1 reversal watch (H1 897-902); the same candles as stage2-pattern-forming, replayed on the S8 build's own output - the user asked for the BOS held at 0.5736 during the watch (2026-12-24)
created: 2026-12-26
---

# The H1 watch, built (PLAN_Y stage 2, S8)

**What it shows.** The S8 build's replay, 2026-01-09 05:00 → 15:00 UTC, M15 view: the H1 07:00 candle (H1 897) closes below
the H1 s0 c1 BOS zone (0.5736) and opens a watch (`REVERSAL_WATCH_START`, lock 0.5736); the bottom is held for H1 897–901;
`continuous` is confirmed on H1 902, the watch's last candle (`REVERSAL_WATCH_END` reversed, `REVERSAL_CANDIDATE` written
there with `apply_idx` 902). The hourly re-runs at H1 897–901 now agree with the replay (PLAN_Y §10.8.5).

**The question it asks.** Whether the build is what the user asked for (commit + save S8).

**Decisions it fed.** The S8 build accepted: commit + save as the new `/compare` baseline (PLAN_Y §10.8.5 "The build AS
BUILT").

## Filed
- 20261226T194520Z-1 → PLAN_Y §10.8.5 "The build AS BUILT" (the user's yes: commit S8 and save it) (2026-12-26)
