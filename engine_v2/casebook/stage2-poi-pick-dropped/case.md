---
title: Stage 2, the POI picks: a pick that is dropped with nothing replacing it (H1 cycle 0, 11-21)
topic: viewer, no-look-ahead, poi
pair: NZD_USD
tf: H1
status: provisional
chosen: census: the as-of POI selection at every candle of every structure on five windows (plan_y_inputs/s3_poi_picks.py) found 2 picks that end with no new pick - this is the one on the reference window; the other (October window, 20 hours) is quoted in the question
created: 2026-12-25
---

# A POI pick that is dropped with nothing replacing it (PLAN_Y stage 2, landing S3 step 0)

**What it shows.** On the S_X1 save's tape, 2025-11-21, H1 view: the H1 structure's cycle 0. The engine run on the candles
up to H1 115 (17:00) and 116 has a live POI at 0.55914–0.56064 (IC H1 112, 14:00; ranked, the other candidate a pinbar);
at H1 117 (19:00) the CTS moves to 0.56154 and the fib deactivates (all imbalances filled) - no POI; the fib reactivates
at H1 172 and the selection has no IC (the only candidate a pinbar). The finished run has no POI for the cycle
(`plan_y_inputs/s3_poi_picks.txt`, `s3_dropped_pick.txt`).

**The question it asks.** What happens to a live pick when the selection finds no candle any more: inactive (today's
convention) or ended (a new end reason).

**Decisions it fed.** PLAN_Y §10.8.10 item 6 / §10.8.3 (S3): a dropped pick goes inactive on that candle and stays on
the record (as built); the selection and the activation are two processes; a replaced pick that is picked again ends
and restarts. No third way to end (the census `plan_y_inputs/s3_pick_returns.txt`: picked again 0 of 19; the user, in
the chat: "agreed, keep what is built").

## Filed
- 20261225T205548Z-1 → PLAN_Y §10.8.10 item 6 ("Your recommendation is correct"; the follow-up census owed) (2026-12-25)
