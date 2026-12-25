---
title: Stage 2: when is a first_confluence probe's answer final? (sub 0: 11-27 or 12-01)
topic: viewer, no-look-ahead, sub-lifecycle, first_confluence
pair: NZD_USD
tf: M15
status: provisional
chosen: census: the only first_confluence probe that RUNS on this window (plan_y_inputs/fc_probe_live.py); raised by the cold review of the stage 2 plan (plan_y_inputs/stage2_plan_cold_review.md, reviewer 2 item 1)
created: 2026-12-25
---

# When a first_confluence probe's answer is final (PLAN_Y stage 2, sec. 10.8.7)

**What it shows.** On the S_X1 save, 2025-11-21 17:00 -> 2025-12-01 15:00 UTC, M15 view: sub 0's probe. The trigger is
11-21 18:00 (M15 463). The sub's own cycle 0 CTS is confirmed on M15 802 (11-27 06:45, 0.57320, a pullback pattern); its
second CTS is established on M15 1020 (12-01 13:15). The finished run stamps the probe final at 1020
(`second_cts_reached`); the probe run on the candles up to k (checked live at k = 463, 700, 801, 802, 803, 900, 1019, 1020,
1021) reports `no_retrace` with finalize = k before 802, = 802 for every k in 802..1019, and `second_cts_reached` 1020
from 1020; the retrace window
that can move the start (CTS established + 1 .. the confirmed CTS's anchor - 1) is closed from 802 on. Between the two
candles (218 M15 candles) the sub's with-trend cycle 0 zones are not touched (low 0.57038); its cycle 0 CTS zone
(0.57263-0.57444) is in play and breaks at 1020.

**The question it asks.** Which candle is "final" for the probe, and so the first candle the sub is actionable: the
sub's cycle 0 CTS confirmation (802) or its second CTS (1020, today's stamp).

**Decisions it fed.** PLAN_Y §10.8.10 / §10.8.7 (S11): a first_confluence probe is final at the sub's OWN cycle 0 CTS
confirmation - that candle ends the probe and starts the live sub; the parent's CTS confirmation is the cap; the "two CTS"
condition is replaced (a second CTS can never come before the first cycle's CTS confirmation).

## Filed
- 20261225T090858Z-1 → PLAN_Y §10.8.10 (the first option; re-answered three times within ten minutes, the last entry counts) (2026-12-25)
- 20261225T091223Z-2 → PLAN_Y §10.8.10 (an earlier wording of the last entry) (2026-12-25)
- 20261225T091401Z-3 → PLAN_Y §10.8.10 (an earlier wording of the last entry) (2026-12-25)
- 20261225T091933Z-4 → PLAN_Y §10.8.10 (the answer that counts: 11-27; the sub's cycle 0 CTS confirmation replaces the two-CTS condition) (2026-12-25)
