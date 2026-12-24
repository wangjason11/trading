---
title: Stage 2, design point 2: a first_confluence sub before its probe is final (sub 0, 11-21 to 12-15)
topic: viewer, no-look-ahead, sub-lifecycle, first_confluence
pair: NZD_USD
tf: M15
status: provisional
chosen: census: the only first_confluence probe that RUNS on this window (the other two are duplicates of an existing sub, PLAN_Y sec. 10.3); replayed candle by candle with plan_y_inputs/fc_probe_live.py
created: 2026-12-24
---

# A first_confluence sub before its probe is final (PLAN_Y stage 2, design point 2)

**What it shows.** On the S_X1 save, 2025-11-21 17:00 → 2025-12-15 05:00 UTC, M15 view: sub 0. The trigger is 11-21 18:00
(M15 463); the probe's answer (start M15 454) is the same at every candle from 11-21 16:45 and is final on 12-01 13:15
(M15 1020, the second CTS); the engine writes the record only when the H1 CTS confirms (12-15 04:00), after the sub's
whole life. On 11-25 11:30 price dips 2.8 pips into the candidate's cycle-0 BOS zone (PLAN_Y §10.3).

**The question it asks.** What this cycle's confluence sub is between the trigger and the probe's final answer.

**Decisions it fed.** Design point 2 (PLAN_Y §10.4): nothing to trade before the probe is final - the record exists from
its creation (the later of the trigger and the parent cycle's start), the sub and its zones from the probe's final
answer. The user's rule with it: known is not the same as actionable; probes run from their trigger, the parent's CTS
confirmation is only a cap; a record creation idx is logged.

## Filed
- 20261224T175530Z-1 → PLAN_Y §10.4 (the first option + the user's notes in the chat) (2026-12-24)
