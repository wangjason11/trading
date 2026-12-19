# PLAN_Y — The live-style replay viewer (Week 9 Part 2a)

**Status:** stage 1 (the prototype) IN PROGRESS — 2026-12-19.

## 1. Why (the user, 2026-12-19)

The user asked for an "integrated visualization system / engine that mimics live trading scenarios & environment":
every example SHOWN as it would unfold live, candle by candle, instead of described by candle index ("show, don't
tell" — verbatim in `strategy/BUILD_REMINDERS.md`, addendum 2026-12-19). "This should look maybe like something
similar to TradingView where depending on the TF we are operating in, each new candle can / would appear as the time
unit passes"; patterns, market structure, zone triggers and activation "in sync". It comes BEFORE the thesis baseline
questions continue (Appendix B: OQ-1…4 re-opened as provisional on 2026-12-19; OQ-19, the stop-loss / take-profit spec,
added).

## 2. Decisions (the user, 2026-12-19 — "Plan + TradingView library")

- **The renderer:** TradingView's open-source charting library, Lightweight Charts™ (npm `lightweight-charts` 5.4.0,
  Apache-2.0), vendored in `engine_v2/replay_viewer/vendor/`; a standalone HTML page (no server; opens by double-click).
  Its attribution requirement (a link to tradingview.com) is met by the chart's `attributionLogo` (left on). The
  existing Plotly charts stay as they are — the full-window views.
- **How the replay knows what was knowable:** the AS-OF TAPE. One engine run; every element carries the clock moment
  it became known and each later state change (bounds, active / inactive, end); the viewer reveals and updates elements
  as the clock passes those moments. NOT a re-run per candle (~1 min × ~4,200 M15 candles). The tape's correctness is
  checked against cut-off re-runs at sampled moments (stage 2) — a mismatch is a look-ahead or a missing stamp.
- **The clock** = the finest candles loaded (M15 now; M5 once Part 2a's 5M candles exist). Clock step `k` = "M15
  candle k has CLOSED". Viewing H1 while the clock steps M15: the current H1 candle builds up across its four steps,
  as on TradingView; H1 elements change only at H1 closes. OANDA serves historical candles (down to 5 s), not ticks.
- **An element known late is drawn where it belongs:** e.g. a BOS zone appears at its confirmation, its box starting
  at its base candle — what a live platform does.
- Every engine element type eventually; style values from `charting/style_registry.py` so the colours match.

## 3. Stages (each one something the user looks at)

1. **Prototype on S_X1** (this session): H1 + M15 candles with the forming H1 candle; play / pause / step / speed,
   the TF switch, jump to a time or index; CTS / BOS events and KL / POI zones appearing, updating (bounds as of the
   clock, POI active / inactive) and ending at their recorded moments. The tape is built from a SAVE (the S_X1 CSVs +
   `plans/thesis_oq_inputs/m15_candles_S_X1.csv`), a prototype shortcut. **Acceptance:** the user's review of the look
   and the controls — chart rules need a rendered example before they are locked.
2. **The full as-of tape + the no-look-ahead check** ⇧ (its design: escalation candidate — Claude Fable 5.2 at `high`):
   the tape exported from the run itself (`run_replay` / the orchestrator's attrs + events), every element type's
   knowable-from stamp audited; the check re-runs the pipeline on data cut at sampled moments and compares with the
   tape's state there. Absorbs Part 2a's "zones as of candle t" + "the causality test"; the stable zone IDs land here.
3. **Full coverage:** candle patterns, imbalances, fibs, wave candles, WVMI, proximity triggers, the sub lifecycle;
   hovers as of the clock; 5M candles (Part 2a).
4. **The trade layer** (after OQ-19 and the first simulator, Part 2b): entry windows opening / closing, the lock, the
   fill, the stop / TP, the R — every rule option switchable, so each baseline question is re-asked by PLAYING its
   options on the example.

## 4. Stage 1 — the prototype

Code: `engine_v2/replay_viewer/` — `export_tape.py` (the tape + the self-contained HTML), `viewer_template.html`
(the page; the library and the tape are inlined into the output so it opens from disk), `vendor/` (the library + its
LICENSE). Output: `artifacts/replay/<name>.html` (gitignored like every artifact).

Recorded moments the prototype takes as given (stage 2 verifies them): a KL zone is known at `meta["confirmed_idx"]`,
its bounds change at each `bounds_steps[*].expanded_idx` (never before the confirmation), it ends at `end_idx`; a POI
is known at `confirmed_idx` (`None` = never confirmed → not drawn), its `activation_history` gives the active /
inactive stretches; an event is known at its `ev.idx` (= the moment, Plan E). An H1 index `i` maps to the clock at
the close of its hour's last M15 candle (`_map_parent_idx_to_m15_hour_end`'s rule); a sub's indices are M15 frame
indices (checked: 80 / 80 base / IC index-time pairs, `plans/thesis_oq_inputs/fetch_m15_frame.py`). A KL zone with
an empty `activation_history` (confirmed and ended on the same candle) is not drawn.

## 5. Log

- 2026-12-19 — the plan agreed by the user ("Plan + TradingView library"); stage 1 started.
- 2026-12-19 — **stage 1 BUILT**, awaiting the user's review: `python -m engine_v2.replay_viewer.export_tape --save
  artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223 --m15
  engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv` → `artifacts/replay/replay_S_X1.html` (0.53 MB). Tape: 4,228
  M15 / 1,058 H1 candles, 59 zones (H1 8, M15 51), 86 events; the engine's H1 candles = the M15 aggregation (0 differ);
  14 zones not drawn (12 KL zones confirmed and ended on one candle — the collapsed cycles — and 2 POIs never
  confirmed). A link opens a moment: `#t=2025-12-31 15:00&tf=M15` (or `#k=` / `#h1=`; `&unit=m15`, `&ended=1`,
  `&zoom=N`). Checked by headless Chrome renders + the suite (2,176 passed). Found while building:
  * **A look-ahead caught by the first render:** an event was first stamped "known at its moment" — but a structure's
    early history is built when the structure starts (an H1 structure after a reversal; a sub from `starting_idx` at
    its `start_idx`), so H1 structure 1's events showed on Dec 30–31, nine days before its reversal (Jan 9 12:00).
    Fixed: an event is known no earlier than its structure exists (the H1 structure's first KL confirmation; the
    sub's `start_idx`) and is drawn back on its own candle; the side panel marks it "built now, back-dated to …".
    31 of the 86 events are back-dated. Zones need no such floor — their `confirmed_idx` is already floored.
  * The library's `logicalToCoordinate` returns 0 for a fractional bar position: edges = whole bars ± half a bar.
  * Stage 2 must audit: a KL bound expansion's `expanded_idx` (some are `range_sync` back-fills — the moment the
    engine KNEW the expansion may be later than the candle it is stamped on); the zones' `confirmed_idx` floors; the
    POI activation toggles.
