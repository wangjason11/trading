# Architecture & System Design (through Week 8)

This doc explains the “shape” of the system so a new engineer can extend it without breaking project invariants.

---

## Design goals

1. **Explainable decisions**
   - Every trade-relevant claim must be backed by (a) dataframe columns, and (b) emitted events.
2. **Deterministic replay**
   - Given the same input candles, the full pipeline should produce identical outputs.
3. **Event-driven composition**
   - Each stage produces explicit outputs that downstream stages consume.
4. **Visualization-first**
   - The canonical debugging tool is the replay chart.

---

## Execution model

### 1) Batch / Replay (today)
- We simulate “live timing” by:
  - Computing features/patterns on the full df
  - Emitting structure events at the candle index where they would have become known
  - Back-filling the candles before a decision candle offline when thresholds are known only after a lookahead window
- The data fetch (`run_replay.main`, the `data_fetch` timing): the H1 frame (`fetch_history_with_auto_extend`), then
  the FLOOR SEEDS — the H1 history before the frame's first candle and, with M15 on, the M15 history before the same
  time (`fetch_floor_seeds`, 400-candle steps until each holds 2 windows = 180 body-% pinbars, PLAN_U U2, and has
  converged — the floor loop ends on the same window without its first window, PLAN_U U3b). They only
  fill the first windows of the rolling pinbar body floor (`features/pinbar_body_floor.py`) and are dropped: the frame
  and every candle index are unchanged. `run_pipeline(df, floor_seeds=…)` makes no network call; the M15 frame itself
  is fetched inside the pipeline (`_run_multi_tf_dual`), only when the H1 has triggers.

The MarketStructure engine is explicitly sequential: look-ahead windows (pattern confirmation, range evaluation) are back-filled offline inside one forward pass. It never rewinds — the reversal-watch expiry's rewind, the last one, was removed 2026-09-29 (F3b; MARKET_STRUCTURE_SPEC "Look-ahead windows without rewinds").【fileciteturn1file0】

### 2) Live (future)
- Same logic should be usable incrementally:
  - Candle features per new candle
  - Pattern detection per new candle
  - Market structure update per new candle
  - Zones updated by structure events (no additional rewinds/waits)

#### Stateless function + caller-managed state pattern (live-mode prep)

When adding components that may run repeatedly as new candles arrive,
prefer **stateless functions with explicit pending/finalized status** over
stateful tracker classes that internalize iteration state. Callers manage
the small amount of state they need (e.g., the current best `start_idx`)
externally and re-invoke the function per new candle.

**Example (already in place):** `structure/unified_probe.py` — a probe that
cannot resolve within its bound returns a `*_pending` / `max_iterations`
condition (the caller builds nothing for that trigger) instead of a guess;
a defined `probe_end_idx` is a real terminal. (The original example,
`compute_structure_scenario_3` Phase 1's `end_idx` split, was deleted
2026-09-30 with that function.)

A live caller re-invokes the probe with the same or advanced `start_idx`
each new candle, and uses status to decide whether to start downstream
work. No tracker class needed. New similar features should follow this
pattern unless there's a strong reason to encapsulate state in a class.

---

## Data model contracts

### The dataframe is the shared “truth”
Each stage:
- Adds well-scoped columns (avoid overwriting unrelated columns)
- Optionally writes debug columns (suffix `_debug` recommended)
- Leaves earlier columns intact

### Event contracts
Downstream components must rely on events over inference. An `event.meta` key is renamed, or the meaning of `ev.idx` /
`ev.price` / a meta key changed, only by an atomic migration — LANDMINES "Event Contract Rules" rule 3 (type names
are never changed and meta fields never removed: rules 1–2).

#### PatternEvent
Produced by structure patterns:
- `name`: continuous / double_maru / one_maru_continuous / one_maru_opposite
- `status`: SUCCESS / CONFIRMED / FAIL_NEEDS_CONFIRM
- `start_idx`, `end_idx`, `confirmation_idx` (if confirmed)
- `confirmation_threshold` (for confirmation lookahead)
- `break_threshold_used` (range or BOS/CTS thresholds)

The pattern selection is defined in BreakoutPatterns: the first pattern to succeed in real time wins (MARKET_STRUCTURE_SPEC "Patterns in real time").【fileciteturn2file7】

#### StructureEvent
Produced by MarketStructure:
- `category`: STRUCTURE / RANGE / (etc)
- `type` examples:
  - `CTS_ESTABLISHED`, `CTS_CONFIRMED`, `CTS_UPDATED`
  - `BOS_CONFIRMED`
  - `RANGE_STARTED`, `RANGE_UPDATED`, `RANGE_RESET`
  - threshold events such as `CTS_THRESHOLD_UPDATED` (used for zones)

**`ev.idx` convention — IMPORTANT (the CANONICAL per-event field table; every other doc points here).**
`ev.idx` is the event's **moment** — the candle at which it became knowable — on every CTS / BOS
event (the types `ef.event_moment` defines) since Plan E E4 (`CTS_ESTABLISHED` E4a, `BOS_CONFIRMED` E4b,
pattern-path `CTS_UPDATED` E4c, all 2026-09-25; before, those three stamped a **price location** there,
a historical, element-definition field). The exception outside that family: `REVERSAL_CANDIDATE`
stamps its pattern's first candle (a pattern-realm anchor) and carries its moment — the candle the reversal was
decided on, since PLAN_Y stage 2 S8 (2026-12-26) — in `meta["apply_idx"]` (row below). In the naming standard (GLOSSARY "Naming Standard") that location is the element's **anchor**
(a structure endpoint) and the knowable candle its **moment**; a `CTS_ESTABLISHED` / `BOS_CONFIRMED` /
pattern-path `CTS_UPDATED` carries both in meta (`cts_anchor_idx` / `bos_anchor_idx` and `confirmed_at`).
Timing / lifecycle reads (scan windows, lifecycle starts/ends, activation gates, "knowable-at" clips)
use the **moment** column (`ef.event_moment`), location reads the **anchor** column
(`ef.cts_anchor_idx` / `ef.bos_anchor_idx`) — never the raw `ev.idx` of a CTS / BOS event — the
"real-time vs historical: never mix" rule. `ev.price` stays the ANCHOR's price on every CTS / BOS event
(PLAN_E Q19): after a flip, `ev.idx` and `ev.price` no longer name the same candle — pair the price with
the anchor key. Verified against the emitters in `structure/market_structure.py` and live on the
reference window (zones-pass audit, 2026-09-22; the `CTS_THRESHOLD_UPDATED` row added by Plan F,
2026-09-24, verified against its emitter; the `ev.price` column and the E4a / E4b rows, 2026-09-25).

| Event | `ev.idx` | The moment (knowable at) | The anchor (price location) | `ev.price` | Other index meta |
|---|---|---|---|---|---|
| `CTS_ESTABLISHED` | **the moment** (Plan E E4a, 2026-09-25 — the emitter asserts `ev.idx == meta["confirmed_at"]`; before E4a it was the CTS anchor) | `meta["confirmed_at"]` = the pattern's apply candle (`end_idx` on SUCCESS, `confirmation_idx` on CONFIRMED). Equals the same cycle's `BOS_CONFIRMED.meta["confirmed_at"]` **by construction** (one `apply_idx`, one emission block; `multitf/parent_tables.py` asserts it) | `meta["cts_anchor_idx"]` (Plan E E2a; `ef.cts_anchor_idx`) = the new cycle's CTS **anchor**: the breakout pattern's extreme candle — the FIRST argmax(`h`) (sd +1) / argmin(`l`) (sd −1) over the winning pattern's span `[start_idx, max(end_idx, confirmation_idx)]` (`_cts_from_breakout_event`) — adopted as the cycle's CTS. When the anchor precedes the apply candle it is adopted retroactively: no CTS event is emitted when the anchor candle closes (raw CTS updates are off during the anchor→apply back-fill of an establishing cycle; the back-fill still runs `_bos_barrier_step` and the reversal-watch checks, which can emit their own events) | the anchor's high (sd +1) / low (sd −1) — when the anchor lags, NOT a price of the `ev.idx` candle | `meta["pattern_anchor_idx"]` = the breakout pattern's FIRST candle (`ev.start_idx`, the MS scan candle) — the PATTERN-realm anchor (renamed from `anchor_idx`, Plan E E1), **not necessarily the CTS anchor** (the two coincide when the pattern's first candle holds the extreme; 0 of 34 `CTS_ESTABLISHED` rows on the reference window) and never a timing value. Non-index meta: `cts_frozen` (PLAN_I S2, 2026-10-07) = the `cts_threshold` MS holds as it establishes the cycle — cycle c−1's frozen threshold the breakout broke (None on cycle 0; read as `meta["cts_frozen"]`, the key always present) — a price, in no `*_META_IDX_KEYS` list |
| `BOS_CONFIRMED` | **the moment** (Plan E E4b, 2026-09-25 — the emitter asserts `ev.idx == meta["confirmed_at"]`, and since 2026-09-28 `bos_anchor_idx <= ev.idx`; before E4b it was the BOS anchor) | `meta["confirmed_at"]` (the same `apply_idx` as the cycle's `CTS_ESTABLISHED`; it is only ever emitted together with one) | `meta["bos_anchor_idx"]` (Plan E E2a; `ef.bos_anchor_idx`) = the BOS **anchor**: the extreme found by the BOS search (cycle 0: the extreme in `[start, cts_idx−1]`; cycle ≥ 1: the retracement extreme in `[window start, the new CTS anchor]` since PLAN_J J3 — so also `<=` the cycle's CTS anchor; a CTS anchor before the window start, the F17 (i) shape, raises since 2026-10-09 — unreached since PLAN_J J2) — `<= confirmed_at`, asserted at the emit since 2026-09-28 (34/34 on the reference window before; `_select_bos_on_breakout`'s swap of a reversed `[window_start, apply]` window — the one way to search past the apply candle, no legal path found — now crashes instead of silently emitting a later anchor; since J3 the window ends at the CTS anchor <= the apply, and since 2026-10-09 a reversed window raises in `_select_bos_on_breakout` itself — no swap) | the BOS level (the anchor's price; stays after E4b) | MS state `st.bos` (was `st.bos_confirmed`) is built from the anchor, not from `ev.idx`. `meta["ended_watch_pattern_anchor_idx"]` (2026-09-29; cycle >= 1 only, and only when the new cycle ended an open watch) = the close-break candle (`REVERSAL_WATCH_START` idx) of the EARLIEST of the reversal watches this new cycle ended (every open watch of the set gets its own `REVERSAL_WATCH_END` `superseded`) (MARKET_STRUCTURE_SPEC "A new cycle ends an open watch"). `meta["last_pullback_apply_idx"]` (`pb_start` until Post-E·4, 2026-09-29d) = a MOMENT: the apply candle of the last pullback pattern since the previous cycle was established (`None` on cycle 0 and before any pullback; the start of `_select_bos_on_breakout`'s window when a pullback fired) |
| `CTS_UPDATED` | Raw path (`meta["via"] == CTS_UPDATED_RAW_VIA`, `"replay_raw"` — the constant in `structure/event_fields.py`, one definition of "raw path"): the processed candle whose wick made a new high/low — knowable at its close, anchor and moment at once. Pattern path (`via` = a pattern name; a breakout while the cycle is unconfirmed whose pattern extreme is a strict new extreme — MARKET_STRUCTURE_SPEC "CTS"): **the moment**, the pattern's apply candle (Plan E E4c, 2026-09-25 — the emitter asserts `ev.idx == meta["confirmed_at"]`; before E4c it was the pattern's extreme candle, the anchor) | raw path: `ev.idx`. Pattern path: `meta["confirmed_at"]` = `ev.idx` (recorded since Plan E E3·0, 2026-09-24; the raw path carries no `confirmed_at`) — `event_moment` returns it | raw path: `ev.idx`. Pattern path: `meta["cts_anchor_idx"]` (Plan E E4c; `ef.cts_anchor_idx`) = the pattern's extreme candle, which since 2026-09-27 always IS its apply candle (asserted at the emit): raw updates stay on during a non-establishing back-fill, so every span candle before the apply candle was raw-processed in the back-fill, so none lies beyond the current CTS (one that did became the CTS: a tie); only the apply candle, not yet raw-processed, can be a strict new extreme — a pattern whose extreme sits earlier emits nothing (the reference window's one former lagging row, confluence sub 2 anchor 2468 / moment 2470, was such a same-price duplicate of the raw 2468 update; now 0 of 36 pattern-path rows lag). Readers still take the role from the accessors (defence in depth; `tests/test_e4_simulation.py` injects a lagging one) | the new extreme's high / low (the anchor's) | pattern path: `confirmed_at`, `cts_anchor_idx` |
| `CTS_CONFIRMED` / `CTS_RECONFIRMED` | the confirmation candle (pullback apply candle, or the proximity candle) | `ev.idx` == `meta["confirmed_at"]` | `meta["cts_anchor_idx"]` = `st.cts.idx` at confirmation = the CURRENT CTS anchor (equals the same cycle's `CTS_ESTABLISHED` anchor unless a `CTS_UPDATED` moved it). Measured: equal on only 7 of the 32 `CTS_CONFIRMED` rows on the reference window (6 of 26 unique cycles — a sub on both lenses counts once; re-measured 2026-10-27 on S_T2) — never assume either way | the current CTS price (`st.cts.price`) | a `CTS_CONFIRMED` by a pullback pattern: `meta["pattern_anchor_idx"]` = the PULLBACK pattern's first candle (since 2026-10-26, "WVMI back on the chart" step 3 — WVMI's first temporary LP reads the pattern's candles; `ef.pattern_anchor_idx`); none on a proximity `CTS_CONFIRMED` or a `CTS_RECONFIRMED` |
| `CTS_THRESHOLD_UPDATED` | NOT a price location: the processing candle whose range sync moved the CTS threshold — emitted only by `_sync_thresholds_from_range(i)` (active-range upkeep `_update_active_range(i)`, a pullback's apply candle, the sd-proximity confirmation candle) | `ev.idx` | — | the new threshold (the range breakout bound) | — (`meta["prev"]` is a price) |
| `REVERSAL_CANDIDATE` | the WINNING watch's first candle — the reversal pattern's pattern-realm anchor (`meta["pattern_anchor_idx"]`, same value) | `meta["apply_idx"]` = the candle the reversal was DECIDED and applied on. Since PLAN_Y stage 2 S8 (2026-12-26) the event is WRITTEN on that candle (the watch set, MARKET_STRUCTURE_SPEC "Reversal watch sets"), so every candidate is a realised reversal, `apply_idx` == its `STATE_CHANGED(to=reversal)`'s `ev.idx`, and `sub_structure_pool.knowable_at_idx` keys it on `apply_idx`. (Until S8 it was written on the first candle with a SCHEDULED apply — a prediction, unrealised when a new cycle ended the watch or an earlier reversal landed.) Readers of the reversal take `STATE_CHANGED(to=reversal)` at its `ev.idx`, via `structure_lifecycle.compute_reversal_idx_by_sid` (KL / POI / the fib finalize / charts, the orchestrator's FibTracker / terminal / prev-BOS map, the zone-proximity scan cap, the H1-main `SidRecord.end_event_idx`) | — (pattern realm only) | the knowable BOS edge on the deciding candle = the earliest open watch's lock (`meta["bos_frozen"]`); the winner's own lock is `meta["winning_lock"]` | `meta["expires_idx"]` (the winning watch's last candle = its first + `range_max_k`, not clamped at the data edge since S8), `meta["set_start_idx"]` (the set's first candle) — entity-absolute in the M15 lens CSVs |
| `REVERSAL_WATCH_START` | the candle that opened the watch — it closed beyond the BOS edge (a set's first watch) or beyond the set's tracker (a later watch); one event per watch since PLAN_Y stage 2 S8 (`_open_watch`) | `ev.idx` | — (pattern realm only) | the watch's LOCK (`meta["bos_frozen"]`): the value its candle closed beyond | `meta["pattern_anchor_idx"]` = that same candle; `meta["expires_idx"]` (its last candle, first + `range_max_k`, not clamped at the data edge); `meta["set_start_idx"]` — entity-absolute in the M15 lens CSVs |
| `REVERSAL_WATCH_END` (since PLAN_Y stage 2 S8, 2026-12-26) | the candle the watch was decided on | `ev.idx` | — (pattern realm only) | the watch's lock (`meta["bos_frozen"]`) | `meta["pattern_anchor_idx"]` = the watch's first candle (pairs it with its `REVERSAL_WATCH_START`); `meta["set_start_idx"]`; `meta["outcome"]`: `failed` (its patterns all failed — its lock dropped), `reversed` (it won the reversal), `closed` (another watch of its set won), `superseded` (a new cycle ended the set). A watch still open on a run's last candle has no end event |
| `BREAKOUT_WATCH_START` / `BREAKOUT_WATCH_END` (since PLAN_Y stage 2 S9, 2026-12-26; the default since the same day — not written with the switch `TREND_WATCH_SETS` off) | START: the candle that opened the trend-side watch (it closed beyond the range's breakout bound, or beyond the set's tracker); END: the candle the watch was decided on | `ev.idx` | — (pattern realm only) | the watch's lock (`meta["lock"]`): the bound / tracker value its candle closed beyond | `meta["pattern_anchor_idx"]` = the watch's first candle (pairs END with START); `meta["set_start_idx"]`; START `meta["expires_idx"]` (first + `range_max_k`); END `meta["outcome"]`: `failed` / `broke_out` (with `meta["pattern"]`) / `closed` / `superseded` — entity-absolute in the M15 lens CSVs. A watch open at its structure's lifecycle end has no END row. MARKET_STRUCTURE_SPEC "Trend-side watch sets" |
| `STATE_CHANGED` | the candle at which the state change takes effect: the processed candle, a pattern's apply candle, or a range's confirm candle | `ev.idx` | — | none | `meta["effective_idx"]` == `ev.idx` on EVERY row since PLAN_N N3 (2026-10-12; `_set_state` asserts it is never overridden — until then a `to=range` / `reason="range_confirmed"` row carried the range-start anchor there, now `RANGE_STARTED.meta["range_anchor_idx"]`); entity-absolute in the M15 lens CSVs since Post-E·2 (2026-09-26; slice-local before). On `to=reversal` only, `meta["bos_frozen"]` = the knowable edge on the reversal's candle (the earliest open watch's lock; the next structure's cross-fib limit) and `meta["winning_lock"]` = the winning watch's own lock (since PLAN_Y stage 2 S8; price keys, not shifted), and `meta["pattern_anchor_idx"]` (PLAN_K A13, 2026-10-09; `ef.pattern_anchor_idx`) = the REALISED reversal pattern's first candle — pattern realm, the bound of a reversal-started structure's IC reference (POI_ZONES_SPEC §3.2); shifted by the mirror like every `pattern_anchor_idx` (`_EVENT_META_IDX_KEYS`); a save before S_K_A lacks it |

`RANGE_STARTED` (audited by PLAN_N N2 / N5, 2026-10-12): `ev.idx` = its moment = `meta["confirmed_at"]` (`confirm_idx`
on the label path until PLAN_N) — the range-label path (`_finalize_range_candidate_offline`) is stamped at the
`is_range_confirm_idx` label (see LANDMINES "Bounded MS Runs Must Not Read Past `end_idx`"), pullback- /
proximity-created ranges at the pullback apply / proximity candle. Its anchor `meta["range_anchor_idx"]` = MS's range
start `st.range_start_idx` on every path: the range-label candle (2–5 candles before the moment; `start_idx` until
PLAN_N), the CTS anchor on the pullback / proximity paths (absent there until PLAN_N). Its `meta["cts_anchor_idx"]`
(`cts_idx` until Post-E·4, 2026-09-29d) = the CTS anchor `st.cts.idx` when the range starts, paired with
`meta["cts_price"]`. Not audited in this table: the other `RANGE_*` events and `BOS_THRESHOLD_UPDATED` (its `ev.idx`
is the processing candle — `ef.event_moment`).

**In code — `structure/event_fields.py` (Plan E E2a, 2026-09-24).** The module names each index's role;
callers import the MODULE and call it qualified (`from engine_v2.structure import event_fields as ef`;
`ef.cts_anchor_idx(ev)`) — a direct import would collide with the many locals of the same names
(`tests/test_event_fields.py` bans it). Direct indexing only, never `.get(key, ev.idx)`:
- `ef.event_moment(ev)` — this table's moment column (added in Plan F in `market_structure`, moved here and
  extended in E2a): `CTS_ESTABLISHED` / `BOS_CONFIRMED` → `meta["confirmed_at"]` (== `ev.idx` since
  E4a / E4b); `CTS_CONFIRMED` /
  `CTS_RECONFIRMED` / `CTS_THRESHOLD_UPDATED` / `BOS_THRESHOLD_UPDATED` (E3g-2) → `ev.idx`; `CTS_UPDATED` → `ev.idx` on the raw path / `meta["confirmed_at"]`
  on the pattern path (the apply candle, recorded since Plan E E3·0); any other type raises `ValueError` (a new consumer must first define
  its event's moment here). Why it matters: IMBALANCE_FILL_SEMANTICS.md "Knowability — the c3 rule".
- `ef.cts_anchor_idx(ev)` — `meta["cts_anchor_idx"]` on `CTS_ESTABLISHED` / `CTS_CONFIRMED` / `CTS_RECONFIRMED`
  and pattern-path `CTS_UPDATED` (since E4c), `ev.idx` on raw-path `CTS_UPDATED`; `ef.bos_anchor_idx(ev)` — `BOS_CONFIRMED.meta["bos_anchor_idx"]`;
  `ef.pattern_anchor_idx(ev)` (`CTS_ESTABLISHED` / `REVERSAL_CANDIDATE` / `REVERSAL_WATCH_START` / `REVERSAL_WATCH_END` / `BREAKOUT_WATCH_START` / `BREAKOUT_WATCH_END`, a
  `STATE_CHANGED` with `to=reversal` since PLAN_K A13 — any other `STATE_CHANGED` raises —, and a `CTS_CONFIRMED`
  with `confirmation_method == "pullback"` since 2026-10-26 — a proximity one raises); `ef.processing_order_key(ev)` — the pre-E4 event processing order `(ev.idx,
  ev.type)` frozen on the anchors (PLAN_E §6.2): the flip reorders nothing. Other types raise.
- `ef.stamped_idx(ev)` — the index `ev.idx` held before the Plan E E4 flip, frozen against it (the anchor for
  `CTS_ESTABLISHED` / `BOS_CONFIRMED` / `CTS_UPDATED` — whose `ev.idx` is the moment since E4a / E4b / E4c on
  the pattern path —, `ev.idx` otherwise). Neither a location nor a moment: the sort keys, the historical `SidRecord.creation_event_idx`,
  struct_start's never-established fallback and the H1-overlay window start
  (`export_m15_chart._h1_overlay_window_start_by_sid`, the first structural anchor) — every E2
  `# Plan E E3x → moment` TIME half has moved to `ef.event_moment` (user decision 2026-09-24).
- `CTS_UPDATED_RAW_VIA` lives here too (`market_structure` imports it).
- **Declared raw `ev.idx` readers** (the only production reads of a `CTS_ESTABLISHED` / `BOS_CONFIRMED` index
  outside this module after Plan E E2c): the events CSV writer (`debug/export_events.py`); the M15 mirror and the
  sibling clip's `new_ev.idx` (they copy the raw index); (KL meta `source_event_idx`, write-only, was one until
  Plan E E4b-pre deleted it); the `[kl_zones]` debug prints (they print the raw idx next to the anchor); the Plan A bounded-run
  assert; the debug probe script `debug/probe_fc_finalize.py`'s Phase-2 leak check (`max_ev_idx` / `past_bound`
  over all events — the `CTS_ESTABLISHED` / BOS rows count at their moment since E4a / E4b: the right
  value for a bound check). Proof: the E4 variant replays (`plans/plan_e_inputs/review_scripts/e4flip_plugin.py`)
  and `tests/test_e4_simulation.py` (PLAN_E §6.4, §6.7; since E4a / E4b also a regression pin of the real
  emitter — the downstream outputs are identical with every `CTS_ESTABLISHED` / `BOS_CONFIRMED` swapped back
  to its anchor).

**Bound and frequency (CTS_ESTABLISHED):** `meta["pattern_anchor_idx"]` (pattern anchor) `<= meta["cts_anchor_idx"]`
(CTS anchor) `<= meta["confirmed_at"]` (moment, `== ev.idx` since Plan E E4a) `<= meta["pattern_anchor_idx"] +
range_max_k (5)`. The CTS anchor (the pattern's extreme candle) precedes the moment whenever an
earlier pattern candle (SUCCESS path) or a candle the confirmation search SKIPPED (CONFIRMED path, `_confirming_idx` (one test for every pattern since PLAN_Y stage 2 S4) — wrong direction,
wrong candle type (e.g. a pinbar), or a close just short of the threshold) holds the extreme. CTS anchor == apply
candle is the COMMON case, not luck: on the reference window 31 of 34 CSV rows (the events CSV `idx` column holds the
moment since E4a; the anchor is meta `cts_anchor_idx`); the 3 others are 2 unique M15 cycles (sub 3 is mirrored into
both lenses), both `one_maru_opposite` CONFIRMED with lag 1 — sub 0 cyc 2: 1223 (a bull PINBAR,
skipped by the type filter, holds the highest high) vs 1224; sub 3 cyc 1: 2828 (closes 0.2 pip
short of the threshold, prints the lowest low) vs 2829. All five H1 cycles have lag 0.

**"Anchor" has two realms (GLOSSARY "Naming Standard"); the key names which one.** *Pattern realm* — a
candle pattern's FIRST candle, event meta `pattern_anchor_idx` (Plan E E1, 2026-09-24; was the bare
`anchor_idx`): `CTS_ESTABLISHED.meta["pattern_anchor_idx"]` (the breakout pattern) and `REVERSAL_CANDIDATE` /
`REVERSAL_WATCH_START` / `REVERSAL_WATCH_END.meta["pattern_anchor_idx"]` (the watch's first candle = the first candle
of the reversal patterns read from it), `STATE_CHANGED(to=reversal).meta["pattern_anchor_idx"]` (the winning watch's
first candle — in a set with several watches not always the first watch's; PLAN_K A13). *Market-structure realm* — an ENDPOINT
(start or end) of a structure element: `CTS_CONFIRMED.meta["cts_anchor_idx"]` (the CTS anchor at
confirmation), `CTS_ESTABLISHED.meta["cts_anchor_idx"]` / `BOS_CONFIRMED.meta["bos_anchor_idx"]` (Plan E E2a), KL-zone `meta["anchor_idx"]` (the BOS anchor for a BOS zone, the CTS anchor for a CTS
zone — the candle its base pattern is found around, `zones/KL_ZONES_SPEC.md`), the fib anchors.

Every **timing / lifecycle** read of a cycle start — `zones/structure_lifecycle.compute_cycle_lifecycle`,
`multitf/parent_tables.build_parent_tables` (`cts_moment`), the POI activation floor's cycle term
(`zones/poi_zones.derive_poi_zones`, direct index — Plan D), the Plan-B early stop's finalize, FibTracker's
imbalance questions at a `CTS_ESTABLISHED` (`ef.event_moment`, direct index — Plan F) — uses
`meta["confirmed_at"]`. A `CTS_ESTABLISHED` without it makes the first two raise (`AssertionError`) and the
direct-index readers raise `KeyError`;
`unified_probe`'s finalize / `cts0_established_idx` reads (`_second_cts_moment`, Phase 2) read it through
`ef.event_moment` too (Plan E E2d removed their `.get("confirmed_at", ev.idx)` fallback to the CTS anchor, and the
other cross-kind `.get` fallbacks — PLAN_E_inputs §3 #3). Every former anchor-as-time read now uses the moment
(Plan E E3·0–E3g, 2026-09-24/25; the list below records where each moved) — (the POI activation sweep applies its
CTS_ESTABLISHED / CTS_UPDATED events at their moment — pre-window split, transition time and order — since Plan E
E3g-1, PLAN_E §7.1 T1;)
(FibTracker's stamped activation / terminal timing and the fill horizons of its CTS_ESTABLISHED / CTS_UPDATED
imbalance reads are on the moment since Plan E E3a, 2026-09-24 — the cycle-0 cond2 / cond3 horizons since E3a′, 2026-09-25;)
(the pool's `knowable_at_idx`, the sibling clip and the reference-zone window / recency key on the moment since
Plan E E3b, 2026-09-25 — `REVERSAL_CANDIDATE` on its `apply_idx` since PLAN_Y stage 2 S8, PART4 §17.12; `unified_probe` Phase 2's retrace-window start `check_lo` is the first CTS's moment + 1 since
Plan E E3c, like Phase 1's `tfb.est_idx + 1`;) the MS
in-flight POI-inner read — since PLAN_I S5 the embedded FibTracker (cut at each fed event's moment, like the drawn
fib) → `representative_fib` → `poi_inner_for_fib` → `select_ic` (the IP pick evaluates fills as-of the fib's CTS
anchor ≤ `st.cts.idx`; until S5 `_refresh_poi_inners_for_cycle` called the retired `compute_poi_inners_for_cycle` /
`select_fib_anchor_for_cycle` + `_update_cycle0_data`, CROSS_CYCLE_FIB_SPEC Appendix A, part 2) — which feeds the
sd-zone-proximity CTS confirmation: the pick's imbalance-EXISTENCE half is settled — no c3 cut, by decision, because
the POI-inner snapshot's only reader is gated `i > st.cts.idx`, so no decision uses a gap before it forms (Plan F, measured 24/24 CSVs identical with a cut;
`structure/MARKET_STRUCTURE_SPEC.md` "Snapshot vs per-candle"; the MS/FibTracker activation divergence (M1) it left
until S5 is retired: IMBALANCE_FILL_SEMANTICS.md "Decided at the event") — its fill-horizon half (until S5, the
retired resolver's): Scenario-2 cond1's horizon was the triggering event's moment since Plan E E3a (measured 0 cells
through the mirror), and cond2 (the cycle-0 mirror) / cond3 on theirs since E3a′ (0 cells; 0 answer flips at the
16 cond3 and 1 cycle-0 calls whose horizon moved); IC cond3 stays on the anchor by decision (T2)). Site lists + staging: `plans/PLAN_E_inputs.md`.

The engine maintains a stable downstream interface by converting structure events into StructureLevels (CTS/BOS list).【fileciteturn1file14】
`StructureLevel.time` (the `structure_levels.csv` `time` column) is the timestamp of the level's ANCHOR
(`ef.cts_anchor_idx` / `ef.bos_anchor_idx`) — a location's time; `price` is that anchor's price and `meta` = `{"event": ev.type, **ev.meta}`. Contrast `KLZone.source_time` = the source event's MOMENT (PLAN_E Q12: both names kept, documented).

#### KLZone
Produced by `derive_kl_zones_v1` from structure events (not structure levels).【fileciteturn2file4】

---

## Lifecycle state convention (active / inactive / ended)

A long-lived object (POI zone, Fib, KL zone, structure cycle) has **two
orthogonal axes of state** that must be kept distinct in its representation:

| Axis | Nature | Reversible? | Determined by |
|---|---|---|---|
| **active / inactive** | Condition-state — "are all my required conditions true right now?" | **Yes** — flips back and forth as conditions change | A defined set of activation conditions evaluated at any candle `t` |
| **ended (terminal)** | Time-based irrelevance | **No** — once ended, stays ended | A defined set of end conditions (next cycle, reversal, the owning sub's window end — `parent_end` / `same_dir_replacement` — etc.) |

Once ended, "active" is undefined / always False. Before ended, the object
flips between active and inactive based on its activation conditions.

**Two tiers — not every lifecycle object has the condition (active/inactive)
axis.** It applies ONLY to objects with a genuinely **reversible condition** —
today just **POI** and **Fib**, whose condition is the unfilled-imbalance state
(flips as imbalances form / commit-fill; an imbalance FORMS at the close of its first c3,
`ImbalanceInstance.formed_at` = `start_idx + 1` — IMBALANCE_FILL_SEMANTICS.md "Knowability — the c3
rule"). Objects with **no reversible
condition** — **structure cycles, structures, KL zones** (and WVMI through its cycle) — are **tier-1**:
their "active" simply means **started-and-not-ended**, fully derivable from
`start_idx`/`end_idx`. They need no stored `active` flag and no
`activation_history`; `status` derives from start/end alone. So when adding a new
lifecycle object, ask **"does it have a reversible condition?"** — if not, give it
only `start_idx` + `end_idx`/`end_reason` + derived `status` (do NOT add an
`active` axis just for symmetry; it would be redundant).

`activation_history` (the per-flip list) is itself only **load-bearing for POI**,
whose chart fill walks it per-candle (the proximity gate did too until PLAN_Q, 2026-10-14 — it now reads a POI like a
KL zone, by location). **Fib dropped it** for
scalar `start_idx` logging (`FIB_LIFECYCLE_SPEC.md §15`, 2026-05-27 — no consumer
walked a fib history). **KL** carries a degenerate single-entry history purely as
a chart-fill convenience. Tier-1 objects carry none.

Recommended representation for a new lifecycle object (full form — trim per tier):

| Field | Type | Meaning |
|---|---|---|
| `end_idx` | `Optional[int]` | Terminal idx if known; `None` if not yet ended |
| `end_reason` | `Optional[str]` | Why it ended. Cycle-owned zones/fibs: `"next_cycle"` \| `"reversal"` \| the sub's `cap_reason` \| `"obsolete:<reason>"` \| ... Sub-structure pool objects (`TriggerRecord`, unique sub) and everything capped by a sub's window: `"reversal"` \| `"same_dir_replacement"` \| `"parent_end"` \| `None` (Plan C, 2026-09-20 — `"lifecycle_end"` is no longer emitted by any production path; `next_cycle` stays internal to `compute_cycle_lifecycle`) |
| `activation_history` | `list[{idx, active, reason}]` | All activate/deactivate flips within `[first_active, end_idx)`, driven by the object's activation conditions |
| `status` (derived) | `"active"` \| `"inactive"` \| `"ended"` | Computed from `end_idx` + `activation_history` at any candle `t` |

Derivation at candle `t`:
```python
if end_idx is not None and t >= end_idx:
    status = "ended"
elif current_state_per_activation_history(t) is True:
    status = "active"
else:
    status = "inactive"
```

**Following this convention:** `POIZone` (tier-2, full `activation_history`),
`KLZone` (tier-1, degenerate single-entry history), and `FibState` (tier-2,
scalar — see below); `WVMI` has no lifecycle of its own (its CYCLE's — see below). POI/KL store `end_idx` +
`end_reason` + `activation_history` + derived 3-state `status` in `meta`. `KLZone` joined the convention in the Phase 3 unified-lifecycle pass
(2026-05-25): it computes no end of its own and inherits its owning cycle's
resolved end (reversal / next-cycle CTS-established / parent-cycle-end for
subs) — see `zones/KL_ZONES_SPEC.md` "Lifecycle". KL has no reversible
condition-state, so its `activation_history` is the single interval
`[{idx: confirmed_idx, active: True, reason: "confirmed"}]` and `status` is
`"active"` until `end_idx`, then `"ended"`.

POI activation conditions
(per-candle, in `zones/poi_zones.py::_compute_poi_activation_history`):
  1. `cts_at(t) >= ic_idx` — IC lies within the fib's bounds at t
     (the fib's `cts_idx` only grows via `CTS_UPDATED`).
  2. `ic_idx <= t` — IC candle exists.
  3. `has_unfilled_imbalance(df, ic_idx + 1, t, check_to_idx=t,
     direction=sd, evaluated_at=t)` — an sd-direction imbalance FORMED by
     t (its first c3 has closed: `inst.formed_at <= t` — Plan F) overlaps
     `(ic_idx, t]` and is not yet *committed-filled* per the two-stroke
     state machine (stroke 1 = 65 % retrace; stroke 2 = a LATER candle's close
     at / past the gap outer in instance direction). The sweep evaluates it event-driven,
     not through the wrapper: an instance enters the unfilled set at
     `max(inst.formed_at, first_active)` and leaves at its cached stroke-2
     candle (`_compute_fill_idx_cache`). See `IMBALANCE_FILL_SEMANTICS.md`
     ("Knowability — the c3 rule" + the predicate). Flips as imbalances
     form / commit-fill. The POI's OWN condition — ANY gap after the IC —
     decoupled from IC identification since PLAN_P (2026-10-13), whose IC
     condition 3 is the IMMEDIATE gap (POI_ZONES_SPEC §3.1 / §4 "Lifecycle").
  5. The touch — the IC candle touches the zone of the fib AS OF t in the
     band the IC was identified in (61.8-80%, or 80-100% for a Step 1A IC —
     `ic_zone_band`, PLAN_P) (from `bos_price` and the time-varying `cts_price_at(t)`; inclusive
     edges; the selection's own `fib_zone_bounds` + `ic_touches_zone`) —
     it can be lost or gained as `cts_price` extends and the zone slides
     (reason `ic_not_touching_fib_zone`). Until PLAN_H landing B
     (2026-10-06) cond5 was "the V30 overlap" (≥ 30 % of the IC inside the
     zone; reason `variant_below_v30`).
  The scan starts at `first_active = max(CTS-established moment, ic_idx,
  lifecycle floor[, pattern_confirmed_idx])` — the last term (PLAN_H R1) the
  moment the IC's institutional pattern is known complete, a pattern's IC only
  (a ranked IC has no pattern term — PLAN_H §6 ICR-2, PLAN_L L2).
The IC itself is ONE per fib record since landing B: `select_ic`'s pick — the
institutional pattern's IC (POI_ZONES_SPEC §3.4) or, with no pattern, a ranked
IC (§3.6, PLAN_L L2, 2026-10-10), among the candidates of Step 1 (the 61.8–80
zone) or, when it finds none, Step 1A (the 80–100 zone, PLAN_P), those passing Step 1B
preferred (the prior-imbalance preference — §3.7, PLAN_S step 3: Steps 2–3 run over the
passers first; it never adds or removes an IC) — the same selector MS's
in-flight sd-proximity read uses (D2), on the same fib decision since PLAN_I S5
(MS's embedded FibTracker, CROSS_CYCLE_FIB_SPEC §8). The IC reference
condition (IC condition 2 in POI_ZONES_SPEC §3.1's numbering; the activation
sweep's own condition list skips its #4 slot for it) (`zones/POI_ZONES_SPEC.md` §3.2; the user's 2026-10-09
re-specification, PLAN_H RX1, of the per-scenario idx/price constraints designed
in Week 7 and never implemented, now that spec's Appendix A) — is computed and
exported since PLAN_K landing A (2026-10-09; `ICCandleCheck.ic_ref_reason`, the
`*_ic_candidates.csv` column, the fib meta `ic_ref_*` + hover) and APPLIED
since landing B (2026-10-09) in both consumers: an IC candidate passes every
IC condition together (`ICCandleCheck.is_ic_candidate`, PLAN_H §6 RX1-F). It is gated at IC selection (`select_ic` → `check_ic_conditions`, per checked candle,
with the other IC conditions — Step 1 — and before the pattern), not re-checked per candle.

**Activation floor (both POI and KL).** A zone's first-active is clamped to
its owning cycle's lifecycle-start: `first_active = max(<zone-specific
confirm idx>, cycle_lifecycle_start)`, where `cycle_lifecycle_start =
max(CTS_n ESTABLISHED MOMENT (meta["confirmed_at"]), structure lifecycle-start[,
lifecycle_floor])` — `zones/structure_lifecycle.compute_cycle_lifecycle`
(Plan C, 2026-09-20: the canonical cycle-start is the established **moment**,
never the CTS anchor (`meta["cts_anchor_idx"]`; `CTS_ESTABLISHED.idx` until Plan E E4a) — see the `ev.idx`
convention above).
`lifecycle_floor` is `None` for main; for a sub it is the unique sub's
real-time `start_idx` (slice-local, passed by
`multitf/entity_df_mutation.render_sub_projection`) — the pre-Plan-C
"parent sid / parent_cycle_id floors" (plan B1, 2026-05-27) are now folded
into that one value, because the record's `start_idx` already contains the
parent floor (`parent_floor_idx`). This prevents a zone from activating before
its structure is alive — e.g. a post-reversal cycle-0 zone whose
`CTS_ESTABLISHED` precedes the reversal confirmation. See
`PART4_REFACTOR_SPEC.md §5` / `§17.4` (starting_idx vs lifecycle-start + the
clamp). NB the per-zone `<zone-specific confirm idx>` term: for KL it is the
zone's own `confirmed_idx` (a BOS zone's `confirmed_idx` IS
`BOS_CONFIRMED.meta["confirmed_at"]` = the moment) clamped to the per-sid
structure start (`compute_struct_start_by_sid`); for POI it is `ic_idx`, and
the cycle term is `cts_established_idx = CTS_ESTABLISHED.meta["confirmed_at"]`
(the moment — Plan D, 2026-09-23; until then it was `CTS_ESTABLISHED.idx`, at
that time the CTS anchor), plus the `struct_start_by_sid` floor. Exception: a (sid, cycle)
with no `CTS_ESTABLISHED` has no cycle-lifecycle entry, and its POI cycle term
falls back to `fib_state.cts_idx` (`zones/POI_ZONES_SPEC.md` §4).

**`FibState` — NOW following (2026-05-27).** Tier-2 (it has the reversible
imbalance condition). Sessions 1 & 2 separated the overloaded `active` into
condition-only `active` + terminal `end_idx`/`end_reason` + derived `status`; the
cross-fib versioning is handled by making the **cycle the lifecycle identity**
with versions an internal sub-axis. The **§15 simplification** then DROPPED
`activation_history` for a sticky scalar `start_idx` (no fib consumer walked the
history) and wired fib onto the shared `compute_cycle_lifecycle` (clamp start to
the structure floor; cycle-end as an earliest-wins terminal candidate — since PLAN_I S5b a CEILING: a fib never
outlives its cycle). Canonical:
`zones/FIB_LIFECYCLE_SPEC.md` (§15 is authoritative); `memory/project_fib_lifecycle_design.md`.

**`WVMI` — no lifecycle of its own (decided 2026-05-27).** A WVMI-record lifecycle
(`lp_status` + scalar `start_idx` / `end_idx`) was briefly added and REMOVED the same
day: WVMI is a derived momentum calc and the lifecycle belongs to its CYCLE
(`compute_cycle_lifecycle`), which bounds the temp-LP search (`end − 1`) and, since
Plan G (2026-09-30), sets the flag `cycle_collapsed` (the cycle's window is empty —
exported, inert, like a collapsed cycle's zones). `status` stays the
`created/updated/locked` computation axis. Canonical: `zones/WVMI_SPEC.md`
"Lifecycle — REMOVED" + "WVMIRecord Fields".

**Sub-structure pool objects — `TriggerRecord` + unique sub (`PooledStructure`)
are tier-1 (Plan C, landed 2026-09-20; canonical: `PART4_REFACTOR_SPEC.md §17`,
code: `multitf/sub_structure_pool.py`, driver: `multitf/lifecycle_sweep.py`).**
Both have no reversible condition: "active" means started-and-not-ended, fully
derivable from `start_idx` / `end_idx`; no stored `active` flag, no
`activation_history`. Their lifecycle fields are **real-time** (what was
tradeable when); their pattern/element fields (`starting_idx`, `trigger_idx`,
`probe_finalize_idx`, every anchor) are **historical** and are only ever
*inputs* to a lifecycle value, never used *as* one in an is-active-at-`t` test.

| Object | `start_idx` | end |
|---|---|---|
| `TriggerRecord` (a triggered instance of a unique sub; identity `(lens, parent_sid, parent_cycle_id, trigger_sub_sid)`, FK `sub_id` — start-numbered at the sweep's end; `pool_idx` during it) | `max(probe_finalize_idx, trigger_idx, parent_floor_idx)` — the record's LIFECYCLE starts here (it takes part in nothing earlier). It is CREATED on `created_idx = max(trigger_idx, parent_floor_idx)` (a derived property; the sweep processes its trigger there — PLAN_Y stage 2 S1, 2026-12-25): known is not actionable, `created_idx <= start_idx`. `parent_floor_idx` = `LOH(max(struct_start[S], cts_moment[(S,C)]))`, the parent cycle's clamped lifecycle-start on the CTS-established **moment** (`multitf/parent_tables.py`). | `trigger_end_idx` = the first end condition to fire (own reversal / `same_dir_replacement` at the replacing record's true `start_idx`, same lens only / `parent_end` = `end_m15[(S,C)]`), or the sub's frozen end on a post-end re-trigger; `end_idx = max(trigger_end_idx, start_idx)`; `end_reason ∈ {reversal, same_dir_replacement, parent_end, None}`; `ended_by_sub_id` names the replacing sub. `is_zero_length = trigger_end_idx is not None and trigger_end_idx <= start_idx` — such a record participates in nothing (logged only). |
| unique sub (`PooledStructure`; identity `(parent_path, sub_tf, direction, starting_idx)`, `sub_id` numbered by lifecycle start at the sweep's end (PLAN_I §9.3 D4; `pool_idx` = the creation index); NOT bound to a parent — spans parent cycles and sids) | the **first live (non-zero-length) record's** `start_idx`; set once (sweep phase 2 `SUB_START`). | re-evaluated at every candle `t` where one of its live records started or ended: over the live records that **exist at `t`** (`start_idx <= t`), `max_start = max(start_idx)`; candidates = non-null record `end_idx`s **strictly `> max_start`**; `end_idx = min(candidates)`, ties broken by `_END_REASON_PRIORITY` (`reversal > parent_end > same_dir_replacement`). Set once, frozen. `end_reason` = the winning record's. A sub with no live record has no `start_idx` and is logged, not rendered. |

`status` for both derives from `start_idx` / `end_idx` alone. The sub's window
`[start_idx, end_idx or data edge]` is the ONE lifecycle every lens draws
(§16.5 rev 2 ownership, `charting/CHARTING_SPEC.md` "M15 Dedicated Chart")
and the `lifecycle_floor` / `lifecycle_cap` / `cap_reason` that
`render_sub_projection` hands the zones layer (so every KL/POI/fib on a sub
inherits the sub's `end_reason` vocabulary as its cap reason).

**Deliberately NOT lifecycle objects:** structure events
(`df.attrs["structure_events"]`) and candle / structure patterns. These are
**immutable, append-only historical facts** (`PART4_REFACTOR_SPEC.md §7`) —
"what the algorithm believed at the time." They are never mutated and carry
no `active`/`ended` state. Their only time-varying property is **currency**
("which sid/cycle owns candle *t* for display"), and that is a *query-time
derivation* (the §16.5 most-recent-sid chart filter on H1; on the M15 charts
`export_m15_chart._compute_owner_by_idx_dir` — owner per `(candle, direction)`
over each unique sub's real-time window `[start_idx, end_idx or edge]`), not
state stored on the event. This is a settled decision, not a deferral: giving
an immutable fact a mutable lifecycle would contradict the append-only event
contract.

**Why decouple:** mixing "condition-state" and "terminal-state" into one
field (today's `active=False`) loses information. A consumer can't tell
whether a fib's `active=False` means "imbalances temporarily filled, could
come back" vs "this cycle is permanently done." Different consumers care
about different distinctions — charting wants to know "currently-tradeable
vs historical"; debug tooling wants to know "why did this go inactive?".
The 3-state status carries enough to answer both without overloading.

---

## Module boundaries

### Pipeline / Orchestration
`run_pipeline(df)` owns ordering and returns a single bundle for replay and future live use:
- df (enriched)
- pattern events
- structure levels
- meta (including zones)

Ordering is intentionally locked for Week 6: base features must be computed **before** structure so zone resolution is stable.【fileciteturn2file1】

### Wave Candles (`zones/wave_candles.py`)
Identifies boundary candles between consecutive waves at each KL zone. For each zone, produces a `WaveCandleResult` with `last_wave_candle_idx` (end of prior wave) and `first_wave_candle_idx` (start of new wave). BIB zones use an event-driven multi-step search; non-BIB zones use a ±5 candle window. Results stored in `df.attrs["wave_candles"]`. See `WAVE_CANDLES_SPEC.md`.

### WVMI (`zones/wvmi.py`)
Measures BOS zone strength via volume ratios of wave candle pairs. Runs **after POI zones** because the main's trigger attribution (its gate until 2026-10-26) reads the zone-proximity triggers, which depend on POI zone inner bounds. One helper, `orchestrator._compute_wvmi_records`, runs the tracker for the main and every sub projection (Plan G, `_run_downstream_pipeline(wvmi=...)`): the frame `df.iloc[:cap + 1]` under a cap, the temp LP bounded to the cycle's `end − 1` and `cycle_collapsed` from the `compute_cycle_lifecycle` table. Lifecycle:
0. **No gate; the main's records are attributed to the first sd zone-proximity trigger** (a sub since Plan G; the main since 2026-10-26 — "WVMI back on the chart" step 2, it was the main's gate before) — `check_zone_proximity()` (in `zones/zone_proximity.py`, the main only) scans candles from CTS_CONFIRMED to zone deactivation (next BOS or reversal). It produces a list of alternating sd / opp_sd trigger candles per cycle. The orchestrator stamps each record with its cycle's first trigger when that is sd (`_stamp_main_wvmi_attribution`; None otherwise). Threshold defaults: H1 = 8 pips, M15 = 5 pips, M5 = 3 pips (`DEFAULT_PROXIMITY_PIPS`; caller-overridable).
1. **Created** at CTS_n confirmation (every cycle with one) — breakout momentum locked from FB/LB volumes
2. **Updated** each candle — the temporary LP moves to each qualified candle closing further in the pullback direction (the first one chosen by how the CTS confirmed; WVMI_SPEC "Temporary LP Selection", since 2026-10-26 — the closest-to-outer rule before)
3. **Locked** at BOS_n+1 confirmation — LP finalizes (a lock LP outside the frame → the temp LP), pullback momentum locked

Results stored in `df.attrs["wvmi"]` (list of `WVMIRecord`). See `WVMI_SPEC.md`.

### Structure orchestrators + the start probe (`structure/structure_engine.py`, `structure/unified_probe.py`)
`compute_structure` runs the H1 main (Scenario 1 start, each reversal's start via
`unified_probe` + scan-from-start); `compute_bounded_structure` runs ONE structure
from a caller-validated start and stops at its first reversal (every sub build).
`unified_probe` is the one start probe (all trigger types + main reversals).
Canonical: MARKET_STRUCTURE_SPEC "Compute_structure variants" + "Probes". The
legacy `compute_structure_scenario_3` (Scenario 3 BOS_0 probe) and
`compute_structure_from_start` (Scenario 2 / Exception 1 / Exception 2 per
reversal) were deleted 2026-09-30 (no production caller).

### Multi-TF Analysis (`multitf/`) — the sub-structure pool (Plan C, landed 2026-09-20)
Subordinate lower-TF (M15) structures triggered by H1 events. Canonical spec:
`PART4_REFACTOR_SPEC.md §17` (rev 2). The pre-pool description (UC1 "H1 reverse
probe" → `compute_structure_from_start` → `lower_tf_pipeline.py`, one build per
trigger, lifecycle bounded by the parent cycle) is history: `lower_tf_pipeline.py`
is deleted, and the Phase-1 two-entity cadence chain (`_ChainCursor` /
`build_two_entity_parent_cycle` / `build_parent_cycle_chain` / `build_one_sid`)
was replaced by the sweep below.

**Flow (`pipeline/orchestrator._run_multi_tf_dual`):**
1. Detect the five trigger types on H1: `first_confluence` (`first_confluence_pipeline`),
   `first_counter` (`uc1_trigger.detect_uc1_triggers`), `subsequent_confluence`,
   `subsequent_counter` (their `*_pipeline.to_multi_tf_trigger`); `reversal` is
   synthesised by the sweep from a sub's own natural reversal. Each H1 trigger is
   lens-tagged (`sub_structure_pool.resolve_lens(use_case)`: `*_confluence` →
   confluence, `*_counter` → counter; a `reversal` inherits the spawning record's
   lens) and timing-mapped: `trigger_idx = LOH(trigger_event_idx)`
   (`entity_df_mutation._map_parent_idx_to_m15_hour_end`, last M15 candle of the
   H1 hour — the mapper for EVERY timing value; the price-extreme mapper
   `data_bridge.map_candle_to_lower_tf` is used only for the `first_confluence`
   probe's structural inputs — and, for display, the M15 chart's H1
   zone-proximity markers (Plan E E5·2); never unify them).
2. Prepare ONE shared M15 feature frame (`prepare_lower_tf_data`, once) plus two
   **lens dfs** (copies; views for the chart/export readers).
3. `multitf/parent_tables.build_parent_tables(sorted_events, h1_df, m15)` — the
   static parent tables from the H1 events: `cts_moment[(S,C)] =
   CTS_ESTABLISHED.meta["confirmed_at"]`, `floor_h1 = max(struct_start[S],
   cts_moment)`, `end_h1 = floor_h1[(S,C+1)]` else `rev_by_sid[S]` else None,
   `floor_m15` / `end_m15` = `LOH(...)`, `collapsed = end_m15 is not None and
   floor_m15 >= end_m15` (`degenerate` until PLAN_N N4). Asserts (never degrades): every LOH map succeeds;
   `BOS_CONFIRMED(S,C).confirmed_at == CTS_ESTABLISHED(S,C).confirmed_at`.
4. `multitf/lifecycle_sweep.run_lifecycle_sweep` — a priority-queue sweep over
   moments, phases at one idx in the order `TRIGGER_FIRE`/`REVERSAL_SPAWN` (0) →
   `RECORD_START` (1) → `SUB_START` (2) → `RECORD_END` (3) → `SUB_END` (4), each
   to completion; start-before-end at the same idx is load-bearing (a same-candle
   handover keeps a sub continuous). Phase 0 resolves a trigger: collapsed
   parent cycle → `UnresolvedTrigger(reason="collapsed_parent_cycle")` (no probe,
   no MS, no `sub_id`); else probe via the injected resolver
   (`_resolve_trigger_m15_start` for the four H1 types — `first_confluence` on its
   own ad-hoc BOS_0 with Phase 2, the sibling types on the OTHER lens's most
   recent qualifying CTS read **from the pool** (`_build_sibling_cts_ref_zone_from_pool`,
   records clipped to their own live window ∩ `[lo, hi]`, `hi` = the reading
   trigger's `trigger_idx`); `_resolve_reversal_start` for a reversal), every
   probe behind the probe cache (`_probe_with_cache`, key `(parent_path, sub_tf,
   direction, initial_input_idx)`; first probe to finalize is the truth for the
   key; a hit skips `unified_probe`, logs `[probe_cache] hit|APPROX hit` and
   `REF-ZONE DIFFERS` when the hitting reference inner ≠ the cached `bos0_inner`);
   then `build_or_get_geometry` (MS first with run cap = the DATA EDGE, pool entry
   only on success); then the `TriggerRecord` (`start_idx = max(finalize,
   trigger_idx, floor)`), with a same-`(lens, S, C)` re-trigger of the same sub
   absorbed into the existing record (`extra_trigger_idxs`).
5. ONE projection per unique sub (`entity_df_mutation.render_sub_projection` →
   `pooled_structure_build.project_to_window` with `floor = sub.start_idx`,
   `cap = sub.end_idx`, `cap_reason = sub.end_reason`, slice-local) mirrored into
   every lens df in `sub.lenses()` by `mirror_lower_tf_result_to_entity_df`, in
   `start_idx` order (later-live wins overlapping structure columns).
6. Sub WVMI trigger metadata per lens (`_stamp_sub_wvmi_trigger_meta`, Plan G —
   the records themselves are computed in step 5's projection, ungated; each lens
   copy gets its lens's first WVMI-class trigger inside the sub's window, or None;
   `zones/WVMI_SPEC.md` "Sub entities") + the per-unique-sub run.log summary.
7. Per lens df: `attrs["sids"]` (one `SidRecord` per unique sub on that lens,
   `sub_id` set, `sub_sid = None`), `attrs["triggers"]` (that lens's
   `TriggerRecord`s incl. zero-length), `attrs["unresolved_triggers"]`
   (pool-wide); registry registration; `meta["sub_pool"]`, `meta["parent_tables"]`.

**Key design decisions:**
- Identity of a unique sub = `(parent_path, sub_tf, direction, starting_idx)`
  with ABSOLUTE `direction` (`StructureKey`); `sub_id` = lifecycle-START order, numbered at
  the sweep's end — so sub x−1 has always started by sub x's start (PLAN_I R4-2; a never-started
  sub gets none, R4-4); the sweep keys on the creation index `pool_idx` (never exported).
  Confluence vs counter lives on the record only: `relative_dir` (semantic:
  `direction == parent_sd` of the parent sid) vs `lens` (which chart) — they
  legitimately differ (reversal-stickiness).
- A record cannot outlive its parent cycle (`parent_end`); a unique sub can
  (it inherits parent bounds only through the aggregation rule above).
- Geometry is cap-free (one MS run to the data edge, slice-local events/df +
  `slice_begin`; the M15 slice keeps the 50-candle lookback and re-runs
  `compute_imbalance` + the `is_range_*` re-derivation after `reset_index`).
- A sub's KL zones: BOS + CTS since PLAN_W 9c-1 (2026-10-28; the lens projection passes `source_kinds=("BOS",
  "CTS")` — the CTS ones drawn hidden behind the M15 control bar's `Sub CTS zones` button; BOS-only before, and
  still in the proximity overlay's views); Fib runs the ONE
  FibTracker logic (no mode since PLAN_I S4 — `zones/CROSS_CYCLE_FIB_SPEC.md`)
  with the sub's cross-fib limit `{0: sub.cross_fib_limit}`.
- Attribution stamped on every mirrored event/zone/POI/fib/wave-candle/WVMI
  record (a WVMI copy also gets its lens's path in the record FIELD, Plan G):
  `structure_path_id`, `timeframe`, `parent_tf`, **`sub_id`** (the
  identity) + informational `use_case`, `parent_sid`, `parent_cycle_id`,
  `started_by` from the sub's FIRST live record. No consumer may use the
  informational three for identity. `sub_sid` survives only on main-entity
  `SidRecord`s (`sub_sid = structure_id`); `trigger_sub_sid` lives on records.
- Exports (decoupled from the chart loop, `debug/export_sub_tables.py`, written
  BEFORE the M15 charts in `run_replay.py`): `*_M15_{lens}_subs.csv`,
  `*_M15_{lens}_triggers.csv`, `*_M15_unresolved_triggers.csv`; the old
  `*_M15_{lens}_sids.csv` is gone.
- Lifecycle values are real-time; `starting_idx` / `trigger_idx` /
  `probe_finalize_idx` are historical. The probe's search bound is
  `probe_end_idx` (a compute bound, unrelated to lifecycle `end_idx`); the
  probe's output anchor is `ProbeResult.starting_idx`.

### Charting
Charting reads from:
- dataframe columns
- `df.attrs["kl_zones"]`
- `df.attrs["wave_candles"]`
- `df.attrs["poi_zones"]`
- `df.attrs["fib_states"]`
- `df.attrs["wvmi"]`
- `df.attrs["prev_bos_lines"]`
- `df.attrs["structure_events"]`
It should not mutate algorithm state.

---

## Debug & QA invariants

### Structure invariants
The MarketStructure engine runs lightweight df-level invariant checks:
- range_lo <= range_hi while active
- CTS_CONFIRMED rows coherent with stage/phase
- BOS_CONFIRMED rows coherent
- reversal watch: a frozen barrier on every active row; `bos_threshold` unchanged within ONE watch (same frozen
  barrier — back-to-back watches after an expiry were two watches, a shape gone with the expiry; MARKET_STRUCTURE_SPEC
  "Invariants", 2026-09-29).
  A pure tripwire since a new cycle ENDS an open watch (MARKET_STRUCTURE_SPEC "A new cycle ends an open watch",
  2026-09-29; the `BOS_CONFIRMED` then carries `meta["ended_watch_pattern_anchor_idx"]`)

Reversal is terminal (once reversal appears, it never leaves reversal) — not a df check: asserted in `_set_state`
since 2026-09-28 (MARKET_STRUCTURE_SPEC "Invariants" + "Reversal inside a back-fill")【fileciteturn1file11】

A reversal watch is never open at its expiry candle — asserted in `_replay_step_no_patterns` since 2026-09-29 (F3b:
its pending applies by then; MARKET_STRUCTURE_SPEC "A reversal confirming on E applies"). The earlier "a rewind is
never requested in REVERSAL" assert went with the rewind.

### Zone visualization invariants
- Chart shows zones for most recent structure_id
- Within that structure, active zones are most recent buy and sell
- Deterministic draw ordering (inactive under active; older under newer)【fileciteturn2file0】

---

## Branching + versioning rules (process)

- **One branch per week** (e.g., `week6-kl-zones`) branched off `main`.
- Short-lived day/topic branches allowed.
- Merge to `main` only when that week’s Definition of Done is satisfied.
- Keep replay outputs for “golden” scenarios to detect regressions.

(These are project-level agreements; treat them as hard guardrails.)

