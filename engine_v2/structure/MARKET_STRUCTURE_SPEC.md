# Market Structure Spec — CTS/BOS/Range/Reversal (through Week 6)

Implementation: `MarketStructure` in `market_structure.py`.【fileciteturn1file0】

This document is meant to be the canonical behavior reference.

---

## Core principles

- **Sequential / event-driven**: process anchor `i`, decide what becomes known at or after `i`, then advance.
- **No skipping**: the engine always moves forward in time; it may “jump” the anchor index to the post-confirm candle for live-like timing; look-ahead windows (pattern confirmation, range labels) are evaluated offline by back-filling the candles
  before the decision candle — it never rewinds (the reversal-watch expiry's rewind was removed 2026-09-29, F3b).
- **Structure IDs**: structure_id partitions regimes; increments on terminal reversal. Zones and charts use structure_id to filter.

---

## State machine overview

MarketStructure maintains an internal state object (MarketStructureState) with:
- `struct_direction` (+1 / -1)
- `structure_id` (regime id)
- CTS lifecycle: `cts_cycle_id`, `cts`, `cts_threshold`, `cts_phase` (written per row as the df column
  `cts_phase_debug`), `cycle_stage`
  - `cts_phase` ∈ {`NONE`, `EST_OR_UPD`, `CONFIRMED`}: `NONE` until the first CTS; `EST_OR_UPD` at each pattern-path
    `CTS_ESTABLISHED` / `CTS_UPDATED`; `CONFIRMED` at `CTS_CONFIRMED` (pullback or sd-proximity). It is never reset to
    `NONE` (the state object is built once per run). It gates the next breakout (and the breakout must break the
    threshold — "A new cycle must break the threshold at its apply" below): a new cycle is ESTABLISHED when
    `st.cts is None` or `cts_phase == "CONFIRMED"`, otherwise the breakout UPDATES the current CTS
    (`market_structure.py`, `establishing_new_cycle`). The type also declares `FALSE_BREAK`, which nothing assigns
    (measured 2026-09-30; moved here from the deleted `PRE_REFACTOR_INVARIANTS.md`).
- BOS lifecycle: `bos` (the BOS anchor `Point(bos_anchor_idx, price)`, built from `_emit_bos_confirmed`'s `bos_anchor_idx` parameter, never from the emitted `ev.idx`; `bos_confirmed` before Plan E E2a), `bos_threshold`, `bos_event`
- Range: `range_active`, `range_hi`, `range_lo`, `range_start_idx`, `range_confirm_idx`
- Reversal watch set (PLAN_Y stage 2 S8, 2026-12-26): `watch_set` (one `(first candle, lock)` per open watch), `watch_set_start_idx`, `watch_tracker` / `watch_tracker_idx`; the single-watch fields `reversal_watch_active`, `reversal_watch_start_idx`, `reversal_bos_th_frozen` are derived from the set (`_sync_watch_state`: the earliest open watch). The pending-reversal fields are gone with the look-ahead scheduling【fileciteturn1file3】

---

## Definitions

### CTS
A continuation level established within the current structure direction.
- It is confirmed by EITHER a pullback pattern OR sd zone proximity
  (whichever fires first — see "Dual CTS confirmation paths" below).
- CTS emits:
  - `CTS_ESTABLISHED` when a new CTS cycle begins (level anchored at an extreme, `meta["cts_anchor_idx"]`;
    `ev.idx` = the moment, the breakout's apply candle, since Plan E E4a).
  - `CTS_CONFIRMED` when CTS is confirmed by the first of pullback / proximity.
    `meta["confirmation_method"]` ∈ {`"pullback"`, `"sd_zone_proximity"`}; a pullback confirmation also carries
    `meta["pattern_anchor_idx"]` = the pullback pattern's first candle (its `start_idx`; since 2026-10-26 — WVMI's
    first temporary LP reads the pattern's candles, WVMI_SPEC "Temporary LP Selection"; `ef.pattern_anchor_idx`).
  - `CTS_UPDATED` when the CTS anchor moves to a new extreme within the appropriate stage (rules depend on cycle stage).
    Pre-confirm, BOTH sources apply ONE rule — a STRICT new extreme beyond the current CTS in the structure
    direction (`MarketStructure._is_new_cts_extreme`; a tie keeps the first occurrence): the raw path (a candle's
    wick, `via="replay_raw"`) and the pattern path (a continuation breakout while the cycle is unconfirmed, its
    pattern extreme). A continuation breakout whose extreme does not clear the current CTS emits nothing, leaves
    `st.cts` and skips the POI-inner refresh — it still breaks the range, sets BREAKOUT and records
    `last_breakout_pat_apply_idx`. So the CTS never regresses (fixed 2026-09-27: the pattern path used to set
    `st.cts` unconditionally, and after a dip a lower breakout could pull the CTS back — then a candle between the
    two levels drew a spurious raw update and the pullback confirmed the wrong candle; pins
    `tests/test_ms_cts_update_no_regress.py`). Consequence: a pattern-path `CTS_UPDATED`'s anchor is always its
    apply candle — the breakout's span is `[anchor candle, apply]` and every span candle before the apply candle was raw-processed in the back-fill, so none lies beyond the current CTS (one that did became the CTS: a tie); only the apply candle, not yet raw-processed, can be a strict new extreme (asserted at the emit;
    ARCHITECTURE "`ev.idx` convention").
  - `CTS_RECONFIRMED` (new) when a valid pullback pattern fires AFTER CTS was
    already confirmed via proximity. The original CTS_CONFIRMED stays at the
    proximity idx; the CTS zone meta is upgraded to `confirmation_method = "pullback"`
    with `reconfirmed_idx` (the CTS_RECONFIRMED moment; `pb_reconfirm_idx` until
    Post-E·5, 2026-09-30) recorded — its `confirmed_idx` keeps the proximity moment
    (clamped up to the structure's lifecycle start, like every KL `confirmed_idx`).

### Cycle-0 pre-CTS_0 scan-from-start mode (`enforce_cts0_new_extreme`)

> **Repurposed 2026-06-07 (true-first-breakout cycle-0 redesign)** from the
> earlier partial anchor-extreme gate to the full pre-CTS_0 scan-from-start
> mode. Full design: `memory/project_true_first_breakout_cycle0.md`; probe-side
> detail: `PART4_REFACTOR_SPEC.md` §4.4.

`MarketStructure` accepts `enforce_cts0_new_extreme: bool = False` and
`bos0_inner: Optional[float] = None`. When the flag is True (the
**pre-CTS_0 scan mode**), `bos0_inner` is **REQUIRED** (raises otherwise):
while cycle 0 is unestablished MS delegates the entire breakout search to
the shared `find_true_first_breakout` routine (mechanism B against
`bos0_inner` + strict full-pattern new extreme + the tie order of "Patterns in real time"),
establishes CTS_0 at the located winner via its NORMAL cycle-0 path, then
resumes. Because the unified probe used the SAME routine with the SAME
`bos0_inner` to decide the start, MS re-finds the identical CTS_0 by
construction (no seed-and-resume). Cycles ≥ 1 are unaffected (subsequent
CTSes break the prior CTS by construction).

Used by `unified_probe` (deterministic method + phase 2) and by
`compute_bounded_structure` for every M15 sub (Commit 1), and by
`compute_structure` for the main `sid=0 cycle=0` (Commit 2 `d1bd7bb`,
2026-06-16) and every main reversal (Step 4, 2026-06-20). The old partial-gate helper `_cts0_new_extreme_passes` was
removed.

### BOS
A break level; confirmed by breakout logic.
- BOS emits `BOS_CONFIRMED` when confirmed.

### Range
A consolidation state bounded by (range_hi, range_lo).
- Can be started by explicit range candidate logic and/or by pullback rules (see below).
- Can expand (update hi/lo) based on later candles and based on pullback pattern window extremes.

### Reversal watch sets (the held BOS edge; PLAN_Y stage 2 S8, 2026-12-26)
The user's design (PLAN_Y §10.6c, every within-candle default confirmed; "The first pattern to succeed in realtime
will always be the winning pattern"). A reversal is decided candle by candle by the watches open on the BOS edge —
`_bos_barrier_step`, the last part of every per-candle step — and nothing in it reads a candle after the current one.

- **No set open.** A candle whose WICK goes beyond the BOS edge without a close beyond it moves the edge to the wick
  (`BOS_THRESHOLD_UPDATED`, reason `probe_no_break`). A candle that CLOSES beyond the edge — with a pattern that can
  still form from it — opens a watch: its **lock**
  = the edge, held from here; the set's **tracker** (`watch_tracker`, `watch_tracker_idx`: value and candle) = that
  candle's wick. One `REVERSAL_WATCH_START` per watch: `bos_frozen` = its lock, `set_start_idx` = the set's first
  candle, `expires_idx` = the watch's last candle (its first + `range_max_k`; a property of the watch, not clamped at
  a run's data edge).
- **A set open — on each candle `i`, in this order:**
  1. the watches already open are read with the candles up to `i` (`BreakoutPatterns.status_at`, each watch against
     its OWN lock, direction = against the structure). A `success` decides the reversal on this candle — from the
     earliest-started succeeding watch, then the pattern order ("Patterns in real time") — and no watch opens here.
     **Fail first (the user, 2026-12-26):** a watch whose patterns have all failed on that same candle gives up its
     lock BEFORE the reversal is written — it ends `failed` (not `closed`), the edge moves to the next open lock
     (`watch_lock_released`) when it was the earliest, and the reversal's barrier is the earliest lock STILL OPEN;
  2. else the candle opens a watch of its own if it closes beyond the TRACKER (not merely the edge), the state is
     not NONE and its patterns have not all failed on this candle already; its lock = the tracker's value before it;
  3. the tracker moves to this candle's wick when the wick is beyond it;
  4. a watch whose patterns have ALL failed by `i` drops its lock (`REVERSAL_WATCH_END`, `outcome` `failed`). The
     earliest lock dropped with another watch still open: the edge moves to the next lock on this candle
     (`BOS_THRESHOLD_UPDATED`, reason `watch_lock_released`); none left: the set has failed and the edge moves to
     the tracker (reason `watch_set_failed`); both carry `prev` and `set_start_idx`. A later watch failing while the
     earliest stays open moves nothing.
- **The knowable edge during a set = the earliest open watch's lock** (`bos_threshold`; `reversal_bos_th_frozen` and
  `reversal_watch_start_idx` are that watch's). The only other `bos_threshold` write that can run while a set is open
  is a new cycle's `BOS_CONFIRMED`, which ends the set (next section).
- **A close beyond the edge from which no pattern can start** (every pattern has failed on the candle itself, or
  the state is NONE) opens NO watch — the user, 2026-12-24: "If must have c0 conditions fail for all patterns, then
  reversal watch does not start (pattern check fail), and BOS would immediately update at the candidate candle's
  end"; 2026-12-26: "it should be considered that the set (in this case first set) has not started". With no set
  open the edge moves to that candle's wick on the candle (`BOS_THRESHOLD_UPDATED`, reason
  `close_break_no_pattern`, no `set_start_idx`) and no watch event is written; in an open set the candle opens no
  watch (step 2) and only the tracker follows its wick. (S8 as first built wrote a watch that opened and failed on
  one candle when it was a set's first candle.)
- **The reversal, decided on candle `i`:** a `[RV_APPLY]` debug line; `REVERSAL_CANDIDATE` — `ev.idx` = the winning
  watch's first candle (pattern realm), `apply_idx` = `i`, the candle it is KNOWN from; `price` / `bos_frozen` = the
  knowable edge, `winning_lock` = the winner's own lock, `set_start_idx`; one `REVERSAL_WATCH_END` per open watch
  (`reversed` the winner, `closed` the others still forming — the user: other still-forming patterns "are
  automatically closed"; one that failed on this candle has already ended `failed`, step 1);
  then the terminal apply (`_apply_pattern_at_apply_idx`, the ONE reversal entry): `STATE_CHANGED(to=reversal)` with
  `reason` `reversal_pattern`, `pat`, `bos_frozen` (the knowable edge), `winning_lock` and `pattern_anchor_idx` = the
  winning pattern's first candle (PLAN_K A13; read through `ef.pattern_anchor_idx`, which accepts a `STATE_CHANGED`
  only when `to` is `reversal`; the bound of a reversal-started structure's IC reference, POI_ZONES_SPEC §3.2, via
  `CrossFibLimit.break_pattern_anchor_idx`). The candidate is written only when the reversal is decided: every
  `REVERSAL_CANDIDATE` a run emits is a realised reversal.
- **A watch's last candle** = its first + `range_max_k` (5; = `WATCH_REACH`): a pattern not succeeded by then is
  failed there, so no watch is open after its last candle (asserted per watch in `_replay_step_no_patterns`); a set
  can outlive one watch's last candle. A pattern succeeding ON its watch's last candle is a reversal ("A reversal
  confirming on E applies").
- **A watch still open on a run's last candle has NO outcome**: no end event, no candidate, the edge held — a
  bounded run cut inside a watch is the prefix of the longer run ("Bounded runs").
- **One candle, two outcomes:** (a) a breakout that establishes a new cycle on the candle ends the set (next
  section); (b) any other winner taking effect on the candle — a PULLBACK confirmation included, whichever candle
  its pattern started on — is applied first, then the candle's own step reads the set: **both are written** (the
  user, 2026-12-26: "I think of pullback confirmation and reversal pattern watch as 2 separate and independent
  processes that are running concurrently. They use the same patterns & logic, but often will start at different
  times. This way, there shouldn't be a reason 1 has to write over the other."). Until then a pullback and a
  reversal from the SAME first candle wrote the reversal only — a leftover of the pre-S8 scan, which picked ONE
  winner per first candle with the reversal first. A reversal pattern read from a first candle in BREAKOUT / RANGE
  is always a pullback pattern too (the same candles, a nearer threshold), so such a reversal now also writes the
  pullback's rows on its candle: `CTS_CONFIRMED` (or `CTS_RECONFIRMED` when the CTS was confirmed by proximity),
  the range row and `STATE_CHANGED(to=pullback)`; the reversal's `from` is then `pullback`.
- A reversal is never a step's winner: `_best_bopb_pattern_at_anchor` returns breakouts and pullbacks only.
- **A watch's candles are ordinary candles for everything else:** while a watch is open the per-candle step keeps
  writing the pullback / range rows (`STATE_CHANGED`, `RANGE_UPDATED`) — until S8 the candles up to a scheduled
  reversal were skipped, so the reversal's `STATE_CHANGED.meta["from"]` can differ from an older save's (the
  reference window: H1 + 3 `STATE_CHANGED`, + 4 `RANGE_UPDATED` at 897–900; measured without effect on wave
  candles, pullback dots and zones — the S8 landing review).
- **The S8 landing review's three corners — ANSWERED by the user 2026-12-26 and built** (the cases
  `stage2-s8-review-*`; PLAN_Y §10.8.5 "The three corners, answered"): fail first (step 1), no watch where no
  pattern can start (above), a pullback confirmation and a reversal on one candle both written (above). Measured on
  five windows (`plans/plan_y_inputs/s8_corners_count.txt`): the first two never occur; the same-first-candle
  pullback + reversal once (M15, 2025-09-18 06:45). Pins `tests/test_plan_y_s8_watch_sets.py` (`test_corner_*`).
- In a set a LATER candle reverses only through a watch of its own, which needs a close beyond the tracker: a
  candle short of the tracker opens no watch and no pattern is read from it.

**Until S8** a close beyond the edge LOOKED AHEAD (`_schedule_reversal_from_anchor`): a pattern that would complete
within the window wrote `REVERSAL_CANDIDATE` on the first candle and a pending reversal applied at its candle (the
`pending_reversal_*` state and `_final.csv` columns showed a scheduled reversal before its candle); with none coming
the edge moved to the close-break candle's wick on that candle (`rv_anchor_failed`) — both decided with candles that
had not closed. A watch therefore held the edge only when its reversal was already certain, and a later candle was
read as a reversal anchor against the first frozen value. Measured before the build on five windows
(`plans/plan_y_inputs/s8_step0.txt`): 26 sets, 32 watches; all 13 reversals the same candle, first candle, pattern
and barrier; all 13 failed sets end on the same edge — on their LAST candle instead of their first; the edge is held
on 58 candles. Pins `tests/test_plan_y_s8_watch_sets.py`, `tests/test_ms_reversal_on_expiry.py`.

### Trend-side watch sets (the held breakout bound; PLAN_Y stage 2 S9, 2026-12-26 — the default)
The mirror of the reversal watch sets on the trend side (the user, 2026-12-26: "Yes: build it as the mirror of the
reversal watches (behind a switch first; you see the build before it is committed)"; their design point 4 covers
"the same on the CTS side"). **ON by default since 2026-12-26** (the user, after seeing the build in the viewer:
"Yes: make it the default (then the usual comparison with the saved baseline, your chart review and a save)"). The
switch `market_structure.TREND_WATCH_SETS` stays as the way back to the engine before S9 for a comparison run: the
environment variable `ENGINE_V2_TREND_WATCH_SETS=0` turns it off for a whole process tree,
`MarketStructure(trend_watch_sets=...)` sets it for one run. Off, the engine is byte for byte S_Y8's. Everything
below describes the default engine (the switch on).

**What it replaces.** Off, a breakout from an active range is picked AHEAD: at the pattern's first candle the scan
(`_best_bopb_pattern_at_anchor`) asks whether a pattern from it will complete, and if one will, the candles up to its
apply are stepped frozen — the range's breakout bound stays although nothing has decided yet. A pattern that will
NOT complete is never picked, so its first candle moves the bound to its wick at once. Both read the future. On,
neither does: the bound is the **edge** of a watch set, decided candle by candle.

- **The edge** = the active range's breakout bound (`range_hi` of an up structure, `range_lo` of a down one); the
  CTS threshold mirrors it once the CTS is confirmed ("Threshold syncing from range"). The rule runs only while a
  range is active — a breakout with no range (cycle 0, the first breakout) stays on the scan.
- **No set open.** A candle whose WICK goes beyond the bound without a close beyond it moves the bound to the wick
  (`RANGE_UPDATED`, as off). A candle that CLOSES beyond it — with a breakout pattern that can still form from it —
  opens a watch: its **lock** = the bound, held from here; the set's tracker (`trend_watch_tracker`,
  `trend_watch_tracker_idx`) = that candle's wick. One `BREAKOUT_WATCH_START` per watch (`lock`, `set_start_idx`,
  `expires_idx` = its first candle + `range_max_k`, `pattern_anchor_idx`). A close beyond the bound from which NO
  pattern can start opens no watch — the set has not started — and the bound moves to the wick at once
  (`RANGE_UPDATED` with `reason` `close_break_no_pattern`, `prev`).
- **A set open — on each candle `i`, in this order** (`_trend_watch_read`, first in the candle's step; then
  `_trend_edge_step`, where the range is updated):
  1. the open watches are read with the candles up to `i` (`status_at`, each against its OWN lock, in the
     structure's direction). A `success` IS the breakout, applied on this candle — the earliest-started succeeding
     watch, then the pattern order. **Fail first:** a watch whose patterns have all failed on that candle gives up
     its lock before the breakout is written (`failed`, not `closed`; the bound moves to the next open lock). The
     breakout is recorded against the knowable bound — the earliest lock still open (a new cycle's `cts_frozen`) —
     while its pattern was read against its own lock; PLAN_J J2's re-detection has nothing to re-ask. The rest of
     the candle is the live post-apply step;
  2. else the candle opens a watch of its own when it closes beyond the TRACKER and a pattern can still form from
     it; its lock = the tracker's value before it;
  3. the tracker moves to the candle's wick when the wick is beyond it;
  4. a watch whose patterns have all failed by `i` drops its lock (`BREAKOUT_WATCH_END`, `outcome` `failed`): the
     earliest lock gone with another watch open → the bound moves to the next lock (`RANGE_UPDATED`, `reason`
     `watch_lock_released`); none left → the set has failed and the bound moves to the tracker (`watch_set_failed`).
     Both rows carry `prev` and `set_start_idx`; the CTS threshold follows (`CTS_THRESHOLD_UPDATED`, `range_sync`).
- **`BREAKOUT_WATCH_END`** — one per watch, on the candle that decides it (`ev.idx` = the moment): `outcome`
  `failed` | `broke_out` (with `pattern`) | `closed` (another watch of its set broke out) | `superseded` (the range
  or the structure ended with it open: `_deactivate_range`, a reversal). The rows carry `pattern_anchor_idx` (the
  watch's first candle), `lock` and `set_start_idx`, all shifted to the entity's clock by the sub mirror
  (`_EVENT_META_IDX_KEYS`). A watch still open when its structure's lifecycle ends (a sub cut at its parent's end)
  has no END row in that lens table - like a reversal watch open at a run's end.
- **The scan.** `_best_bopb_pattern_at_anchor` asks no breakout while a range is active; pullbacks are picked as
  before. The candles between a watch's first candle and its success are therefore ordinary anchors: each is
  stepped live and can start a pullback. In a pullback winner's frozen back-fill the trend side is still read
  candle by candle (`_update_active_range(trend_side_only=True)`), and a breakout applied there ends the back-fill:
  it came first in real time, the pullback picked at the anchor is not applied.
- **Independent processes** (the user, 2026-12-26): the reversal watches, the breakout watches and the pullback
  confirmation run side by side on their own state; none writes over another. `_ensure_range_on_pullback` leaves
  the breakout bound alone (every wick was read on its own candle); the pullback-side bound behaves as before.
- **One row not fed to the embedded fib tracker.** When a lock is released on the very candle its set's breakout
  starts the next cycle (fail first), the CTS threshold's row is written in real-time order (before the new
  cycle's rows — the KL zone derivation expands the old cycle's CTS zone from it) but is not fed to MS's embedded
  FibTracker: downstream that row is handled after the establishment (`processing_order_key` sorts a tied
  `CTS_ESTABLISHED` first), where it asks nothing, and the embedded tracker must take the same decisions.
  **Still guarded, not solved:** a lock released on a candle strictly between the next cycle's CTS anchor and its
  apply would be handled in two different orders by the two trackers — `check_processing_order` raises on it
  (0 cases on five windows; asked of the user as the case `stage2-s9-built`). Its real fix is the downstream
  dispatch in moment order, its own landing (register §D.3).
- **Measured, five windows, switch off vs on** (`plans/plan_y_inputs/s9_build_measure.txt`, `s9_build_fields.txt`):
  no CTS / BOS / state / pattern / range-start row differs — only when the bound and the threshold move, and what
  follows a threshold move: the expansion candles of a CTS zone's `bounds_steps` (39 zone rows, every one with the
  same final bounds, most with fewer steps) and, on four windows, a few fib records whose hand-over to the next
  record or whose off / on moments come one or two candles later (a cross fib starts on the source cycle's
  threshold move). No POI, IC, WVMI, trigger or sub row moves. 423 watches: 108 broke out, 299 failed, 14 closed,
  2 open at their sub's lifecycle end. The hourly no-look-ahead check on the reference window, switch on: 315 of
  998 cuts differ (316 off) — the three forming-breakout differences (cuts 651, 747, 1038) are gone, none is new
  (`plans/plan_y_inputs/check_tape_s9_switch_on_2025-11-15_2026-01-20.txt`).
- **In the replay viewer** a trend-side watch is one mark, `bo watch`, decided on its END row's candle
  (`replay_viewer/export_tape.TREND_WATCH`; PLAN_Y §10.8.6 "S9 AS BUILT").
- **Tests that encoded the switch-off step shape — RE-PINNED when the switch became the default (2026-12-26;
  none shows a decision change, PLAN_Y §10.8.6 "S9 the default")**: `test_bounded_structure`'s frozen first
  segment (+ the two watch rows, 53 → 55 events), `test_ms_stop_after_cts` `TestQuiescence` ×2 (the breakout is
  applied in its own candle's step, so the step log reads (9, 10), (10, 11) instead of (9, 11)),
  `test_plan_i_s5_landing_review_pins::test_ms_feeds_every_threshold_update` (the climb's threshold moves 14 → 8)
  and `test_plan_i_s5_ms_reads_the_fib::test_the_f16_candles…` (candle 24 closes beyond the bound: a watch, the
  threshold moves once at 25), and two of `test_plan_j_j2_new_cycle_break`, now run in BOTH switch positions (the
  void winner of 410 / 230 is pre-empted in real time: no `VOID` line, no re-test; the same establishment on 26;
  302 / 167's void establishment, picked with no range, is the scan's either way). The switch's own test:
  `test_the_switch_is_on_unless_the_environment_turns_it_off_and_a_run_can_override_it`.

### A new cycle ends an open watch (2026-09-29)
A watch freezes the CURRENT cycle's BOS. When a breakout establishes a new cycle (cycle >= 1) while a watch is open,
the market made a new extreme instead of reversing, and the new cycle's `BOS_CONFIRMED` supersedes the barrier the
watch froze. The watch ends at the establishing candle (`_end_watch_superseded_by_new_cycle`, called for that
`BOS_CONFIRMED`): every open watch of the set ends there (`REVERSAL_WATCH_END`, `outcome` `superseded` — whether
one would have reversed is decided only on a later candle, not knowable yet; until S8, 2026-12-26, the watch's pending
reversal was dropped and its `REVERSAL_CANDIDATE` stayed in the stream unrealised), no rewind, and `bos_threshold`
is the new BOS. A later close beyond the NEW BOS opens a new watch by the normal rule. Trace: that `BOS_CONFIRMED`
carries `meta["ended_watch_pattern_anchor_idx"]` = the close-break candle of the ended set's earliest open watch (= its
`REVERSAL_WATCH_START` idx; pattern realm, GLOSSARY "Naming Standard"; the key is present only when a watch was ended). No exception: a
watch whose pattern would succeed ON the establishing candle ends too (user decision after the landing review of
`2285232`, which built the case): on that candle the new BOS — the pullback low over a window that includes it — is
at or beyond its close, so that reversal could never have broken the current BOS (with the code as first landed the
cycle was established and then reversed on the superseded barrier on the same candle; at the watch's expiry candle
the expiry won instead and rewound the cycle away). It needs a `one_maru_opposite` breakout whose small opposite
candle also confirms the old pattern — a price gap, or a breakout candle ~20x the range-high-to-threshold distance;
0 in 20k random tails. The cycle-0 `BOS_CONFIRMED` cannot meet a watch (a watch needs a BOS; there is none before
cycle 0). A `CTS_UPDATED` inside a watch (same cycle, same BOS)
leaves it open. The watch was otherwise inconsistent with the cycle it guarded: the old pending applied on the
superseded barrier, sometimes on a close that never broke the new BOS (the old pattern's confirm threshold can lie
short of it), and invariant 4 raised (a live crash path); or the old watch's own expiry rewound the new cycle away
(`_make_double_rewind_data`: the .6066 high at 8 became neither a cycle nor a CTS update). Measured before (user
decision 2026-09-29): reference window 0 in-watch cycles (byte-identical); suite 38 (2 crash); random tails 0 crashes
in 48k but ~38% of trials with an in-watch cycle (all rewound away by the old watch's expiry); 32 crashes in 12k tails
started from an open watch. The options weighed (re-freeze the watch on the new BOS — identical to ending it on 12k
trials, since the new BOS is the pullback low at or beyond the old anchor's wick; block the breakout until the watch
resolves — the new extreme is lost as a CTS; keep and relax invariant 4 — a reversal without a break of the current
BOS): memory `project_zones_timing_audit_20260922.md`. Pins `tests/test_ms_new_cycle_ends_watch.py`.

### A new cycle must break the threshold at its apply (PLAN_J J2, 2026-10-09)
A breakout that would ESTABLISH cycle T >= 1 must break cycle T−1's `cts_threshold` as it stands at its apply — the
mirror of the reversal's frozen BOS barrier (PLAN_I R3-1 / R9-2 (i)). The winner is picked at its anchor against the
detection threshold of that moment (`winner_break_th` — the range's breakout bound, None when no range is active, and
`check_break` then passes anything); its frozen back-fill can CONFIRM the cycle in between (a proximity hit) and set the
threshold. At the apply, when the two differ, the WATCH is read again from its first candle against `cts_threshold`
(`detect_best_for_anchor` — its winner, not the one pattern's own function); unless that winner is the same pattern
(name, apply), the breakout is **VOID** (`_apply_pattern_at_apply_idx` returns True; the log
line `[ms] breakout VOID: …`): nothing is applied — no event, no range reset — and `_step_anchor` undoes the winner's
back-fill (`_restore_state`, the snapshot it took before it), steps the anchor candle and continues at anchor + 1, so
the anchors the void winner skipped are scanned, each with the state as of itself (user decision PLAN_J J2-Q1 (a),
"J2b"). Before J2 the breakout established cycle T anyway — on the previous cycle's own CTS candle in the F17 (i) shape
(synthetic WAVES 413 / 1074: CTS anchor 46, BOS the proximity candle 47 — the order tripwires raised), or one
candle-pattern late (WAVES 302 / 167: cycle 2 at 32 from a pattern whose first candle never closed above the
threshold; J2: cycle 2 at 36 from the pattern anchored at 32). 0 on the reference window (byte-identical: every
establishment there detects against the threshold it lands on, PLAN_I §9.2 F12); 112 voids in the PLAN_J corpus
(72,000 trials), each detected with no range. The `cts_frozen` WARNING (PLAN_I D3) now prints only for a mismatched
breakout that qualified. Pins `tests/test_plan_j_j2_new_cycle_break.py`, `tests/test_plan_i_s2b_dispatch_order.py`.

### Reversal inside a back-fill (terminal; 2026-09-28)
A reversal is decided and applied by the watch set in the BOS barrier step, which is part of the per-candle step
(`_replay_step_no_patterns`) — and that step also runs inside every **frozen back-fill**, the candles a step
processes offline around the candle it acts on: `_step_anchor`'s winner back-fill `[anchor, apply)` and its no-winner
range back-fill `[anchor, min(confirm, D))` (the step's `D = min(anchor + range_max_k, effective_end)`), and a
breakout's `_post_apply_range_check` back-fill `[apply, min(confirm, apply + range_max_k))` — which starts AT the
apply candle and runs past it. A reversal applied there is the structure's end: **the step ends at that candle** —
the rest of the back-fill, the winner's apply (a later candle), the range finalize and the anchor's re-step are never
reached, so the structure emits no event and writes no row after its reversal candle. (It may have READ past it: the
look-ahead to `D` chose the breakout / pullback winner whose back-fill reversed — that side's look-ahead is PLAN_Y
§10.8.6.)
On the reversal's candle the barrier step runs LAST: that candle's range update, raw CTS update and sd-zone proximity
confirmation come before it — a proximity `CTS_CONFIRMED` on the reversal's own candle precedes the terminal (0 on
five windows, 2026-12-26) — and nothing runs after it: no `RANGE_UPDATED` follows the terminal. In REVERSAL the raw
CTS update, the proximity confirmation and the BOS barrier all skip (`_maybe_update_cts_pre_confirm` /
`_maybe_confirm_cts_via_proximity` / `_bos_barrier_step`). The reversal ends the watch set
(`_apply_pattern_at_apply_idx` clears it).
**Until S8 (2026-12-26)** a reversal was scheduled at its first candle and reached its apply two ways: as a step's
WINNER (the candles up to the apply a frozen back-fill — no range update on them; the apply candle's one per-candle
step then ran in REVERSAL and could still emit a `RANGE_UPDATED` AFTER the terminal on the reversal candle) or as
the PENDING (`_maybe_apply_pending_reversal`). The fixes of that pair went with it (the
winner re-applying the pending on the same candle, a lingering pending keeping `_should_stop_after_cts` from a
quiescent point — 2026-09-29, `reversal_shadow.py`). With the watch set the candles of a watch are stepped as
themselves: they get their `RANGE_UPDATED` and PULLBACK ↔ PULLBACK_RANGE `STATE_CHANGED` rows (reference window: H1
897–901, + 4 and + 3).
Before the terminal fix (2026-09-28) the step went on after a reversal inside a back-fill: the winner applied after
the reversal (state left REVERSAL; e.g. a pullback's `CTS_RECONFIRMED` + `STATE_CHANGED(reversal→pullback)`), a range
finalized, and a later close-break could reverse again — two `STATE_CHANGED(to=reversal)` for one sid, the H1
hand-off taking the first (df mask `.min()`) and every reader the last (`compute_reversal_idx_by_sid`). 0 cases on
the reference window; pins `tests/test_ms_reversal_terminal.py`.

### Expiry inside a step — history (2026-09-29; the later-anchor cap gone with S8)
Nothing of this section is live: since S8 (2026-12-26) there is no watch expiry and no later-anchor cap — a reversal
is never a step's candidate, every open watch is read on every candle against its own lock and ends on the candle its
last pattern fails, at the latest its first candle + `range_max_k` ("Reversal watch sets").

**History — the later-anchor cap (2026-09-29 → S8).** A reversal candidate against an open watch's frozen barrier at
a later anchor `i` (`A < i <= E`) had to apply by the watch's E: `_best_bopb_pattern_at_anchor` capped it at
`min(D, expires_idx)`, so that a pattern completing after the window could not steer the step layout. Measured then
(HEAD vs the cap removed): reference window 0 binds; 42k random tails 376 signatures differ, the reversal candle
always the same. Under the watch set a later candle reverses only through its own watch (a close beyond the tracker,
its own lock, its own last candle).

**History — the stop at the expiry (2026-09-29, removed the same day).** Until F3b the expiry ran before the pending
apply and fired exactly when the pending applied ON E, requesting a rewind to `A + 1` (false break: `bos_threshold` :=
the anchor's wick, `jump_to_idx` + a seed snapshot). The run loop honoured it only between steps, so a step that went
on after its own expiry had its work thrown away by the rewind + seed restore (a direct `state.state =`): a later
anchor's reversal winner applied after E and was discarded (F3), a second expiry inside the continuation overwrote the
jump target and the seed, and a `_rewind_to` rebuild — which ignored nested jumps (LANDMINES "MarketStructure
Deep-Couples…" point 1, history) — replayed a discarded continuation into a reversal and crashed on its assert. The
fix `52ac1e9` capped the later-anchor candidate at E (above) and ended every step at its expiry, returning the jump
target; `run()` asserted a rewind was never requested in REVERSAL. F3b (`c36777c`, next section) made the expiry
unreachable; the expiry, `_rewind_to` + the seed restore, the four stop returns, the run-loop rewind branch + its
tripwire and the rebuild assert were then removed (byte-identical). `_replay_step_no_patterns` asserts instead that a
watch is never open at its expiry candle — a watch left open would skip the BOS barrier step for good.

### A reversal confirming on E applies (F3b; 2026-09-29)
A watch opened on candle A has the last candle `E = A + range_max_k` (5 — one constant, `WATCH_REACH`, "Patterns in
real time"): the LAST candle a reversal pattern from A may succeed on (2-candle patterns: up to 4 candles after their
end; `continuous`: up to 3). **A pattern succeeding ON E is a reversal** (user decision 2026-09-29, option I "E
inclusive"): at E's close the watch's last candle closes and the pattern succeeds at the same moment — nothing past E
is read either way. Since S8 (2026-12-26) this is one path: the open watch is read on E like on every candle, and one
whose patterns have not succeeded by E fails there (`REVERSAL_WATCH_END`, `failed`), so no watch is open after its E.
The H1 main reversal of the reference window is the case — sid 0 @902, 2026-01-09 12:00: `continuous` 897–899,
900 / 901 pinbars cannot confirm, 902 = E confirms. E is NOT clamped at a run's data edge (`expires_idx` is the
watch's own; `min(A + range_max_k, effective_end)` until S8): a watch whose E lies past the run's last candle is
still open there, with no outcome — the run is the prefix of the longer run (LANDMINES L4).

**History (F3b).** Until 2026-09-29 the expiry ran before the pending apply, and the same kind of pattern confirming
on E was applied (P1: the close-break candle its own step's anchor and its pattern that step's winner — 3 of the
reference window's 5 reversals; P2: a later anchor's reversal winner applying at E) or DISCARDED as a false break
(P3: the pattern never won a step, so it lived only as the pending — the expiry rewound to `A + 1` and re-ran those
candles with a barrier decided at E, events stamped before the moment they became knowable). The outcome depended on
the step layout, not the market; at the data edge it was a repaint (a false break at the bound B became a reversal AT
B as soon as B + 1 arrived). Measured then: reference window 0 expiries; 42k random tails 813 P3 discards vs 1,179
P1 + 36 P2 applied. Rejected: "E exclusive" (cap every reversal at E − 1) removed the H1 main reversal and 3 of the
window's 5 reversals; "a confirm on E counts as no pattern" lost the same reversals. Pins
`tests/test_ms_reversal_on_expiry.py` (a reversal on a watch's last candle, a watch failing there, the data edge's
prefix stability, a watch still open at its last candle raises).

---

## Range behavior (canonical rules)

### Range reset vs not reset
- **Breakout**: may reset/deactivate range (depending on whether range was active).
- **Pullback**: **never resets range**.

### Pullback creates range (Week 5 rule update)
If a valid pullback pattern occurs and no range is active, it *creates* a range:
- range starts from the confirmed CTS index (range_start_idx = CTS idx)
- bounds:
  - if struct_direction=+1:
    - range_hi = CTS price
    - range_lo = lowest low of the original pullback pattern window (excluding confirmation candle)
  - if struct_direction=-1:
    - range_lo = CTS price
    - range_hi = highest high of the original pullback pattern window (excluding confirmation candle)

If a range exists, pullback expands it to include the pullback pattern window extremes (does not reset).【fileciteturn2file5】

### The `RANGE_STARTED` event (PLAN_N N2 / N5, 2026-10-12)
Three paths create a range, each emitting one `RANGE_STARTED`; every one carries the same index keys:

| Path | `ev.idx` = `meta["confirmed_at"]` (the MOMENT) | `meta["range_anchor_idx"]` (MS's range start `st.range_start_idx` — an ANCHOR) | Path-specific |
|---|---|---|---|
| range label (`_finalize_range_candidate_offline`; no `reason`) | the `is_range_confirm_idx` label | the range-label candle `i` (2–5 candles earlier on the reference window); the range is back-filled from it | `hi`, `lo` |
| `pullback_created_range` | the pullback's apply candle (== `pullback_apply_idx`) | the CTS anchor (`st.cts.idx` — "range starts from the confirmed CTS index", above) | `pullback_apply_idx`, `pat`, `hi`, `lo` |
| `proximity_created_range` | the sd-proximity confirmation candle (== `proximity_apply_idx`) | the CTS anchor | `proximity_apply_idx`, `hi`, `lo` |

Every path also carries `cts_anchor_idx` / `cts_price` (the CTS anchor when the range starts — on the pullback /
proximity paths the same candle as `range_anchor_idx`), `structure_id`, `struct_direction`. The paired
`STATE_CHANGED(to=range)` carries `effective_idx` == its `ev.idx` like every `STATE_CHANGED` (`_set_state` asserts it is
never overridden). The H1 chart draws the range box from `range_anchor_idx` (CHARTING_SPEC). Until PLAN_N the label path
carried `start_idx` / `confirm_idx`, the other two paths neither, and the range-confirmed `STATE_CHANGED` carried the
range start as its `effective_idx`.

### Threshold syncing from range
When a range is active:
- `cts_threshold` mirrors the breakout bound:
  - sd=+1: cts_threshold = range_hi
  - sd=-1: cts_threshold = range_lo
- This sync is a first-class event source for zones (CTS threshold updates) and is emitted when cts_threshold changes due to range sync.【fileciteturn2file14】

---

## Dual CTS confirmation paths

After `CTS_ESTABLISHED`, the engine watches for both:
1. **A valid pullback pattern** (existing path, all cycles)
2. **First sd zone proximity hit** (uses the BOS inner + the cycle's POI inner — the IC pick of the representative fib, read with no POI activation gate; see "The proximity check picks the closest…" below) — gated by **both**:
   - **Rule 1 (narrow-gap gate):** `|cts_price − bos_threshold| ≥ min_gap_threshold` (per-TF table)
   - **Cycle-0 carve-out — on two structures only since PLAN_T T2 (2026-10-27):** `cts_cycle_id > 0 or not cycle0_proximity_blocked` — a cycle-0 CTS cannot confirm by proximity on the main sid 0 and on the sub the main sid 0 cycle 0's first_confluence creates (+ that trigger's probe); every other cycle 0 is guarded by Rule 1 alone, like every cycle k > 0

   Both gates must pass for sd-proximity to be eligible to confirm CTS. See "Rule 1: narrow-gap gate" and "Cycle-0 carve-out" sections below for the rationale of each.

### Rule 1: narrow-gap gate

The dual-CTS sd-proximity confirmation path requires `|cts_price −
bos_threshold| ≥ min_gap_threshold` at the candidate candle. The
per-TF threshold (`zones/zone_proximity.py::DEFAULT_MIN_GAP_FOR_REPEATED_PROXIMITY_PIPS`)
is:

| Timeframe | min_gap_pips |
|---|---|
| H1 | 50 |
| M15 | 30 |
| M5 | 15 |

**Why:** when the BOS-to-CTS gap is small (< 50 pips on H1), the sd
proximity buffer can overlap the CTS price level itself or fire on
trivially-small retracements — producing spurious confirmations and a
cascade of premature cycle transitions. The 50-pip floor ensures the
V/λ retracement pattern has room to develop before proximity can
substitute for pullback as a confirmation signal.

**Monotonicity:** the gap is monotonically non-decreasing within a
cycle (BOS extends in struct direction via probe; CTS extends via range
sync — both widen the gap). So a cycle can cross the threshold at most
once (narrow → wide), never the reverse. Once wide, the gate opens for
the rest of the cycle.

**Evaluation point:** uses `st.cts.price` (the current CTS anchor's price) and
`st.bos_threshold` (the running BOS level). No self-rescue concern in
the in-MarketStructure check: sd-direction wicks of the candidate
candle wick AWAY from CTS, so they can't extend `cts_threshold` this
candle (extensions happen on struct-dir wicks, the opposite
direction).

**Implication for CTS_RECONFIRMED:** since proximity can't confirm CTS
in narrow cycles, the only way a narrow cycle's CTS gets confirmed is
via pullback (or, in the mid-cycle-crossing case, via proximity AFTER
the gap widens). The `CTS_RECONFIRMED` event — which fires when
proximity confirmed first AND pullback later fires — therefore only
ever appears in wide cycles or after a mid-cycle crossing where
proximity confirmed post-crossing before pullback.

**Range-under-proximity-only path narrows scope similarly:** the
"Option B" range seeding (see below) only fires when proximity confirms
CTS, which after Rule 1 is restricted to wide cycles / post-crossing.

### Cycle-0 carve-out (proximity disabled) — the main sid 0 and its first_confluence sub only

**The rule (PLAN_T T2, the user 2026-10-27):** sd-proximity cannot confirm a cycle-0 CTS on exactly two structures —
the **main sid 0** (`compute_structure`, `structure_id == 0`) and **the sub the first_confluence of the main sid 0
cycle 0 creates** (`multitf/lifecycle_sweep.cycle0_proximity_blocked_for`: trigger type `first_confluence`, parent
cycle (0, 0), parent path `H1.main` — keyed on what the sub IS, not on `sub_id == 0`) **and that trigger's probe**
(its Phase 2 MS; probe and sub must agree on the 2nd CTS). Every other cycle 0 — a main reversal's, every other sub's
— is guarded by the narrow-gap gate alone, like every cycle k > 0. In code: `MarketStructure(cycle0_proximity_blocked=)`
(REQUIRED at `structure_engine._make_market_structure`; MS's own default True = the pre-PLAN_T rule, for direct
construction); the gate reads `cts_cycle_id > 0 or not cycle0_proximity_blocked`.

**Why those two.** BOS_0 is the extreme between the structure's START and its CTS_0 anchor
(`_initial_bos_before_first_cts`: the lowest low for an up-structure, the highest high for a down one — the base of
the first breakout, inside the structure's span), labelled `source: "initial_prior_extreme"` on every structure.
What differs is where the START comes from: the main sid 0's from Scenario 1's pick over the data (the trading open —
no structural reference, no probe, no retrace resets); every other structure's from a probe over a structural
reference (a prior CTS, a sibling lens's CTS, the parent BOS anchor) with retrace resets (the true-first-breakout
cycle-0 redesign, 2026-06). The first_confluence of the main sid 0 cycle 0 probes from the main sid 0's own BOS_0
anchor, so its cycle 0 sits on the same trading-open BOS_0 — it keeps the carve-out with it.

**History.** The carve-out landed 2026-05-11 (`47e7532`) for every cycle 0, the day before the narrow-gap gate
(`fa93e0a`, 2026-05-12; both kept by the user that day). Its two reasons: (1) geometric — the BOS_0–CTS_0 gap is
uncontrolled; a small one lets the proximity buffer overlap the CTS level and the candle right after CTS_ESTABLISHED
fire (the May cases, H1 sid 0 c0 and sid 1 c0) — the narrow-gap gate now covers this on every cycle (on the
reference window the same first-candle hit still occurs on H1 sid 0 at 116, sub 7 at 3787 and sub 8 at 4032 — all
blocked by the narrow-gap gate); (2) semantic — "BOS_0 is a weaker anchor than BOS_k", the one reason that outlived
the narrow-gap gate, and since the true-first-breakout redesign it holds only where the start has no structural
reference. Detail + every measurement: `plans/qa_cycle0_carveout_inputs/user_spec_20261027_cycle0_carveout.md`.

**What the narrowing changes.** A cycle 0 whose gap passes the floor can now confirm by proximity when price first
reaches its POI / BOS inner — a pullback pattern later in the cycle then emits `CTS_RECONFIRMED`. On the reference
window: subs 4, 7, 8 (confirmations 3489 → 3336, 4157 → 4071, 4103 → 4098; PLAN_T §3.3); H1 unchanged. In general
(not on the window) an earlier cycle-0 confirmation also (i) shrinks an unblocked first_confluence probe's retrace
window (`[CTS_0 moment + 1, the confirmation's CTS anchor − 1]`) and moves its `no_retrace` finalize → can move a
sub's start and lifecycle start; (ii) on a main reversal sid N ≥ 1, moves FC (N, 0)'s `parent_cts_anchor_idx` → that
probe's end.

On a blocked structure, cycle 0 relies on **pullback confirmation only**. On any structure, while cycle 0 is not
yet confirmed (no pullback pattern, and — where allowed — no proximity hit), a same-direction breakout calls
`_emit_cts_updated` (extending cycle 0's CTS to the new extreme — only when
its pattern extreme IS a strict new extreme, see "CTS" above), not `_emit_cts_established` — keeping the same cycle
alive rather than spawning a phantom cycle 1.

The proximity check picks the closest-to-current-price sd inner across
BOS and POIs. POI inners are refreshed at `CTS_ESTABLISHED` (new cycle)
and at each `CTS_UPDATED` (CTS extended → Fib bounds expand → IC
candidates may shift). **Since PLAN_I S5 (2026-10-08) the POI inner is the
drawn fib's own decision:** MS carries an EMBEDDED `FibTracker` (built and
injected by `structure_engine._make_market_structure` with the structure's
REQUIRED cross-fib limit — MS imports nothing from `zones/`) and feeds it each
CTS event as it is emitted (`_feed_fib_tracker`: CTS_ESTABLISHED after its
cycle's BOS_CONFIRMED, every CTS_UPDATED, CTS_CONFIRMED, CTS_THRESHOLD_UPDATED);
a refresh reads the tracker's `representative_fib(sid, cycle)` (the active
latest cross, else the active single, else none) and hands it to
`poi_zones.poi_inner_for_fib` → `select_ic` (the drawn POI's selector,
PLAN_H D2): 0 or 1 inner, the pick's. Since PLAN_K A14 (2026-10-09) the
refresh also hands the tracker and the fed event's MOMENT
(`_refresh_poi_inners_for_cycle(moment)`: the pattern path's apply candle,
the raw path's re-stepped candle = `ef.event_moment` of the event just fed);
the read builds the fib's IC reference from the tracker at that moment,
inside its re-raising scope (POI_ZONES_SPEC §3.2). The pick is a pattern's IC or, with
no pattern, a ranked one (POI_ZONES_SPEC §3.6, PLAN_L L2 — the same selector, ICR-12); no
fib or no IC (no IC candidate / every candidate a pinbar) → the BOS inner alone. Errors are NOT swallowed (LANDMINES "The POI Resolver Fails Loudly"):
the read takes the frame's candle stamp first on every refresh and re-raises
anything as `ICSelectionError`; a tracker error arrives as
`EmbeddedFibTrackerError` (both `RuntimeError`s). The snapshot is per-cycle in
`MarketStructureState.poi_inners_for_cycle`. Both refreshes run on cycle 0 too
(cheap); the per-candle check is gated off there only on a blocked structure (the
cycle-0 carve-out, PLAN_T T2). The snapshot's ONLY
reader is that check (`_maybe_confirm_cts_via_proximity` →
`_check_proximity_at_candle`). At the end of every run MS calls the tracker's
`check_processing_order()`: it raises `FibEventOrderError` when the emission
order it was fed is not the downstream's `processing_order_key` order (the F16
and F17 (i) shapes, PLAN_I §9.2 — F17 (ii) trips only the downstream dispatch). MS produces none of them since
PLAN_J (J1 "Look-ahead windows without rewinds", J2 "A new cycle must break the threshold at its apply", J3
"BOS_n+1 derivation rule"; 0 trips / 0 dispatch skips in its 72,000-trial random-tail corpus) — the tripwires stay
as guards; 0 on the reference window. It runs in
the probe's Phase-2 MS too (CROSS_CYCLE_FIB_SPEC §8). Canonical: `zones/CROSS_CYCLE_FIB_SPEC.md` §8; the read
MS ran until S5 (the Scenario-2 selector, the cycle-0 snapshot, the M1
divergence) is that spec's Appendix A, part 2.

**Snapshot vs per-candle — deliberate approximation:** The proximity
check uses a per-cycle POI snapshot, NOT a full per-candle activity check.
Refresh points are CTS_ESTABLISHED and CTS_UPDATED — plus, since PLAN_Y stage 2 S3b, ONE second ask on the
first candle after the CTS anchor that reads a snapshot asked on or before the anchor (below) — between those,
POI inners stay fixed (the embedded tracker's state can still move at a
CTS_CONFIRMED / CTS_THRESHOLD_UPDATED, but the check is gated off once the
cycle's CTS is confirmed). What can go stale between two refreshes (read
from the code, PLAN_X X2, 2026-10-28): NOT the IC pick's fill questions —
`select_ic` takes no moment and asks them as of the fib's CTS anchor, which
a refresh already follows (so "an imbalance fill mid-cycle that disqualifies
an IC candidate", this paragraph's example until 2026-10-28, cannot move it)
— only the embedded tracker's REPRESENTATIVE fib of the cycle and the IC
reference (`ic_reference(…, evaluated_at=)`). **Measured** (PLAN_X X2, a shadow
that re-reads the inner as of every checked candle, five windows): 6,326
checked candles, 4,656 with a POI — the as-of inner = the snapshot every
time, 0 proximity decisions differ. Full per-candle recomputation stays a
live-mode item (register §F) for its cost, not for a measured deviation.

**Snapshot fib on SUBS ≠ the drawn sub fib — RESOLVED by PLAN_I S5 (2026-10-08; found 2026-10-01, user
2026-10-02):** the retired resolver read the INTRA-cycle fib for every sub (and, after PLAN_I S4, for main wherever a
cross or the limit decided); the snapshot now reads the embedded tracker's representative fib — the drawn fib's
decision. Measured (PLAN_I §9.10): the inner moved at 20 / 371 refreshes of the reference window, 0 / 475 proximity
answers changed. The old text: `zones/CROSS_CYCLE_FIB_SPEC.md` Appendix A, part 2.

**Snapshot vs per-candle — imbalance knowability (Plan F, 2026-09-24; PLAN_I S5):**
the FIB decision behind the snapshot is cut at each fed event's MOMENT — the
embedded tracker asks every imbalance question with `evaluated_at` =
`event_fields.event_moment(ev)`, exactly as the drawn fib's tracker does
(IMBALANCE_FILL_SEMANTICS.md "Knowability — the c3 rule"); the retired
resolver's uncut Scenario-2 read and the M1 divergence it caused are gone. The
IP pick's own imbalance reads inside `select_ic` — IC cond3 in
`check_ic_conditions` (the immediate gap, IC + 1 … min(IC + 2, the fib CTS anchor), since PLAN_P; + the retired
`(candidate, fib CTS anchor]` test as information), the tiebreak rules' imbalance read (the most-recent-before-
imbalance reference; + the immediate unfilled imbalance until PLAN_P), since PLAN_L L2 the ranking rules' (the
SAME helper on their own list — POI_ZONES_SPEC §3.6) —
stay uncut (`evaluated_at=None`; the drawn POI's own reads, PLAN_H). Since PLAN_S step 3, Step 1B's read (each
candidate's closest prior gap, `is_filled` through the candle BEFORE it, POI_ZONES_SPEC §3.7) takes no moment at
all — every candle it reads is ≤ the candidate.

**The pick is asked AS OF its candle, and asked again after the CTS anchor (PLAN_Y stage 2 S3b, 2026-12-25 — the
user: "the read asks as of its own candle, like every other gap question").** Those reads take no moment of their
own, so the cut is made on what they are HANDED: `poi_inner_for_fib` runs `select_ic` on
`poi_zones._as_of_frames(df)(moment)` — the candles up to the asked candle and the gaps formed by it
(`formed_at <= moment`), the SAME cut as the pick history's asks (POI_ZONES_SPEC §4 "Pick history"), so MS's read
at a candle is the history's pick as of that candle. Until S3b it ran on the whole resolver frame and its whole gap
list: a refresh on `st.cts.idx` itself (a lag-0 `CTS_ESTABLISHED`, a raw or pattern `CTS_UPDATED`) counted a gap
whose c2 is the refresh candle — one that forms only at the NEXT candle (measured: 1 of 1,350 reads on five
windows; 02–03 2026, M15 3132). The old text here called that safe — the snapshot's only reader
(`_maybe_confirm_cts_via_proximity`) is gated `i > st.cts.idx`, by which candle the gap has formed — and warned
"do NOT add a refresh-time cut: it would drop a gap that is formed at every candle the snapshot is read on". Both
halves are kept by the SECOND ASK: `MarketState.poi_inners_evaluated_at` = the candle the snapshot was asked as
of; when the proximity test is about to read a snapshot asked on or before the CTS anchor
(`poi_inners_evaluated_at <= st.cts.idx`), it is asked again as of the tested candle — once per anchor, on the
first candle after the anchor whose gates pass. A snapshot asked after its anchor (a new cycle established by a
pattern that applies later) is not asked again: every gap on the anchor had formed. So the snapshot the test reads
was always asked on a candle AFTER the anchor and no later than the tested one (pinned,
`tests/test_plan_y_s3b_ms_read.py`). Measured, five windows (`plans/plan_y_inputs/s3b_ms_read.txt`): 406 second
asks, 0 answer otherwise than the first; 6,311 tested candles, the POI edge read differs from the pre-S3b run on 0;
0 output tables change. The state field is part of `state.__dict__`, so a frozen look-ahead's undo restores it.

Whichever fires first confirms the CTS at that candle's idx:
- `CTS_CONFIRMED.meta["confirmation_method"] = "pullback"` if pullback won
  (or pullback fired at the same candle as the proximity wick)
- `CTS_CONFIRMED.meta["confirmation_method"] = "sd_zone_proximity"` if proximity won

If proximity confirmed first AND a valid pullback later fires, the engine
emits `CTS_RECONFIRMED` at the pullback idx. The original `CTS_CONFIRMED`
event is not modified (append-only contract). KL zone derivation post-pass
upgrades the CTS zone's `confirmation_method` to `"pullback"` and records
`reconfirmed_idx` (the CTS_RECONFIRMED moment). Only main (H1) CTS zones are
exported: a sub's KL export is BOS-only, so a sub's upgrade stays internal
(the reference window's one CTS_RECONFIRMED, confluence sub 1 cycle 1 @1904).

### Range under proximity-only confirmation (Option B)

When CTS is confirmed via proximity (no pullback pattern fired yet), the
engine creates a range with bounds seeded by the proximity candle's wick:
- sd=+1: `range_hi = cts.price`, `range_lo = candle.low at proximity_idx`
- sd=-1: `range_lo = cts.price`, `range_hi = candle.high at proximity_idx`

This preserves all downstream behavior (CTS_THRESHOLD_UPDATED via range
sync, breakout detection via range thresholds) for proximity-confirmed
cycles. A subsequent pullback pattern (CTS_RECONFIRMED case) expands the
range as usual via `_ensure_range_on_pullback`.

### BOS_n+1 derivation rule

When transitioning to cycle n+1 via breakout pattern:
- **If cycle n had a pullback** (existing behavior):
  BOS_n+1 = pullback's deepest extreme in `[last_pullback_pat_apply_idx, cts_anchor_idx_n+1]`
- **If cycle n was proximity-only** (no pullback fired):
  BOS_n+1 = max retracement in `[cts_n_confirmed_idx, cts_anchor_idx_n+1]`

The window ENDS at the new cycle's CTS anchor (the breakout's pattern extreme; PLAN_J J3, 2026-10-09 — PLAN_I R9-2
(ii), F17 (ii)): the retracement before the extreme the breakout reached, so the BOS never lies after its CTS. Until
J3 it ended at `breakout_apply_idx`, and a breakout whose extreme is not its apply candle could take a deeper
pullback candle AFTER its extreme (synthetic WAVES 301 / 572: BOS 44 after CTS 43 — the anchor-keyed processing order
then handed the cycle's CTS_ESTABLISHED to the downstream before its BOS, which raises since PLAN_I S2b). 0 on the
reference window (byte-identical); the session-4 random-tail corpus 7 trials → 0. A CTS anchor BEFORE the window start
(the F17 (i) shape — a cycle established on the previous cycle's CTS candle, before that cycle's confirmation)
RAISES (2026-10-09: unreached since PLAN_J J2 — 0 on the window, 0 in its 72,000-trial corpus; until then the window
was swapped to `[cts_anchor_idx, start]`); a CTS anchor AT the window start is the one-candle window. Pins `tests/test_plan_j_j3_bos_window.py`,
`tests/test_ms_bos_selection_guards.py`.

The implementation is in `_select_bos_on_breakout` and switches based on
`pullback_fired_for_cycle` state. Neither → it raises (unreachable: a cycle n+1
breakout needs CTS_n CONFIRMED, and both paths set `cts_confirmed_idx`; 2026-09-28 —
the silent fallback returned the structure's BOS_0). The BOS anchor is never after
its moment: `_emit_bos_confirmed` asserts `bos_anchor_idx <= idx` (the anchor-keyed
processing order needs the cycle's BOS before its CTS_ESTABLISHED; on the reference
window all 19 cycle >= 1 selections used the pullback window, none reversed). Both
guards — and the pattern-path `CTS_UPDATED` anchor == apply assert — fail the REPLAY,
on H1 and on subs alike: no MS caller catches `AssertionError` (a sub's geometry build
catches `ValueError` / `IndexError` only, LANDMINES "Lower-TF Pipeline Steps May Fail").

### Trigger threshold per timeframe

`MarketStructure.__init__` accepts `timeframe`, `proximity_pips`, and
`min_gap_pips` parameters. The per-TF values are the tables in
`zones/zone_proximity.py`, looked up by
`structure/structure_engine.py::_make_market_structure` (every production
build goes through it, `setdefault`):

| Parameter | Source | H1 | M15 | M5 |
|---|---|---|---|---|
| `proximity_pips` | `DEFAULT_PROXIMITY_PIPS` | 8 | 5 | 3 |
| `min_gap_pips` (Rule 1) | `DEFAULT_MIN_GAP_FOR_REPEATED_PROXIMITY_PIPS` | 50 | 30 | 15 |

`MarketStructure` itself cannot import that module (it imports
`StructureEvent` from here), so a DIRECT construction with `None` falls back to
the H1 values whatever its `timeframe`: `_FALLBACK_PROXIMITY_PIPS` = 8 and
`_FALLBACK_MIN_GAP_PIPS` = 50 (`tests/test_ms_fallback_proximity_defaults.py`
guards both against the tables; the first was a stale 9 until PLAN_R step 0b,
2026-10-20 — and this table read 9 / 6 / 3, stale since `804d19d`, until the
PLAN_R landing review). The start-candle probe's Phase-2 run (first_confluence only)
builds through the helper with the CALLER's `timeframe` and pip size and its sub's
cross-fib limit — it reads what the sub's own MS reads (PLAN_T T1, 2026-10-27; until
then it ran at the H1 values and 0.0001 on M15 with no limit, inert while cycle 0
could never confirm by proximity). Pip size derived from `df.attrs["pair"]` (0.01
for JPY pairs, 0.0001 otherwise) — on every MS build, the probe's included.

The `min_gap_pips` value also feeds Rules 2 & 3 in the post-facto
`zones/zone_proximity.py::check_zone_proximity` scan — see that
module's docstring for narrow-cycle scan semantics.

---

## Patterns in real time (PLAN_Y stage 2 S4, 2026-12-25)

The user's rule (PLAN_Y §10.6c / §10.6d): "The first pattern to succeed in realtime will always be the winning
pattern", "in all instances where candle patterns are being used". ONE evaluator in `patterns/structure_patterns.py`
reads every pattern the way it would be read live:

- **A watch** opens on a first candle `i` (a direction, a break threshold) and reads the four patterns side by side,
  candle by candle, up to `i + WATCH_REACH` (5 — the same number as MS's `range_max_k`; the test file pins them
  equal).
- **`status_at(pattern, i, d, T, k)`** = the pattern read with the candles up to `k` ONLY:

  | Status | Meaning |
  |---|---|
  | `pending` | its candles do not all exist yet (`PATTERN_CANDLES`: `continuous` 3, the others 2) and the ones that do break none of its must-haves — all re-read from the first candle |
  | `wait` | its candles exist, it is short of a success and it may still get a confirming candle |
  | `success` | it has succeeded by `k`: on its own last candle, or on a confirming candle |
  | `fail` | it cannot succeed any more: a must-have is broken, its candles are complete and it neither succeeded nor waits, or its confirmation did not come by `i + WATCH_REACH`. (A `continuous` whose shape's first two conditions are both false is still `pending` on its second candle — conditions are counted on the third; PLAN_Y §10.8.4 "The S4–S7 landing review", for S8) |

  `fail` and `success` are final: no later `k` changes them. A status at `k` reads no candle after `k` (the frame cut
  at `k` gives the same status — pinned on random frames).
- **When a pattern waits** (each pattern's own rule, not changed by S4): `continuous` — exactly 2 of its shape's 3
  conditions hold; `one_maru_continuous` / `one_maru_opposite` — exactly one of their two candidate checks;
  `double_maru` — a maru second candle: exactly one of its two candidate checks; a normal second candle: the second
  check without the first.
- **`continuous` is read on its OWN shape** (PLAN_Y stage 2 S5, 2026-12-26; the user, PLAN_Y §10.6d: "we'll get to the
  final shape we should be evaluating by the 2nd candle. From there, only this shape is possible and so we only need
  to evaluate this shape's 3 conditions"). Every shape: three candles in the direction, the first closing beyond the
  break threshold, the third a maru. The first two candles fix the shape (`BreakoutPatterns._continuous_shape`) and
  ONLY that shape's three conditions are counted — 3 of 3 = success on the third candle, 2 of 3 = it waits for a
  confirming candle, fewer = no pattern:

  | Shape | First candle | Second candle | Condition 1 | Condition 2 | Condition 3 |
  |---|---|---|---|---|---|
  | 2 | a pinbar | any type | the first candle is big (`is_big_normal_as0`) | the second candle closes within 1.5 pips (0.00015) of the first candle's extreme — its high going up, its low going down | the third candle is big (`is_big_normal_as2`) and closes beyond the first two candles' extreme (at it does not count) |
  | 1 | normal or maru | a pinbar | the first candle is big | (the pinbar second candle — true by the shape) | the same |
  | 3 | normal or maru | normal or maru | the first candle is big | the second candle is big (`is_big_normal_as1`) | the same |

  Every pair of the three candle types has a shape, so `continuous` can no longer fail on its second candle's TYPE
  (only on its direction). **Shape 3 takes a maru since S6** (PLAN_Y stage 2, 2026-12-26; the user, PLAN_Y §10.6e:
  "`c0.candle_type in ["normal", "maru"]`" and the same for the second candle — "Now there's a path for shape 3 to
  be successful without needing confirmation"). Until S6 a normal / maru first candle followed by a maru had NO
  shape (the pattern failed on its second candle), and only a NORMAL candle counted in shape 3's first and second
  condition (a maru first candle was in the shape and never counted). The big flags are ratio-only
  (`candles_v2.classify_big_flags`), so a maru can carry them. Five windows
  (`plans/plan_y_inputs/s6_shape3_maru.txt`): 91 of 84,958 pattern reads — 67 are a `continuous` where there was no
  pattern (54 on the third candle, 13 confirmed later); 24 are a `continuous` on the very candle a two-candle
  pattern from the same first candle was CONFIRMED on (23 `one_maru_continuous`, 1 `double_maru`): the tie goes to
  `continuous` (`PATTERN_ORDER`), so only the pattern's name changes.
  **Until S5** the three shapes' conditions were ALL scored on any three candles that passed the gate, and the first
  shape with 2 or 3 was taken, in the order 1, 2, 3 — whatever the candles' own shape. Two consequences, both gone:
  (a) a perfect shape 3 scored 2 on shape 1 first (a big first candle + the third candle) and a perfect shape 2 with a
  pinbar second candle likewise (the pinbar + the third candle), so they only WAITED for a confirming candle and were
  no pattern without one; (b) three candles with 1 of their own shape's 3 could wait on ANOTHER shape's conditions.
  Five windows (`plans/plan_y_inputs/s5_own_shape.txt`): 122 of 84,871 pattern reads — 54 succeed on their third
  candle, 1 to 3 candles before the confirmation they waited for; 55 that waited and were never confirmed are a
  pattern; 13 that were confirmed on another shape's conditions are none.
- **The direction rule** (PLAN_Y stage 2 S7, 2026-12-26; the user, PLAN_Y §10.6e: "Whenever we reference a candle
  direction required to equal a specific reference direction, to meet the condition, both the candle direction &
  volume direction must both equal the reference direction and each other"; §10.8.10: where one of the two is 0, "we
  take that direction" of the other). ONE test, `structure_patterns.in_direction(candle, d)`: a candle is in direction
  `d` when its **agreed direction** (GLOSSARY; `candles_v2.agreed_direction`) is `d`. The volume direction (`vol_dir`)
  = the close against the previous candle's close.

  | candle direction (close vs open) | volume direction (close vs previous close) | in direction d? |
  |---|---|---|
  | d | d | yes |
  | d | 0 (closes on the previous close) | yes — the candle's direction |
  | 0 (a doji) | d | yes — the volume direction |
  | d | −d (a **split candle**: its body points one way, its close moved the other) | no — in NO direction |
  | 0 | 0 | no |

  Every candle of the four patterns that must be in the direction is read through it — all three of `continuous`,
  both of `double_maru` and `one_maru_continuous`, the first of `one_maru_opposite` — and so is the confirming
  candle. **`one_maru_opposite`'s second candle is any candle NOT in the breakout direction** (`not in_direction`;
  the user, PLAN_Y §10.8.10 item 3: against it, a split candle either way, a doji closing against it, "0+0"). So
  for a maru first candle in the direction, every second candle passes the DIRECTION test of exactly one of
  `one_maru_continuous` (in the direction) and `one_maru_opposite` (not in it) — each pattern's other tests still
  apply (a strong opposing maru is in neither). Until S7 every test read the candle direction alone
  (`one_maru_opposite`'s second candle: its candle direction is not d). `vol_dir` is a REQUIRED column of a frame
  that has a `direction` column, and `direction` of a frame that has `vol_dir`: `BreakoutPatterns` raises on one
  without the other (no silent default — that would switch the rule off); a frame with neither column has no
  candle in any direction. The feature step writes `vol_dir` from the closes whether or not the frame has a
  `volume` column (since the S4–S7 landing review; until then a frame without one got 0 everywhere). A frame's
  FIRST candle has no previous close: `vol_dir` 0, so it is read on its candle direction alone (H1 / M15 row 0;
  a sub's slice keeps the frame's values — register §D.3). Five windows
  (`plans/plan_y_inputs/s7_direction_rule.txt`): 68 of 84,954 pattern reads — 36 patterns gone (a split candle in
  them, or their confirming candle), 16 new (15 through a doji that takes its volume direction, 1 `one_maru_opposite`
  with a split second candle), 9 `one_maru_opposite` → `one_maru_continuous` (the second candle a doji closing in
  the direction; 5 of them succeed 1 to 4 candles earlier — no confirming candle needed), 7 `one_maru_continuous`
  → `one_maru_opposite` (a split second candle; 3 of them 1 to 4 candles later — they wait for a confirming candle).
  The same rule elsewhere in the engine: the institutional pattern, wave candles + WVMI; every OTHER read of a candle
  direction is not audited (register §D.3 "The candle + volume direction rule outside the breakout patterns").
- **The confirming candle** (ONE test, `_confirming_idx`): the first candle after the pattern's last candle that is in
  the pattern's direction (the direction rule above), a normal or maru candle, with its close AT or beyond the
  pattern's confirmation threshold (the extreme of the pattern's own candles) — no later than `i + WATCH_REACH`.
- **The winner** (`detect_best_for_anchor(i, d, T)`): the pattern that succeeds on the EARLIEST candle; two on one
  candle → `PATTERN_ORDER` = `continuous`, `one_maru_opposite`, `one_maru_continuous`, `double_maru`. Every other
  pattern of the watch is closed there. So a two-candle pattern that succeeds on `i + 1` wins over a `continuous`
  that would succeed on `i + 2`. (Until S4 `continuous` was asked first and won: candle `i + 2` decided what candle
  `i + 1` already showed — 74 of 84,879 pattern reads on five windows, 1 of them reached an event;
  `plans/plan_y_inputs/s4_first_success.txt`.) The returned event is `SUCCESS` when it won on its own last candle,
  else `CONFIRMED` with `confirmation_idx`; callers read the candle through `_apply_idx` ("Pattern application
  timing" below).
- **Cut frames.** Because the winner is the first success, the answer on a frame cut at any candle `t` (or on
  `BreakoutPatterns(df, end_idx=t)`) is this answer when it wins by `t`, else none — never another pattern. The
  cross-limit breakout watch's two readings (the whole frame, a break counting once its confirmation ≤ `t`; the frame
  cut at `t`) are therefore ONE (CROSS_CYCLE_FIB_SPEC §3).
- **A structure's first breakout** (`structure/true_first_breakout.py`) calls the four pattern functions itself and
  ranks by: the earliest candle it takes effect, then the earliest first candle, then `PATTERN_ORDER` (until S4 its
  own order `continuous` > `double_maru` > `one_maru_continuous` > `one_maru_opposite`, read BEFORE the first
  candle). Its strict-new-extreme condition is tested per pattern: **a pattern that makes no new extreme is not a
  first breakout, so it wins nothing and closes no other pattern from the same first candle** (the user 2026-12-26,
  "leave it as it is"; PLAN_Y §10.8.10 item 8). So the routine can return a `continuous` from a first candle whose
  two-candle pattern was complete one candle earlier without a new extreme (2 of 86 first breakouts on five windows;
  the worked example `plans/plan_y_inputs/s4_first_breakout_case.txt`). This is the one place where "the first
  success wins" is not the pattern watch's result alone: a first breakout's threshold is FIXED (the BOS 0 inner), and
  price can already have traded beyond it through candles that are in no valid pattern.
- **Still to come** (PLAN_Y §10.8.6): outside a reversal watch, every candle watched side by side — today the
  market structure asks one first candle at a time, and the candles up to a winner's apply are never first
  candles (S9, S10). (The reversal side is built: "Reversal watch sets", S8, 2026-12-26.)
- **Shape 2's "within 1.5 pips" at EXACTLY 1.5 pips is decided by float noise** (`abs(close − extreme) <= 0.00015`:
  0.0001500000000000945 at some prices) — left as it is by the user, 2026-12-26 ("Yes we can leave as is for now on Shape 2. This could be something we optimize / test for in the future."; register §D.3; PLAN_Y §10.8.4 "The S4–S7 landing
  review").
- **A first breakout's new extreme may come from a candle the confirmation skipped** (the user, 2026-12-26: "yes that's the new extreme"):
  `pattern_extreme` spans the pattern's first candle … its confirming candle, so the wick of a candle in between —
  neither a pattern candle nor the confirming one — counts as the pattern's new extreme.

---

## Pattern application timing

MarketStructure uses the notion of “apply candle”:
- If pattern is SUCCESS: apply_idx = end_idx
- If pattern is CONFIRMED: apply_idx = confirmation_idx【fileciteturn2file5】

The engine advances so that after a successful evaluation:
- it continues from **apply_idx + 1**, which corresponds to “the next candle that has opened but not closed yet” in live time.

---

## Look-ahead windows without rewinds

Range evaluation uses a look-ahead window (min/max K): a candle `i` is marked a range-start candidate, a later candle
`c` decides range vs breakout (the label's `confirm_idx`), and the range confirmed at `c` is active from `i` — the
range label's look-ahead. MS does this in ONE forward pass: `_step_anchor` back-fills `[i, min(c, D))` offline
(`_replay_step_no_patterns(k, freeze_range=True)`) before starting the range, then continues at `i + 1` — those candles
are stepped AGAIN as anchors (pattern confirmation windows work the same way; a winner's back-fill is NOT re-stepped).
**Since PLAN_J J1 (2026-10-09; PLAN_I R9-1, F16) a range back-fill's effects are undone** (both sites — this one and
`_post_apply_range_check`'s `[apply, …)`): MS snapshots the state, the events, the embedded FibTracker and the
output rows before it (`_snapshot_state`) and restores them after it (`_restore_state`) unless a reversal ended the
structure inside it (terminal, kept — "Reversal inside a back-fill"). So a re-stepped candle reads the state AS OF
ITSELF — the CTS, a confirmation, the BOS barrier / a watch, and the range's bounds: the range starts with the CTS as
of `i` and each re-stepped candle widens it (user decision PLAN_J J1-Q1 (a)). Until J1 the re-steps read the state the
look-ahead had reached: a pullback re-stepped at `k` confirmed a CTS anchored at a candle after `k` (F16: NZD_USD M15
2025-03-24 — the pullback at 13:30 confirmed the 13:45 low; now the 13:00 CTS, 0.5723), a proximity confirmation /
a watch inside the window reached earlier candles, and the range's sd-side bound was seeded with the CTS the
look-ahead reached (H1 2025-12-03 20:00: the range top 0.57774 = the 21:00 high; now 0.57766 until 21:00). Reference
window: 4 CSVs (the range events: `RANGE_STARTED`'s meta CTS, + `RANGE_UPDATED`s, one sub range break at M15
2026-01-13 16:15; the H1 per-row CTS / range columns; event ROW ORDER — a raw `CTS_UPDATED` is now emitted by its own
candle's step, after the range's `RANGE_STARTED`) and the H1 range band; KL / POI / fib / WVMI unchanged (PLAN_J §2). It never rewinds: the original design's "seed snapshot → rewind to
the start → replay → resume at decision + 1" survived only as the reversal-watch expiry's rewind to `anchor + 1`,
unreachable since F3b and removed 2026-09-29 ("Expiry inside a step" above). A VOID breakout winner (PLAN_J J2, "A new
cycle must break the threshold at its apply") undoes its own frozen back-fill (`_snapshot_state` / `_restore_state`)
and the step continues at anchor + 1 — the candles are then stepped once, in order; nothing is re-read past them.

---

## Bounded runs (`end_idx`)

A run with `end_idx=B` has **truncation semantics** (Plan A, 2026-09-19): it
produces exactly the events and output rows an unbounded run on the frame
truncated to `[0, B]` would (look-ahead labels recomputed on the truncated
frame). `effective_end = min(n-1, B)` is the run's **data edge** — nothing
past it is read, and the run does at the edge exactly what it does at the real
data edge. Unbounded runs (`end_idx=None`, the main H1 path) are the identity
case (`effective_end = n-1`).

What clamps at `effective_end` (never at `len(df) - 1`):
- the pattern-apply / range back-fill horizon `D = min(i + range_max_k, effective_end)`;
- the range label: a candidate whose `is_range_confirm_idx` (the FIRST confirming
  close in `[i+2, i+5]`, computed full-frame) is past the edge is *not* a range
  candle yet;
- the pattern detector: `BreakoutPatterns(df, end_idx=effective_end)` — candles
  past the edge do not exist for it (a SUCCESS / CONFIRMED that would need them is
  `None` / unconfirmed, never a candidate to be dropped later — which matters
  because `detect_best_for_anchor` returns ONE pattern per anchor: since PLAN_Y stage 2 S4 the first to succeed,
  so a bounded run's answer = the unbounded one when it wins by the edge, else none — "Patterns in real time");
- the reversal watch set: read candle by candle with the candles up to the current one only (S8, 2026-12-26), so
  the edge needs no rule of its own — a watch whose pattern succeeds by the edge (the edge candle included)
  reverses there; one still open at the edge has NO outcome (no end event, no candidate, the BOS edge held),
  exactly the prefix of the longer run. `expires_idx` = the watch's first candle + `range_max_k`, not clamped at
  the edge. (Until S8: `min(anchor + range_max_k, effective_end)`, and a reversal applying past the edge was never
  scheduled — its close-break candle moved the BOS edge at once, another output than the longer run's.) Pin
  `tests/test_ms_bounded_equals_truncated.py::test_l4_a_watch_open_at_the_bound_has_no_outcome`;
- the zone resolvers (BOS inner at `BOS_CONFIRMED`, POI inners at
  `CTS_ESTABLISHED` / `CTS_UPDATED`) read a view of the frame truncated at the
  edge (`_resolver_df()`, built once per run). `attrs["imbalances"]` stays
  full-frame — a documented residual (instance existence / merged bounds at the
  edge). Its **existence** half is unobservable (Plan F): a full-frame-only gap
  (c3 past the edge) is inside a resolver window only when its c2 == the edge ==
  `st.cts.idx`, and the snapshot is read only at `i > st.cts.idx`
  ("Snapshot vs per-candle" above) — candles the run never processes; the
  embedded tracker cuts at each event's moment ≤ the edge anyway (PLAN_I S5). The **merged-bounds**
  half matters only where a prefix and its merged run differ in degeneracy (the
  c3 rule's caveat) — LANDMINES "Bounded MS Runs Must Not Read Past `end_idx`",
  Known residual.

**Shared 5-candle horizon:** `range_max_k` = the detector's max confirmation
offset (`idx+5`) = `RangeLabelConfig.max_lookahead` = the inside-bar scan
half-width. One number; do not decouple them.

**Guard:** `run()` asserts post-loop that `max(ev.idx) <= effective_end`
(every emit site stamps `i`, an anchor, an extreme inside a pattern span ≤
apply ≤ `D`, or the range label's `confirm_idx`). If it fires, a forward read
was missed — fix the read, never the assert. Property test over every bound:
`tests/test_ms_bounded_equals_truncated.py`.

**Not prefix-equivalence.** A bounded run at `B` is NOT the natural-end run
clipped at `B`: the last `range_max_k` candles before `B` can legitimately
differ (a pattern the natural run is back-filling past `B` vs. those candles
processed as anchors). That is the 5-candle pending-confirmation nature of the
machine. (Until PLAN_Y stage 2 S8 a reversal pending past `B` differed too; a
reversal watch is read candle by candle now — a watch open at `B` is simply
open, with no outcome, in the bounded run.)
Callers: `compute_bounded_structure` (subs — their frames are already sliced to
the bound), `unified_probe` Phase 2 (the first_confluence probe — the one
production path that runs MS on a frame longer than its bound).

## Early stop after N `CTS_ESTABLISHED` (`stop_after_cts_established`)

Opt-in (`MarketStructure(stop_after_cts_established=N)`, keyword-only, `N >= 1`,
default `None`; Plan B, 2026-09-20). The main loop also ends at the first
**quiescent** point — no reversal watch set open (a reversal may still land while one is; until S8, 2026-12-26,
also "no pending reversal") — after the N-th `CTS_ESTABLISHED` in `events` (counted from the
event list, the same source the probe classifies from; no `structure_id`
filter — one instance runs one structure. Both date from when an expiry
rewind rebuilt the event list and reset `structure_id`; no rewind exists since
2026-09-29). `early_stop_idx` records
the first anchor NOT processed because of the stop (`None` = no early stop:
the count was never reached, or the N-th CTS landed on the last in-bound step
— then the run simply ends at its bound; "stopped early" is read from
`early_stop_idx`, never from the count). The check runs after `_step_anchor`
returns, on the state as of the last stepped candle (since PLAN_J J1 a range back-fill's look-ahead is undone before
the check — the probe fixture `_make_watch_over_second_cts_data` now stops at 11, before candle 11's watch; 0 waits
of the gate in 3,300 random tails with the option, PLAN_J §9). Cost of "quiescent": a watch set open at the N-th CTS resolves within its
watches' windows (a watch succeeds → reversal, the loop ends; every watch fails; or a new cycle ends the set)
— a few extra candles, not asserted `<= 5` (a set can outlast one watch's window).

Semantics: the stopped run's events are an **ordered prefix** of the run without
the option (exact — until 2026-09-29 only when that run had no rewind after the stop point), and its
output rows before `early_stop_idx` are that run's rows. The last step's range
back-fill may have stamped events/rows up to `range_max_k` past
`early_stop_idx` (a range candidate at the apply candle is stamped at its label
`confirm_idx`, exactly as in the unbounded run — FC(0,0) on the reference
window stops at 1021 with `RANGE_STARTED@1022`); since PLAN_J J1 the back-fill's
own rows are undone, so rows from `early_stop_idx` on are never written. The `end_idx` bound and
its post-run assert apply unchanged — the stop is in addition to the bound.
Only consumer: `unified_probe._run_phase2` (the first_confluence probe,
`N = 2`: the double-CTS rule is an early stop, finalize = the 2nd CTS's
`confirmed_at`). Tests: `tests/test_ms_stop_after_cts.py`.

---

## DF outputs (selected)

MarketStructure writes:
- `market_state` (labels)
- per-row event markers: `cts_event`, `bos_event`
- level info: `cts_idx`, `cts_price`, `bos_idx`, `bos_price`
- `range_active`, `range_hi`, `range_lo`, `range_start_idx`, `range_break_frac`
- the reversal watch set: `reversal_watch_active`, `reversal_bos_th_frozen`, `watch_tracker`, `watch_tracker_idx` (NaN / −1 outside a set; since S8, 2026-12-26 — the `pending_reversal_pattern_anchor_idx` / `pending_reversal_apply_idx` columns are removed: a `_final.csv` save-format boundary). **These are per-RUN columns:** on the H1 `_final.csv` a reversal's watch rows are overwritten by the NEXT structure's run, which starts before the reversal candle (the reference window: sid 0's watch 897–902 reads empty there — rows 893–904 are sid 1's). Read a watch from its events (`REVERSAL_WATCH_START` / `_END`), never from these columns across structures
- `structure_id`, `struct_direction` per row【fileciteturn1file11】

---

## Invariants / guard checks

MarketStructure includes df-level invariant checks (low-noise):
- range_lo must not exceed range_hi while active
- CTS_CONFIRMED coherence with phase/stage
- BOS_CONFIRMED coherence
- reversal watch (invariant 4): an active row has a frozen barrier, and `bos_threshold` does not change between two
  consecutive rows of the SAME watch — same `reversal_bos_th_frozen` (2026-09-29). Back-to-back watches were two
  watches: an expiry rewound to anchor + 1 and that candle could open a new watch on the moved barrier, strictly
  beyond the old frozen one; comparing every consecutive active pair made that a false positive that ended the run
  (every measured false positive was of this kind; pins `tests/test_ms_invariant_watch_identity.py`). The shape is
  gone with the expiry (F3b, 2026-09-29). The
  guarded case — a BOS moving inside one watch — was reachable on real rows through a cycle established while a
  watch is open (GOTCHAS "A Cycle Cannot Be Established Inside an Open Reversal Watch") until that cycle started to
  END the watch ("A new cycle ends an open watch", 2026-09-29): the only `bos_threshold` write that can run during a
  watch is that `BOS_CONFIRMED`, so the check is now a pure tripwire (pinned on constructed rows). Since S8
  (2026-12-26) a set's lock release moves `bos_threshold` and `reversal_bos_th_frozen` together (to the next lock),
  so rows with the same frozen value still share one threshold.

Reversal is terminal (cannot leave reversal once entered) — asserted at the source (2026-09-28): `_set_state`
raises on any transition out of REVERSAL (a tripwire: "Reversal inside a back-fill" above stops every path that
reached one). (Until 2026-09-29 a `_rewind_to` rebuild asserted it never reached one and `run()` asserted a rewind
was never requested in REVERSAL — both removed with the rewind, F3b.) No watch is open after its last candle
— asserted per watch in `_replay_step_no_patterns` (since S8: a watch's patterns have succeeded or failed by its
first candle + `range_max_k`; 2026-09-29 → S8 the one watch's pending applied by its expiry). (The former df-level check ran after `run()`'s forward stamp of `market_state` and could never fire
— deleted.)【fileciteturn1file11】

---

## Compute_structure variants (orchestration layer)

`MarketStructure` is the underlying state-machine engine. Two orchestration
functions wrap it (`structure/structure_engine.py`):

| Function | Start source | Multi-structure continuation | Use case |
|---|---|---|---|
| `compute_structure` | Scenario 1 (auto-identify via `identify_start_scenario_1`) | ✓ (each reversal's start via `unified_probe` + scan-from-start) | H1 main pipeline (orchestrator) |
| `compute_bounded_structure` | Caller-provided (a validated `unified_probe` start) | — (ONE structure; stops at its first reversal and reports `reversal_idx`) | Every sub build (the pool's geometry) + the per-sid scan-from-start runs |

**Per-reversal continuation (Step 4, 2026-06-20).** `compute_structure` (H1 main)
selects every post-reversal start via the **`unified_probe` + scan-from-start**
path — the SAME primitive the subordinate reversals use: reference = the prior
sid's most recent `{CONF/UPD/EST}` CTS; the probe runs in the flipped direction
over `[prior CTS anchor, reversal apply idx]` and hands back a DECISION (start +
BOS_0 inner), NOT events; the reversed structure's cycle-0 CTS_0 is then
established by a fresh **unbounded** scan-from-start MS run gated on that BOS_0
inner (`enforce_cts0_new_extreme` + `bos0_inner`).

**Deleted 2026-09-30 (user decision; no production caller, tests only):** the
legacy orchestrators `compute_structure_from_start` (caller-provided start +
Scenario 2 → Exception 1 → Exception 2 per reversal) and
`compute_structure_scenario_3` (the Scenario 3 BOS_0 probe, Phase 1, + an optional
multi-structure continuation, Phase 2), with `identify_start_scenario_2_after_reversal`
(Scenario 2 + its Exception 1) and their private helpers
(`_find_closest_candle_to_outer`, `_get_bos0_zone_bounds`, `_probe_reset_pips`,
`Scenario3Result`) and `tests/test_scenario3.py`. The Exception 2 probe and the
Scenario 3 BOS_0 probe went with them; `unified_probe` had replaced both (PART4
§4.4, memory `project_unified_identify_start_probe.md`). Git history keeps their
text (e.g. this section before the deletion commit).

---

## Probes

One probe primitive: `structure/unified_probe.py` (`unified_probe`) — for every
trigger type and the main reversals. Its contract is in the module docstring and
PART4 §4.4: a deterministic pass (the shared `find_true_first_breakout` routine +
the two-condition retrace reset, no MS) for every caller, plus an MS-based
iterative pass (Phase 2) for `first_confluence` only.

### Common probe patterns

- **Always on `df.copy()`** — no mutation of outer state until the result is accepted
- **Max iterations cap** (10) — prevents infinite loops; all iterations resetting → `max_iterations` (pending)
- **Retrace window opens at CTS_0's established MOMENT + 1** (Phase 1 `tfb.est_idx + 1`; Phase 2 `cts0_established_idx + 1` since Plan E E3c) — after the candle that set the level, so the CTS anchor candle (the breakout span's **pattern extreme**, at or before that moment) is never read: its far wick belongs to the breakout leg away from the zone, not a return to it (GOTCHAS "Exception Check Must Exclude CTS_ESTABLISHED Candle" — learned on the deleted Scenario 3 probe)
- **`probe_end_idx` is the supreme upper bound** for both the breakout search and the retrace window (LANDMINES "Probe `end_idx` Is the Supreme Bound")
- **Reset tolerance scales with timeframe** — `zones/zone_proximity.py::DEFAULT_PROBE_RESET_PIPS` (H1=4, M15=3, M5=2 on 2026-09-30; typed `float`) + the wick cap `DEFAULT_PROBE_RESET_WICK` (H1=16, M15=12, M5=8). Invariant: `DEFAULT_PROBE_RESET_PIPS[tf] < DEFAULT_PROXIMITY_PIPS[tf]` per TF (asserted at module load).

