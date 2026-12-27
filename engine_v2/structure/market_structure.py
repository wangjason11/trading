from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import pandas as pd

from engine_v2.common.types import PatternEvent, PatternStatus, StructureLevel, COL_TIME, COL_O, COL_C
from engine_v2.patterns.structure_patterns import (BreakoutPatterns, pattern_extreme, PATTERN_ORDER, SUCCESS, FAIL,
                                                   WATCH_REACH)
from engine_v2.structure import event_fields as ef
from engine_v2.structure.event_fields import CTS_UPDATED_RAW_VIA


# ---------------------------------------------------------------------
# Path 2b: MarketStructure output-column schema for batched writes.
#
# `_write_df_row` writes 27 columns per candle. Instead of ~27 `df.at`
# scalar writes per candle (slow on a wide frame), we write into
# preallocated numpy arrays per column and bulk-assign them to the df once
# at end of `run()`. Each group's dtype + default reproduces the EXACT final
# dtype/value the old per-row `df.at` writes produced — VERIFIED against the
# saved baseline CSV (2026-06-20):
#   - int64 idx/id columns default -1 (incl. structure_id);
#   - int64 counter/flag columns default 0 (range_active, cts_cycle_id,
#     reversal_watch_active, struct_direction);
#   - range_hi/range_lo are created int -1 by `_ensure_output_cols` but upcast
#     to float64 on the first nan write, so their UNPROCESSED-row value is
#     -1.0 (NOT nan) — load-bearing for `range_break_frac` at the first
#     processed candle;
#   - threshold/price columns default nan;
#   - state/event string columns are object "" (written as empty CSV fields).
# Nothing reads these df output columns mid-run (pattern detection + the
# zone resolvers read only input columns), so deferring the write to
# end-of-run is safe.
_OUT_INT_NEG1 = (
    "range_start_idx", "range_confirm_idx", "cts_idx", "bos_idx",
    "watch_tracker_idx",
    "last_breakout_pat_apply_idx", "structure_id",
)
_OUT_INT_ZERO = (
    "range_active", "cts_cycle_id", "reversal_watch_active", "struct_direction",
)
_OUT_FLOAT_NEG1 = ("range_hi", "range_lo")
_OUT_FLOAT_NAN = (
    "breakout_th", "pullback_th", "range_break_frac", "cts_price",
    "bos_price", "cts_threshold", "bos_threshold", "reversal_bos_th_frozen", "watch_tracker",
)
_OUT_OBJ_EMPTY = (
    "market_state", "cts_event", "bos_event", "cycle_stage", "cts_phase_debug",
)


# Resolver protocol for the dual CTS proximity check (Part 4 §13.5.b).
# MarketStructure does not import from zones/ — instead it consumes these
# callables, wired by the orchestrator (`structure/structure_engine.py`)
# from the relocated derivation primitives in `zones/kl_zones_v1.py` /
# `zones/poi_zones.py`.
BosInnerResolver = Callable[[pd.DataFrame, int, int], Optional[float]]
# (df, bos_idx, struct_direction) -> inner_price | None

# PLAN_I S5 (D5, Q7): MS's in-flight POI read is the SAME fib decision as the drawn fib — an EMBEDDED
# `zones.fib_tracker.FibTracker` (duck-typed here: MS imports nothing from zones/), built and injected by
# `structure/structure_engine._make_market_structure` with the structure's cross-fib limit. MS feeds it each CTS
# event as it is emitted (`_feed_fib_tracker`: CTS_ESTABLISHED after its cycle's BOS_CONFIRMED, every CTS_UPDATED,
# CTS_CONFIRMED, CTS_THRESHOLD_UPDATED), reads `representative_fib(sid, cycle)` at every POI refresh and hands it to
# the injected `poi_inner_for_fib` (`zones.poi_zones`: the IC pick's inner — a pattern's IC or, since PLAN_L L2, a
# ranked one — or None), and calls
# `check_processing_order()` at the end of every run (the order tripwire, PLAN_I §9.2 F16 / F17 (i)).
# `poi_inner_for_fib(df, fib, fill_threshold, *, tracker, evaluated_at)` — PLAN_K A4 / A14: the IC reference is built
# by `tracker.ic_reference(...)` INSIDE the read's re-raising scope, at `evaluated_at` — the candle the read is asked
# AS OF: the fed event's moment, or (PLAN_Y stage 2 S3b) the first candle after the CTS anchor that reads a snapshot
# asked on or before the anchor; the selection runs on the candles up to it and the gaps formed by it.
PoiInnerForFib = Callable[..., Optional[float]]
# (df, representative fib or None, fill_threshold, *, tracker, evaluated_at) -> the pick's inner | None


class EmbeddedFibTrackerError(RuntimeError):
    """An error inside MarketStructure's embedded FibTracker (PLAN_I S5 / D5), re-raised as a RuntimeError so the
    sub geometry's narrow `except (ValueError, IndexError)` (`entity_df_mutation._build_geometry`) cannot drop the
    sub (as `poi_zones.ICSelectionError` does for the IP read). The tracker's own RuntimeErrors
    (`FibEventOrderError`, `CrossFibLimitError`) pass through unchanged."""


# Default fallback proximity threshold for direct/test callers that don't
# pass `proximity_pips`. Real callers go through `structure/structure_engine.py`
# wrappers which look up the TF-keyed value from `DEFAULT_PROXIMITY_PIPS`.
# Must equal `zones/zone_proximity.py::DEFAULT_PROXIMITY_PIPS["H1"]` (a direct
# import would create a cycle — zone_proximity imports StructureEvent from this
# module), so a test guards it: `tests/test_ms_fallback_proximity_defaults.py`
# (PLAN_R step 0b; it was 9 — stale since the H1 default became 8 in `804d19d`).
_FALLBACK_PROXIMITY_PIPS = 8  # == DEFAULT_PROXIMITY_PIPS["H1"] (guarded)

# Default fallback narrow-cycle gap threshold for the dual CTS proximity
# confirmation gate (Rule 1). Below this, sd-proximity cannot confirm CTS.
# Same import-cycle reason as above — must equal
# `zones/zone_proximity.py::DEFAULT_MIN_GAP_FOR_REPEATED_PROXIMITY_PIPS["H1"]`
# (guarded by the same test).
_FALLBACK_MIN_GAP_PIPS = 50  # == DEFAULT_MIN_GAP_FOR_REPEATED_PROXIMITY_PIPS["H1"] (guarded)


def _check_sd_proximity_at_candle(
    df: pd.DataFrame,
    candle_idx: int,
    struct_direction: int,
    bos_inner: float,
    threshold: float,
    poi_inners: Optional[List[float]] = None,
) -> Optional[Tuple[float, str]]:
    """Check if a candle wick comes within `threshold` of the closest
    sd-direction inner bound (BOS or POI). Returns (trigger_inner, zone_kind)
    on hit; None otherwise.

    Pure function — no zone-derivation deps. Moved into structure/ from the
    deleted `proximity_helpers.py` in Part 4 §13.5.b.
    """
    if candle_idx not in df.index:
        return None

    inners: List[Tuple[float, str]] = [(float(bos_inner), "BOS")]
    if poi_inners:
        for v in poi_inners:
            inners.append((float(v), "POI"))

    if struct_direction == 1:
        chosen_inner, zone_kind = max(inners, key=lambda t: t[0])
        candle_low = float(df.loc[candle_idx, "l"])
        if candle_low <= chosen_inner + threshold:
            return (chosen_inner, zone_kind)
    else:
        chosen_inner, zone_kind = min(inners, key=lambda t: t[0])
        candle_high = float(df.loc[candle_idx, "h"])
        if candle_high >= chosen_inner - threshold:
            return (chosen_inner, zone_kind)

    return None


# ---------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------

class MarketState(str, Enum):
    NONE = "none"  # only at very beginning before first breakout/CTS
    BREAKOUT = "breakout"
    RANGE = "range"
    PULLBACK = "pullback"
    PULLBACK_RANGE = "pullback_range"
    REVERSAL = "reversal"


@dataclass(frozen=True)
class Point:
    idx: int
    price: float


@dataclass
class StructureEvent:
    idx: int
    category: Literal["STRUCTURE", "RANGE", "STATE"]
    type: str
    price: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MarketStructureState:
    # Structure unit id (increments on reversal)
    struct_direction: int # structure direction or starting_direction
    structure_id: int = 0
    state: MarketState = MarketState.NONE
    prev_state: MarketState = MarketState.NONE

    # CTS lifecycle
    cts: Optional[Point] = None
    cts_phase: Literal["NONE", "EST_OR_UPD", "CONFIRMED", "FALSE_BREAK"] = "NONE"
    confirmed_cts_anchor_idx: Optional[int] = None  # prevent duplicate CTS_CONFIRMED emits for same CTS
    cts_event: str = ""  # one-candle event marker written by _write_df_row

    # NEW (Part 2): CTS cycles + thresholds
    cts_cycle_id: int = -1  # increments to 0 on first CTS cycle (0-indexed)
    cts_threshold: Optional[float] = None  # mirrors active range bound after CTS confirmation (debug)

    # BOS lifecycle
    bos: Optional[Point] = None  # the BOS anchor (Point(bos_anchor_idx, price)), set by _emit_bos_confirmed
    bos_threshold: Optional[float] = None  # used for reversal checks when implemented
    bos_event: str = ""  # one-candle event marker written by _write_df_row

    # Range (active)
    range_active: bool = False
    range_hi: Optional[float] = None
    range_lo: Optional[float] = None
    range_start_idx: Optional[int] = None
    range_confirm_idx: Optional[int] = None

    # Breakout bookkeeping
    last_breakout_pat_apply_idx: Optional[int] = None  # j
    last_pullback_pat_apply_idx: Optional[int] = None

    # Zone-proximity-based CTS confirmation (per-cycle state)
    # confirmation_method indicates HOW the current cycle's CTS got confirmed.
    # "pullback" = via pullback pattern (existing behavior).
    # "sd_zone_proximity" = via first sd zone proximity trigger.
    # None = not yet confirmed.
    cts_confirmed_method: Optional[Literal["pullback", "sd_zone_proximity"]] = None
    # Whether a valid pullback pattern fired for the current cycle.
    pullback_fired_for_cycle: bool = False
    # Idx where CTS was confirmed (proximity or pullback, whichever first).
    # Used to bound BOS_n+1 max-retracement search.
    cts_confirmed_idx: Optional[int] = None
    # BOS inner price (computed once when BOS_CONFIRMED fires for the new cycle)
    # — used by the per-candle proximity check.
    bos_inner_for_cycle: Optional[float] = None
    # POI inner snapshot for the current cycle — refreshed at CTS_ESTABLISHED
    # and each CTS_UPDATED. Stays empty until first refresh.
    poi_inners_for_cycle: List[float] = field(default_factory=list)
    # The candle the snapshot was asked AS OF (PLAN_Y stage 2 S3b; None = never asked this structure). A snapshot
    # asked on or before the CTS anchor is asked again on the first candle after it that uses it
    # (`_maybe_confirm_cts_via_proximity`). Part of the state, so a frozen look-ahead's undo restores it.
    poi_inners_evaluated_at: Optional[int] = None

    # -------------------------------------------------
    # The BOS barrier and the reversal WATCH SET (PLAN_Y stage 2 S8; PLAN_Y §10.6c, MARKET_STRUCTURE_SPEC
    # "Reversal watch sets")
    #
    # A candle CLOSE beyond bos_threshold opens a watch, which LOCKS the edge at its value before that candle.
    # While a set is open the tracker follows the edge "as if no lock were in place" (the furthest wick since
    # the set's first candle); a later candle closing beyond the tracker opens its own watch, locked on the
    # tracker. The knowable edge = the earliest open watch's lock: bos_threshold and reversal_bos_th_frozen
    # hold it. A watch is read candle by candle (`BreakoutPatterns.status_at`): a success reverses the
    # structure on that candle; a watch whose patterns have all failed drops its lock; the last one gone, the
    # edge moves to the tracker. A new cycle ends the set. Nothing is scheduled ahead (until S8 a close-break
    # looked ahead for the pattern that would complete: `pending_reversal_*`).
    # -------------------------------------------------
    reversal_watch_active: bool = False                  # a set is open
    reversal_watch_start_idx: Optional[int] = None       # the earliest OPEN watch's first candle
    reversal_bos_th_frozen: Optional[float] = None       # the knowable edge = that watch's lock
    watch_set: List[Tuple[int, float]] = field(default_factory=list)   # open watches (first candle, lock), by start
    watch_set_start_idx: Optional[int] = None            # the set's first candle
    watch_tracker: Optional[float] = None
    watch_tracker_idx: Optional[int] = None              # the candle whose wick the tracker is

    # The winning BREAKOUT's detection threshold (`_step_anchor`'s `breakout_th`, None when no range was
    # active), carried from the winner's selection to its apply and cleared there — the comparand of the
    # `cts_frozen` WARNING (PLAN_I §9.3 D3). None for a pullback winner.
    winner_break_th: Optional[float] = None

    # -------------------------------------------------
    # The TREND-SIDE watch set (PLAN_Y stage 2 S9; only with `MarketStructure.trend_watch_sets`): the mirror of the
    # reversal watch set on the active range's breakout bound (range_hi of a BUY structure, range_lo of a SELL one).
    # A candle CLOSE beyond the bound, with a breakout pattern still possible from it, opens a watch that LOCKS the
    # bound; the tracker follows the wicks; a later candle closing beyond the tracker opens its own watch; the first
    # success IS the breakout, applied on that candle; a failed watch drops its lock (the bound moves to the next
    # open lock, or to the tracker when the set has failed). Part of the state, so a frozen look-ahead's undo
    # restores it.
    # -------------------------------------------------
    trend_watch_set: List[Tuple[int, float]] = field(default_factory=list)   # open watches (first candle, lock)
    trend_watch_set_start_idx: Optional[int] = None      # the set's first candle
    trend_watch_tracker: Optional[float] = None
    trend_watch_tracker_idx: Optional[int] = None        # the candle whose wick the tracker is
    trend_breakout_applied_idx: Optional[int] = None     # the last candle a watch's breakout was applied on


# ---------------------------------------------------------------------
# PLAN_Y stage 2 S9: the TREND-SIDE watch sets (the mirror of the reversal watch sets, on the active range's breakout
# bound). ON BY DEFAULT since 2026-12-26 (the user's yes after seeing the build: "Yes: make it the default"). The
# switch stays as the way back to the engine before S9 for a comparison run: the environment variable
# `ENGINE_V2_TREND_WATCH_SETS=0` turns it off for a whole process tree (the hourly check's cut runs are
# sub-processes); a `MarketStructure(trend_watch_sets=...)` argument overrides it for one run.
# MARKET_STRUCTURE_SPEC "Trend-side watch sets".
# ---------------------------------------------------------------------
TREND_WATCH_SETS = os.environ.get("ENGINE_V2_TREND_WATCH_SETS", "1") == "1"


# ---------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------

class MarketStructure:
    """
    Week 5: State-driven market structure labeling.

    Key properties:
      - Sequential (event-driven). No skipping.
      - Pattern evaluation uses BreakoutPatterns.detect_best_for_anchor(...) with dynamic break_threshold: the
        first pattern to succeed in real time (MARKET_STRUCTURE_SPEC "Patterns in real time").
      - Range candidate anchored at current candle i
      - Activates a range starting at candidate candle j (bounds = high[j], low[j]). Expansion occurs later via incremental updates; replay handles threshold-correct pattern evaluation between j and the decision point.
      - A candle cannot become a range starter if it is a pattern apply candle (end_idx or confirmation_idx).
      - A candle also cannot become a range starter if it participated in the original pattern window excluding the last candle (e.g., continuous: start+middle; 2-candle patterns: first candle).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        struct_direction: int,
        *,
        eps: float = 0.0001,
        range_min_k: int = 2,
        range_max_k: int = 5,
        debug_invariants: bool = True,
        start_idx: int = 0,
        structure_id: int = 0,
        end_idx: int | None = None,
        timeframe: str = "H1",
        proximity_pips: Optional[int] = None,
        min_gap_pips: Optional[int] = None,
        pip_size: float = 0.0001,
        bos_inner_resolver: Optional[BosInnerResolver] = None,
        enforce_cts0_new_extreme: bool = False,
        bos0_inner: Optional[float] = None,
        stop_after_cts_established: Optional[int] = None,
        fib_tracker: Optional[Any] = None,
        poi_inner_for_fib: Optional[PoiInnerForFib] = None,
        cycle0_proximity_blocked: bool = True,
        trend_watch_sets: Optional[bool] = None,
    ):
        if struct_direction not in (1, -1):
            raise ValueError(f"[market_structure] struct_direction must be 1 or -1, got {struct_direction}")
        self.df = df.copy()
        # ---- Perf (Path 2a): positional numpy price views for the per-candle
        # hot loop. MS used to read o/h/l/c thousands of times via
        # `float(df.iloc[i][<col>])`, each of which builds a full-row Series
        # just to pull one scalar. These float arrays replace that with O(1)
        # indexed access. Prices are immutable for the whole run, so the views
        # never go stale.
        #
        # INVARIANT: MS reads candles positionally (`.iloc[i]`) AND by label
        # (`.loc[candle_idx]`) with candle_idx sourced from the positional loop
        # var, so the existing code already requires a 0..n-1 RangeIndex. Assert
        # it so positional array access is provably equivalent (and so a future
        # caller passing a non-reset index fails loudly instead of silently
        # corrupting).
        if not self.df.index.equals(pd.RangeIndex(len(self.df))):
            raise ValueError(
                "[market_structure] requires a 0..n-1 RangeIndex df (got "
                f"{self.df.index!r}); MS mixes positional .iloc[i] and label "
                ".loc[candle_idx] access."
            )
        self._o = self.df["o"].to_numpy(dtype=float)
        self._h = self.df["h"].to_numpy(dtype=float)
        self._l = self.df["l"].to_numpy(dtype=float)
        self._c = self.df["c"].to_numpy(dtype=float)
        self.struct_direction = struct_direction
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx) if end_idx is not None else None  # optional stopping point (inclusive)
        # The run's DATA EDGE (inclusive). A bounded run reads nothing past it:
        # it is identical to an unbounded run on the frame truncated at
        # `end_idx` (Plan A; MARKET_STRUCTURE_SPEC "Bounded runs"). Every
        # internal horizon — pattern applies / range back-fill (`D`), the
        # range label's confirming close, the detector's visible length and
        # the resolvers' frame — clamps here, never to `len(self.df) - 1`.
        # Unbounded runs: `n - 1` (identity). (A reversal watch's `expires_idx`
        # is NOT clamped: it is a property of the watch, never a read — S8.)
        n = len(self.df)
        self._effective_end = n - 1 if self.end_idx is None else min(n - 1, int(self.end_idx))
        # Lazily-built truncated view handed to the zone resolvers (L5);
        # see `_resolver_df`.
        self._resolver_view: Optional[pd.DataFrame] = None
        self.eps = float(eps)
        self.debug_invariants = bool(debug_invariants)
        # Opt-in 'true first breakout' rule (see PART4_REFACTOR_SPEC §4.4
        # / project_unified_identify_start_probe memory). When True, MS
        # rejects a breakout pattern that would establish cycle 0 unless
        # its anchor's extreme is the running max/min over
        # [start_idx, cts_idx - 1]. Default False preserves existing
        # behavior — only Phase 2 of the unified probe passes True.
        #
        # REPURPOSED 2026-06-07 (scan-from-start, see
        # project_true_first_breakout_cycle0.md): when True this is the
        # "pre-CTS_0 scan mode" switch. While cycle 0 is unestablished MS
        # delegates the entire breakout search to the shared
        # `find_true_first_breakout` routine (mechanism B against the
        # handed `bos0_inner` + strict full-pattern extreme + cycle-0
        # tie-break), establishes CTS_0 at the located winner via the
        # normal cycle-0 path, then resumes. The probe and MS therefore
        # agree on CTS_0 by construction (same routine, same data, same
        # `bos0_inner`).
        self.enforce_cts0_new_extreme = bool(enforce_cts0_new_extreme)
        # The cycle-0 breakout gate threshold (= the BOS_0 inner the probe
        # finalized). REQUIRED in scan mode — condition 1 (anchor close
        # past the BOS_0 inner) is meaningless without it.
        self.bos0_inner = float(bos0_inner) if bos0_inner is not None else None
        if self.enforce_cts0_new_extreme and self.bos0_inner is None:
            raise ValueError(
                "[market_structure] enforce_cts0_new_extreme (pre-CTS_0 scan "
                "mode) requires bos0_inner (the cycle-0 breakout gate threshold)."
            )
        # Opt-in early stop (Plan B): end the run at the first QUIESCENT point
        # (no reversal watch open)
        # after the N-th CTS_ESTABLISHED. `early_stop_idx` records the first
        # anchor NOT processed because of it (None = no early stop happened).
        # In addition to `end_idx`, never instead of it. Used only by the
        # first_confluence probe's Phase 2 (`unified_probe._run_phase2`).
        self.stop_after_cts_established = (
            int(stop_after_cts_established) if stop_after_cts_established is not None else None
        )
        if self.stop_after_cts_established is not None and self.stop_after_cts_established < 1:
            raise ValueError(
                "[market_structure] stop_after_cts_established must be >= 1 "
                f"(got {stop_after_cts_established}); 0 would stop after the first step."
            )
        self.early_stop_idx: Optional[int] = None
        # Lazily-computed cycle-0 true-first-breakout decision (scan mode).
        self._cts0_tfb = None
        self._cts0_tfb_computed = False

        self.state = MarketStructureState(struct_direction=struct_direction, structure_id=0)
        self.state.struct_direction = int(struct_direction)
        self.state.structure_id = int(structure_id)
        self.events: List[StructureEvent] = []

        # Pattern detector (uses df feature columns), bounded at the data edge
        # so a pattern that would need candles past `end_idx` does not exist.
        self._bp = BreakoutPatterns(self.df, end_idx=self._effective_end)

        self.range_min_k = int(range_min_k)
        self.range_max_k = int(range_max_k)
        # ONE number (MARKET_STRUCTURE_SPEC "do not decouple them"): a reversal watch's last candle, first +
        # `range_max_k` (`expires_idx`, the per-watch assert), is where the pattern evaluator fails a pattern that
        # is still waiting, first + `WATCH_REACH`. Another `range_max_k` would write a wrong `expires_idx`.
        assert self.range_max_k == WATCH_REACH, (
            f"[market_structure] range_max_k={self.range_max_k} != the pattern evaluator's reach {WATCH_REACH}: "
            f"change both (patterns/structure_patterns.WATCH_REACH) or neither")

        # Zone-proximity-based CTS confirmation config. The TF→pips lookup
        # lives in `structure/structure_engine.py` (the orchestrator); when
        # a direct/test caller doesn't pass proximity_pips, we fall back to
        # the H1 default to keep the code path safe.
        self.timeframe = str(timeframe)
        self.proximity_pips = int(proximity_pips) if proximity_pips is not None else _FALLBACK_PROXIMITY_PIPS
        self.min_gap_pips = int(min_gap_pips) if min_gap_pips is not None else _FALLBACK_MIN_GAP_PIPS
        self.pip_size = float(pip_size)
        self._proximity_threshold = self.proximity_pips * self.pip_size
        self._min_gap_threshold = self.min_gap_pips * self.pip_size

        # Dual CTS resolver protocol (Part 4 §13.5.b). When unset, the
        # proximity check returns None — the dual CTS path is effectively
        # disabled. All real callers wire resolvers via structure_engine.py.
        self._bos_inner_resolver = bos_inner_resolver

        # The embedded FibTracker + the IP read (PLAN_I S5 / D5): both or neither. None (direct construction, the
        # unit tests) = the proximity check reads the BOS inner only.
        assert (fib_tracker is None) == (poi_inner_for_fib is None), (
            "[market_structure] fib_tracker and poi_inner_for_fib come together (PLAN_I D5)")
        self._fib_tracker = fib_tracker
        self._poi_inner_for_fib = poi_inner_for_fib
        # The cycle-0 carve-out (PLAN_T T2): True = sd-proximity cannot confirm a cycle-0 CTS (the main sid 0 and
        # the sub its cycle-0 first_confluence creates); False = cycle 0 is guarded by the narrow-gap gate alone,
        # like every cycle k > 0. Production builds pass it (`_make_market_structure`, REQUIRED); the default =
        # the pre-PLAN_T rule, for direct construction.
        self.cycle0_proximity_blocked = bool(cycle0_proximity_blocked)
        # PLAN_Y stage 2 S9 (None = the module switch, read when the run is built)
        self.trend_watch_sets = TREND_WATCH_SETS if trend_watch_sets is None else bool(trend_watch_sets)

        self._ensure_output_cols()

    # ----------------------------
    # Public API
    # ----------------------------

    def run(self) -> Tuple[pd.DataFrame, List[StructureEvent], List[StructureLevel]]:
        """
        Sequentially labels market_state, CTS/BOS/range fields, and emits StructureEvents.
        No skipping. Uses pending confirmation for patterns + an internal range evaluation window
        (min/max lookahead) back-filled offline; never rewinds (the reversal-watch expiry rewind
        was removed 2026-09-29 — unreachable since F3b, MARKET_STRUCTURE_SPEC "A reversal
        confirming on E applies").

        If `end_idx` is set the run has TRUNCATION semantics: it produces exactly the
        events and output rows an unbounded run on the frame truncated to `[0, end_idx]`
        would (nothing past `end_idx` is read; `end_idx` is the run's data edge). This is
        NOT prefix-equivalence with the natural-end run — the last `range_max_k` candles
        before the bound may legitimately differ (pending confirmations, a pattern applying
        past the bound). See Plan A §2.

        With `stop_after_cts_established=N` the loop also ends at the first quiescent
        point (no reversal watch open) after the N-th `CTS_ESTABLISHED`;
        `early_stop_idx` records it. Used by the first_confluence probe (Plan B).
        """
        n = len(self.df)
        # i = 0
        i = int(self.start_idx)
        if i < 0:
            i = 0
        if i >= n:
            return self.df, self.events, self._events_to_structure_levels()

        # Effective end index (inclusive) = the run's data edge (set in __init__).
        effective_end = self._effective_end

        # Path 2b: preallocate output arrays. Placed after the start_idx>=n
        # early returns so degenerate runs skip it.
        self._init_output_arrays(n)

        while i <= effective_end:
            if self.state.state == MarketState.REVERSAL:
                break

            next_i = self._step_anchor(i)
            self._dbg(f"[POST_STEP] i={i} next_i={next_i}")

            i = next_i
            # Plan B: opt-in early stop. Checked only while in-bound candles
            # remain — if `next_i` is already past the edge nothing is
            # pre-empted and the run simply ends at its bound (no early stop).
            if i <= effective_end and self._should_stop_after_cts():
                self.early_stop_idx = int(i)
                self._dbg(f"[EARLY_STOP] i={i} cts_established>={self.stop_after_cts_established}")
                break

        # Plan A invariant: a bounded run reads nothing past its data edge, so
        # it can stamp nothing past it either (every emit site stamps `i`, an
        # anchor, an extreme inside a pattern span <= apply <= D, or the range
        # label's confirm_idx — all clamped at `_effective_end`). Unconditional
        # (O(events)); if it fires a forward read was missed — do not weaken it.
        if self.events:
            _max_idx = max(int(ev.idx) for ev in self.events)
            assert _max_idx <= self._effective_end, (
                f"[market_structure] event past effective_end: max idx {_max_idx} > {self._effective_end}")

        # Path 2b: flush the batched per-candle output arrays to df columns
        # before the terminal reversal stamping + invariant checks below
        # (both read the df output columns).
        self._flush_output_arrays()

        levels = self._events_to_structure_levels()

        # --- Terminal reversal stamping ---
        # If a reversal was reached and we exited early, later rows were never updated.
        # Stamp market_state forward so invariants and charts are consistent.
        if "market_state" in self.df.columns:
            rev_mask = self.df["market_state"].astype(str) == "reversal"
            if rev_mask.any():
                first_rev_idx = int(rev_mask.idxmax())
                self.df.loc[first_rev_idx:, "market_state"] = "reversal"

        if self.debug_invariants:
            self._check_invariants_df()

        # The order tripwire (PLAN_I §9.3 D5, R9-1), last — `self.events` / `self.df` are complete when it raises:
        # the embedded tracker saw MS's EMISSION order, the drawn fib is decided in `processing_order_key` order,
        # and they must be the same sequence (0 on the reference window; the F16 / F17 (i) shapes raised
        # `FibEventOrderError` until PLAN_J J1 / J2 removed them — 0 in its 72,000-trial corpus; a guard now).
        if self._fib_tracker is not None:
            self._fib_tracker.check_processing_order()

        return self.df, self.events, levels

    
    def _should_stop_after_cts(self) -> bool:
        """Plan B: True iff the opt-in stop is set, the state is QUIESCENT (no reversal
        watch open — a reversal may still land otherwise) and at
        least `stop_after_cts_established` CTS_ESTABLISHED events exist.

        Counts the events (the same source of truth the probe's
        `_collect_cts_established` reads) rather than a state counter. No `structure_id`
        filter — one MS instance runs exactly one structure. (Both choices date from when
        an expiry rewind rebuilt the state with `structure_id` 0; no rewind exists since
        2026-09-29.) O(events) per step only while the option is set.
        """
        n = self.stop_after_cts_established
        if n is None:
            return False
        st = self.state
        if st.reversal_watch_active:
            return False
        established = sum(1 for ev in self.events if ev.type == "CTS_ESTABLISHED")
        return established >= int(n)

    # ----------------------------
    # Per-candle step
    def _replay_step_no_patterns(self, i: int, *, freeze_range: bool = False) -> None:
        """Advance deterministic range/state fields without running pattern detection.

        IMPORTANT: When we're back-filling candles *before* a known pattern apply candle,
        we must NOT expand the active range bounds, otherwise the range can "absorb"
        breakout/pullback window candles and the pattern will no longer qualify.

        freeze_range=True means:
          - do not call _update_active_range(i)
          - do not transition RANGE->PULLBACK/PULLBACK_RANGE based on candle-by-candle expansion
          - just persist current state (typically RANGE) and write the row
        """
        st = self.state
        if self.trend_watch_sets and st.range_active and self._trend_watch_read(i):
            # S9: a trend-side watch's breakout succeeded on this candle and is applied. The rest of the candle is
            # the live post-apply step, whatever the caller asked for (as `_step_anchor` steps a winner's apply
            # candle). Its post-apply range back-fill can meet a reversal: terminal, the row is already written.
            if st.state == MarketState.REVERSAL:
                return
            freeze_range = False
        elif self.trend_watch_sets and freeze_range and st.range_active:
            # S9: a frozen step still reads the trend side candle by candle (a watch, the tracker, a wick probe);
            # the pullback-side bound stays frozen.
            self._update_active_range(i, trend_side_only=True)
        if not freeze_range:
            # If an active range exists, evolve it candle-by-candle (unless frozen).
            if st.range_active:
                prev_hi = st.range_hi
                prev_lo = st.range_lo

                self._update_active_range(i)

                if st.state in (MarketState.PULLBACK, MarketState.PULLBACK_RANGE):
                    # Do not auto-downgrade on the same candle that *applied* the pullback pattern.
                    if st.last_pullback_pat_apply_idx is not None and i == st.last_pullback_pat_apply_idx:
                        self._set_state(MarketState.PULLBACK, i, meta={"reason": "pullback_apply_candle"})
                    else:
                        if self._expanded_pullback_side(i, prev_hi=prev_hi, prev_lo=prev_lo):
                            self._set_state(MarketState.PULLBACK, i, meta={"reason": "replay_expand_pullback_side"})
                        else:
                            self._set_state(MarketState.PULLBACK_RANGE, i, meta={"reason": "replay_no_expand_pullback_side"})

        # Option B: even when backfilling (freeze_range=True), CTS can update pre-confirm
        # based on raw new extremes in struct_direction.
        self._maybe_update_cts_pre_confirm(i, via=CTS_UPDATED_RAW_VIA)

        # Per-candle CTS confirmation via sd zone proximity. Runs on every
        # candle (anchor, back-fill, apply, fallthrough) — see LANDMINES
        # "Dual CTS Proximity Confirmation" for the load-bearing gates.
        self._maybe_confirm_cts_via_proximity(i)

        # -------------------------------------------------
        # The BOS barrier and the reversal watch set (PLAN_Y stage 2 S8)
        # -------------------------------------------------
        # - "cross" = wick crosses the barrier; "break" = close breaks it
        # - a wick cross without a close break moves bos_threshold to the wick
        # - a close break opens a watch that locks the barrier; the open watches are read on every candle
        # A reversal decided on this candle is applied inside the step (terminal) - one confirming ON its watch's
        # last candle is a reversal (E inclusive, F3b; MARKET_STRUCTURE_SPEC "A reversal confirming on E applies").
        if self._bos_barrier_step(i):
            # write row after terminal apply state updates
            self._write_df_row(i)
            return

        # Per watch (F3b): one still open after candle i's step has a later candle to be read on.
        assert all(int(i) < s + int(self.range_max_k) for s, _ in st.watch_set), (
            f"[market_structure] a watch of {st.watch_set} is still open at its expiry (candle {i})")
        assert all(int(i) < s + int(self.range_max_k) for s, _ in st.trend_watch_set), (
            f"[market_structure] a trend-side watch of {st.trend_watch_set} is still open at its expiry (candle {i})")
        self._write_df_row(i)

    # ----------------------------
    # PLAN_J: undo a frozen look-ahead
    # ----------------------------

    def _snapshot_state(self, lo: int, hi: int) -> tuple:
        """Everything a frozen look-ahead over candles `[lo, hi)` can change: the state, the events it emits, the
        embedded FibTracker it feeds and the output rows it writes (PLAN_J). The tracker is deep-copied with MS's
        events kept BY IDENTITY (its order tripwire, `check_processing_order`, compares identities). `_restore_state`
        puts it all back."""
        memo = {id(e): e for e in self.events}
        memo[id(self.df)] = self.df
        tracker = None if self._fib_tracker is None else copy.deepcopy(self._fib_tracker.__dict__, memo)
        rows = {c: a[lo:hi].copy() for c, a in self._out.items()}
        return copy.deepcopy(self.state.__dict__, memo), len(self.events), tracker, lo, hi, rows

    def _restore_state(self, snap: tuple) -> None:
        """Undo everything since `_snapshot_state` — IN PLACE: callers hold aliases of `self.state` (`st = self.state`)
        and the tracker object is shared with whoever built it."""
        state, n_events, tracker, lo, hi, rows = snap
        self.state.__dict__.clear()
        self.state.__dict__.update(state)
        del self.events[n_events:]
        if tracker is not None:
            self._fib_tracker.__dict__.clear()
            self._fib_tracker.__dict__.update(tracker)
        for c, a in rows.items():
            self._out[c][lo:hi] = a

    # ----------------------------
    # Week 5 Part 3A: BOS barrier + reversal watch helpers
    # ----------------------------

    def _bos_barrier_step(self, i: int) -> bool:
        """The BOS barrier and the reversal WATCH SET on candle `i` (PLAN_Y stage 2 S8; PLAN_Y §10.6c / §10.8.5).
        Returns True iff a reversal was decided - and applied - on this candle (terminal).

        No set open: a wick beyond the edge without a close beyond it moves the edge to the wick
        (`probe_no_break`); a close beyond it opens a watch locked on the edge - unless no pattern can start from
        the candle (every pattern has failed on the candle itself, or the state is NONE): then NO watch opens, no
        set has started, and the edge moves to the wick at once (`close_break_no_pattern`; the user, 2026-12-24 /
        2026-12-26). A set open:
        (1) the open watches are read with the candles up to `i` - a success decides the reversal on this candle,
            from the earliest-started succeeding watch, then the pattern order, and no watch opens here. A watch
            that FAILS on that same candle gives up its lock first (the user, 2026-12-26 "fail first"): it ends
            `failed`, and the reversal's barrier is the earliest lock still open;
        (2) else the candle opens a watch of its own if it closes beyond the tracker and a pattern from it has not
            failed already, locked on the tracker's value before it;
        (3) the tracker moves to this candle's wick;
        (4) failed watches drop their locks (`_release_failed_watches`).
        Nothing here reads a candle after `i`. (Until S8 a close beyond the edge LOOKED AHEAD for the pattern that
        would complete - `REVERSAL_CANDIDATE` was written on the first candle - and, with none coming, moved the
        edge at once; a watch held the edge only when its reversal was already certain.)
        """
        st = self.state
        if st.bos_threshold is None:
            return False

        # Don't process BOS barrier in REVERSAL state (terminal - structure is over)
        if st.state == MarketState.REVERSAL:
            return False

        sd = self.struct_direction
        wick = float(self._l[i]) if sd == 1 else float(self._h[i])
        close = float(self._c[i])

        if not st.watch_set:
            bos = float(st.bos_threshold)
            if self._beyond_bos(close, bos) and st.state != MarketState.NONE and any(
                    v != FAIL for v in self._watch_statuses(i, bos, i).values()):
                # ---- close-break, a pattern can still form from it -> the set's first watch
                self._open_watch(i, lock=bos)
                st.watch_tracker, st.watch_tracker_idx = wick, int(i)
                self._dbg(f"[BOS_CLOSE_BREAK] i={i} close={close:.5f} bos_prev={bos:.5f} dir={sd}")
            elif self._beyond_bos(close, bos):
                # ---- close-break from which no pattern can start -> no watch, no set: the edge moves at once
                st.bos_threshold = wick
                self._emit_bos_threshold_updated(i, wick, meta={"prev": bos, "reason": "close_break_no_pattern"})
            elif self._beyond_bos(wick, bos):
                # ---- wick-cross probe (no close-break) -> update barrier to wick extreme
                st.bos_threshold = wick
                self._emit_bos_threshold_updated(i, wick, meta={"prev": bos, "reason": "probe_no_break"})
            return False

        # ---- (1) the watches already open. On a candle that decides the reversal, a watch that fails on it gives
        # up its lock FIRST (the user, 2026-12-26): it ends `failed`, the edge moves to the next open lock, and the
        # reversal's barrier (`bos_frozen`) is the earliest lock still open - the succeeding watch is always kept.
        if any(SUCCESS in self._watch_statuses(s, lock, i).values() for s, lock in st.watch_set):
            self._release_failed_watches(i)
        for start, lock in st.watch_set:
            won = next((p for p, s in self._watch_statuses(start, lock, i).items() if s == SUCCESS), None)
            if won is None:
                continue
            ev = self._bp.detect_best_for_anchor(start, -sd, lock)
            assert ev is not None and ev.name == won and int(self._apply_idx(ev)) == int(i), (
                f"[market_structure] watch {start} (lock {lock}): {won} succeeds on {i}, the watch's winner is "
                f"{None if ev is None else (ev.name, self._apply_idx(ev))}")
            self._dbg(f"[RV_APPLY] i={i} anchor={start} apply={i} pat={ev.name} lock={lock:.5f} "
                      f"bos_frozen={float(st.reversal_bos_th_frozen):.5f}")
            # Written when the reversal is DECIDED: `idx` = the winning watch's first candle (pattern realm), known
            # from `apply_idx`, this candle.
            self.events.append(
                StructureEvent(
                    idx=int(start),
                    category="STRUCTURE",
                    type="REVERSAL_CANDIDATE",
                    price=float(st.reversal_bos_th_frozen),
                    meta={
                        "pattern_anchor_idx": int(start),
                        "apply_idx": int(i),
                        "pattern": ev.name,
                        "bos_frozen": float(st.reversal_bos_th_frozen),
                        "expires_idx": int(start) + int(self.range_max_k),
                        "structure_id": int(st.structure_id),
                        "struct_direction": int(sd),
                        "winning_lock": float(lock),
                        "set_start_idx": int(st.watch_set_start_idx),
                    },
                )
            )
            for s2, lock2 in st.watch_set:
                self._emit_watch_end(i, s2, lock2, "reversed" if s2 == start else "closed")
            # Terminal apply (it ends the set)
            self._apply_pattern_at_apply_idx(ev, i, "reversal")
            return True

        # ---- (2) a watch of this candle's own, (3) the tracker, (4) failed watches
        tracker = float(st.watch_tracker)
        if (self._beyond_bos(close, tracker) and st.state != MarketState.NONE
                and any(v != FAIL for v in self._watch_statuses(i, tracker, i).values())):
            self._open_watch(i, lock=tracker)
        if self._beyond_bos(wick, tracker):
            st.watch_tracker, st.watch_tracker_idx = wick, int(i)
        self._release_failed_watches(i)
        return False

    def _beyond_bos(self, a: float, b: float) -> bool:
        """`a` is beyond `b` on the reversal side of the BOS edge (below it in an up structure)."""
        return a < b if self.struct_direction == 1 else a > b

    def _watch_statuses(self, start: int, lock: float, k: int) -> Dict[str, str]:
        """Each pattern of the watch whose first candle is `start`, against its `lock`, read with the candles up
        to `k` only (`BreakoutPatterns.status_at`), in the tie order."""
        return {p: self._bp.status_at(p, start, -self.struct_direction, lock, k) for p in PATTERN_ORDER}

    def _sync_watch_state(self) -> None:
        """The single-watch fields every other reader takes, from the set: active = a watch is open; the frozen
        barrier = the knowable edge (the earliest open watch's lock) and that watch's first candle."""
        st = self.state
        if not st.watch_set:
            self._clear_reversal_watch()
            return
        st.reversal_watch_active = True
        st.reversal_watch_start_idx = int(st.watch_set[0][0])
        st.reversal_bos_th_frozen = float(st.watch_set[0][1])

    def _open_watch(self, i: int, *, lock: float) -> None:
        """Candle `i` opens a watch locked on `lock`. `REVERSAL_WATCH_START` - one per watch; `expires_idx` = the
        watch's last candle, `i + range_max_k`, NOT clamped at the run's data edge (it is a property of the watch;
        clamped until S8, so a run cut inside a watch wrote another value than the full run)."""
        st = self.state
        if not st.watch_set:
            st.watch_set_start_idx = int(i)
        st.watch_set.append((int(i), float(lock)))
        self._sync_watch_state()
        self.events.append(
            StructureEvent(
                idx=int(i),
                category="STRUCTURE",
                type="REVERSAL_WATCH_START",
                price=float(lock),
                meta={
                    "pattern_anchor_idx": int(i),
                    "bos_frozen": float(lock),
                    "expires_idx": int(i) + int(self.range_max_k),
                    "structure_id": int(st.structure_id),
                    "struct_direction": int(self.struct_direction),
                    "set_start_idx": int(st.watch_set_start_idx),
                },
            )
        )

    def _emit_watch_end(self, i: int, start: int, lock: float, outcome: str) -> None:
        """`REVERSAL_WATCH_END`: the watch opened on `start` is decided on candle `i` (`ev.idx` = the moment).
        `outcome`: `failed` (its patterns have all failed - its lock is dropped), `reversed` (it won the reversal),
        `closed` (another watch of its set won it), `superseded` (a new cycle ended the set)."""
        st = self.state
        self.events.append(
            StructureEvent(
                idx=int(i),
                category="STRUCTURE",
                type="REVERSAL_WATCH_END",
                price=float(lock),
                meta={
                    "pattern_anchor_idx": int(start),
                    "bos_frozen": float(lock),
                    "outcome": outcome,
                    "structure_id": int(st.structure_id),
                    "struct_direction": int(self.struct_direction),
                    "set_start_idx": int(st.watch_set_start_idx),
                },
            )
        )

    def _release_failed_watches(self, i: int) -> None:
        """Step 4 of a set's candle: a watch whose patterns have all failed by `i` drops its lock. The earliest
        lock gone and another watch open: the knowable edge moves to the next lock on this candle
        (`watch_lock_released`); none left: the set has failed and the edge moves to the tracker
        (`watch_set_failed`). (No watch opens in state NONE - no pattern is read there.)"""
        st = self.state
        kept = [(s, lock) for s, lock in st.watch_set
                if any(v != FAIL for v in self._watch_statuses(s, lock, i).values())]
        if len(kept) == len(st.watch_set):
            return
        prev = float(st.bos_threshold)
        assert prev == float(st.watch_set[0][1]), (
            f"[market_structure] the BOS edge {prev} is not the earliest lock of {st.watch_set} (candle {i})")
        for s, lock in st.watch_set:
            if (s, lock) not in kept:
                self._emit_watch_end(i, s, lock, "failed")
        new_edge = float(kept[0][1]) if kept else float(st.watch_tracker)
        meta = {"prev": prev, "reason": "watch_lock_released" if kept else "watch_set_failed",
                "set_start_idx": int(st.watch_set_start_idx)}
        st.watch_set = kept
        self._sync_watch_state()
        if new_edge != prev:
            assert self._beyond_bos(new_edge, prev), (
                f"[market_structure] a released lock moves the edge back: {prev} -> {new_edge} (candle {i})")
            st.bos_threshold = new_edge
            self._emit_bos_threshold_updated(i, new_edge, meta=meta)

    def _clear_reversal_watch(self) -> None:
        st = self.state
        st.reversal_watch_active = False
        st.reversal_watch_start_idx = None
        st.reversal_bos_th_frozen = None
        st.watch_set = []
        st.watch_set_start_idx = None
        st.watch_tracker = None
        st.watch_tracker_idx = None

    # ----------------------------

    def _step_anchor(self, i: int) -> int:
        # Horizon for pattern applies + range back-fill, clamped at the run's
        # data edge (L1) — never at len(df) - 1.
        D = min(i + self.range_max_k, self._effective_end)  # range_max_k is 5 by default

        st = self.state

        # If state NONE: we may still allow breakout patterns, but we don't allow ranges
        allow_range = (st.state != MarketState.NONE)

        # Determine applicable thresholds (if range active)
        breakout_th = None
        pullback_th = None
        if st.range_active:
            breakout_th = self._range_breakout_threshold()
            pullback_th = self._range_pullback_threshold()

        # 1) Evaluate patterns starting at i (offline computation), but only "act" at apply candle
        winner = self._best_bopb_pattern_at_anchor(
            i=i,
            breakout_th=breakout_th,
            pullback_th=pullback_th,
            D=D,
        )

        if winner is not None:
            ev, apply_idx, kind = winner  # kind in {"breakout", "pullback"} (a reversal is the watch set's, since S8)
            # A breakout winner can be VOID at its apply (PLAN_J J2): it must break the threshold as it stands there.
            # The state before its back-fill is kept so a void can be undone and the anchors it skipped scanned.
            void_snapshot = self._snapshot_state(i, apply_idx + 1) if kind == "breakout" else None
            st.winner_break_th = (None if breakout_th is None else float(breakout_th)) if kind == "breakout" else None

            # Back-fill candles from anchor up to (but not including) apply candle.
            # Back-fill candles before the apply candle WITHOUT expanding range bounds.
            # (Prevents the active range from absorbing the breakout/pullback window.)
            for k in range(i, apply_idx):
                self._replay_step_no_patterns(k, freeze_range=True)
                # A reversal applied inside the back-fill (the watch set's, in the BOS barrier step)
                # is terminal: the structure ends at candle k, so the rest of the
                # back-fill and the winner's apply (a later candle) are never reached
                # (MARKET_STRUCTURE_SPEC "Reversal inside a back-fill"). The run loop
                # ends on REVERSAL, so the returned index is never used.
                if self.state.state == MarketState.REVERSAL:
                    return k + 1
                # S9: a trend-side watch's breakout applied inside the back-fill (in candle k's own step) came
                # first in real time: the winner picked at the anchor is not applied, and the scan goes on from
                # the next candle with the state the breakout left.
                if self.trend_watch_sets and st.trend_breakout_applied_idx == k:
                    return k + 1

            # A pullback confirmation and a reversal on ONE candle are both written, whichever candles their
            # patterns started on (the user, 2026-12-26: two independent processes that run concurrently - neither
            # writes over the other): the pullback applies here, the reversal in this candle's own step below.
            # (Until then a pullback and a reversal from the SAME first candle wrote the reversal only - the
            # pre-S8 scan picked ONE winner per first candle and the reversal had priority.)

            # "live-like": we act as if apply candle just closed
            if self._apply_pattern_at_apply_idx(ev, apply_idx, kind):
                # VOID (PLAN_J J2): nothing was applied. Undo the back-fill, step the anchor candle itself (as the
                # no-winner path does) and scan from the next anchor — the candles the void winner skipped are
                # stepped as anchors, each with the state as of itself.
                self._restore_state(void_snapshot)
                self._replay_step_no_patterns(i)
                return i + 1

            # A breakout's post-apply range back-fill (`_post_apply_range_check`)
            # can meet the reversal too: terminal, no apply-row re-write.
            if self.state.state == MarketState.REVERSAL:
                return apply_idx + 1

            # reversal check at apply_idx
            # self._maybe_trigger_reversal(apply_idx)

            # Always write the apply candle row (post-apply)
            self._replay_step_no_patterns(apply_idx)

            # IMPORTANT: do NOT attempt to "finalize" a new range anchored at the apply candle.
            # After a breakout, the next range candidate (if any) must begin at a later candle
            # (e.g. your example: breakout at 53, next range starts at 57), so we simply
            # continue sequentially from the next candle.
            return apply_idx + 1

        # 2b) No valid pattern by D:
        if allow_range and not st.range_active:
            range_confirmed, confirm_idx = self._is_range_candle_given_confirm(i)

            if range_confirmed:
                min_d = D if confirm_idx is None else min(confirm_idx, D)
                # The frozen look-ahead over [i, min_d) decides one thing: whether a reversal ends the structure
                # inside it (terminal, kept). Otherwise its effects are UNDONE before the range starts (PLAN_J J1,
                # F16): the step returns i + 1 and those candles are stepped again as anchors — each must read the
                # state as of itself (the CTS, a confirmation, the BOS barrier / a watch, the range's bounds), not
                # the state the look-ahead reached. The range confirmed at `confirm_idx` is active from `i` (the
                # documented look-ahead of the range label) but starts from the state as of `i`.
                look_ahead = self._snapshot_state(i, min_d)
                for k in range(i, min_d):
                    self._replay_step_no_patterns(k, freeze_range=True)
                    # Terminal inside the range back-fill: no finalize, no re-step of i
                    # (see the winner back-fill above).
                    if self.state.state == MarketState.REVERSAL:
                        return k + 1
                self._restore_state(look_ahead)

                self._finalize_range_candidate_offline(i)

        # Re-write the i candle row after finalize
        self._replay_step_no_patterns(i)

        # Next anchor always i+1 (the next candle after the candidate)
        return i + 1

    def _best_bopb_pattern_at_anchor(
        self,
        *,
        i: int,
        breakout_th: Optional[float],
        pullback_th: Optional[float],
        D: int,
    ) -> Optional[Tuple[PatternEvent, int, Literal["breakout", "pullback"]]]:
        st = self.state

        # Pre-CTS_0 scan-from-start mode: while cycle 0 is unestablished,
        # the ONLY breakout that may establish CTS_0 is the shared routine's
        # true first breakout. Suppress every other candidate (range is
        # already disabled at state NONE; pullback/reversal detection gate
        # on st.cts/state, so they're dormant pre-CTS_0). MS then drives the
        # located winner through its normal establishment path — no
        # duplicated cycle-0 logic. See project_true_first_breakout_cycle0.
        if self.enforce_cts0_new_extreme and st.cts is None:
            tfb = self._get_cts0_tfb()
            if tfb is None:
                return None
            if int(i) == int(tfb.pattern.start_idx):
                # est_idx is the apply/confirm idx == MS's _apply_idx
                # (asserted) — the candle that establishes cycle-0 CTS.
                assert int(self._apply_idx(tfb.pattern)) == int(tfb.est_idx)
                return (tfb.pattern, int(tfb.est_idx), "breakout")
            return None

        # If state NONE: only breakout direction checks (no pullback)
        candidates = []

        # Breakout. With the trend-side watch sets (S9) a breakout from an ACTIVE RANGE is the watch set's: it is
        # read candle by candle in the per-candle step (`_trend_watch_read`), never picked ahead here. A breakout
        # with no range active (no bound to hold) stays on this scan.
        ev_b = (None if (self.trend_watch_sets and st.range_active)
                else self._bp.detect_best_for_anchor(i, self.struct_direction, breakout_th))

        if ev_b is not None:
            apply_b = self._apply_idx(ev_b)
            if apply_b is not None and apply_b <= D:
                candidates.append((ev_b, apply_b, "breakout"))

        # Pullback (only after first breakout/CTS regime AND not already in pullback modes)
        allow_pullback_detection = (
            st.state not in (MarketState.NONE, MarketState.PULLBACK, MarketState.PULLBACK_RANGE)
        )
        if allow_pullback_detection:
            ev_p = self._bp.detect_best_for_anchor(i, -self.struct_direction, pullback_th)

            if ev_p is not None:
                apply_p = self._apply_idx(ev_p)
                if apply_p is not None and apply_p <= D:
                    candidates.append((ev_p, apply_p, "pullback"))

        # A reversal is no candidate (PLAN_Y stage 2 S8): the watch set decides it on its own candle, in the BOS
        # barrier step. (Until S8 a close beyond the BOS edge at i, or any candle of an open watch, was read here
        # as a reversal anchor and could win the step - the candles up to its apply were then a frozen back-fill.)

        if not candidates:
            return None

        # Choose earliest apply time; tie-breaker: breakout wins over pullback
        # candidates.sort(key=lambda x: (x[1], 0 if x[2] == "breakout" else 1))
        priority = {"breakout": 1, "pullback": 2}
        candidates.sort(key=lambda x: (x[1], priority.get(x[2], 9)))
        return candidates[0]


    # ----------------------------
    # Range candidate creation & activation
    # ----------------------------

    def _is_range_candle_given_confirm(self, i: int | None) -> tuple[bool, int | None]:
        """
        Range candle test for the *candidate start candle i*,
        using the same rule everywhere.

        Must have confirm_idx plus base range label from range_label.py, and then:
        (pinbar and direction == struct_direction) OR (direction != struct_direction)
        """
        if i is None:
            return (False, None)

        base = int(self.df.iloc[i].get("is_range", 0)) == 1
        if not base:
            return (False, None)

        confirm_idx = int(self.df.iloc[i].get("is_range_confirm_idx", -1))
        if confirm_idx < 0 or confirm_idx > self._effective_end:
            # The confirming close has not happened yet (L2): the label is
            # computed full-frame and locks the FIRST close in [i+2, i+5]
            # inside candle i's range, so a confirm past the data edge means
            # no close <= effective_end confirmed it — exactly what the label
            # would say on the truncated frame.
            return (False, None)

        candle_i = str(self.df.iloc[i].get("candle_type", ""))
        dir_i = int(self.df.iloc[i].get("direction", 0))

        qualifies = (candle_i == "pinbar" and dir_i == self.struct_direction) or (dir_i != self.struct_direction)
        return (qualifies, confirm_idx)

    def _finalize_range_candidate_offline(self, i: int) -> None:
        st = self.state

        # If we already have an active range, this anchor-range-candidate logic probably shouldn't run.
        # In your simplified model, range-active mode is handled by per-candle expansion instead.

        lo_i = float(self._l[i])
        hi_i = float(self._h[i])
        confirm_idx = int(self.df.iloc[i]["is_range_confirm_idx"])

        # NEW: seed range bound using the current CTS anchor's price (if any)
        if st.cts is not None:
            cts_price = float(st.cts.price)
            if self.struct_direction == 1:
                hi_i = max(hi_i, cts_price)   # ensure range_hi reaches prior CTS high
            else:
                lo_i = min(lo_i, cts_price)   # ensure range_lo reaches prior CTS low

        # Activate range anchored at i, decision at confirm_idx
        st.range_active = True
        st.range_start_idx = i
        st.range_confirm_idx = confirm_idx
        st.range_hi = hi_i
        st.range_lo = lo_i

        self.events.append(
            StructureEvent(
                idx=confirm_idx,
                category="RANGE",
                type="RANGE_STARTED",
                meta={
                    "range_anchor_idx": int(st.range_start_idx),   # MS's range start (= i; PLAN_N N2)
                    "confirmed_at": int(confirm_idx),              # the moment (== ev.idx)
                    "hi": hi_i,
                    "lo": lo_i,
                    "cts_anchor_idx": None if st.cts is None else st.cts.idx,
                    "cts_price": None if st.cts is None else float(st.cts.price),
                    "structure_id": int(st.structure_id),
                    "struct_direction": int(self.struct_direction),
                },
            )
        )
        self._set_state(MarketState.RANGE, confirm_idx, meta={"reason": "range_confirmed"})

    def _update_active_range(self, i: int, *, trend_side_only: bool = False) -> None:
        """
        Expand range_hi/lo using candle i.
        Emit RANGE_UPDATED when expanded.

        With the trend-side watch sets (S9) the BREAKOUT bound is the watch rule's (`_trend_edge_step`): held while
        a watch is open, moved by a wick probe / a close from which no pattern can start / a released lock / a
        failed set; the pullback bound follows the wick as before - not at all in a frozen step
        (`trend_side_only`).
        """
        st = self.state
        if not st.range_active:
            return

        hi0 = float(st.range_hi) if st.range_hi is not None else float("-inf")
        lo0 = float(st.range_lo) if st.range_lo is not None else float("inf")

        why = None
        if self.trend_watch_sets:
            buy = self.struct_direction == 1
            edge1, why = self._trend_edge_step(i, hi0 if buy else lo0)
            hi1, lo1 = (edge1, lo0) if buy else (hi0, edge1)
            if not trend_side_only:
                if buy:
                    lo1 = min(lo0, float(self._l[i]))
                else:
                    hi1 = max(hi0, float(self._h[i]))
        else:
            hi1 = max(hi0, float(self._h[i]))
            lo1 = min(lo0, float(self._l[i]))

        if hi1 != hi0 or lo1 != lo0:
            st.range_hi = hi1
            st.range_lo = lo1
            meta = {
                "hi": hi1,
                "lo": lo1,
                "structure_id": int(st.structure_id),
                "struct_direction": int(self.struct_direction),
            }
            meta.update(why or {})
            self.events.append(
                StructureEvent(
                    idx=i,
                    category="RANGE",
                    type="RANGE_UPDATED",
                    meta=meta,
                )
            )

        # keep thresholds aligned whenever range is active
        self._sync_thresholds_from_range(i)

    # ----------------------------
    # PLAN_Y stage 2 S9: the trend-side watch set (only with `self.trend_watch_sets`)
    # ----------------------------

    def _beyond_trend(self, a: float, b: float) -> bool:
        """`a` is beyond `b` on the breakout side (above it in an up structure)."""
        return a > b if self.struct_direction == 1 else a < b

    def _trend_statuses(self, start: int, lock: float, k: int) -> Dict[str, str]:
        """Each breakout pattern of the trend-side watch whose first candle is `start`, against its `lock`, read
        with the candles up to `k` only, in the tie order."""
        return {p: self._bp.status_at(p, start, self.struct_direction, lock, k) for p in PATTERN_ORDER}

    def _trend_edge_step(self, i: int, edge0: float) -> Tuple[float, Optional[dict]]:
        """The range's breakout bound after candle `i` (it is `edge0` before it), and - when a released lock or a
        failed set moved it - the meta of that move. Steps (2) - (4) of the watch-set rule (step (1), a watch that
        succeeds, is `_trend_watch_read`, run first in the candle's step). Reads no candle after `i`.

        No set open: a close beyond the bound with a breakout pattern still possible from the candle opens the
        set's first watch, locked on the bound (held); else a wick beyond the bound moves it to the wick - a wick
        probe, or a close from which no pattern can start (no watch, the set has not started; reason
        `close_break_no_pattern`).
        A set open: (2) a close beyond the TRACKER with a pattern still possible opens the candle's own watch,
        locked on the tracker's value before it; (3) the tracker follows the wick; (4) failed watches drop their
        locks (`_release_failed_trend_watches`)."""
        st = self.state
        wick = float(self._h[i]) if self.struct_direction == 1 else float(self._l[i])
        close = float(self._c[i])
        if not st.trend_watch_set:
            if self._beyond_trend(close, edge0):
                if any(v != FAIL for v in self._trend_statuses(i, edge0, i).values()):
                    self._open_trend_watch(i, lock=edge0)
                    st.trend_watch_tracker, st.trend_watch_tracker_idx = wick, int(i)
                    return edge0, None
                # no pattern can start from this close: no watch, the set has not started (the user, 2026-12-26,
                # on the reversal side) - the bound moves at once, with the reason
                return wick, {"reason": "close_break_no_pattern", "prev": float(edge0)}
            return (wick if self._beyond_trend(wick, edge0) else edge0), None
        tracker = float(st.trend_watch_tracker)
        if self._beyond_trend(close, tracker) and any(
                v != FAIL for v in self._trend_statuses(i, tracker, i).values()):
            self._open_trend_watch(i, lock=tracker)
        if self._beyond_trend(wick, tracker):
            st.trend_watch_tracker, st.trend_watch_tracker_idx = wick, int(i)
        return self._release_failed_trend_watches(i, edge0)

    def _release_failed_trend_watches(self, i: int, edge0: float) -> Tuple[float, Optional[dict]]:
        """A trend-side watch whose patterns have all failed by `i` drops its lock (`BREAKOUT_WATCH_END`, outcome
        `failed`). Returns the bound after it and the meta of its move: the earliest lock gone with another watch
        open -> the next lock (`watch_lock_released`); none left -> the tracker (`watch_set_failed`)."""
        st = self.state
        kept = [(s, lock) for s, lock in st.trend_watch_set
                if any(v != FAIL for v in self._trend_statuses(s, lock, i).values())]
        if len(kept) == len(st.trend_watch_set):
            return edge0, None
        assert float(edge0) == float(st.trend_watch_set[0][1]), (
            f"[market_structure] the range's breakout bound {edge0} is not the earliest lock of "
            f"{st.trend_watch_set} (candle {i})")
        for s, lock in st.trend_watch_set:
            if (s, lock) not in kept:
                self._emit_trend_watch_end(i, s, lock, "failed")
        new_edge = float(kept[0][1]) if kept else float(st.trend_watch_tracker)
        why = {"reason": "watch_lock_released" if kept else "watch_set_failed", "prev": float(edge0),
               "set_start_idx": int(st.trend_watch_set_start_idx)}
        st.trend_watch_set = kept
        if not kept:
            self._clear_trend_watch()
        if new_edge == float(edge0):
            return float(edge0), None
        assert self._beyond_trend(new_edge, edge0), (
            f"[market_structure] a released trend-side lock moves the bound back: {edge0} -> {new_edge} (candle {i})")
        return new_edge, why

    def _trend_watch_read(self, i: int) -> bool:
        """Step (1) of the trend-side watch set on candle `i`: the open watches are read with the candles up to
        `i`, each against its OWN lock. A success IS the breakout - from the earliest-started succeeding watch,
        then the pattern order - and it is applied on this candle (True). A watch that fails on that same candle
        gives up its lock first (the user's "fail first", 2026-12-26), so the threshold the breakout is recorded
        against (`cts_frozen`) is the earliest lock still open."""
        st = self.state
        if not st.trend_watch_set:
            return False
        sd = self.struct_direction
        if any(SUCCESS in self._trend_statuses(s, lock, i).values() for s, lock in st.trend_watch_set):
            edge0 = self._range_breakout_threshold()
            edge1, why = self._release_failed_trend_watches(i, edge0)
            if edge1 != edge0:
                # The bound and the CTS threshold move now, before the breakout (its `cts_frozen` reads the
                # threshold). The threshold's row is NOT fed to the embedded fib tracker: the breakout starts the
                # next cycle on this same candle, so downstream the row is handled after that cycle's
                # establishment (`processing_order_key`), where it asks nothing (the next cycle is no longer
                # pre-established) - and the embedded tracker must take the same decisions (`check_processing_order`).
                self._set_trend_edge(i, edge1, why, sync=False)
                if st.cts_threshold is not None and float(st.cts_threshold) != float(edge1):
                    assert st.cts_phase == "CONFIRMED", (i, st.cts_phase)
                    prev, st.cts_threshold = float(st.cts_threshold), float(edge1)
                    self._emit_cts_threshold_updated(i, float(edge1), meta={"prev": prev, "reason": "range_sync"},
                                                     feed_fib=False)
        for start, lock in st.trend_watch_set:
            won = next((p for p, s in self._trend_statuses(start, lock, i).items() if s == SUCCESS), None)
            if won is None:
                continue
            ev = self._bp.detect_best_for_anchor(start, sd, lock)
            assert ev is not None and ev.name == won and int(self._apply_idx(ev)) == int(i), (
                f"[market_structure] trend-side watch {start} (lock {lock}): {won} succeeds on {i}, the watch's "
                f"winner is {None if ev is None else (ev.name, self._apply_idx(ev))}")
            self._dbg(f"[BO_APPLY] i={i} anchor={start} apply={i} pat={ev.name} lock={lock:.5f}")
            for s2, lock2 in st.trend_watch_set:
                self._emit_trend_watch_end(i, s2, lock2, "broke_out" if s2 == start else "closed",
                                           pattern=ev.name if s2 == start else None)
            self._clear_trend_watch()
            # The breakout's recorded threshold = the knowable bound on this candle (the earliest lock still open;
            # with the CTS confirmed, `cts_threshold` mirrors it) - the mirror of the reversal's `bos_frozen`. The
            # winner was read against its own lock, so PLAN_J J2's re-detection has nothing to re-ask.
            st.winner_break_th = (float(st.cts_threshold) if st.cts_phase == "CONFIRMED" and st.cts_threshold is not None
                                  else float(lock))
            void = self._apply_pattern_at_apply_idx(ev, i, "breakout")
            assert not void, f"[market_structure] a trend-side watch's breakout was void (candle {i})"
            st.winner_break_th = None
            st.trend_breakout_applied_idx = int(i)
            return True
        return False

    def _set_trend_edge(self, i: int, edge: float, why: Optional[dict], *, sync: bool = True) -> None:
        """Move the range's breakout bound to `edge` on candle `i` (a `RANGE_UPDATED` + the threshold sync;
        `sync=False`: the caller writes the threshold's move itself)."""
        st = self.state
        if self.struct_direction == 1:
            st.range_hi = float(edge)
        else:
            st.range_lo = float(edge)
        meta = {"hi": float(st.range_hi), "lo": float(st.range_lo), "structure_id": int(st.structure_id),
                "struct_direction": int(self.struct_direction)}
        meta.update(why or {})
        self.events.append(StructureEvent(idx=int(i), category="RANGE", type="RANGE_UPDATED", meta=meta))
        if sync:
            self._sync_thresholds_from_range(i)

    def _open_trend_watch(self, i: int, *, lock: float) -> None:
        """Candle `i` opens a trend-side watch locked on `lock`. `BREAKOUT_WATCH_START` - one per watch;
        `expires_idx` = the watch's last candle, `i + range_max_k`, not clamped at the run's data edge."""
        st = self.state
        if not st.trend_watch_set:
            st.trend_watch_set_start_idx = int(i)
        st.trend_watch_set.append((int(i), float(lock)))
        self.events.append(
            StructureEvent(
                idx=int(i),
                category="STRUCTURE",
                type="BREAKOUT_WATCH_START",
                price=float(lock),
                meta={
                    "pattern_anchor_idx": int(i),
                    "lock": float(lock),
                    "expires_idx": int(i) + int(self.range_max_k),
                    "structure_id": int(st.structure_id),
                    "struct_direction": int(self.struct_direction),
                    "set_start_idx": int(st.trend_watch_set_start_idx),
                },
            )
        )

    def _emit_trend_watch_end(self, i: int, start: int, lock: float, outcome: str,
                              pattern: Optional[str] = None) -> None:
        """`BREAKOUT_WATCH_END`: the trend-side watch opened on `start` is decided on candle `i` (`ev.idx` = the
        moment). `outcome`: `failed` (its patterns have all failed - its lock is dropped), `broke_out` (it IS the
        breakout; `pattern` names it), `closed` (another watch of its set broke out), `superseded` (the range or
        the structure ended with it open)."""
        st = self.state
        self.events.append(
            StructureEvent(
                idx=int(i),
                category="STRUCTURE",
                type="BREAKOUT_WATCH_END",
                price=float(lock),
                meta={
                    "pattern_anchor_idx": int(start),
                    "lock": float(lock),
                    "outcome": outcome,
                    "pattern": pattern,
                    "structure_id": int(st.structure_id),
                    "struct_direction": int(self.struct_direction),
                    "set_start_idx": int(st.trend_watch_set_start_idx),
                },
            )
        )

    def _end_trend_watches(self, i: int, outcome: str) -> None:
        """Every open trend-side watch ends on candle `i` with `outcome`; the set is cleared."""
        st = self.state
        for s, lock in st.trend_watch_set:
            self._emit_trend_watch_end(i, s, lock, outcome)
        self._clear_trend_watch()

    def _clear_trend_watch(self) -> None:
        st = self.state
        st.trend_watch_set = []
        st.trend_watch_set_start_idx = None
        st.trend_watch_tracker = None
        st.trend_watch_tracker_idx = None

    def _deactivate_range(self, i: int, meta: Optional[dict] = None) -> None:
        st = self.state
        if not st.range_active:
            return
        # S9: the range ends -> a trend-side watch still open on its bound ends with it (the winner's set is
        # already closed by `_trend_watch_read`; this is a range ended by anything else)
        self._end_trend_watches(i, "superseded")
        m = dict(meta or {})
        m["structure_id"] = int(st.structure_id)
        m["struct_direction"] = int(self.struct_direction)
        self.events.append(
            StructureEvent(
                idx=i,
                category="RANGE",
                type="RANGE_RESET",
                meta=m,
            )
        )
        st.range_active = False
        st.range_hi = None
        st.range_lo = None
        st.range_start_idx = None
        st.range_confirm_idx = None

    def _ensure_range_on_pullback(self, i: int, pullback_ev: PatternEvent) -> None:
        """
        Week 5 rule update:
        - A valid pullback pattern NEVER resets range.
        - If no active range exists, the first pullback should CREATE a range:
            * struct_direction = +1: range_hi = confirmed CTS price, range_lo = lowest low of the original pullback pattern window (excluding confirmation candle)
            * struct_direction = -1: range_lo = confirmed CTS price, range_hi = highest high of the original pullback pattern window (excluding confirmation candle)
        - If range already exists, expand it to include the pullback apply candle extremes if needed.
        """
        st = self.state
        apply_idx = self._apply_idx(pullback_ev)
        if apply_idx is None:
            return

        if st.cts is None:
            # Should not happen in normal flow (pullback after at least one breakout/CTS),
            # but keep safe.
            return

        cts_price = float(st.cts.price)
        
        # Use extremes from the ORIGINAL pattern window; exclude confirmation candle (but include full original pattern window).
        L = self._pattern_len(pullback_ev)
        end = int(pullback_ev.end_idx)
        start = max(0, end - (L - 1))

        hi_c = float(self._h[start : end + 1].max())
        lo_c = float(self._l[start : end + 1].min())

        # apply_idx = self._apply_idx(pullback_ev)  # keep for logging

        if not st.range_active:
            # Create range anchored to CTS and pullback low/high
            st.range_active = True
            st.range_start_idx = st.cts.idx  # range starts from the CTS that is now confirmed by pullback
            st.range_confirm_idx = apply_idx

            if self.struct_direction == 1:
                st.range_hi = cts_price
                st.range_lo = lo_c
            else:
                st.range_lo = cts_price
                st.range_hi = hi_c

            self.events.append(
                StructureEvent(
                    idx=i,
                    category="RANGE",
                    type="RANGE_STARTED",
                    price=None,
                    meta={
                        # MS's range start = the CTS anchor (PLAN_N N5); the moment (== ev.idx)
                        "range_anchor_idx": int(st.range_start_idx),
                        "confirmed_at": int(i),
                        "reason": "pullback_created_range",
                        "cts_anchor_idx": st.cts.idx,
                        "cts_price": cts_price,
                        "pullback_apply_idx": apply_idx,
                        "hi": float(st.range_hi),
                        "lo": float(st.range_lo),
                        "pat": pullback_ev.name,
                        "structure_id": int(st.structure_id),
                        "struct_direction": int(self.struct_direction),
                    },
                )
            )
            self._sync_thresholds_from_range(i)
            return

        # Range exists: expand if needed (do NOT reset)
        hi0 = float(st.range_hi) if st.range_hi is not None else float("-inf")
        lo0 = float(st.range_lo) if st.range_lo is not None else float("inf")

        hi1 = max(hi0, hi_c)
        lo1 = min(lo0, lo_c)
        if self.trend_watch_sets:
            # S9: the breakout bound is the watch rule's - every candle's wick was read on its own candle
            # (`_trend_edge_step`, frozen steps included), and a bound held by an open watch must stay held.
            if self.struct_direction == 1:
                hi1 = hi0
            else:
                lo1 = lo0

        if hi1 != hi0 or lo1 != lo0:
            st.range_hi = hi1
            st.range_lo = lo1
            self.events.append(
                StructureEvent(
                    idx=i,
                    category="RANGE",
                    type="RANGE_UPDATED",
                    meta={
                        "reason": "pullback_expand",
                        "hi": hi1,
                        "lo": lo1,
                        "pat": pullback_ev.name,
                        "structure_id": int(st.structure_id),
                        "struct_direction": int(self.struct_direction),
                    },
                )
            )
            self._sync_thresholds_from_range(i)


    # ----------------------------
    # Pattern helpers
    # ----------------------------

    def _pattern_len(self, ev: PatternEvent) -> int:
        """
        Returns the length of the ORIGINAL pattern (not including confirmation candle).
        Assumptions (current Week 4 set):
          - continuous is a 3-candle pattern
          - double_maru, one_maru_continuous, one_maru_opposite are 2-candle patterns
        """
        # Use ev.name because that's what you're already logging (meta={"via": ev.name})
        return 3 if ev.name == "continuous" else 2


    def _apply_idx(self, ev: PatternEvent) -> Optional[int]:
        if ev.status == PatternStatus.CONFIRMED:
            return ev.confirmation_idx
        return ev.end_idx
    
    def _apply_pattern_at_apply_idx(self, ev: PatternEvent, apply_idx: int, kind: str) -> bool:
        """Apply the winner at its apply candle. Returns True iff a breakout was VOID (PLAN_J J2: nothing applied; the
        caller undoes its back-fill), False otherwise."""
        st = self.state

        # Record pattern ownership/disqualification if you keep it (you said you want to drop most of it)
        # You can keep ONLY apply-candle ownership if desired.
        apply_idx = self._apply_idx(ev)
        if apply_idx is None:
            return False
        
        # Reversal is terminal: the watch set ends with it
        if kind == "reversal":
            self._set_state(
                MarketState.REVERSAL,
                apply_idx,
                meta={
                    "reason": "reversal_pattern",
                    "pat": ev.name,
                    # The REALISED reversal pattern's first candle (pattern realm) — the ONE source of the bound of
                    # a reversal-started structure's IC reference (PLAN_K A13, RX1-1). (Since PLAN_Y stage 2 S8
                    # every reversal also writes its REVERSAL_CANDIDATE on this candle, with the same anchor.)
                    "pattern_anchor_idx": int(ev.start_idx),
                    # the knowable edge on the deciding candle = the earliest open watch's lock (the cross-fib
                    # limit of the structure this reversal starts); `winning_lock` = the winning watch's own
                    "bos_frozen": None if st.reversal_bos_th_frozen is None else float(st.reversal_bos_th_frozen),
                    "winning_lock": next((float(lock) for s, lock in st.watch_set if s == int(ev.start_idx)), None),
                },
            )
            self._clear_reversal_watch()
            self._end_trend_watches(apply_idx, "superseded")   # S9: the structure is over
            return False

        if kind == "breakout":
            # CTS anchor = the breakout's pattern extreme (`pattern_extreme`,
            # shared with find_true_first_breakout); resolved before any state
            # mutation.
            cts_anchor_idx, cts_price = self._cts_from_breakout_event(ev)

            # Cycle-0 scan-from-start mode (`enforce_cts0_new_extreme`):
            # the breakout reaching this block in scan mode is ALREADY the
            # shared routine's true-first-breakout (selected in
            # `_best_bopb_pattern_at_anchor`), so no gate is needed here —
            # MS establishes it through the normal cycle-0 path below.
            # (The old partial `_cts0_new_extreme_passes` anchor-extreme
            # gate is removed; selection-time gating replaced it.)

            # A breakout establishing cycle T >= 1 must break cycle T-1's `cts_threshold` AS IT STANDS AT THE APPLY
            # (PLAN_J J2, PLAN_I R9-2 (i) / R3-1 — the mirror of the reversal's frozen barrier). The winner was
            # picked at its anchor against the detection threshold of THAT moment (`winner_break_th`: the range's
            # breakout bound, None with no range active — `check_break` then passes anything); its back-fill can
            # have confirmed the cycle since (a proximity hit) and set the threshold. Then the pattern is re-detected
            # at its anchor against that threshold; unless the same pattern (name, apply) qualifies, it is VOID —
            # nothing applied, no event, no range reset (F17 (i): it used to establish cycle T on cycle T-1's own
            # CTS candle). 0 on the reference window (every establishment detects against the threshold it lands on).
            if st.cts is not None and st.cts_phase == "CONFIRMED" and st.winner_break_th != st.cts_threshold:
                again = self._bp.detect_best_for_anchor(int(ev.start_idx), self.struct_direction, st.cts_threshold)
                if again is None or again.name != ev.name or self._apply_idx(again) != int(apply_idx):
                    print(f"[ms] breakout VOID: {ev.name} anchor {int(ev.start_idx)} apply {int(apply_idx)} does not "
                          f"break cts_threshold {st.cts_threshold} (detected against {st.winner_break_th}) "
                          f"sid={int(st.structure_id)} cycle={int(st.cts_cycle_id)} ({self.timeframe})")
                    st.winner_break_th = None
                    return True

            # Breakout breaks range (if active)
            if st.range_active:
                self._deactivate_range(apply_idx, meta={"reason": "range_breakout", "pat": ev.name})

            # Establishing a NEW CTS cycle only if:
            #   - CTS is None (first ever), OR
            #   - previous CTS is CONFIRMED (i.e., we've seen at least one pullback since last CTS cycle start)
            establishing_new_cycle = (st.cts is None) or (st.cts_phase == "CONFIRMED")

            if establishing_new_cycle:
                # advance CTS cycle id for the new CTS
                st.cts_cycle_id += 1
                assert ev.start_idx is not None, "a breakout pattern always has a first candle"
                # `ev.idx` = the MOMENT (the apply candle; Plan E E4a); the CTS
                # anchor rides in meta `cts_anchor_idx`, `ev.price` is its price.
                self._emit_cts_established(
                    int(apply_idx),
                    cts_price,
                    cts_anchor_idx=cts_anchor_idx,
                    meta={
                        "via": ev.name,
                        # The breakout pattern's FIRST candle (pattern realm; GLOSSARY "Naming Standard").
                        # Read by wave_candles (the BIB forward scan + CTS window start).
                        "pattern_anchor_idx": int(ev.start_idx),
                        "pattern_name": str(ev.name),
                        "confirmed_at": int(apply_idx),  # apply candle that established CTS
                        # The `cts_threshold` MS holds as it establishes the cycle = cycle c−1's frozen
                        # threshold the breakout broke (None on cycle 0); read once, before the reset
                        # below (PLAN_I R3-1 / R4-1, §9.3 D3). A price, so in no *_META_IDX_KEYS list.
                        "cts_frozen": (None if st.cts_threshold is None else float(st.cts_threshold)),
                    },
                )
                ce = self.events[-1]
                if int(ce.meta["cycle_id"]) >= 1 and (
                        st.winner_break_th is None or ce.meta["cts_frozen"] != st.winner_break_th):
                    # Equal at every cycle >= 1 establishment on the window (§9.2 F12, 19 / 19) but not by
                    # construction: a proximity confirmation inside the back-fill re-inits `cts_threshold`
                    # (F14), and a breakout from no active range has no detection threshold. Since PLAN_J J2 such
                    # a breakout is re-detected against the threshold above and VOID unless it qualifies — this
                    # WARNING now prints only for one that qualified (0 in the PLAN_J corpus).
                    print(
                        f"WARNING [ms] cts_frozen {ce.meta['cts_frozen']} != the breakout's detection threshold "
                        f"{st.winner_break_th} at CTS_ESTABLISHED sid={ce.meta['structure_id']} "
                        f"cycle={ce.meta['cycle_id']} idx={int(ce.idx)} ({self.timeframe})"
                    )
                st.winner_break_th = None

                # Create + confirm BOS simultaneously with CTS establishment
                if st.cts_cycle_id == 0:
                    bos_anchor_idx, bos_price = self._initial_bos_before_first_cts(cts_anchor_idx)
                    # `ev.idx` = the MOMENT (Plan E E4b), like the cycle's CTS_ESTABLISHED.
                    self._emit_bos_confirmed(
                        int(apply_idx),
                        bos_price,
                        bos_anchor_idx=bos_anchor_idx,
                        meta={
                            "source": "initial_prior_extreme",
                            "confirmed_at": int(apply_idx),
                            "last_pullback_apply_idx": self.state.last_pullback_pat_apply_idx,
                        },
                    )
                else:
                    # BOS from the cycle's retracement window (pullback or proximity), ending at
                    # the new CTS anchor (PLAN_J J3): `_select_bos_on_breakout`.
                    bos_anchor_idx, bos_price = self._select_bos_on_breakout(apply_idx, cts_anchor_idx)
                    self._emit_bos_confirmed(
                        int(apply_idx),
                        bos_price,
                        bos_anchor_idx=bos_anchor_idx,
                        meta=self._end_watch_superseded_by_new_cycle(int(apply_idx), {  # an open watch ends here
                            "source": "pullback_extreme",
                            "confirmed_at": int(apply_idx),
                            "last_pullback_apply_idx": self.state.last_pullback_pat_apply_idx,
                        }),
                    )

                # The embedded tracker gets the establishment now that its cycle's BOS is known (PLAN_I D5;
                # the downstream pairs them the same way, `orchestrator._run_downstream_pipeline`).
                self._feed_fib_tracker("on_cts_established", ce, self._resolver_df(), int(st.bos.idx),
                                       float(st.bos.price))

                # New cycle => reset CTS confirmation guard & threshold
                st.confirmed_cts_anchor_idx = None
                st.cts_threshold = None

                # New cycle => reset proximity-based confirmation state
                st.cts_confirmed_method = None
                st.pullback_fired_for_cycle = False
                st.cts_confirmed_idx = None
                # Compute BOS inner for the new cycle's proximity check via
                # the resolver wired by structure_engine.py (Part 4 §13.5.b).
                if self._bos_inner_resolver is not None:
                    st.bos_inner_for_cycle = self._bos_inner_resolver(
                        self._resolver_df(),
                        int(bos_anchor_idx),
                        int(self.struct_direction),
                    )
                else:
                    st.bos_inner_for_cycle = None

                # After consuming the pullback to create BOS for the new cycle, clear the pullback moment
                st.last_pullback_pat_apply_idx = None

            # Not allowed to create a new CTS cycle yet => this continuation breakout
            # updates the CTS (pre-confirm) — ONLY if its pattern extreme is a strict
            # new extreme, the raw path's rule (`_is_new_cts_extreme`). The raw path
            # already moved `st.cts` through the back-filled candles, so a breakout
            # after a dip can top out at or below the current CTS; it then emits
            # nothing and leaves `st.cts` (the CTS never regresses; 2026-09-27).
            cts_moves = establishing_new_cycle or self._is_new_cts_extreme(cts_price)
            if not establishing_new_cycle and cts_moves:
                # The span is [anchor i, apply] and the back-fill ran the raw path over
                # [i, apply): only the apply candle can still be a strict new extreme.
                assert int(cts_anchor_idx) == int(apply_idx), (
                    f"pattern-path CTS_UPDATED anchor {cts_anchor_idx} != apply {apply_idx}: "
                    f"an earlier span candle beyond the CTS escaped the raw path")
                # `ev.idx` = the MOMENT the update became knowable, the pattern's apply
                # candle (recorded as `confirmed_at` since Plan E E3·0; the idx since
                # E4c); the CTS anchor (a location) rides in meta `cts_anchor_idx`
                # (ARCHITECTURE "`ev.idx` convention").
                self._emit_cts_updated(
                    int(apply_idx), cts_price,
                    meta={"via": ev.name, "confirmed_at": int(apply_idx),
                          "cts_anchor_idx": int(cts_anchor_idx)},
                )

            if cts_moves:
                st.cts = Point(idx=cts_anchor_idx, price=cts_price)
            st.cts_phase = "EST_OR_UPD"
            st.last_breakout_pat_apply_idx = apply_idx

            # Refresh POI inner snapshot for the cycle (Stage 2). New cycle:
            # uses fresh BOS_n + CTS_n. Continuation breakout (CTS_UPDATED):
            # same BOS, extended CTS — POIs may shift as Fib bounds expand. No
            # CTS move = no event, nothing fed to the embedded tracker, no refresh.
            if cts_moves:
                self._refresh_poi_inners_for_cycle(int(apply_idx))

            self._set_state(MarketState.BREAKOUT, apply_idx, meta={"reason": "breakout_pattern", "pat": ev.name})
            self._post_apply_range_check(apply_idx)
            return False


        # pullback
        if kind == "pullback":
            # Mark that a pullback fired for this cycle (used for BOS_n+1 derivation)
            st.pullback_fired_for_cycle = True

            # Ensure range exists or expand it based on pullback pattern.
            # If proximity already created the range, this expands it.
            self._ensure_range_on_pullback(apply_idx, ev)  # note: pass apply_idx (time) not anchor i

            if st.cts_confirmed_method == "sd_zone_proximity":
                # CTS already confirmed via proximity. Emit CTS_RECONFIRMED to
                # log the pullback as the "stronger" reaffirmation. Do not
                # re-emit CTS_CONFIRMED. Phase stays CONFIRMED.
                self._emit_cts_reconfirmed(apply_idx, meta={"via": ev.name})
            else:
                # Standard pullback-based confirmation (existing behavior).
                # `pattern_anchor_idx` = the pullback pattern's first candle: the
                # WVMI first temporary LP reads the pattern's candles (WVMI_SPEC
                # "Temporary LP Selection", 2026-10-26).
                self._emit_cts_confirmed_once(
                    apply_idx,
                    meta={"via": ev.name, "pattern_anchor_idx": int(ev.start_idx)},
                    confirmation_method="pullback",
                )
                st.cts_phase = "CONFIRMED"

                # initialize cts_threshold to the confirmed CTS value at confirmation time.
                # NOTE: do NOT reset bos_threshold here — BOS locked at BOS_CONFIRMED and
                # may have legitimately expanded via barrier probes in [BOS_CONFIRMED,
                # CTS_CONFIRMED]; re-initing it to st.bos.price would discard that
                # expansion (see GOTCHAS "bos_threshold is reset to the ORIGINAL BOS").
                if st.cts is not None:
                    st.cts_threshold = float(st.cts.price)

            st.last_pullback_pat_apply_idx = apply_idx
            self._set_state(MarketState.PULLBACK, apply_idx, meta={"reason": "pullback_pattern", "pat": ev.name})
            self._sync_thresholds_from_range(apply_idx)
            return False
        return False

    def _post_apply_range_check(self, i: int) -> None:
        D = min(i + self.range_max_k, self._effective_end)  # range_max_k is 5 by default (L1)

        st = self.state

        range_confirmed, confirm_idx = self._is_range_candle_given_confirm(i)

        if range_confirmed:
            # Preserve one-candle event markers across the back-fill loop.
            # These get cleared by _write_df_row, but we need them to be written
            # to the apply candle row by _step_anchor after this function returns.
            saved_bos_event = st.bos_event
            saved_cts_event = st.cts_event

            min_d = D if confirm_idx is None else min(confirm_idx, D)
            # As `_step_anchor`'s no-winner range back-fill (PLAN_J J1, F16): kept only when a reversal ends the
            # structure inside it; else undone — `_step_anchor` returns i + 1 and those candles are stepped again.
            look_ahead = self._snapshot_state(i, min_d)
            for k in range(i, min_d):
                self._replay_step_no_patterns(k, freeze_range=True)
                # Terminal inside the back-fill: no finalize (`_step_anchor` then
                # ends the step — see its winner back-fill).
                if st.state == MarketState.REVERSAL:
                    return
            self._restore_state(look_ahead)

            self._finalize_range_candidate_offline(i)

            # Restore event markers for the final write in _step_anchor
            st.bos_event = saved_bos_event
            st.cts_event = saved_cts_event


    # ----------------------------
    # Zone-resolver frame (L5)
    # ----------------------------

    def _resolver_df(self) -> pd.DataFrame:
        """The frame a resolver may read: truncated at the run's data edge.

        Main / unbounded runs (`end_idx=None`) and runs whose frame already ends
        at the bound get `self.df` itself — no slicing, no behaviour or perf
        change. A bounded run on a longer frame (the first_confluence probe's
        Phase-2 MS) gets `self.df.iloc[: effective_end + 1]` — a RangeIndex
        frame with `loc == iloc`, `len(df) == effective_end + 1` and the same
        `attrs` (`attrs["imbalances"]` stays full-frame: the documented Plan A
        §2 residual). Built ONCE per run and cached: the resolvers read only
        immutable feature columns, and an `iloc` slice deep-copies `attrs`
        (GOTCHAS "Per-cell .iloc[] on a df with heavy .attrs"), which on a
        probe frame carrying the mirrored sub attrs is far too slow to pay per
        CTS_UPDATED.
        """
        if self._effective_end >= len(self.df) - 1:
            return self.df
        if self._resolver_view is None:
            self._resolver_view = self.df.iloc[: self._effective_end + 1]
        return self._resolver_view

    # ----------------------------
    # CTS/BOS helpers & emits
    # ----------------------------

    def _cts_from_breakout_event(self, ev: PatternEvent) -> tuple[int, float]:
        """
        CTS anchor of a breakout = the pattern extreme of its full span
        (`structure_patterns.pattern_extreme`, the same computation as
        `find_true_first_breakout`): max high for a bullish structure, min
        low for a bearish one, over [start_idx..max(end_idx,
        confirmation_idx)] — the confirming candle included whenever the
        pattern has one (CONFIRMED). The only place a pattern extreme
        becomes a CTS anchor. Returns (cts_anchor_idx, cts_price).
        """
        found = pattern_extreme(self._h, self._l, ev, self.struct_direction)
        assert found is not None, f"breakout pattern span out of bounds: {ev}"
        return found

    
    def _maybe_update_cts_pre_confirm(self, i: int, *, via: str) -> None:
        """
        Option B: Before the current CTS is confirmed (cts_phase != CONFIRMED),
        update CTS whenever price makes a new extreme in struct_direction,
        regardless of whether a breakout pattern fired.
        """
        st = self.state
        # Reversal is terminal: no CTS move after it. (Since PLAN_Y stage 2 S8 the reversal is
        # decided LAST in its candle's step, in `_bos_barrier_step`, so nothing of that step
        # runs after it; the guard stays for a step entered in the REVERSAL state.)
        if st.state == MarketState.REVERSAL:
            return
        if st.cts is None:
            return
        if st.cts_phase == "CONFIRMED":
            return

        new_price = float(self._h[i]) if self.struct_direction == 1 else float(self._l[i])
        if self._is_new_cts_extreme(new_price):
            self._emit_cts_updated(i, new_price, meta={"via": via})
            st.cts = Point(idx=i, price=new_price)
            self._refresh_poi_inners_for_cycle(int(i))

    def _is_new_cts_extreme(self, price: float) -> bool:
        """True iff `price` lies strictly beyond the current CTS in the structure
        direction — the ONE rule for a pre-confirm `CTS_UPDATED`, on both the raw
        path (`_maybe_update_cts_pre_confirm`) and the pattern path (a
        continuation breakout, `_apply_pattern_at_apply_idx`). A tie is not new
        (the first occurrence keeps the anchor), so the CTS never regresses
        (MARKET_STRUCTURE_SPEC "CTS")."""
        cts_price = float(self.state.cts.price)
        return price > cts_price if self.struct_direction == 1 else price < cts_price

    def _initial_bos_before_first_cts(self, cts_anchor_idx: int) -> tuple[int, float]:
        """
        Cycle-0 BOS (BOS_0) anchor: the price extreme before the first CTS anchor.
        - Uptrend: min low in [start_idx .. cts_anchor_idx-1]
        - Downtrend: max high in [start_idx .. cts_anchor_idx-1]
        Returns (bos_anchor_idx, bos_price); bos_anchor_idx is a *positional* index.
        """
        start = self.start_idx

        if cts_anchor_idx <= start:
            bos_idx = start
            bos_price = float(self._l[start]) if self.struct_direction == 1 else float(self._h[start])
            return bos_idx, bos_price

        if self.struct_direction == 1:
            series = self._l[start:cts_anchor_idx]
            rel = int(series.argmin())          # position within window
            bos_idx = start + rel               # offset by start_idx
            bos_price = float(series[rel])
            return bos_idx, bos_price

        else:
            series = self._h[start:cts_anchor_idx]
            rel = int(series.argmax())          # position within window
            bos_idx = start + rel               # offset by start_idx
            bos_price = float(series[rel])
            return bos_idx, bos_price

    def _sync_thresholds_from_range(self, i: int) -> None:
        """
        Threshold behavior (your spec):
        - cts_threshold mirrors the range breakout bound (range_hi for uptrend, range_lo for downtrend).
        Part 3A update:
        - DO NOT update bos_threshold here.
        - NOTE: This sync is not a probe/no-break threshold update, so it does NOT emit threshold-update events.
        """
        st = self.state
        if not st.range_active or st.range_hi is None or st.range_lo is None:
            return

        # st.cts_threshold = float(st.range_hi) if self.struct_direction == 1 else float(st.range_lo)
        new_thr = float(st.range_hi) if self.struct_direction == 1 else float(st.range_lo)
        prev = st.cts_threshold
        if prev is not None and prev != new_thr:
            st.cts_threshold = new_thr

            # This is the ONLY source of CTS threshold change -> emit for zone expansion
            self._emit_cts_threshold_updated(
                i,
                new_thr,
                meta={"prev": None if prev is None else float(prev), "reason": "range_sync"},
            )

    def _get_cts0_tfb(self):
        """Lazily compute (and cache) the cycle-0 true-first-breakout
        decision for scan-from-start mode.

        Delegates to the ONE shared `find_true_first_breakout` routine over
        `[start_idx, effective_end]` against the handed `bos0_inner`
        threshold — the SAME call the unified probe made, so MS re-finds
        the identical CTS_0 by construction. Returns a `TrueFirstBreakout`
        or None (no qualifying breakout in the window — MS then establishes
        no cycle 0, writing NONE-state rows forward).
        """
        if not self._cts0_tfb_computed:
            from engine_v2.structure.true_first_breakout import (
                find_true_first_breakout,
            )
            self._cts0_tfb = find_true_first_breakout(
                self._bp,
                int(self.start_idx),
                int(self._effective_end),
                int(self.struct_direction),
                self.bos0_inner,
            )
            self._cts0_tfb_computed = True
        return self._cts0_tfb

    def _emit_cts_established(
        self, idx: int, price: float, *, cts_anchor_idx: int, meta: Optional[dict] = None
    ) -> None:
        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        # The CTS endpoint (a price location; `ev.price` is its price). `idx` is
        # the MOMENT (Plan E E4a; ARCHITECTURE "`ev.idx` convention"). int():
        # `_shift_meta_indices` shifts Python int only.
        meta2["cts_anchor_idx"] = int(cts_anchor_idx)
        assert int(idx) == meta2["confirmed_at"], (
            f"CTS_ESTABLISHED idx {idx} != confirmed_at {meta2['confirmed_at']} (ev.idx is the moment)")
        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="CTS_ESTABLISHED", price=price, meta=meta2)
        )
        self.state.cts_event = "CTS_ESTABLISHED"

    def _emit_cts_updated(self, idx: int, price: float, meta: Optional[dict] = None) -> None:
        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        # Raw path: `idx` = the processing candle, anchor and moment at once (no
        # meta keys). Pattern path: `idx` = the moment (Plan E E4c), the anchor in
        # meta `cts_anchor_idx`.
        if meta2["via"] != CTS_UPDATED_RAW_VIA:
            assert int(idx) == meta2["confirmed_at"] and meta2["cts_anchor_idx"] <= int(idx), (
                f"pattern-path CTS_UPDATED idx {idx} != confirmed_at {meta2.get('confirmed_at')} "
                f"or anchor {meta2.get('cts_anchor_idx')} past it (ev.idx is the moment)")
        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="CTS_UPDATED", price=price, meta=meta2)
        )
        self.state.cts_event = "CTS_UPDATED"
        self._feed_fib_tracker("on_cts_updated", self.events[-1], self._resolver_df())

    def _emit_cts_confirmed_once(
        self,
        idx: int,
        meta: Optional[dict] = None,
        confirmation_method: str = "pullback",
    ) -> None:
        st = self.state
        cts_anchor = st.cts.idx if st.cts is not None else None
        if cts_anchor is not None and st.confirmed_cts_anchor_idx == cts_anchor:
            return

        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)

        # ✅ add these
        meta2["confirmed_at"] = int(idx)                 # pullback candle (confirmation candle)
        meta2["cts_anchor_idx"] = int(cts_anchor) if cts_anchor is not None else None  # CTS being confirmed
        # confirmation_method: "pullback" (existing path) or "sd_zone_proximity" (new path)
        meta2["confirmation_method"] = str(confirmation_method)

        # Carry the CTS anchor's price on the event so chart consumers don't have
        # to fall back to the df's cts_price column (which is NaN at the CTS-
        # established candle's own row when confirmed_at > the CTS anchor — see the
        # sd_zone_proximity path that can fire 1–2 candles after CTS_ESTABLISHED).
        cts_price_val = float(st.cts.price) if st.cts is not None else None

        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="CTS_CONFIRMED", price=cts_price_val, meta=meta2)
        )
        st.confirmed_cts_anchor_idx = cts_anchor
        st.cts_confirmed_method = confirmation_method
        st.cts_confirmed_idx = int(idx)
        st.cts_event = "CTS_CONFIRMED"
        self._feed_fib_tracker("on_cts_confirmed", self.events[-1])

    def _emit_cts_reconfirmed(self, idx: int, meta: Optional[dict] = None) -> None:
        """Emit CTS_RECONFIRMED — fires when a valid pullback pattern fires
        AFTER CTS was already confirmed via sd zone proximity. Does not change
        the original CTS_CONFIRMED's idx or method; CTS zone metadata can use
        this event to upgrade its confirmation_method to "pullback" and record
        reconfirmed_idx (KL zone meta).
        """
        st = self.state
        cts_anchor = st.cts.idx if st.cts is not None else None

        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        meta2["confirmed_at"] = int(idx)
        meta2["cts_anchor_idx"] = int(cts_anchor) if cts_anchor is not None else None
        meta2["confirmation_method"] = "pullback"  # the upgrade method

        cts_price_val = float(st.cts.price) if st.cts is not None else None

        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="CTS_RECONFIRMED", price=cts_price_val, meta=meta2)
        )

    def _emit_bos_confirmed(
        self, idx: int, price: float, *, bos_anchor_idx: int, meta: Optional[dict] = None
    ) -> None:
        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        # The BOS endpoint (the swing extreme; `ev.price` is its price). `idx` is
        # the MOMENT (Plan E E4b; ARCHITECTURE "`ev.idx` convention"). int():
        # `_shift_meta_indices` shifts Python int only, and the degenerate
        # `_initial_bos_before_first_cts` branch passes the caller's type through.
        meta2["bos_anchor_idx"] = int(bos_anchor_idx)
        assert int(idx) == meta2["confirmed_at"], (
            f"BOS_CONFIRMED idx {idx} != confirmed_at {meta2['confirmed_at']} (ev.idx is the moment)")
        # The anchor is a location already SEEN at the moment (2026-09-28): an anchor
        # after its apply is not knowable yet (since PLAN_J J3 the cycle >= 1 window ends
        # at the CTS anchor <= the apply, its swap included, so no path is known to give one).
        # This guard does NOT keep the BOS before the cycle's CTS_ESTABLISHED in the anchor-keyed
        # processing order (`ef.processing_order_key`): a BOS anchor after the CTS anchor (both
        # <= the moment) still sorts after it — PLAN_I §9.2 F17; J3 removes the (ii) source, a
        # swapped window (the (i) shape) can still give one; the downstream dispatch raises
        # `FibEventOrderError` then (S2b).
        assert int(bos_anchor_idx) <= int(idx), (
            f"BOS_CONFIRMED anchor {bos_anchor_idx} after its moment {idx}")
        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="BOS_CONFIRMED", price=price, meta=meta2)
        )
        self.state.bos_event = "BOS_CONFIRMED"
        # MS state stays on the ANCHOR (PLAN_E §6.1): built from the param, not
        # from the emitted idx, so the E4b idx flip leaves it unchanged.
        self.state.bos = Point(idx=int(bos_anchor_idx), price=float(price))
        self.state.bos_threshold = float(price)

    def _feed_fib_tracker(self, handler: str, *args: Any) -> None:
        """Feed the embedded FibTracker one event as it is emitted (PLAN_I S5 / D5). Its RuntimeErrors pass through;
        any other error is re-raised as `EmbeddedFibTrackerError` (a RuntimeError — never swallowed by a sub
        geometry's narrow `except`)."""
        if self._fib_tracker is None:
            return
        try:
            getattr(self._fib_tracker, handler)(*args)
        except RuntimeError:
            raise
        except Exception as exc:
            ev = args[0]
            raise EmbeddedFibTrackerError(
                f"[market_structure] the embedded FibTracker failed on {ev.type} idx {int(ev.idx)} "
                f"(sid {ev.meta.get('structure_id')}, cycle {ev.meta.get('cycle_id')}): {exc!r}") from exc

    # ----------------------------
    # Zone proximity (Stage 1: BOS-only)
    # ----------------------------

    def _check_proximity_at_candle(self, i: int) -> Optional[Tuple[float, str]]:
        """Check if candle i wicks within proximity threshold of the closest
        sd-direction inner (BOS, or the cycle's POI inner = the IC pick of the
        embedded tracker's representative fib — no POI activation gate,
        `_refresh_poi_inners_for_cycle`). Returns (trigger_inner, zone_kind)
        on hit; None otherwise."""
        st = self.state
        if st.bos_inner_for_cycle is None:
            return None
        return _check_sd_proximity_at_candle(
            self.df,
            candle_idx=i,
            struct_direction=self.struct_direction,
            bos_inner=st.bos_inner_for_cycle,
            threshold=self._proximity_threshold,
            poi_inners=list(st.poi_inners_for_cycle) if st.poi_inners_for_cycle else None,
        )

    def _maybe_confirm_cts_via_proximity(self, i: int) -> None:
        """Per-candle CTS confirmation via sd zone proximity.

        Called from `_replay_step_no_patterns`, so it runs on every candle
        (anchor, back-fill, apply, fallthrough). Two gates are load-bearing —
        see LANDMINES "Dual CTS Proximity Confirmation" (the cycle-0 carve-out,
        on the structures `cycle0_proximity_blocked` names since PLAN_T T2, +
        Rule 1 narrow-gap gate).
        """
        st = self.state
        # Reversal is terminal: a step entered in the REVERSAL state must not confirm the CTS
        # or create a range. (Since PLAN_Y stage 2 S8 the reversal is decided LAST in its own
        # candle's step, so a proximity confirmation on that candle comes BEFORE the terminal.)
        if st.state == MarketState.REVERSAL:
            return
        if st.cts is None or st.bos_threshold is None:
            return
        cycle_gap_ok = (
            abs(float(st.cts.price) - float(st.bos_threshold))
            >= self._min_gap_threshold
        )
        if not (
            st.cts_phase == "EST_OR_UPD"
            and (st.cts_cycle_id > 0 or not self.cycle0_proximity_blocked)
            and cycle_gap_ok
            and st.bos_inner_for_cycle is not None
            and i > st.cts.idx
        ):
            return
        # PLAN_Y stage 2 S3b: the snapshot is the POI pick AS OF the candle it was asked on. A gap whose first gap
        # candle is the CTS anchor exists from the candle AFTER the anchor, so a snapshot asked on or before the
        # anchor (a raw CTS_UPDATED / a lag-0 CTS_ESTABLISHED: asked on the anchor itself) is asked again here, on
        # the first candle after the anchor that reads it — as of this candle. From then on it stands until the
        # next CTS move (MARKET_STRUCTURE_SPEC "Snapshot vs per-candle").
        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at <= st.cts.idx:
            self._refresh_poi_inners_for_cycle(int(i))
        hit = self._check_proximity_at_candle(i)
        if hit is None:
            return
        trigger_inner, zone_kind = hit
        self._fire_cts_confirmation_via_proximity(i, trigger_inner, zone_kind)

    def _refresh_poi_inners_for_cycle(self, moment: int) -> None:
        """Recompute the cycle's POI inner snapshot (Stage 2 — POI awareness of the proximity check). Called at
        CTS_ESTABLISHED (new cycle) and each CTS_UPDATED (CTS extended), after the event was fed to the embedded
        tracker.

        PLAN_I S5 (D5, Q7): the SAME fib decision as the drawn fib — the embedded tracker's representative fib of
        this cycle (`FibTracker.representative_fib`: the active latest cross, else the active single, else None),
        its IC pick's inner (a pattern's IC or a ranked one; `poi_inner_for_fib`, which also reads the frame's candle stamp on
        every call, a no-fib refresh included — PLAN_H PR1). The FIB's imbalance questions were asked at the fed
        event's MOMENT (the tracker's knowability cut, Plan F); the PICK's are asked as of `moment` (below). No tracker (direct construction) = no POI inner — the
        proximity check reads the BOS inner only.

        `moment` = the candle the snapshot is asked AS OF: the fed event's MOMENT (`ef.event_moment` — the pattern
        path's apply candle, the raw path's re-stepped candle, PLAN_K A14), or the first candle after the CTS anchor
        that reads a snapshot asked on or before the anchor (`_maybe_confirm_cts_via_proximity`, PLAN_Y stage 2
        S3b). The read runs the selection on the candles up to `moment` and the gaps formed by it, and builds the
        fib's IC reference from the tracker AT it (`poi_zones.poi_inner_for_fib`, inside its re-raising scope —
        PLAN_K A4 / §9 C01)."""
        st = self.state
        st.poi_inners_evaluated_at = int(moment)
        if self._fib_tracker is None:
            st.poi_inners_for_cycle = []
            return
        fib = self._fib_tracker.representative_fib(int(st.structure_id), int(st.cts_cycle_id))
        inner = self._poi_inner_for_fib(self._resolver_df(), fib, float(self._fib_tracker.config.fill_threshold),
                                        tracker=self._fib_tracker, evaluated_at=int(moment))
        st.poi_inners_for_cycle = [] if inner is None else [float(inner)]

    def _fire_cts_confirmation_via_proximity(
        self,
        candle_idx: int,
        trigger_inner: float,
        zone_kind: str,
    ) -> None:
        """Fire CTS_CONFIRMED via sd zone proximity. Mirrors the state
        transitions of pullback-based confirmation, including range creation
        with range_lo (sd=+1) / range_hi (sd=-1) seeded by the proximity
        candle's wick (Option B)."""
        st = self.state
        if st.cts_phase == "CONFIRMED":
            return  # already confirmed
        if st.cts is None:
            return  # no CTS to confirm

        # Emit event with method label
        self._emit_cts_confirmed_once(
            candle_idx,
            meta={
                "via": "sd_zone_proximity",
                "trigger_inner": float(trigger_inner),
                "zone_kind": str(zone_kind),
                "proximity_pips": int(self.proximity_pips),
            },
            confirmation_method="sd_zone_proximity",
        )
        st.cts_phase = "CONFIRMED"

        # Create range (Option B: range_lo = proximity candle's low for sd=+1)
        # Mirror the logic in _ensure_range_on_pullback's "create" branch.
        cts_price = float(st.cts.price)
        if not st.range_active:
            st.range_active = True
            st.range_start_idx = int(st.cts.idx)
            st.range_confirm_idx = int(candle_idx)
            if self.struct_direction == 1:
                st.range_hi = cts_price
                st.range_lo = float(self._l[candle_idx])
            else:
                st.range_lo = cts_price
                st.range_hi = float(self._h[candle_idx])
            self.events.append(
                StructureEvent(
                    idx=int(candle_idx),
                    category="RANGE",
                    type="RANGE_STARTED",
                    price=None,
                    meta={
                        # MS's range start = the CTS anchor (PLAN_N N5); the moment (== ev.idx)
                        "range_anchor_idx": int(st.range_start_idx),
                        "confirmed_at": int(candle_idx),
                        "reason": "proximity_created_range",
                        "cts_anchor_idx": int(st.cts.idx),
                        "cts_price": cts_price,
                        "proximity_apply_idx": int(candle_idx),
                        "hi": float(st.range_hi),
                        "lo": float(st.range_lo),
                        "structure_id": int(st.structure_id),
                        "struct_direction": int(self.struct_direction),
                    },
                )
            )
            # Proximity CREATED the range (prior state is provably BREAKOUT here:
            # gated on `not range_active`, and no pullback could have confirmed
            # without setting cts_phase=CONFIRMED, which blocks proximity). Set a
            # coherent RANGE state to match _finalize_range_candidate_offline and
            # _ensure_range_on_pullback. Dispatch eligibility is UNCHANGED — line
            # ~992 treats BREAKOUT and RANGE identically (both allow pullback +
            # breakout detection); only the no-create branch leaves state as-is.
            self._set_state(
                MarketState.RANGE,
                candle_idx,
                meta={"reason": "proximity_created_range"},
            )

        # Initialize cts_threshold (mirrors pullback path).
        # NOTE: do NOT reset bos_threshold here — see the matching note on the
        # pullback path and GOTCHAS "bos_threshold is reset to the ORIGINAL BOS".
        st.cts_threshold = cts_price
        # Sync cts_threshold to the live range bound, mirroring the pullback
        # path's inline _sync_thresholds_from_range(apply_idx) call. Without
        # this the proximity path lagged one candle (relied on the next
        # candle's _expand_range). No-op when proximity just created the range
        # (range bound == cts_price); only fires when the range already
        # expanded before confirmation.
        self._sync_thresholds_from_range(candle_idx)

        # Note: when proximity CREATES the range above, state is set to RANGE
        # (coherent with the pullback / offline-finalize paths). When the range
        # already existed, state is left unchanged. Either way pattern dispatch
        # is preserved — both pullback and breakout patterns remain eligible for
        # subsequent candles (line ~992 buckets BREAKOUT and RANGE together).

    def _emit_cts_threshold_updated(self, idx: int, price: float, meta: Optional[dict] = None, *,
                                    feed_fib: bool = True) -> None:
        # `feed_fib=False`: S9, `_trend_watch_read` - a lock released on the candle its set's breakout starts the
        # next cycle
        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="CTS_THRESHOLD_UPDATED", price=float(price), meta=meta2)
        )
        if feed_fib:
            self._feed_fib_tracker("on_cts_threshold_updated", self.events[-1], self._resolver_df())

    def _emit_bos_threshold_updated(self, idx: int, price: float, meta: Optional[dict] = None) -> None:
        meta2 = dict(meta or {})
        meta2["cycle_id"] = int(self.state.cts_cycle_id)
        meta2["structure_id"] = int(self.state.structure_id)
        meta2["struct_direction"] = int(self.state.struct_direction)
        self.events.append(
            StructureEvent(idx=idx, category="STRUCTURE", type="BOS_THRESHOLD_UPDATED", price=float(price), meta=meta2)
        )

    def _select_bos_on_breakout(self, breakout_apply_idx: int, cts_anchor_idx: int) -> tuple[int, float]:
        """
        Cycle >= 1 BOS: select the BOS anchor — the price extreme of the cycle's retracement window.

        Window selection — the start:
        - If a pullback fired for the just-completed cycle: last_pullback_pat_apply_idx.
        - Else if cycle was confirmed via sd zone proximity: cts_confirmed_idx (max
          retracement from the proximity candle on).
        - Neither: unreachable — a cycle >= 1 breakout needs the CTS CONFIRMED,
          and both confirmation paths set `cts_confirmed_idx`
          (`_emit_cts_confirmed_once`); raises (2026-09-28: the silent fallback
          to `_initial_bos_before_first_cts` returned the STRUCTURE's BOS_0).
        The end: the new cycle's CTS anchor `cts_anchor_idx` (PLAN_J J3, PLAN_I R9-2 (ii), F17 (ii)) — the
        retracement BEFORE the extreme the breakout reached, so the BOS never lies after its CTS (the anchor-keyed
        processing order needs the cycle's BOS first). Until J3 the end was `breakout_apply_idx`: a breakout whose
        extreme is not its apply candle could take a deeper pullback candle after the extreme (WAVES 301 / 572:
        BOS 44 after CTS 43). A CTS anchor BEFORE the window start (the F17 (i) shape — a cycle established on the
        previous cycle's CTS candle) raises: unreached since PLAN_J J2 (a new cycle must break the previous cycle's
        threshold at its apply; 0 in the 72,000-trial corpus). Until 2026-10-09 the window was swapped to
        `[cts_anchor_idx, start]`. A CTS anchor AT the window start is the one-candle window `[start, start]`.

        Returns (bos_anchor_idx, bos_price).
        """
        st = self.state

        # Determine search window start
        if st.pullback_fired_for_cycle and st.last_pullback_pat_apply_idx is not None:
            window_start = st.last_pullback_pat_apply_idx
        elif st.cts_confirmed_idx is not None:
            # Proximity-only confirmation — search from confirmed candle onward
            window_start = st.cts_confirmed_idx
        else:
            raise AssertionError(
                f"cycle >= 1 BOS at breakout apply {breakout_apply_idx} without a pullback or a "
                f"proximity confirmation (cts_phase={st.cts_phase!r})")

        s = int(window_start)
        e = int(cts_anchor_idx)
        if e < s:
            raise AssertionError(
                f"cycle >= 1 BOS at breakout apply {breakout_apply_idx}: the new CTS anchor {e} precedes the BOS "
                f"window start {s} (the F17 (i) shape, unreached since PLAN_J J2)")

        if self.struct_direction == 1:
            series = self._l[s : e + 1]
            # bos idx in positional coordinates
            rel = int(series.argmin())
            bos_anchor_idx = s + rel
            bos_price = float(series.min())
            return bos_anchor_idx, bos_price
        else:
            series = self._h[s : e + 1]
            rel = int(series.argmax())
            bos_anchor_idx = s + rel
            bos_price = float(series.max())
            return bos_anchor_idx, bos_price

    def _maybe_trigger_reversal(self, i: int) -> None:
        """
        Part 2 v1 reversal rule:
        - Once a BOS threshold exists, if price breaks it in the opposite direction by eps,
          mark REVERSAL and stop the run loop.
        """
        st = self.state
        if st.bos_threshold is None:
            return

        bos = float(st.bos_threshold)
        c = float(self._c[i])
        h = float(self._h[i])
        l = float(self._l[i])

        # Conservative check uses close; you can switch to wick-based later if desired.
        if self.struct_direction == 1:
            # Uptrend: reversal if close breaks below BOS by eps
            if c < bos - self.eps:
                self._set_state(MarketState.REVERSAL, i, meta={"reason": "bos_threshold_broken", "bos": bos})
        else:
            # Downtrend: reversal if close breaks above BOS by eps
            if c > bos + self.eps:
                self._set_state(MarketState.REVERSAL, i, meta={"reason": "bos_threshold_broken", "bos": bos})


    # ----------------------------
    # Pullback-side expansion decision
    # ----------------------------

    def _expanded_pullback_side(
        self,
        i: int,
        prev_hi: float | None = None,
        prev_lo: float | None = None,
    ) -> bool:
        st = self.state

        if not st.range_active or st.range_hi is None or st.range_lo is None:
            return False

        # ✅ Use previous bounds if provided, otherwise fall back to current
        hi = st.range_hi if prev_hi is None else prev_hi
        lo = st.range_lo if prev_lo is None else prev_lo

        if self.struct_direction == 1:
            return float(self._l[i]) < float(lo)
        return float(self._h[i]) > float(hi)

    # ----------------------------
    # Range threshold helpers
    # ----------------------------

    def _range_breakout_threshold(self) -> float:
        st = self.state
        if st.range_hi is None or st.range_lo is None:
            raise ValueError("[market_structure] range thresholds requested but range is not initialized")
        return float(st.range_hi) if self.struct_direction == 1 else float(st.range_lo)

    def _range_pullback_threshold(self) -> float:
        st = self.state
        if st.range_hi is None or st.range_lo is None:
            raise ValueError("[market_structure] range thresholds requested but range is not initialized")
        return float(st.range_lo) if self.struct_direction == 1 else float(st.range_hi)

    # ----------------------------
    # State + df writing
    # ----------------------------

    def _set_state(self, new_state: MarketState, i: int, meta: Optional[dict] = None) -> None:
        st = self.state

        # Uniform schema: always include effective_idx == idx (the candle the state change takes effect —
        # a moment on EVERY row since PLAN_N N3; until then a range confirmation overrode it with the range's
        # start, a location — that start is RANGE_STARTED's `range_anchor_idx`). Never overridden.
        m = dict(meta or {})
        assert "effective_idx" not in m, f"[market_structure] effective_idx is always the state-change idx ({i})"
        m["effective_idx"] = i

        # Reversal is terminal (MARKET_STRUCTURE_SPEC "Invariants"): nothing may leave it.
        # Every back-fill stops at the terminal candle, so this is a tripwire.
        assert not (st.state == MarketState.REVERSAL and new_state != MarketState.REVERSAL), (
            f"[market_structure] state left reversal at {i} -> {new_state.value}")

        if new_state != st.state:
            self.events.append(
                StructureEvent(
                    idx=i,
                    category="STATE",
                    type="STATE_CHANGED",
                    meta={
                        "from": st.state.value,
                        "to": new_state.value,
                        "structure_id": int(st.structure_id),
                        "struct_direction": int(self.struct_direction),
                        **m,
                    },
                )
            )
        st.state = new_state


    def _init_output_arrays(self, n: int) -> None:
        """Path 2b: preallocate the per-column output arrays. `_write_df_row`
        writes into these per candle; `run()` bulk-assigns them to the df at
        the end (one vectorized assignment per column instead of ~27 `df.at`
        scalar writes per candle). Created once per run.

        CRITICAL — init each array FROM the existing df column, NOT from fresh
        defaults. `compute_structure` chains MULTIPLE structures through the
        SAME df (`df2` is reassigned to each structure's run() output and fed to
        the next). The old per-row `df.at` writes only touched THIS structure's
        processed rows; a whole-column flush of default-filled arrays would
        clobber a PRIOR structure's rows back to defaults. Seeding from the df
        means rows this structure never processes flush back unchanged. For the
        first/only structure the df holds `_ensure_output_cols` defaults, so
        `to_numpy(dtype)` reproduces the schema defaults exactly (the `_OUT_*`
        dtypes match those defaults' post-write dtype — verified vs saved CSV).
        `.copy()` so per-candle writes never mutate the df in place pre-flush."""
        self._out: Dict[str, np.ndarray] = {}
        for c in _OUT_INT_NEG1 + _OUT_INT_ZERO:
            self._out[c] = self.df[c].to_numpy(dtype=np.int64).copy()
        for c in _OUT_FLOAT_NEG1 + _OUT_FLOAT_NAN:
            self._out[c] = self.df[c].to_numpy(dtype=np.float64).copy()
        for c in _OUT_OBJ_EMPTY:
            self._out[c] = self.df[c].to_numpy(dtype=object).copy()

    def _flush_output_arrays(self) -> None:
        """Path 2b: bulk-assign the per-column output arrays to df columns.
        Runs after the processing loop, BEFORE terminal reversal stamping +
        invariant checks (which read the df output columns)."""
        for col, arr in self._out.items():
            self.df[col] = arr

    def _ensure_output_cols(self) -> None:
        out = self.df
        # market_state
        if "market_state" not in out.columns:
            out["market_state"] = ""
        # range
        for c in ("range_active", "range_hi", "range_lo", "range_start_idx", "range_confirm_idx"):
            if c not in out.columns:
                out[c] = 0 if c == "range_active" else -1
        # thresholds (derived, but nice for debugging)
        for c in ("breakout_th", "pullback_th", "range_break_frac"):
            if c not in out.columns:
                out[c] = float("nan")
        # CTS/BOS columns
        for c in ("cts_idx", "cts_price", "cts_event", "bos_idx", "bos_price", "bos_event"):
            if c not in out.columns:
                out[c] = -1 if c.endswith("_idx") else ("" if c.endswith("_event") else float("nan"))
        # Part 2 extras
        for c in ("cts_cycle_id", "cts_threshold", "bos_threshold"):
            if c not in out.columns:
                out[c] = float("nan") if c.endswith("_threshold") else 0
        # Part 3 (C): trend progression / cycle stage debug
        for c in ("cycle_stage", "cts_phase_debug"):
            if c not in out.columns:
                out[c] = ""
        # Part 3 (B/D): reversal watch debug columns (for chart + invariants)
        for c in ("reversal_watch_active", "reversal_bos_th_frozen"):
            if c not in out.columns:
                if c == "reversal_watch_active":
                    out[c] = 0
                else:
                    out[c] = float("nan")
        # the watch set's tracker (PLAN_Y stage 2 S8): the edge as if no lock were in place, and the candle that
        # made it - set only while a set is open. (Until S8: two `pending_reversal_*` columns, which showed a
        # scheduled reversal BEFORE its candle; with sets a reversal is decided and applied on one candle.)
        if "watch_tracker" not in out.columns:
            out["watch_tracker"] = float("nan")
        if "watch_tracker_idx" not in out.columns:
            out["watch_tracker_idx"] = -1
        # structure
        for c in ("structure_id", "struct_direction"):
            if c not in out.columns:
                if c == "structure_id":
                    out[c] = -1
                else:
                    out[c] = 0
        # last breakout pat idx
        if "last_breakout_pat_apply_idx" not in out.columns:
            out["last_breakout_pat_apply_idx"] = -1


    def _write_df_row(self, i: int) -> None:
        # Path 2b: write into the preallocated per-column output arrays at
        # positional index `i` (bulk-assigned to df at end of run()). Mirrors
        # the prior per-row `self.df.at[row, col] = ...` writes 1:1 — same
        # values, same None->default handling.
        st = self.state
        out = self._out
        # prev_i mirrors the old `prev_row = index[i-1] if i>0 else row`: for
        # range_break_frac we read the PREVIOUS candle's range bounds (i>0),
        # or the just-written current row for i==0.
        prev_i = i - 1 if i > 0 else i

        out["market_state"][i] = st.state.value
        out["range_active"][i] = int(st.range_active)
        out["range_hi"][i] = float(st.range_hi) if st.range_hi is not None else float("nan")
        out["range_lo"][i] = float(st.range_lo) if st.range_lo is not None else float("nan")
        out["range_start_idx"][i] = int(st.range_start_idx) if st.range_start_idx is not None else -1
        out["range_confirm_idx"][i] = int(st.range_confirm_idx) if st.range_confirm_idx is not None else -1

        if st.range_active and st.range_hi is not None and st.range_lo is not None:
            out["breakout_th"][i] = self._range_breakout_threshold()
            out["pullback_th"][i] = self._range_pullback_threshold()
        else:
            out["breakout_th"][i] = float("nan")
            out["pullback_th"][i] = float("nan")

        out["cts_idx"][i] = int(st.cts.idx) if st.cts is not None else -1
        out["cts_price"][i] = float(st.cts.price) if st.cts is not None else float("nan")
        out["cts_event"][i] = st.cts_event
        out["cts_cycle_id"][i] = int(st.cts_cycle_id)
        out["cts_threshold"][i] = float(st.cts_threshold) if st.cts_threshold is not None else float("nan")
        out["bos_threshold"][i] = float(st.bos_threshold) if st.bos_threshold is not None else float("nan")

        # Part 3 (B/D): reversal watch debug (for chart + invariants)
        out["reversal_watch_active"][i] = int(st.reversal_watch_active)
        out["reversal_bos_th_frozen"][i] = (
            float(st.reversal_bos_th_frozen) if st.reversal_bos_th_frozen is not None else float("nan")
        )

        out["watch_tracker"][i] = float(st.watch_tracker) if st.watch_tracker is not None else float("nan")
        out["watch_tracker_idx"][i] = int(st.watch_tracker_idx) if st.watch_tracker_idx is not None else -1


        # ----------------------------
        # Part 3 (C): trend progression / cycle stage
        # ----------------------------
        out["cts_phase_debug"][i] = str(st.cts_phase)

        if st.cts is None:
            out["cycle_stage"][i] = "NONE"
        else:
            # If CTS is confirmed, we're in the "wait for next breakout" portion of the cycle.
            # Otherwise, we're still in the "wait for pullback confirmation" portion.
            out["cycle_stage"][i] = "SEEK_BREAKOUT" if st.cts_phase == "CONFIRMED" else "SEEK_PULLBACK"

        out["bos_idx"][i] = int(st.bos.idx) if st.bos is not None else -1
        out["bos_price"][i] = float(st.bos.price) if st.bos is not None else float("nan")
        out["bos_event"][i] = st.bos_event

        out["last_breakout_pat_apply_idx"][i] = (
            int(st.last_breakout_pat_apply_idx) if st.last_breakout_pat_apply_idx is not None else -1
        )

        # Debug: range body-break fraction on this candle (close-breaks only)
        # If candle CLOSE breaks above range_hi / below range_lo, compute the fraction of the
        # candle's real body that lies beyond the breached threshold.
        # NOTE: the old `is not None` guard on the prev range bounds was always
        # true (df values are never None post-_ensure_output_cols; array values
        # are never None either), so it's dropped — body runs unconditionally,
        # identical to before. prev bounds read from the arrays (range_hi/lo
        # default -1.0 on an unprocessed prev row, matching the int->float
        # upcast of the old df default).
        frac = float("nan")
        prev_hi = out["range_hi"][prev_i]
        prev_lo = out["range_lo"][prev_i]
        o = float(self._o[i])
        c = float(self._c[i])
        body_low = min(o, c)
        body_high = max(o, c)
        body_len = body_high - body_low

        if body_len > 0:
            # Close-break above / below range
            if c > float(prev_hi):
                th = float(prev_hi)
                above = max(0.0, body_high - max(th, body_low))
                frac = above / body_len
            elif c < float(prev_lo):
                th = float(prev_lo)
                below = max(0.0, min(th, body_high) - body_low)
                frac = below / body_len

        out["range_break_frac"][i] = frac

        # Clear one-candle event fields so they don't smear across rows
        st.cts_event = ""
        st.bos_event = ""

        # Structure ID + direction
        out["structure_id"][i] = int(st.structure_id)
        out["struct_direction"][i] = int(st.struct_direction)


    # ----------------------------
    # Week 5 (B): Invariant checks (df-level, low-noise)
    # ----------------------------

    def _check_invariants_df(self) -> None:
        df = self.df

        def _isnan(x) -> bool:
            try:
                return pd.isna(x)
            except Exception:
                return x != x

        # 1) Range bounds consistency when active
        if all(c in df.columns for c in ("range_active", "range_lo", "range_hi")):
            active = df["range_active"].astype(bool)
            lo = df["range_lo"].astype(float)
            hi = df["range_hi"].astype(float)

            bad = active & (lo > hi)
            if bad.any():
                i = int(bad.idxmax())
                raise AssertionError(f"[INV] range_lo > range_hi at idx={i}: lo={lo.loc[i]} hi={hi.loc[i]}")

        # 2) CTS confirmed rows must be coherent
        if all(c in df.columns for c in ("cts_event", "cts_phase_debug", "cycle_stage", "cts_idx", "cts_price")):
            conf = df["cts_event"].astype(str) == "CTS_CONFIRMED"
            if conf.any():
                bad_phase = conf & (df["cts_phase_debug"].astype(str) != "CONFIRMED")
                if bad_phase.any():
                    i = int(bad_phase.idxmax())
                    raise AssertionError(f"[INV] CTS_CONFIRMED but cts_phase_debug!=CONFIRMED at idx={i}")

                bad_stage = conf & (df["cycle_stage"].astype(str) != "SEEK_BREAKOUT")
                if bad_stage.any():
                    i = int(bad_stage.idxmax())
                    raise AssertionError(f"[INV] CTS_CONFIRMED but cycle_stage!=SEEK_BREAKOUT at idx={i}")

                bad_idx = conf & (df["cts_idx"].astype(int) < 0)
                if bad_idx.any():
                    i = int(bad_idx.idxmax())
                    raise AssertionError(f"[INV] CTS_CONFIRMED but cts_idx<0 at idx={i}")

                bad_price = conf & df["cts_price"].apply(_isnan)
                if bad_price.any():
                    i = int(bad_price.idxmax())
                    raise AssertionError(f"[INV] CTS_CONFIRMED but cts_price is NaN at idx={i}")

        # 3) BOS confirmed rows must be coherent
        if all(c in df.columns for c in ("bos_event", "bos_idx", "bos_price")):
            conf = df["bos_event"].astype(str) == "BOS_CONFIRMED"
            if conf.any():
                bad_idx = conf & (df["bos_idx"].astype(int) < 0)
                if bad_idx.any():
                    i = int(bad_idx.idxmax())
                    raise AssertionError(f"[INV] BOS_CONFIRMED but bos_idx<0 at idx={i}")

                bad_price = conf & df["bos_price"].apply(_isnan)
                if bad_price.any():
                    i = int(bad_price.idxmax())
                    raise AssertionError(f"[INV] BOS_CONFIRMED but bos_price is NaN at idx={i}")

        # 4) Reversal watch: frozen must exist; bos_threshold must not change while active
        if all(c in df.columns for c in ("reversal_watch_active", "reversal_bos_th_frozen", "bos_threshold")):
            active = df["reversal_watch_active"].astype(bool)

            if active.any():
                bad_frozen = active & df["reversal_bos_th_frozen"].apply(_isnan)
                if bad_frozen.any():
                    i = int(bad_frozen.idxmax())
                    raise AssertionError(f"[INV] reversal_watch_active but reversal_bos_th_frozen is NaN at idx={i}")

                bos = df["bos_threshold"].astype(float)
                bos_prev = bos.shift(1)
                prev_active = active.shift(1).fillna(False).astype(bool)
                active_b = active.astype(bool)
                # Only within ONE watch: the frozen barrier identifies the watch (MARKET_STRUCTURE_SPEC
                # "Invariants"; landing review of 52ac1e9 — back-to-back watches after an expiry's rewind,
                # a shape gone since F3b removed the expiry).
                # A pure tripwire since 2026-09-29: the one BOS write that can run during a watch (a new
                # cycle's BOS_CONFIRMED) ends the watch (`_end_watch_superseded_by_new_cycle`); the cycle-0
                # BOS_CONFIRMED cannot meet one (a watch needs a BOS, and there is none before cycle 0).
                frozen = df["reversal_bos_th_frozen"].astype(float)
                frozen_prev = frozen.shift(1)
                changed = active_b & prev_active & (frozen == frozen_prev) & (bos != bos_prev)
                if changed.any():
                    i = int(changed.idxmax())
                    raise AssertionError(
                        f"[INV] bos_threshold changed during reversal watch at idx={i}: prev={bos_prev.loc[i]} "
                        f"now={bos.loc[i]} (frozen {frozen.loc[i]})"
                    )

        # (Reversal is terminal: asserted at the source in `_set_state`. A df check
        # here could never fire — `run()` forward-stamps `market_state` from the
        # first reversal before calling this.)

    # ----------------------------
    # A new cycle ends an open reversal watch (placed below the invariant checks so the pandas
    # FutureWarning they emit keeps its line number: run.log stays byte-identical)
    # ----------------------------

    def _end_watch_superseded_by_new_cycle(self, apply_idx: int, meta: dict) -> dict:
        """A cycle >= 1 is being established at `apply_idx` (its BOS_CONFIRMED `meta` is passed in, returned).

        An open reversal watch froze the PREVIOUS cycle's BOS, which this cycle's BOS_CONFIRMED supersedes —
        the market made a new extreme instead of reversing (user decision 2026-09-29; MARKET_STRUCTURE_SPEC
        "A new cycle ends an open watch"). Whether a watch would reverse is decided only on a later candle (not
        knowable here), so every open watch of the set ends (`REVERSAL_WATCH_END`, outcome `superseded`); a later
        close beyond the NEW BOS opens a new watch. Traced on the BOS_CONFIRMED: `ended_watch_pattern_anchor_idx` = the ended watch's close-break
        candle (= its REVERSAL_WATCH_START idx; pattern realm, GLOSSARY "Naming Standard").
        No exception (user decision 2026-09-29, landing review of 2285232): a watch whose pattern succeeds ON this
        candle ends too — on that candle the new BOS (the pullback low, a window including the candle) is at
        or beyond its close, so that reversal could never have broken the current BOS. It needs a
        `one_maru_opposite` breakout whose small opposite candle also confirms the old pattern: a price gap, or a
        breakout candle ~20x the range-high-to-threshold distance. A watch that succeeded before this candle cannot
        exist (it would have reversed the structure, terminal).
        """
        st = self.state
        if not st.reversal_watch_active:
            return meta
        meta["ended_watch_pattern_anchor_idx"] = int(st.reversal_watch_start_idx)
        for s, lock in st.watch_set:
            self._emit_watch_end(apply_idx, s, lock, "superseded")
        self._clear_reversal_watch()
        return meta

    # ----------------------------
    # Convert events -> StructureLevel (for downstream consumers like KL zones)
    # ----------------------------

    def _events_to_structure_levels(self) -> List[StructureLevel]:
        """
        Keep the downstream interface stable: produce BOS/CTS levels list.
        We'll emit:
          - CTS: CTS_ESTABLISHED + CTS_UPDATED
          - BOS: BOS_CONFIRMED
        """
        levels: List[StructureLevel] = []
        t = pd.to_datetime(self.df[COL_TIME], utc=True)

        for ev in self.events:
            if ev.category != "STRUCTURE":
                continue
            if ev.type in ("CTS_ESTABLISHED", "CTS_UPDATED") and ev.price is not None:
                levels.append(
                    StructureLevel(
                        time=t.iloc[ef.cts_anchor_idx(ev)],  # the level's location (Q12)
                        kind="CTS",
                        direction=self.struct_direction,
                        price=float(ev.price),
                        meta={"event": ev.type, **(ev.meta or {})},
                    )
                )
            if ev.type == "BOS_CONFIRMED" and ev.price is not None:
                levels.append(
                    StructureLevel(
                        time=t.iloc[ef.bos_anchor_idx(ev)],  # the level's location (Q12)
                        kind="BOS",
                        direction=self.struct_direction,
                        price=float(ev.price),
                        meta={"event": ev.type, **(ev.meta or {})},
                    )
                )

        return levels

    # ----------------------------
    # Debug
    # ----------------------------
    def _dbg(self, msg: str) -> None:
        # Print only when debug is enabled
        if bool(getattr(self, "debug", False)):
            print(msg)
