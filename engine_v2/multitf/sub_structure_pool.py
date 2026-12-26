"""Sub-structure pool — Phase 2 (PART4_REFACTOR_SPEC.md §17, rev 2 2026-09-19).

The pool holds the two objects of the sub-structure model (§17.2):

- **`PooledStructure` = the unique sub** — one MS run + its cap-free geometry,
  identified by `(parent_path, sub_TF, direction, starting_idx)` with ABSOLUTE
  direction (§17.3). Two numbers: `pool_idx` = the creation index (the sweep's
  internal FK, never exported) and `sub_id` = the user-facing id, numbered by
  lifecycle START once the sweep has run (`number_subs_by_start`; PLAN_I R4-2 /
  R4-4 — None for a sub that never starts). NOT bound to a parent: it spans
  parent cycles and parent sids, and carries ONE real-time lifecycle
  `[start_idx, end_idx]` aggregated from its records (§17.5). This is what we
  trade on.
- **`TriggerRecord` = a triggered instance** of a unique sub — identity
  `(lens, parent_sid, parent_cycle_id, trigger_sub_sid)`, FK `pool_idx` during
  the sweep and `sub_id` after it (None only on a never-started sub's
  zero-length records), its OWN parent-bound lifecycle (§17.4) and the chart lens.
- **`UnresolvedTrigger`** — a trigger that produced no record (§17.7).

This module is the pure data model. It is deliberately free of pandas / MS /
chart imports so it can be unit-tested in isolation and depended on by the
sweep (`multitf/lifecycle_sweep.py`), the build layer (`entity_df_mutation`),
the orchestrator and the chart. The lifecycle *evaluation* — the ordered sweep
of §17.6 — lives in `lifecycle_sweep.py`; nothing here computes a lifecycle.

Landed by Plan C (`plans/PLAN_C_lifecycle_rewrite.md`). Rev 1's post-pass
(`finalize_lifecycles`: `start = min(trigger_dt)`, pool-wide `end = min(end ≥
max start)`) is gone — see LANDMINES "Sub-Structure Pool" entries and GOTCHAS
"A Lifecycle Floor That Lives in a Build Function Is Lost…" for why.

**One principle (§17 header):** lifecycle fields (`start_idx`, `end_idx`,
`trigger_end_idx`) are REAL-TIME; pattern/element fields (`starting_idx`,
`trigger_idx`, `probe_finalize_idx`) are HISTORICAL. Historical fields are
inputs to a lifecycle value, never used as one.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Set, Tuple

from engine_v2.structure import event_fields as ef


# --- Identity -----------------------------------------------------------------

class StructureKey(NamedTuple):
    """Pool identity for a unique sub structure (§17.3).

    `direction` is ABSOLUTE (+1 / -1) — dedup keys off the actual MS run, not the
    confluence/counter label (which lives on the record as `relative_dir` /
    `lens`). `parent_path` (not just parent TF) so an M5-under-counter can't
    collide with an M5-under-confluence. `starting_idx` is entity-absolute on
    the shared sub-TF frame.
    """
    parent_path: str
    sub_tf: str
    direction: int
    starting_idx: int


# Lens (chart) labels. A sub can appear on both.
LENS_CONFLUENCE = "confluence"
LENS_COUNTER = "counter"

# Named-trigger → lens mapping (§17.3). `reversal` is NOT here — it is
# sticky-per-chart (inherits the reversing record's lens), resolved by the caller.
_USE_CASE_LENS = {
    "first_confluence": LENS_CONFLUENCE,
    "subsequent_confluence": LENS_CONFLUENCE,
    "first_counter": LENS_COUNTER,
    "subsequent_counter": LENS_COUNTER,
}

# End-reason priority at an EQUAL idx (lower wins) — §17.4: reversal is the most
# structure-intrinsic cause, then the parent boundary, then a replacement. Used
# by the sweep's phase 3 (record end) and phase 4 (sub end tie-break).
_END_REASON_PRIORITY = {
    "reversal": 0,
    "parent_end": 1,
    "same_dir_replacement": 2,
}

# The unresolved-trigger reasons (§17.7).
UNRESOLVED_REASONS = frozenset(
    {"pending", "collapsed_parent_cycle", "probe_failed", "geometry_failed"}
)


def knowable_at_idx(ev) -> int:
    """The idx at which an event became KNOWN — the clip key for projecting a
    pooled structure into a lifecycle window (§17.9 / `project_to_window`).

    `BOS_CONFIRMED` / `CTS_ESTABLISHED` / `CTS_UPDATED`: `event_fields.event_moment`
    (their `confirmed_at`; a raw-path CTS_UPDATED's `ev.idx`) — all three were
    stamped at an ANCHOR that can precede that moment until Plan E E4a / E4b /
    E4c (CTS_ESTABLISHED / CTS_UPDATED keyed on the moment since Plan E E3b). Every
    other event: `ev.idx`. Clipping by knowable-at (not `ev.idx`) neutralizes
    the boundary-straddling case: an event whose anchor is inside the window but
    whose moment landed past it is correctly excluded.
    `REVERSAL_CANDIDATE` (PLAN_Y stage 2 S8): written when the reversal is decided, its `ev.idx` = the winning
    watch's first candle (pattern realm) — known from `meta["apply_idx"]` (the §17.12 limit, closed).
    """
    if ev.type in _KNOWABLE_AT_MOMENT_TYPES:
        return ef.event_moment(ev)
    if ev.type == "REVERSAL_CANDIDATE":
        return int(ev.meta["apply_idx"])
    return int(ev.idx)


# Event types keyed on `event_fields.event_moment` (Plan E E3b).
_KNOWABLE_AT_MOMENT_TYPES = frozenset({"BOS_CONFIRMED", "CTS_ESTABLISHED", "CTS_UPDATED"})


def resolve_lens(use_case: str, *, reversed_from_lens: Optional[str] = None) -> str:
    """Chart-lens for a trigger (§17.3) — THE lens rule (the `"confluence" in
    sub_path_id` substring test is retired).

    The four named variations map by `use_case`. A `reversal` trigger is
    sticky-per-chart: it inherits the lens of the record whose sub reversed
    (`reversed_from_lens` — required for `use_case == "reversal"`). A sub can end
    up on both charts when records of both lenses map to it; that union is
    computed at the `PooledStructure` level (`lenses()`), not here.
    """
    if use_case == "reversal":
        if reversed_from_lens is None:
            raise ValueError(
                "resolve_lens: reversal trigger requires reversed_from_lens "
                "(sticky-per-chart, §17.3)"
            )
        return reversed_from_lens
    lens = _USE_CASE_LENS.get(use_case)
    if lens is None:
        raise ValueError(f"resolve_lens: unknown use_case {use_case!r}")
    return lens


# --- Trigger record (§17.4) ---------------------------------------------------

@dataclass
class TriggerRecord:
    """A triggered INSTANCE of a unique sub (§17.4) with its own lifecycle.

    Identity `(lens, parent_sid, parent_cycle_id, trigger_sub_sid)`; FK
    `pool_idx` (the sub's creation index — the sweep's key; never exported) and
    `sub_id` (the sub's final, start-numbered id — None until
    `SubStructurePool.number_subs_by_start` runs at the sweep's end, and for good
    on a never-started sub's zero-length records, PLAN_I R4-4). Likewise
    `ended_by_pool_idx` (sweep-time) → `ended_by_sub_id` (final). All idxs
    entity-absolute M15, except `parent_bos_anchor_idx` (H1, FC only).

    Historical (never adjusted): `trigger_idx` (LOH of the parent trigger
    candle; native M15 for `reversal`), `probe_finalize_idx` (when THIS record's
    probe — the run keyed by (direction, initial input) — finalized; own run
    as-is, or the cached finalize on a probe-cache hit), `starting_idx` (= the
    sub's structural anchor), `parent_bos_anchor_idx` (FC only: the H1 BOS anchor),
    `probe_input_idx` (the M15 candle the probe started from).

    Real-time: `created_idx = max(trigger_idx, parent_floor_idx)` (a property) — the candle the record is CREATED
    on: its trigger has happened and its parent cycle exists (the user 2026-12-24, PLAN_Y §10.4: "the latest (max)
    between trigger candle and parent cycle's start"); the sweep processes the trigger there. KNOWN is not ACTIONABLE:
    `start_idx = max(probe_finalize_idx, trigger_idx,
    parent_floor_idx)` — the record's LIFECYCLE starts here (decisions can be made from here) and nothing earlier;
    `trigger_end_idx` = the first end condition (own reversal /
    same_dir_replacement / parent_end), or the sub's frozen end on a post-end
    re-trigger; `end_idx = max(trigger_end_idx, start_idx)`.

    Not frozen: the sweep writes the lifecycle fields in place (write-once).
    `source_trigger` is the originating `MultiTFTrigger` (opaque here; never
    exported) — it feeds `LowerTFResult.trigger` for the sub's projection when
    this is the sub's first live record.
    """
    # identity
    lens: str                        # LENS_CONFLUENCE | LENS_COUNTER
    parent_sid: int
    parent_cycle_id: int
    trigger_sub_sid: int             # per (lens, parent_sid, parent_cycle_id); creation-ordered
    # foreign keys
    sub_id: Optional[int]            # final (start-numbered) id; None until the sweep numbers the subs
    pool_idx: int                    # the sub's creation index — the sweep-time FK (NOT exported)
    # provenance (historical)
    trigger_type: str                # first_confluence | subsequent_confluence | first_counter
                                     # | subsequent_counter | reversal
    trigger_idx: int
    probe_finalize_idx: int
    probe_finalize_condition: str
    parent_bos_anchor_idx: Optional[int]
    probe_input_idx: Optional[int]   # the probe's M15 input (entity-absolute), every resolved type (PLAN_E E5·4b)
    starting_idx: int
    direction: int
    sub_tf: str
    relative_dir: str                # "confluence" iff direction == parent_sd(parent sid) else "counter"
    parent_floor_idx: int            # the floor that was applied (diagnostic)
    # lifecycle (real-time)
    start_idx: int
    source_trigger: Any = None
    trigger_end_idx: Optional[int] = None
    end_idx: Optional[int] = None
    end_reason: Optional[str] = None  # "reversal" | "same_dir_replacement" | "parent_end" | None
    ended_by_sub_id: Optional[int] = None    # final id of the replacer (set at numbering)
    # bookkeeping
    seq: int = 0                     # creation order (deterministic tie-break; never identity)
    extra_trigger_idxs: List[int] = field(default_factory=list)
    ended_by_pool_idx: Optional[int] = None  # the replacer's pool_idx — sweep-time (NOT exported)

    @property
    def created_idx(self) -> int:
        """The candle this record is created on in real time (PLAN_Y §10.4 / §10.8.3 S1): the later of its trigger
        candle and its parent cycle's floor. Derived, never stored — ONE formula; exported as a `_triggers.csv`
        column. `created_idx <= start_idx`; `seq` orders the records created on one candle."""
        return max(int(self.trigger_idx), int(self.parent_floor_idx))

    @property
    def is_zero_length(self) -> bool:
        """Defined on `trigger_end_idx`, NOT `end_idx`, so it is already correct
        in phases 1–2 of the idx at which the record is ended (phase 3 writes
        `end_idx` later the same idx). A zero-length record participates in
        nothing (§17.4) — it is logged only."""
        return self.trigger_end_idx is not None and self.trigger_end_idx <= self.start_idx

    def is_active_at(self, at_idx: int) -> bool:
        """Interval rule on `trigger_end_idx` (half-open `[start_idx,
        trigger_end_idx)`): the incumbent test of the sweep's phase 1."""
        if self.is_zero_length:
            return False
        if self.start_idx > int(at_idx):
            return False
        return self.trigger_end_idx is None or self.trigger_end_idx > int(at_idx)

    def is_live_at_reversal(self, reversal_idx: int) -> bool:
        """The successor-spawn rule (§17.5): a record whose parent ends AT `R`
        is still live *at* `R` (closed on the right, unlike `is_active_at`)."""
        if self.is_zero_length:
            return False
        if self.start_idx > int(reversal_idx):
            return False
        return self.trigger_end_idx is None or self.trigger_end_idx >= int(reversal_idx)

    @property
    def identity(self) -> Tuple[str, int, int, int]:
        return (self.lens, self.parent_sid, self.parent_cycle_id, self.trigger_sub_sid)

    @property
    def scope(self) -> Tuple[str, int, int]:
        """The `(lens, parent_sid, parent_cycle_id)` scope of `trigger_sub_sid`."""
        return (self.lens, self.parent_sid, self.parent_cycle_id)


# --- Unresolved trigger (§17.7) -----------------------------------------------

@dataclass(frozen=True)
class UnresolvedTrigger:
    """A trigger that produced no record — logged, never built. No `sub_id`, no
    `trigger_sub_sid`. `reason ∈ UNRESOLVED_REASONS`. Two inputs, one frame each
    (PLAN_E §9.2): `parent_input_idx` = the parent trigger's H1 input candle
    (`SweepTrigger.parent_input_idx`; every parent-triggered type — it seeds the
    probe only for `first_confluence`; None for `reversal`); `probe_input_idx` =
    the M15 input the resolver had mapped / co-sourced — a `ProbeFailure`'s, or the
    successful `ResolvedStart`'s on a `geometry_failed` row (None when it never got
    one — every `pending` / `collapsed_parent_cycle` row)."""
    lens: str
    parent_sid: int
    parent_cycle_id: int
    trigger_type: str
    trigger_idx: int
    direction: int
    parent_input_idx: Optional[int]  # H1 (the parent trigger's input candle)
    probe_input_idx: Optional[int]   # M15, entity-absolute (the resolver's input), or None
    reason: str
    detail: str


# --- Probe cache entry (§17.8) ------------------------------------------------

@dataclass(frozen=True)
class ProbeCacheEntry:
    """The full result of the first probe to finalize for a cache key
    `(parent_path, sub_tf, direction, initial_input_idx)` — the truth for every
    later probe of that key regardless of its `probe_end_idx` and reference
    zone (accepted approximation, §17.8)."""
    starting_idx: int
    finalize_idx: int
    finalize_condition: str
    bos0_inner: Optional[float]          # the FINAL iteration's BOS_0 threshold (moves on a reset)
    probe_end_idx: Optional[int]
    ref_inner: Optional[float] = None    # the reference zone's inner the probe was RUN against
                                         # (iteration 1's threshold) — the tripwire's comparand


# --- Pooled structure (§17.5) -------------------------------------------------

@dataclass
class PooledStructure:
    """A unique sub structure (§17.2/§17.5). Computed once; many records point
    at it. Identity is `key`; `pool_idx` is the global creation index (the
    sweep's key — log lines say `pool#k`); `sub_id` is the user-facing id,
    numbered by `(start_idx, pool_idx)` after the sweep — so sub x−1 has always
    started by sub x's start (PLAN_I R4-2) — and None for a sub that never
    starts (R4-4).

    `geometry` = `(bounded, slice_begin)` attached by the geometry builder
    (`entity_df_mutation.build_or_get_geometry`) — the natural-end MS run with
    run cap = the DATA EDGE, SLICE-LOCAL events/df + `slice_begin` for
    entity-absolute. Untyped here to keep this module pandas/MS-free.

    Lifecycle (real-time, set once by the sweep): `start_idx` = the first
    non-zero-length record's `start_idx`; `end_idx` per the §17.5 rule
    (`min` of record ends strictly `> max_start` over the records that EXIST
    at `t`); `end_reason` and `ended_by_pool_idx` (sweep-time) →
    `ended_by_sub_id` (final) = the WINNING record's — the replacer of a
    `same_dir_replacement` end, on whichever lens that record is (None for every
    other reason); `relative_dir_segments` = the §17.3 step function.
    """
    key: StructureKey
    pool_idx: int
    sub_id: Optional[int] = None         # set by `SubStructurePool.number_subs_by_start`
    geometry: Any = None
    natural_reversal_idx: Optional[int] = None
    bos0_inner: Optional[float] = None
    # The sub's cross-fib LIMIT (`zones.cross_cycle_fib.CrossFibLimit`, untyped here like `geometry`): computed
    # at the creating trigger's fire, before the geometry is built (PLAN_I R6-2 (a), §9.3 D2); its `from_sub_id`
    # is filled when the sweep numbers the subs. Set by the geometry builder on creation — never left None for
    # a built sub (`render_sub_projection` asserts it).
    cross_fib_limit: Any = None
    # The cycle-0 carve-out flag its geometry ran with (PLAN_T T2; set by `build_or_get_geometry` on creation from
    # its creating trigger — True only for the sub the main sid 0 cycle 0's first_confluence creates). Not exported.
    cycle0_proximity_blocked: bool = False
    records: List[TriggerRecord] = field(default_factory=list)
    # lifecycle (real-time; set once)
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None
    end_reason: Optional[str] = None
    ended_by_sub_id: Optional[int] = None     # final id of the replacer (set at numbering)
    relative_dir_segments: List[Tuple[int, str]] = field(default_factory=list)
    ended_by_pool_idx: Optional[int] = None   # the replacer's pool_idx — sweep-time

    # --- convenience accessors ---
    @property
    def parent_path(self) -> str:
        return self.key.parent_path

    @property
    def sub_tf(self) -> str:
        return self.key.sub_tf

    @property
    def direction(self) -> int:
        return self.key.direction

    @property
    def starting_idx(self) -> int:
        return self.key.starting_idx

    @property
    def dir_key(self) -> Tuple[str, str, int]:
        """`(parent_path, sub_tf, direction)` — informational grouping key."""
        return (self.key.parent_path, self.key.sub_tf, self.key.direction)

    def live_records(self) -> List[TriggerRecord]:
        """Non-zero-length records, creation order (§17.4: a zero-length record
        participates in nothing)."""
        return [r for r in self.records if not r.is_zero_length]

    def lenses(self) -> Set[str]:
        """Charts this sub renders on = union of its LIVE records' lenses
        (§17.5). A sub with no live record has no lens (logged, not rendered)."""
        return {r.lens for r in self.live_records()}

    def relative_dir_at(self, at_idx: int) -> Optional[str]:
        """Read the step function at `at_idx` (None before the first segment)."""
        cur: Optional[str] = None
        for from_idx, rd in self.relative_dir_segments:
            if int(from_idx) <= int(at_idx):
                cur = rd
            else:
                break
        return cur


# --- The pool (§17.2 / §17.8) -------------------------------------------------

class SubStructurePool:
    """Session-scoped store of unique sub structures + their records + the
    unresolved-trigger log + the probe cache.

    Single-entity storage: one pool holds every sub across both lenses and all
    parent cycles. `get_or_create` is the dedup interception point — the
    geometry builder calls it ONLY after a successful MS run (§17.7: a failed
    build creates no entry and consumes no `pool_idx`).

    Two id spaces (PLAN_I §9.3 D4): `pool_idx` (creation order) keys everything
    DURING the sweep (`get_by_pool_idx`); `sub_id` exists only after
    `number_subs_by_start` (`get_by_id`).
    """

    def __init__(self) -> None:
        self._by_key: Dict[StructureKey, PooledStructure] = {}
        self._by_pool_idx: Dict[int, PooledStructure] = {}
        self._by_id: Dict[int, PooledStructure] = {}     # filled by number_subs_by_start
        self._next_pool_idx = 0
        self._numbered = False
        self._next_tss: Dict[Tuple[str, int, int], int] = defaultdict(int)
        self._seq = 0
        self.unresolved: List[UnresolvedTrigger] = []
        self._probe_cache: Dict[Tuple[str, str, int, int], ProbeCacheEntry] = {}

    # --- structure dedup ---
    def get(self, key: StructureKey) -> Optional[PooledStructure]:
        return self._by_key.get(key)

    def get_or_create(self, key: StructureKey) -> Tuple[PooledStructure, bool]:
        """Return `(structure, created)`. `created` is True only on the first
        request for `key`; False on a dedup hit."""
        existing = self._by_key.get(key)
        if existing is not None:
            return existing, False
        assert not self._numbered, f"[pool] get_or_create({tuple(key)}) after the subs were numbered"
        s = PooledStructure(key=key, pool_idx=self._next_pool_idx)
        self._next_pool_idx += 1
        self._by_key[key] = s
        self._by_pool_idx[s.pool_idx] = s
        return s, True

    def get_by_pool_idx(self, pool_idx: int) -> PooledStructure:
        """The sub created `pool_idx`-th (KeyError if absent) — the sweep's lookup."""
        return self._by_pool_idx[int(pool_idx)]

    def get_by_id(self, sub_id: int) -> PooledStructure:
        """The sub with the FINAL `sub_id` (KeyError if absent, if the subs are
        not numbered yet, or for a never-started sub — it has none)."""
        return self._by_id[int(sub_id)]

    def all(self) -> List[PooledStructure]:
        """Structures in creation (`pool_idx`) order (deterministic)."""
        return sorted(self._by_key.values(), key=lambda s: s.pool_idx)

    def number_subs_by_start(self) -> List[Tuple[int, Optional[int]]]:
        """Give every sub its final `sub_id` (PLAN_I R4-2 / R4-4, §9.3 D4): the
        subs that STARTED (`start_idx` set), sorted by `(start_idx, pool_idx)`,
        get 0, 1, …; a never-started sub gets None. Every record takes its sub's
        id; `ended_by_sub_id` (on every record AND on every sub) = the final id
        of the sub `ended_by_pool_idx` names (None if that sub never started).
        Runs ONCE, after the sweep's last moment. Returns `[(pool_idx, sub_id)]`
        in `pool_idx` order."""
        assert not self._numbered, "[pool] number_subs_by_start ran twice"
        started = sorted(
            (s for s in self._by_key.values() if s.start_idx is not None),
            key=lambda s: (int(s.start_idx), s.pool_idx),
        )
        final_by_pool_idx: Dict[int, int] = {}
        for i, s in enumerate(started):
            s.sub_id = i
            final_by_pool_idx[s.pool_idx] = i
        for s in self._by_key.values():
            if s.start_idx is None:
                s.sub_id = None
            s.ended_by_sub_id = (final_by_pool_idx.get(s.ended_by_pool_idx)
                                 if s.ended_by_pool_idx is not None else None)
            for r in s.records:
                r.sub_id = s.sub_id
                r.ended_by_sub_id = (final_by_pool_idx.get(r.ended_by_pool_idx)
                                     if r.ended_by_pool_idx is not None else None)
        self._by_id = {s.sub_id: s for s in started}
        self._numbered = True
        return [(s.pool_idx, s.sub_id) for s in self.all()]

    # --- records ---
    def next_seq(self) -> int:
        """Global creation counter for records (the sweep's tie-break)."""
        v = self._seq
        self._seq += 1
        return v

    def next_trigger_sub_sid(self, lens: str, parent_sid: int, parent_cycle_id: int) -> int:
        """Starts at 0 per `(lens, parent_sid, parent_cycle_id)`; CONSUMES a value
        (call only when a trigger resolves to a NEW unique sub in that scope)."""
        scope = (lens, int(parent_sid), int(parent_cycle_id))
        v = self._next_tss[scope]
        self._next_tss[scope] = v + 1
        return v

    def add_record(self, rec: TriggerRecord) -> None:
        """Append a record to its sub (`sub.records` is the ONLY store — the
        scope queries below read through it, §4.3 step 7)."""
        self.get_by_pool_idx(rec.pool_idx).records.append(rec)

    def records_for(self, lens: str, parent_sid: int, parent_cycle_id: int) -> List[TriggerRecord]:
        """Every record in the `(lens, parent_sid, parent_cycle_id)` scope,
        INCLUDING zero-length ones, creation (`seq`) order. Callers filter."""
        scope = (lens, int(parent_sid), int(parent_cycle_id))
        return sorted(
            (r for s in self._by_key.values() for r in s.records if r.scope == scope),
            key=lambda r: r.seq,
        )

    def all_records(self) -> List[TriggerRecord]:
        """Every record across every sub, creation (`seq`) order."""
        return sorted(
            (r for s in self._by_key.values() for r in s.records), key=lambda r: r.seq,
        )

    def active_record(
        self, lens: str, parent_sid: int, parent_cycle_id: int, direction: int,
        at_idx: int, *, exclude: Optional[TriggerRecord] = None,
    ) -> Optional[TriggerRecord]:
        """The ≤1 record of `(lens, S, C, direction)` active at `at_idx` per the
        interval rule on `trigger_end_idx` (`TriggerRecord.is_active_at`).
        Asserts at most one (§17.4 invariant)."""
        cands = [
            r for r in self.records_for(lens, parent_sid, parent_cycle_id)
            if r is not exclude and r.direction == int(direction) and r.is_active_at(at_idx)
        ]
        assert len(cands) <= 1, (
            f"[pool] >1 active record for ({lens},{parent_sid},{parent_cycle_id},"
            f"dir={direction}) at {at_idx}: "
            f"{[(r.identity, f'pool#{r.pool_idx}', r.start_idx, r.trigger_end_idx) for r in cands]}"
        )
        return cands[0] if cands else None

    # --- probe cache (§17.8) ---
    def get_cached_probe(
        self, parent_path: str, sub_tf: str, direction: int, initial_input_idx: int,
    ) -> Optional[ProbeCacheEntry]:
        return self._probe_cache.get((parent_path, sub_tf, int(direction), int(initial_input_idx)))

    def record_probe(
        self, parent_path: str, sub_tf: str, direction: int, initial_input_idx: int,
        entry: ProbeCacheEntry,
    ) -> None:
        """First write wins. A same-key probe never runs twice (a hit skips the
        probe), so a second write with a DIFFERENT entry is a bug — assert."""
        k = (parent_path, sub_tf, int(direction), int(initial_input_idx))
        prev = self._probe_cache.get(k)
        if prev is None:
            self._probe_cache[k] = entry
            return
        assert prev == entry, (
            f"[probe_cache] second write for key {k} differs: had {prev}, got {entry}"
        )
