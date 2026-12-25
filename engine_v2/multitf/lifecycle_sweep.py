"""The lifecycle sweep — the sub-structure driver (PART4 §17.6, Plan C §4).

Replaces the Phase-1 two-entity cadence chain (`_ChainCursor` /
`build_two_entity_parent_cycle` / `build_parent_cycle_chain`). Every rule in
§17.4–§17.5 is monotone and write-once, so a priority-queue sweep over
MOMENTS is provably identical to iterating candle-by-candle (the real
per-candle driver is Phase 3; this step body is that loop body).

Pure orchestration: the probe, the geometry build and the reversal handoff are
INJECTED callables so the predicted-table test can stub them. This module
imports no pandas / MS / chart code.

Moments and phases — at each idx, phases run in this order, each to completion
before the next (start-before-end at the same idx is LOAD-BEARING: it is what
keeps a sub continuous across a same-candle handover under the strict `>`
filter of §17.5):

| phase | moment            | action                                                        |
|-------|-------------------|---------------------------------------------------------------|
| 0     | TRIGGER_FIRE /    | resolve (collapsed check → probe → geometry) → create record |
|       | REVERSAL_SPAWN    | → queue its RECORD_START and any end already known            |
| 1     | RECORD_START      | freeze zero-length if the sub already ended BEFORE this idx;  |
|       |                   | else mark active + queue a same_dir_replacement candidate     |
|       |                   | for the same-lens incumbent (different sub)                   |
| 2     | SUB_START         | set sub.start_idx if unset and a live record started here     |
| 3     | RECORD_END        | apply the highest-priority end entry at this idx (of equal    |
|       |                   | ones the LAST queued: the replacer that survives, PLAN_V      |
|       |                   | 8b); entries for an already-ended record are stale, dropped   |
| 4     | SUB_END           | re-evaluate the §17.5 end rule for every sub touched here     |
| 5     | PROXIMITY_TICK    | (PLAN_R step 2, when a `proximity` driver is injected) one    |
|       |                   | per non-collapsed parent cycle and H1 candle h of its scan,   |
|       |                   | at LOH(h − 1): every moment ≤ LOH(h − 1) is processed, so the |
|       |                   | driver reads the pool as "known before candle h opens"; it    |
|       |                   | steps the cycle's proximity scan and returns the new          |
|       |                   | subsequent_* triggers, queued at FIRE of LOH(h) (the future)  |

Order within a phase: TRIGGER_FIRE by `(lens_rank, type_rank,
trigger_event_idx)` (confluence before counter, `first_*` before
`subsequent_*` — today's cadence order; the second trigger's sibling read at
`hi = t` inclusive can see the first's sub); REVERSAL_SPAWN sorts BEFORE
TRIGGER_FIRE at the same idx (the successor must exist before an H1 trigger at
that candle runs its sibling read); every other moment orders by record `seq`;
PROXIMITY_TICKs by `(S, C, h)`. The heap is idx-monotone: a moment is never
queued in the past (asserted).

Ids (PLAN_I §9.3 D4): DURING the sweep a sub is keyed by its creation index
`pool_idx` (every order key, record FK, replacement link and log line —
`pool#k`); after the last moment `_after_sweep` numbers the subs by lifecycle
START (`SubStructurePool.number_subs_by_start` — `(start_idx, pool_idx)` → 0,
1, …; a never-started sub gets no `sub_id`) before any assert, so every
`SweepResult` consumer sees the final ids.

Logging (stdout, greppable — the `/compare` skill greps
`error|warning|skipping|unavailable|degenerate|collapsed|pending|no sid|retry`): `[sweep] fire …`,
`[sweep] record …`, `[sweep] replace …`, `[sweep] spawn …`, `[sweep] sub_end …`,
`[sweep] UNRESOLVED (skipping) reason=…`, `[sweep] number pool#k -> sub_id=…`.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from engine_v2.multitf.parent_tables import ParentTables
from engine_v2.multitf.sub_structure_pool import (
    LENS_CONFLUENCE,
    LENS_COUNTER,
    PooledStructure,
    StructureKey,
    SubStructurePool,
    TriggerRecord,
    UnresolvedTrigger,
    _END_REASON_PRIORITY,
)


# --- Inputs / outputs ---------------------------------------------------------

@dataclass(frozen=True)
class SweepTrigger:
    """One H1-derived (or sweep-synthesised reversal) trigger, already
    lens-tagged (`resolve_lens`) and LOH-mapped (`trigger_idx`)."""
    lens: str
    parent_sid: int
    parent_cycle_id: int
    trigger_type: str            # first_confluence | subsequent_confluence | first_counter
                                 # | subsequent_counter | reversal
    trigger_idx: int             # LOH(trigger_event_idx); native M15 for reversal
    direction: int               # lower_sd
    trigger_event_idx: int       # H1 idx (order key); == trigger_idx for reversal
    source: Any = None           # the MultiTFTrigger (opaque)
    pending: bool = False        # first_confluence with status != "finalized"
    parent_input_idx: Optional[int] = None  # the parent trigger's H1 input candle (the four parent-triggered
                                            # types; seeds the probe only for first_confluence); None for reversal

    @property
    def cycle(self) -> Tuple[int, int]:
        return (int(self.parent_sid), int(self.parent_cycle_id))


class ResolvedStart(NamedTuple):
    """A resolver's success value (§5.2: the four-tuple + `finalize_condition`)."""
    starting_idx: int
    parent_bos_anchor_idx: Optional[int]   # FC only: the H1 BOS anchor that seeded the probe (PLAN_E Q4)
    bos0_inner: Optional[float]
    finalize_idx: int
    finalize_condition: str
    probe_input_idx: Optional[int] = None   # the probe's initial input (M15, entity-absolute) — exported as
                                            # TriggerRecord.probe_input_idx (E5·4b); every production resolver sets it
    cache_hit: bool = False


class ProbeFailure(NamedTuple):
    """A resolver's failure value (`None` is accepted too). `probe_input_idx` is
    the M15 input (entity-absolute) the resolver had mapped / co-sourced before it
    failed, or None — never an H1 value (PLAN_E §9.2)."""
    detail: str
    probe_input_idx: Optional[int] = None


@dataclass
class SweepResult:
    pool: SubStructurePool
    unresolved: List[UnresolvedTrigger]
    spawned: List[SweepTrigger] = field(default_factory=list)


# --- Ordering -----------------------------------------------------------------

_PHASE_FIRE, _PHASE_RECORD_START, _PHASE_SUB_START, _PHASE_RECORD_END, _PHASE_SUB_END, _PHASE_PROXIMITY = range(6)
_KIND_REVERSAL_SPAWN, _KIND_TRIGGER_FIRE = 0, 1     # spawn sorts before fire at the same idx

_LENS_RANK = {LENS_CONFLUENCE: 0, LENS_COUNTER: 1}
_TYPE_RANK = {
    "first_confluence": 0, "first_counter": 0,
    "subsequent_confluence": 1, "subsequent_counter": 1,
    "reversal": 2,
}


def cycle0_proximity_blocked_for(trigger_type: str, parent_cycle: Tuple[int, int], parent_path: str) -> bool:
    """The cycle-0 carve-out's sub (PLAN_T T2, the user 2026-10-27): True ONLY for the first_confluence of the
    main sid 0 cycle 0 — its probe input is the main sid 0's BOS_0 anchor, the trading-open BOS_0 the main sid 0
    keeps the carve-out for; its probe and the sub it creates then never confirm cycle 0 by proximity. Every other
    trigger's cycle 0 is guarded by the narrow-gap gate alone. Keyed on what the sub IS, not on `sub_id == 0`."""
    return (trigger_type == "first_confluence" and tuple(parent_cycle) == (0, 0)
            and parent_path == "H1.main")


def _fire_order_key(t: SweepTrigger) -> Tuple[int, int, int]:
    return (
        _LENS_RANK.get(t.lens, 9),
        _TYPE_RANK.get(t.trigger_type, 9),
        int(t.trigger_event_idx),
    )


# --- The sweep ----------------------------------------------------------------

class _Sweep:
    def __init__(
        self,
        *,
        pool: SubStructurePool,
        tables: ParentTables,
        resolve_start: Callable[..., Any],            # (trigger, hi, *, cycle0_proximity_blocked)
        build_geometry: Callable[..., Optional[Tuple[PooledStructure, bool]]],
        # (key, bos0_inner, cross_fib_limit, *, cycle0_proximity_blocked)
        resolve_reversal: Callable[[PooledStructure, int, int], Any],
        resolve_cross_fib_limit: Callable[[SweepTrigger, int, Optional[PooledStructure]], Any],
        synth_reversal_trigger: Callable[[Any, int, int], Any],
        parent_path: str,
        sub_tf: str,
        log: Callable[[str], None],
        proximity: Any = None,
        check_probe_sub_consistency: Optional[Callable[[SweepTrigger, Any, PooledStructure], None]] = None,
    ) -> None:
        self.pool = pool
        self.check_probe_sub_consistency = check_probe_sub_consistency
        self.proximity = proximity
        self.tables = tables
        self.resolve_start = resolve_start
        self.build_geometry = build_geometry
        self.resolve_reversal = resolve_reversal
        self.resolve_cross_fib_limit = resolve_cross_fib_limit
        self.synth_reversal_trigger = synth_reversal_trigger
        self.parent_path = parent_path
        self.sub_tf = sub_tf
        self.log = log
        self._heap: List[tuple] = []
        self._push_counter = 0
        self._cur_idx: Optional[int] = None
        self._cur_phase: int = -1
        self._active: Set[int] = set()              # record seqs currently active
        self._touched: Set[int] = set()             # pool_idxs touched at the current idx
        self.spawned: List[SweepTrigger] = []
        self._by_seq: Dict[int, TriggerRecord] = {}

    # --- heap ---
    def _push(self, idx: int, phase: int, order: tuple, payload: Any) -> None:
        idx = int(idx)
        if self._cur_idx is not None:
            assert (idx, phase) >= (self._cur_idx, self._cur_phase), (
                f"[sweep] moment queued in the past: ({idx},{phase}) while at "
                f"({self._cur_idx},{self._cur_phase})"
            )
        self._push_counter += 1
        heapq.heappush(self._heap, (idx, phase, tuple(order), self._push_counter, payload))

    def _fire_idx(self, t: SweepTrigger) -> int:
        """The moment a trigger is PROCESSED = the candle its record is created on (`TriggerRecord.created_idx`,
        PLAN_Y §10.4 / §10.8.3 S1): the later of its trigger candle and its parent cycle's floor — a trigger of a
        dated-back parent cycle is not processed before that cycle exists. A trigger that creates nothing (no such
        cycle / a collapsed cycle) is logged at its trigger candle, as before."""
        S, C = t.cycle
        if not self.tables.has_cycle(S, C) or self.tables.is_collapsed(S, C):
            return int(t.trigger_idx)
        return max(int(t.trigger_idx), int(self.tables.floor(S, C)))

    # --- entry ---
    def run(self, triggers: List[SweepTrigger]) -> None:
        for t in triggers:
            self._push(self._fire_idx(t), _PHASE_FIRE, (_KIND_TRIGGER_FIRE,) + _fire_order_key(t),
                       ("fire", t))
        if self.proximity is not None:
            for idx, order, payload in self.proximity.initial_ticks():
                self._push(idx, _PHASE_PROXIMITY, tuple(order), ("prox_tick", payload))
        last_idx: Optional[int] = None
        while self._heap:
            idx, phase, _order, _n, payload = heapq.heappop(self._heap)
            if last_idx is not None:
                assert idx >= last_idx, f"[sweep] heap popped {idx} after {last_idx}"
            if idx != last_idx:
                self._touched = set()
            last_idx = idx
            self._cur_idx, self._cur_phase = idx, phase
            kind = payload[0]
            if kind == "fire":
                self._phase0_fire(payload[1], idx)
            elif kind == "spawn":
                self._phase0_spawn(payload[1], idx)
            elif kind == "record_start":
                self._phase1_record_start(payload[1], idx)
            elif kind == "sub_start":
                self._phase2_sub_start(payload[1], idx)
            elif kind == "record_end":
                rec = payload[1]
                entries = [(idx, payload[2], payload[3])]
                # Every RECORD_END entry for this record at this idx is adjacent
                # in pop order (same idx / phase / seq) — drain them and apply once.
                while (self._heap and self._heap[0][0] == idx
                       and self._heap[0][1] == _PHASE_RECORD_END
                       and self._heap[0][4][0] == "record_end"
                       and self._heap[0][4][1] is rec):
                    _i, _p, _o, _n, pl = heapq.heappop(self._heap)
                    entries.append((idx, pl[2], pl[3]))
                self._phase3_record_end(rec, idx, entries)
            elif kind == "sub_end":
                self._phase4_sub_end(payload[1], idx)
            elif kind == "prox_tick":
                self._phase5_proximity_tick(payload[1], idx)
            else:  # pragma: no cover
                raise AssertionError(f"[sweep] unknown moment {kind}")
        self._after_sweep()

    # --- phase 0 ---
    def _unresolved(self, t: SweepTrigger, reason: str, detail: str,
                    probe_input_idx: Optional[int] = None) -> None:
        # One frame per column (PLAN_E §9.2): H1 from the trigger, M15 only from the
        # resolver — no cross-frame fallback.
        u = UnresolvedTrigger(
            lens=t.lens, parent_sid=int(t.parent_sid), parent_cycle_id=int(t.parent_cycle_id),
            trigger_type=t.trigger_type, trigger_idx=int(t.trigger_idx), direction=int(t.direction),
            parent_input_idx=(int(t.parent_input_idx) if t.parent_input_idx is not None else None),
            probe_input_idx=(int(probe_input_idx) if probe_input_idx is not None else None),
            reason=reason, detail=detail,
        )
        self.pool.unresolved.append(u)
        self.log(
            f"[sweep] UNRESOLVED (skipping) reason={reason} lens={t.lens} "
            f"parent=({t.parent_sid},{t.parent_cycle_id}) type={t.trigger_type} "
            f"trigger_idx={t.trigger_idx} detail={detail}"
        )

    def _phase0_fire(self, t: SweepTrigger, idx: int) -> None:
        self.log(
            f"[sweep] fire lens={t.lens} parent=({t.parent_sid},{t.parent_cycle_id}) "
            f"type={t.trigger_type} trigger_idx={t.trigger_idx} dir={t.direction}"
        )
        if t.pending:
            # A first_confluence whose parent CTS is not confirmed yet: its own probe has no bound, but a DUPLICATE of
            # a known probe is known at the trigger (PLAN_Y stage 2, S2 — the probe cache's key needs only the
            # trigger). The resolver is asked only when the record could be created (the cycle exists, not collapsed).
            S, C = t.cycle
            if self.tables.has_cycle(S, C) and not self.tables.is_collapsed(S, C):
                known = self.resolve_start(t, int(t.trigger_idx), cycle0_proximity_blocked=cycle0_proximity_blocked_for(
                    t.trigger_type, t.cycle, self.parent_path))
                if isinstance(known, ResolvedStart):
                    assert known.cache_hit, f"[sweep] {t.cycle}@{t.trigger_idx}: a probe ran without its bound"
                    self.log(
                        f"[sweep] fire parent=({t.parent_sid},{t.parent_cycle_id}) trigger_idx={t.trigger_idx}: "
                        f"the parent CTS is not confirmed yet, a duplicate of a known probe - recorded at its trigger"
                    )
                    self._resolve_and_record(t, idx, resolved=known)
                    return
            self._unresolved(t, "pending", "first_confluence probe not finalized")
            return
        self._resolve_and_record(t, idx)

    def _phase0_spawn(self, sub: PooledStructure, R: int) -> None:
        live = [r for r in sub.records if r.is_live_at_reversal(R)]
        if not live:
            self.log(
                f"[sweep] spawn pool#{sub.pool_idx} R={R}: no live record at R — reversal inert"
            )
            return
        for r in live:
            src = self.synth_reversal_trigger(r.source_trigger, -int(sub.direction), int(R))
            t = SweepTrigger(
                lens=r.lens, parent_sid=r.parent_sid, parent_cycle_id=r.parent_cycle_id,
                trigger_type="reversal", trigger_idx=int(R), direction=-int(sub.direction),
                trigger_event_idx=int(R), source=src, pending=False, parent_input_idx=None,
            )
            self.spawned.append(t)
            self.log(
                f"[sweep] spawn pool#{sub.pool_idx} R={R} from record {r.identity} "
                f"-> reversal trigger lens={t.lens} dir={t.direction}"
            )
            self._resolve_and_record(t, R, reversing_sub=sub)

    def _resolve_and_record(self, t: SweepTrigger, idx: int,
                            reversing_sub: Optional[PooledStructure] = None,
                            resolved: Optional["ResolvedStart"] = None) -> None:
        S, C = t.cycle
        # 1. collapsed parent cycle → log, don't build (no probe, no MS).
        assert self.tables.has_cycle(S, C), (
            f"[sweep] trigger {t.trigger_type} in ({S},{C}) has no parent CTS_ESTABLISHED"
        )
        if self.tables.is_collapsed(S, C):
            self._unresolved(
                t, "collapsed_parent_cycle",
                f"floor {self.tables.floor(S, C)} >= end {self.tables.end(S, C)}",
            )
            return
        # The cycle-0 carve-out flag (PLAN_T T2): evaluated ONCE here, handed to the probe and to the geometry.
        blocked = cycle0_proximity_blocked_for(t.trigger_type, t.cycle, self.parent_path)
        # 2. probe (the cache lives inside the resolver).
        if resolved is not None:                  # already asked (`_phase0_fire`'s duplicate at the trigger)
            res = resolved
        elif t.trigger_type == "reversal":
            assert reversing_sub is not None
            res = self.resolve_reversal(reversing_sub, int(idx), int(t.direction))
        else:
            res = self.resolve_start(t, int(t.trigger_idx), cycle0_proximity_blocked=blocked)
        if res is None:
            self._unresolved(t, "probe_failed", "resolver returned None")
            return
        if isinstance(res, ProbeFailure):
            self._unresolved(t, "probe_failed", res.detail, res.probe_input_idx)
            return
        assert isinstance(res, ResolvedStart), f"[sweep] bad resolver result {res!r}"
        finalize_idx = int(res.finalize_idx)
        if t.trigger_type not in ("first_confluence", "reversal") and not res.cache_hit:
            # §5.2: sibling types are Phase-1 probes bounded at hi = trigger_idx →
            # finalize == trigger_idx by construction (a cache hit inherits an
            # earlier finalize and is exempt).
            assert finalize_idx == int(t.trigger_idx), (
                f"[sweep] {t.trigger_type} finalize_idx={finalize_idx} != trigger_idx={t.trigger_idx}"
            )
        # The record's real-time start — ONE formula for the record (step 5) and the sub's cross-fib limit.
        floor = int(self.tables.floor(S, C))
        assert int(idx) >= max(int(t.trigger_idx), floor), (
            f"[sweep] {t.trigger_type} trigger {t.cycle}@{t.trigger_idx} processed at {idx}, before its record can be "
            f"created (parent floor {floor})"
        )
        record_start = max(finalize_idx, int(t.trigger_idx), floor)
        # 3. geometry — build first, pool entry only on success. On a MISS the sub's cross-fib limit `P` is
        #    computed first, from THIS trigger at its record's start (PLAN_I R6-2 (a)): the sub's MS run
        #    happens here, at its first trigger's fire.
        key = StructureKey(self.parent_path, self.sub_tf, int(t.direction), int(res.starting_idx))
        miss = self.pool.get(key) is None
        limit = self.resolve_cross_fib_limit(t, record_start, reversing_sub) if miss else None
        built = self.build_geometry(key, res.bos0_inner, limit,
                                    cycle0_proximity_blocked=(blocked if miss else None))
        if built is None:
            self._unresolved(t, "geometry_failed", f"no geometry for key {tuple(key)}",
                             res.probe_input_idx)
            return
        sub, created = built
        if blocked and (res.cache_hit or not created):
            # The premise: the main's earliest trigger creates the carve-out's sub with its own probe (PLAN_T §3.2).
            self.log(
                f"WARNING [sweep] the cycle-0 carve-out's first_confluence {t.cycle}@{t.trigger_idx} did not create "
                f"its sub: cache_hit={res.cache_hit} created={created} pool#{sub.pool_idx} key={tuple(key)}"
            )
        if created:
            assert sub.cross_fib_limit is limit and limit is not None, (
                f"[sweep] pool#{sub.pool_idx} built without its cross-fib limit")
            self.log(
                f"[sweep] cross_fib_limit pool#{sub.pool_idx} P={limit.price} source={limit.source} "
                f"from=" + (f"pool#{limit.from_pool_idx}" if limit.from_pool_idx is not None else "None")
                + f" (trigger {t.trigger_type}@{t.trigger_idx}, record start {record_start})"
                + (f" moves={len(limit.price_moves)}" if limit.price_moves else "")   # PLAN_M: a moving P
            )
        if created and sub.natural_reversal_idx is not None:
            R = int(sub.natural_reversal_idx)
            if R > int(idx):
                self._push(R, _PHASE_FIRE, (_KIND_REVERSAL_SPAWN, sub.pool_idx), ("spawn", sub))
            # R <= idx: reversed before this trigger — nothing to spawn (no record
            # can be live at R); step 6 makes this record zero-length.
        if created and self.check_probe_sub_consistency is not None:
            # The probe that decided this sub's start vs the sub's own run (PLAN_T T1; log only).
            self.check_probe_sub_consistency(t, res, sub, log=self.log)
        if (not created and res.bos0_inner is not None and sub.bos0_inner is not None
                and abs(float(sub.bos0_inner) - float(res.bos0_inner)) > 1e-9):
            self.log(
                f"WARNING [sweep] bos0_inner mismatch on pool#{sub.pool_idx} key={tuple(key)}: "
                f"pool={sub.bos0_inner} probe={res.bos0_inner} (keeping the first)"
            )
        # 4. same (lens, parent) → same record: absorb.
        existing = [r for r in self.pool.records_for(t.lens, S, C) if r.pool_idx == sub.pool_idx]
        if existing:
            existing[0].extra_trigger_idxs.append(int(t.trigger_idx))
            self.log(
                f"[sweep] record {existing[0].identity} absorbs trigger {t.trigger_type}@{t.trigger_idx}"
            )
            return
        # 5. the record.
        parent_sd = self.tables.parent_sd.get(S)
        assert parent_sd is not None, f"[sweep] no parent_sd for sid {S}"
        rec = TriggerRecord(
            lens=t.lens, parent_sid=S, parent_cycle_id=C,
            trigger_sub_sid=self.pool.next_trigger_sub_sid(t.lens, S, C),
            sub_id=None, pool_idx=sub.pool_idx,      # sub_id: numbered after the sweep (D4)
            trigger_type=t.trigger_type, trigger_idx=int(t.trigger_idx),
            probe_finalize_idx=finalize_idx,
            probe_finalize_condition=str(res.finalize_condition),
            parent_bos_anchor_idx=(int(res.parent_bos_anchor_idx)
                                  if res.parent_bos_anchor_idx is not None else None),
            probe_input_idx=(int(res.probe_input_idx)
                             if res.probe_input_idx is not None else None),
            starting_idx=int(sub.starting_idx), direction=int(sub.direction), sub_tf=self.sub_tf,
            relative_dir=("confluence" if int(t.direction) == int(parent_sd) else "counter"),
            parent_floor_idx=floor,
            start_idx=record_start,
            source_trigger=t.source,
            seq=self.pool.next_seq(),
        )
        self._by_seq[rec.seq] = rec
        # 6. known-in-advance ends.
        if sub.end_idx is not None and rec.start_idx > sub.end_idx:
            # post-end re-trigger: the sub is frozen — link, never active.
            rec.trigger_end_idx = int(sub.end_idx)
            rec.end_reason = sub.end_reason
            ender = next((r for r in sub.records if r.end_idx == sub.end_idx
                          and r.end_reason == sub.end_reason), None)
            rec.ended_by_pool_idx = ender.ended_by_pool_idx if ender is not None else None
        else:
            cands: List[Tuple[int, str]] = []
            if sub.natural_reversal_idx is not None:
                cands.append((int(sub.natural_reversal_idx), "reversal"))
            pe = self.tables.end(S, C)
            if pe is not None:
                cands.append((int(pe), "parent_end"))
            e = min(cands, key=lambda c: (c[0], _END_REASON_PRIORITY[c[1]])) if cands else None
            if e is not None and e[0] <= rec.start_idx:
                rec.trigger_end_idx, rec.end_reason = e          # zero-length now
            elif e is not None:
                self._push(e[0], _PHASE_RECORD_END, (rec.seq,), ("record_end", rec, e[1], None))
        rec.end_idx = (max(rec.trigger_end_idx, rec.start_idx)
                       if rec.trigger_end_idx is not None else None)
        # 7. register + queue the start.
        self.pool.add_record(rec)
        self.log(
            f"[sweep] record {rec.identity} pool#{rec.pool_idx} type={rec.trigger_type} "
            f"trigger_idx={rec.trigger_idx} finalize={rec.probe_finalize_idx} floor={floor} "
            f"start_idx={rec.start_idx} known_end={rec.trigger_end_idx}/{rec.end_reason} "
            f"relative_dir={rec.relative_dir} zero_length={rec.is_zero_length}"
        )
        if not rec.is_zero_length:
            self._push(rec.start_idx, _PHASE_RECORD_START, (rec.seq,), ("record_start", rec))

    # --- phase 1 ---
    def _phase1_record_start(self, rec: TriggerRecord, t: int) -> None:
        sub = self.pool.get_by_pool_idx(rec.pool_idx)
        assert rec.trigger_end_idx is None or rec.trigger_end_idx > t, (
            f"[sweep] record {rec.identity} reached RECORD_START at {t} already ended "
            f"at {rec.trigger_end_idx}"
        )
        if sub.end_idx is not None and sub.end_idx < rec.start_idx:
            # The sub froze while this record was pending (strict <: == t is the
            # same-candle handover, which keeps the sub alive).
            rec.trigger_end_idx = int(sub.end_idx)
            rec.end_reason = sub.end_reason
            rec.end_idx = max(rec.trigger_end_idx, rec.start_idx)
            ender = next((r for r in sub.records if r is not rec and r.end_idx == sub.end_idx
                          and r.end_reason == sub.end_reason), None)
            rec.ended_by_pool_idx = ender.ended_by_pool_idx if ender is not None else None
            self.log(
                f"[sweep] record {rec.identity} start {t} after pool#{sub.pool_idx} ended "
                f"{sub.end_idx}/{sub.end_reason} -> frozen zero-length"
            )
            return
        self._touched.add(sub.pool_idx)
        # The incumbent = the record of this (lens, S, C, direction) that has
        # STARTED (its RECORD_START ran — `_active`) and not ended. The interval
        # rule alone would also see a same-idx record whose start moment is
        # still queued (a later seq); the collision rule is "the later seq
        # replaces the earlier", so only started records count here.
        incs = [
            r for r in self.pool.records_for(rec.lens, rec.parent_sid, rec.parent_cycle_id)
            if r is not rec and r.direction == rec.direction and r.seq in self._active
            and r.is_active_at(t)
        ]
        if len(incs) > 1:
            # Acausal: an earlier incumbent whose replacement end is queued for
            # phase 3 of THIS idx plus a same-idx starter. §4.2 says degrade
            # ("the later seq replaces the earlier" + WARNING), never crash —
            # every started incumbent is replaced by this record.
            self.log(
                f"WARNING [sweep] {len(incs)} started records for ({rec.lens},"
                f"{rec.parent_sid},{rec.parent_cycle_id},dir={rec.direction}) at {t}: "
                f"{[r.identity for r in incs]} — all replaced by {rec.identity}"
            )
        self._active.add(rec.seq)
        for inc in incs:
            if inc.pool_idx == rec.pool_idx or inc.trigger_end_idx is not None:
                continue
            if inc.start_idx == rec.start_idx:
                # Acausal case (§4.2): the later seq replaces the earlier. The
                # incumbent is zero-length by construction (end == start), so it
                # is frozen here and now — a zero-length record participates in
                # nothing, and deferring to phase 3 would let phase 2 read it as
                # live for one moment.
                self.log(
                    f"WARNING [sweep] same-idx start collision at {t}: {inc.identity} "
                    f"(pool#{inc.pool_idx}) replaced by {rec.identity} (pool#{rec.pool_idx})"
                )
                inc.trigger_end_idx = int(t)
                inc.end_reason = "same_dir_replacement"
                inc.ended_by_pool_idx = rec.pool_idx
                inc.end_idx = max(int(t), inc.start_idx)
                self._active.discard(inc.seq)
                # The replacer that survives (PLAN_V 8b): a co-starter `inc` froze at this idx now names `rec`.
                for r in self.pool.records_for(rec.lens, rec.parent_sid, rec.parent_cycle_id):
                    if r.trigger_end_idx == int(t) and r.ended_by_pool_idx == inc.pool_idx:
                        r.ended_by_pool_idx = rec.pool_idx
            else:
                self.log(
                    f"[sweep] replace {inc.identity} pool#{inc.pool_idx} by pool#{rec.pool_idx} at {t}"
                )
                self._push(t, _PHASE_RECORD_END, (inc.seq,),
                           ("record_end", inc, "same_dir_replacement", rec.pool_idx))
        self._push(t, _PHASE_SUB_START, (rec.seq,), ("sub_start", rec))
        # A live record STARTED here → the sub is re-evaluated in phase 4 (a no-op
        # by monotonicity — a start only shrinks the candidate set — kept for
        # fidelity with §4.4).
        self._push(t, _PHASE_SUB_END, (sub.pool_idx,), ("sub_end", sub.pool_idx))

    # --- phase 2 ---
    def _phase2_sub_start(self, rec: TriggerRecord, t: int) -> None:
        sub = self.pool.get_by_pool_idx(rec.pool_idx)
        if sub.start_idx is None and not rec.is_zero_length and rec.start_idx == t:
            sub.start_idx = int(t)
            self.log(f"[sweep] sub_start pool#{sub.pool_idx} start_idx={t} via {rec.identity}")

    # --- phase 3 ---
    def _phase3_record_end(self, rec: TriggerRecord, t: int,
                           entries: List[Tuple[int, str, Optional[int]]]) -> None:
        if rec.trigger_end_idx is not None:
            return                                  # stale entries (ended earlier)
        # Of the highest-priority entries, the LAST queued names the replacer that survives (PLAN_V 8b): equal-priority
        # `same_dir_replacement` entries at one idx come from that idx's RECORD_STARTs in seq order, and each later
        # starter freezes the earlier co-starters (the same-idx collision rule) — the first may never start.
        top = min(_END_REASON_PRIORITY.get(e[1], 99) for e in entries)
        best = [e for e in entries if _END_REASON_PRIORITY.get(e[1], 99) == top][-1]
        rec.trigger_end_idx = int(t)
        rec.end_reason = best[1]
        rec.ended_by_pool_idx = best[2]
        rec.end_idx = max(int(t), rec.start_idx)
        self._active.discard(rec.seq)
        self._touched.add(rec.pool_idx)
        ended_by = f"pool#{rec.ended_by_pool_idx}" if rec.ended_by_pool_idx is not None else None
        self.log(
            f"[sweep] record_end {rec.identity} pool#{rec.pool_idx} at {t} "
            f"reason={rec.end_reason} ended_by={ended_by}"
        )
        self._push(t, _PHASE_SUB_END, (rec.pool_idx,), ("sub_end", rec.pool_idx))

    # --- phase 4 ---
    def _phase4_sub_end(self, pool_idx: int, t: int) -> None:
        sub = self.pool.get_by_pool_idx(pool_idx)
        if sub.end_idx is not None:
            return
        live = [r for r in sub.records if not r.is_zero_length and r.start_idx <= t]
        if not live:
            return
        max_start = max(r.start_idx for r in live)
        cands = [
            (r.end_idx, _END_REASON_PRIORITY.get(r.end_reason, 99), r)
            for r in live if r.end_idx is not None and r.end_idx > max_start
        ]
        if not cands:
            return
        e, _p, r = min(cands, key=lambda c: (c[0], c[1], c[2].seq))
        sub.end_idx = int(e)
        sub.end_reason = r.end_reason
        # The winning record's replacer — on whichever lens it is; another lens's
        # record may still run (and be replaced by another sub) after this end.
        sub.ended_by_pool_idx = r.ended_by_pool_idx
        self.log(
            f"[sweep] sub_end pool#{sub.pool_idx} end_idx={sub.end_idx} reason={sub.end_reason} "
            f"via {r.identity} (max_start={max_start})"
        )

    # --- phase 5 (PLAN_R step 2) ---
    def _phase5_proximity_tick(self, payload: Any, t: int) -> None:
        fired, unresolved = self.proximity.on_tick(payload, int(t))
        for trig in fired:
            self._push(self._fire_idx(trig), _PHASE_FIRE, (_KIND_TRIGGER_FIRE,) + _fire_order_key(trig),
                       ("fire", trig))
        for trig, reason, detail in unresolved:
            self._unresolved(trig, reason, detail)

    # --- after ---
    def _after_sweep(self) -> None:
        # The final ids FIRST (PLAN_I §9.3 D4): every SweepResult consumer sees them.
        for pool_idx, sub_id in self.pool.number_subs_by_start():
            sub = self.pool.get_by_pool_idx(pool_idx)
            self.log(
                f"[sweep] number pool#{pool_idx} -> sub_id={sub_id} start_idx={sub.start_idx}"
                + ("" if sub_id is not None else " (never started)")
            )
        # Each sub's cross-fib limit names its supplier by FINAL id (PLAN_I §9.3 D2), before any projection.
        for sub in self.pool.all():
            lim = sub.cross_fib_limit
            if lim is None or lim.from_pool_idx is None:
                continue
            from_id = self.pool.get_by_pool_idx(lim.from_pool_idx).sub_id
            sub.cross_fib_limit = replace(lim, from_sub_id=from_id)
            if from_id is None:
                self.log(
                    f"WARNING [sweep] pool#{sub.pool_idx}'s cross-fib limit came from pool#{lim.from_pool_idx}, "
                    f"which never started — from_sub_id None"
                )
        for r in self.pool.all_records():
            if r.ended_by_pool_idx is not None and r.ended_by_sub_id is None:
                self.log(
                    f"WARNING [sweep] record {r.identity} ended by pool#{r.ended_by_pool_idx}, "
                    f"which never started — ended_by_sub_id None"
                )
        for sub in self.pool.all():
            sub.relative_dir_segments = _relative_dir_segments(sub)
            for r in sub.records:
                assert r.pool_idx == sub.pool_idx, (
                    f"[sweep] record {r.identity} pool#{r.pool_idx} filed under pool#{sub.pool_idx}"
                )
                if r.is_zero_length:
                    continue
                assert r.sub_id is not None and self.pool.get_by_id(r.sub_id) is sub, (
                    f"[sweep] live record {r.identity} sub_id={r.sub_id} does not resolve to its sub"
                )
                assert r.end_idx is None or r.start_idx < r.end_idx, (
                    f"[sweep] live record {r.identity} has start {r.start_idx} >= end {r.end_idx}"
                )
                assert sub.end_idx is None or r.start_idx <= sub.end_idx, (
                    f"[sweep] live record {r.identity} starts {r.start_idx} after its sub "
                    f"{sub.sub_id} ended {sub.end_idx}"
                )
            if sub.start_idx is not None:
                assert sub.end_idx is None or sub.end_idx > sub.start_idx, (
                    f"[sweep] sub {sub.sub_id} window [{sub.start_idx},{sub.end_idx}] is empty"
                )
            else:
                assert not sub.live_records(), (
                    f"[sweep] pool#{sub.pool_idx} has live records but no start_idx"
                )
        # Per (lens, S, C, direction): live windows non-overlapping as half-open intervals.
        by_scope: Dict[Tuple[str, int, int, int], List[TriggerRecord]] = {}
        for r in self.pool.all_records():
            if r.is_zero_length:
                continue
            by_scope.setdefault((r.lens, r.parent_sid, r.parent_cycle_id, r.direction), []).append(r)
        for scope, recs in by_scope.items():
            recs.sort(key=lambda r: (r.start_idx, r.seq))
            for a, b in zip(recs, recs[1:]):
                a_end = a.end_idx
                assert a_end is not None and a_end <= b.start_idx, (
                    f"[sweep] overlapping live records in {scope}: {a.identity} "
                    f"[{a.start_idx},{a.end_idx}] vs {b.identity} [{b.start_idx},{b.end_idx}]"
                )


def _relative_dir_segments(sub: PooledStructure) -> List[Tuple[int, str]]:
    """§17.3 step function over `[start_idx, end_idx]`: at each record start/end,
    the active record with the latest `start_idx` → its `relative_dir`; carry
    forward when none is active."""
    if sub.start_idx is None:
        return []
    live = sub.live_records()
    points: Set[int] = set()
    for r in live:
        points.add(int(r.start_idx))
        if r.end_idx is not None:
            points.add(int(r.end_idx))
    if sub.end_idx is not None:
        points = {p for p in points if p <= sub.end_idx}
    out: List[Tuple[int, str]] = []
    cur: Optional[str] = None
    for p in sorted(points):
        if p < sub.start_idx:
            continue
        active = [r for r in live if r.start_idx <= p and (r.end_idx is None or r.end_idx > p)]
        if active:
            latest = max(active, key=lambda r: (r.start_idx, r.seq))
            rd = latest.relative_dir
        else:
            rd = cur
        if rd is not None and rd != cur:
            out.append((int(p), rd))
            cur = rd
    return out


def run_lifecycle_sweep(
    triggers: List[SweepTrigger],
    *,
    pool: SubStructurePool,
    tables: ParentTables,
    resolve_start: Callable[..., Any],                # (trigger, hi, *, cycle0_proximity_blocked)
    build_geometry: Callable[..., Optional[Tuple[PooledStructure, bool]]],
    # (key, bos0_inner, cross_fib_limit, *, cycle0_proximity_blocked)
    resolve_reversal: Callable[[PooledStructure, int, int], Any],
    resolve_cross_fib_limit: Callable[[SweepTrigger, int, Optional[PooledStructure]], Any],
    synth_reversal_trigger: Optional[Callable[[Any, int, int], Any]] = None,
    parent_path: str = "H1.main",
    sub_tf: str = "M15",
    log: Callable[[str], None] = print,
    proximity: Any = None,
    check_probe_sub_consistency: Optional[Callable[[SweepTrigger, Any, PooledStructure], None]] = None,
) -> SweepResult:
    """Run the §17.6 sweep over `triggers` and populate `pool` in place.

    - `resolve_start(trigger, hi, *, cycle0_proximity_blocked)` → `ResolvedStart` | `ProbeFailure` | None for
      the four H1 types (`hi` = the trigger's `trigger_idx`, the sibling window's
      inclusive upper edge; the flag = `cycle0_proximity_blocked_for`, PLAN_T T2, evaluated once per trigger
      and handed to the probe and the geometry alike).
    - `build_geometry(key, bos0_inner, cross_fib_limit, *, cycle0_proximity_blocked)` → `(sub, created)` or
      None (the §5.4 builder: MS first, pool entry only on success; on a
      creation it stores `cross_fib_limit` + the flag on the sub; on a hit the sweep hands both as None —
      the sub keeps its creator's).
    - `resolve_cross_fib_limit(trigger, record_start, reversing_sub)` → the
      sub's `CrossFibLimit`, called on a geometry MISS before the build (PLAN_I
      R6-2 (a); `multitf/cross_fib_limit.py`).
    - `resolve_reversal(sub, R, probe_direction)` → the reversal handoff over
      `sub`'s geometry, entity-absolute.
    - `synth_reversal_trigger(source_trigger, sd, R)` → the successor's
      `MultiTFTrigger`; default = `entity_df_mutation._synth_reversal_trigger`.
    - `proximity` (PLAN_R step 2) — the proximity overlay driver
      (`multitf/proximity_overlay.ProximityOverlay`) or None: its
      `initial_ticks()` → `[(idx, order, payload)]` are queued at phase 5, and
      each `on_tick(payload, idx)` → `(SweepTriggers to FIRE, [(SweepTrigger,
      reason, detail)] to log unresolved)`.
    - `check_probe_sub_consistency(trigger, resolved_start, sub, log=)` (PLAN_T T1) — called once per sub CREATED,
      right after its geometry is built; logs a disagreement between the probe that decided the start and the
      sub's own run (`entity_df_mutation.check_probe_sub_consistency`); None = no check.
    """
    if synth_reversal_trigger is None:
        from engine_v2.multitf.entity_df_mutation import _synth_reversal_trigger
        synth_reversal_trigger = _synth_reversal_trigger
    sweep = _Sweep(
        pool=pool, tables=tables, resolve_start=resolve_start, build_geometry=build_geometry,
        resolve_reversal=resolve_reversal, resolve_cross_fib_limit=resolve_cross_fib_limit,
        synth_reversal_trigger=synth_reversal_trigger,
        parent_path=parent_path, sub_tf=sub_tf, log=log, proximity=proximity,
        check_probe_sub_consistency=check_probe_sub_consistency,
    )
    sweep.run(list(triggers))
    return SweepResult(pool=pool, unresolved=pool.unresolved, spawned=sweep.spawned)
