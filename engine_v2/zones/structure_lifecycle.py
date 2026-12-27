# engine_v2/zones/structure_lifecycle.py
"""Shared structure/cycle lifecycle-start resolution (pure leaf).

Single home for the per-`structure_id` lifecycle-start used by BOTH zone
derivations (`kl_zones_v1`, `poi_zones`). Previously each recomputed this block
verbatim; this is the start-side unification of the pass-through lifecycle model
(`PART4_REFACTOR_SPEC.md §5`, plan "B1", 2026-05-27).

Pure leaf: imports nothing from `charting/`, nothing from `structure/` but the
`event_fields` accessors, and from `zones/` only the `CrossFibLimit` value type
(`cross_cycle_fib`, itself free of `zones/` imports) — it only reads duck-typed
structure events (`ev.meta`, `ev.idx`). Both callers depend on it without a
cycle.

Start AND end resolution live here (B1 + B2, 2026-05-27): the per-cycle
lifecycle (`compute_cycle_lifecycle`) starts at the CTS-established MOMENT
(`meta["confirmed_at"]`, Plan C 2026-09-19 — not the CTS anchor `ev.idx`) and ends as a
pass-through of the next cycle's clamped start / the reversal / the cap. The
same rule serves the H1 main, every sub cycle, and the sub-structure parent
tables (`multitf/parent_tables.py`). See
`memory/project_cycle_lifecycle_parent_cycle_floor.md`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from engine_v2.structure import event_fields as ef
from engine_v2.zones.cross_cycle_fib import CrossFibLimit


def compute_reversal_idx_by_sid(events: List) -> Dict[int, int]:
    """Reversal-confirmation idx per `structure_id` from `STATE_CHANGED` events.

    `{sid: MAX ev.idx}` over `STATE_CHANGED where to=="reversal"`. Single home
    for what `kl_zones_v1._get_reversal_confirmed_by_sid_from_events` and POI's
    inline `reversal_idx_by_sid` each built verbatim (proven byte-identical).
    Events are duck-typed (`ev.type`, `ev.meta`, `ev.idx`); rows missing a
    `structure_id` are skipped (reversal events always carry one).

    Reliable across structures because `market_state` df columns get overwritten
    by later structures while events are append-only.
    """
    rev_by_sid: Dict[int, int] = {}
    for ev in events:
        if getattr(ev, "type", None) != "STATE_CHANGED":
            continue
        meta = ev.meta or {}
        if meta.get("to") != "reversal":
            continue
        sid = meta.get("structure_id")
        if sid is None:
            continue
        sid = int(sid)
        idx = int(ev.idx)
        if sid not in rev_by_sid or idx > rev_by_sid[sid]:
            rev_by_sid[sid] = idx
    return rev_by_sid


def compute_main_started_by(events: List) -> Dict[int, str]:
    """`started_by` of every MAIN structure (PLAN_I §4 N-c, I1 — the variation
    attaches to the starting trigger, not the sid number): `"reversal"` iff the
    previous sid's `STATE_CHANGED(to=reversal)` exists, else `"start_trading"`
    (the first MS run). Keyed by every `structure_id` the events carry."""
    sids = sorted({int(ev.meta["structure_id"]) for ev in events
                   if (ev.meta or {}).get("structure_id") is not None})
    reversed_sids = set(compute_reversal_idx_by_sid(events))
    return {s: ("reversal" if (s - 1) in reversed_sids else "start_trading") for s in sids}


def compute_main_cross_fib_limits(events: List) -> Dict[int, CrossFibLimit]:
    """The cross-fib LIMIT of every main structure (PLAN_I §1.2 / §9.3 D2), by its
    starting trigger (`compute_main_started_by`): `start_trading` → no `P`
    (source `none`); `reversal` → the applied reversal's frozen BOS barrier = the
    previous sid's `STATE_CHANGED(to=reversal)` `meta["bos_frozen"]` (source
    `reversal_bos_frozen`) — asserted: not None, one such event per sid, and
    a lock of the sid's LAST WATCH SET (its `REVERSAL_WATCH_START`s at or before
    the reversal with the last `set_start_idx`; PLAN_Y stage 2 S8: the barrier =
    the knowable edge on the reversal's candle, the lock of the EARLIEST watch
    of that set still open on it — a watch whose `REVERSAL_WATCH_END` is on the
    reversal's candle with outcome `reversed` / `closed`; one released earlier,
    or one that FAILS on the reversal's candle (it gives up its lock first — the
    user, 2026-12-26), is refused. One watch per reversal
    until S8; CROSS_CYCLE_FIB_SPEC §3). Main structures carry
    `started_by` on the limit (a sub's comes from its mirror)."""
    reversed_sids = [int(ev.meta["structure_id"]) for ev in events
                     if getattr(ev, "type", None) == "STATE_CHANGED" and (ev.meta or {}).get("to") == "reversal"]
    assert len(reversed_sids) == len(set(reversed_sids)), (
        f"[cross_fib_limit] two reversals for one main sid: {sorted(reversed_sids)}")
    return {s: compute_main_cross_fib_limit(events, s) for s in compute_main_started_by(events)}


def compute_main_cross_fib_limit(events: List, sid: int) -> CrossFibLimit:
    """ONE main structure's cross-fib limit (`compute_main_cross_fib_limits`' rule) from the events of the sids
    BEFORE it — so MarketStructure's embedded tracker gets it before sid `sid` runs (`structure_engine.
    compute_structure`, PLAN_I S5 / D5) and the downstream the same value after: sid `sid` was started by a
    reversal iff sid `sid` − 1 has a `STATE_CHANGED(to=reversal)` (else start trading, no `P`).

    A reversal start also carries the IC reference's inputs (PLAN_K A9, RX1-1 / RX1-2): `ref_anchor_price` = sid
    `sid` − 1's most recent `BOS_CONFIRMED` price by the reversal's moment (the BOS anchor, not its threshold), and
    the break = the REALISED reversal pattern's first candle (`ef.pattern_anchor_idx` on the `STATE_CHANGED`) and
    its apply (that event's idx)."""
    sid = int(sid)
    revs = [ev for ev in events
            if getattr(ev, "type", None) == "STATE_CHANGED" and (ev.meta or {}).get("to") == "reversal"
            and int(ev.meta["structure_id"]) == sid - 1]
    if not revs:
        return CrossFibLimit(None, "none", started_by="start_trading")
    assert len(revs) == 1, f"[cross_fib_limit] two reversals for main sid {sid - 1}"
    rev = revs[0]
    frozen = rev.meta["bos_frozen"]
    assert frozen is not None, f"[cross_fib_limit] sid {sid - 1}'s reversal has no bos_frozen"
    watches = [ev for ev in events
               if getattr(ev, "type", None) == "REVERSAL_WATCH_START"
               and int(ev.meta["structure_id"]) == sid - 1 and int(ev.idx) <= int(rev.idx)]
    # Watch sets (PLAN_Y stage 2 S8): the reversal's barrier = the knowable edge on its candle = the lock of the
    # EARLIEST watch of the LAST set that is still open on that candle. A watch that ended earlier (its
    # `REVERSAL_WATCH_END` before the reversal: it failed and released its lock) is no longer the edge - and neither
    # is one that fails ON the reversal's candle: it gives up its lock first (outcome `failed` there).
    last_set = [w for w in watches if int(w.meta["set_start_idx"]) == int(watches[-1].meta["set_start_idx"])] if watches else []
    ends = {ef.pattern_anchor_idx(ev): ev for ev in events
            if getattr(ev, "type", None) == "REVERSAL_WATCH_END" and int(ev.meta["structure_id"]) == sid - 1}
    ended_at = {a: int(ev.idx) for a, ev in ends.items()}
    still_open = [w for w in last_set if ended_at.get(int(w.idx)) == int(rev.idx)
                  and ends[int(w.idx)].meta["outcome"] != "failed"]
    assert still_open and float(frozen) == float(still_open[0].meta["bos_frozen"]), (
        f"[cross_fib_limit] sid {sid - 1}'s reversal at {int(rev.idx)}: bos_frozen {frozen} is not the lock of the "
        f"earliest watch still open on it; the last watch set (first candle, lock, ended at): "
        f"{[(int(w.idx), float(w.meta['bos_frozen']), ended_at.get(int(w.idx))) for w in last_set]}")
    boses = [ev for ev in events
             if getattr(ev, "type", None) == "BOS_CONFIRMED" and int(ev.meta["structure_id"]) == sid - 1
             and ef.event_moment(ev) <= int(rev.idx)]
    assert boses, f"[cross_fib_limit] sid {sid - 1} reversed at {int(rev.idx)} with no BOS_CONFIRMED before it"
    last_bos = max(boses, key=ef.event_moment)
    return CrossFibLimit(float(frozen), "reversal_bos_frozen", started_by="reversal",
                         ref_anchor_price=float(last_bos.price),
                         break_pattern_anchor_idx=ef.pattern_anchor_idx(rev), break_confirmed_idx=int(rev.idx))


def compute_cycle_lifecycle(
    events: List,
    reversal_idx_by_sid: Dict[int, int],
    lifecycle_floor: Optional[int] = None,
    lifecycle_cap: Optional[int] = None,
    cap_reason: str = "lifecycle_end",
) -> Dict[Tuple[int, int], Tuple[int, Optional[int], Optional[str]]]:
    """Per-`(sid, cycle)` lifecycle `(start_idx, end_idx, end_reason)`.

    The end side of the pass-through model (`PART4_REFACTOR_SPEC.md §5`,
    "End resolution as start-passthrough", plan "B2", 2026-05-27). Ends are
    derived from starts — never computed independently:

      - `start` = `max(CTS_ESTABLISHED.meta["confirmed_at"]` (the MOMENT the
        cycle was established — the apply candle; canonical cycle-start idx,
        Plan C 2026-09-19)`, struct_start, floor)`. NOT the CTS ANCHOR
        (`meta["cts_anchor_idx"]`, `CTS_ESTABLISHED.ev.idx` until Plan E E4a: the
        pattern's extreme candle) — a historical price location like the BOS
        anchor — which can precede the apply candle (bound
        `meta["pattern_anchor_idx"] <= cts_anchor_idx <= confirmed_at <=
        meta["pattern_anchor_idx"] + range_max_k`; CTS anchor == moment is the
        common case — ARCHITECTURE "`ev.idx` convention"). Since E4a `ev.idx`
        IS `confirmed_at`; the reader keeps the named key.
        `struct_start` from `compute_struct_start_by_sid` already embeds the
        reversal handoff and, for subs, both parent floors via `lifecycle_floor`.
      - `end` = `min(next-cycle clamped start, reversal_idx_by_sid[sid],
        lifecycle_cap)`. Each term is the lifecycle-START of whatever supersedes
        the cycle (next cycle on the same structure / structure-end via reversal /
        the parent-driven cap). `min` mirrors the start-side `max`: the first end
        condition wins.

    `lifecycle_cap` (mirror of `lifecycle_floor`): `None` for main; for a sub it
    is the slice-local end-cap (= parent-cycle/parent-sid end == `end_m15_abs`,
    also the M15 slice/run bound). `cap_reason` tags an end the cap produced
    (`"reversal"` when the sub reversed at the cap idx, else `"lifecycle_end"`);
    a reversal also present in `reversal_idx_by_sid` wins the tag on ties (the
    reversal term is applied first).

    Tie-break matches the prior per-zone code: reversal set first, next-cycle and
    cap override only when *strictly* earlier. End uses the next cycle's CLAMPED
    start (not its raw established moment); the two differ only for collapsed
    sub cycles. A collapsed cycle (clamped `start >= end`) is left for the caller to
    render inert (`status="inactive"`, empty activation_history).
    """
    struct_start = compute_struct_start_by_sid(events, reversal_idx_by_sid, lifecycle_floor)

    # CTS-established MOMENT per (sid, cycle) — `meta["confirmed_at"]`, the apply
    # candle (== BOS_CONFIRMED.confirmed_at, definitional). Last-seen wins. The
    # CTS anchor (`meta["cts_anchor_idx"]`, the pattern's extreme candle) is a
    # historical price location and never a lifecycle value.
    cts_established_idx_by_key: Dict[Tuple[int, int], int] = {}
    for ev in events:
        if getattr(ev, "type", None) != "CTS_ESTABLISHED":
            continue
        meta = ev.meta or {}
        esid = meta.get("structure_id")
        ecyc = meta.get("cycle_id")
        if esid is None or ecyc is None:
            continue
        moment = meta.get("confirmed_at")
        assert moment is not None, (
            f"CTS_ESTABLISHED ({esid},{ecyc}) @ {ev.idx} lacks meta['confirmed_at'] "
            f"(the established moment — market_structure always stamps it)"
        )
        cts_established_idx_by_key[(int(esid), int(ecyc))] = int(moment)

    # Pass 1: clamped cycle starts.
    start_by_key: Dict[Tuple[int, int], int] = {}
    for (s, c), cts_established_idx in cts_established_idx_by_key.items():
        ss = struct_start.get(s)
        start_by_key[(s, c)] = max(cts_established_idx, int(ss)) if ss is not None else cts_established_idx

    # Pass 2: ends = min(next-cycle clamped start, reversal, cap).
    out: Dict[Tuple[int, int], Tuple[int, Optional[int], Optional[str]]] = {}
    for (s, c), start in start_by_key.items():
        end_idx: Optional[int] = None
        end_reason: Optional[str] = None
        # Structure end via reversal (set first → wins ties).
        if s in reversal_idx_by_sid:
            end_idx = int(reversal_idx_by_sid[s])
            end_reason = "reversal"
        # Next cycle on the same structure (clamped start).
        nk = (s, c + 1)
        if nk in start_by_key:
            ns = start_by_key[nk]
            if end_idx is None or ns < end_idx:
                end_idx = ns
                end_reason = "next_cycle"
        # Parent-driven cap (sub only; None for main).
        if lifecycle_cap is not None:
            cap = int(lifecycle_cap)
            if end_idx is None or cap < end_idx:
                end_idx = cap
                end_reason = cap_reason
        # `end_idx` is EXCLUSIVE: the cycle is live on `[start, end_idx)` (POI scans to
        # `end_idx - 1`, KL collapses a zone at `confirmed_idx >= end_idx`, WVMI's temp-LP
        # search stops at `end_idx - 1`); None = open.
        out[(s, c)] = (start, end_idx, end_reason)
    return out


def compute_struct_start_by_sid(
    events: List,
    reversal_idx_by_sid: Dict[int, int],
    lifecycle_floor: Optional[int] = None,
) -> Dict[int, int]:
    """Per-`structure_id` lifecycle-start idx (the first idx a structure is active).

    Rule (identical for main and subordinate):
      1. base = the MOMENT the structure became known = its first
         `CTS_ESTABLISHED` moment (`ef.event_moment`; == its BOS_0 moment) —
         Plan E E3f / Q5 (user decision 2026-09-25; before it the first
         structural ANCHOR, BOS_0's, e.g. H1 sid 0 96 → 115). A sid that emitted
         events but never established (reachable only at the data edge) has no
         such moment: its base is its first stamped idx (`ef.stamped_idx`), which
         the reversal handoff then overrides.
      2. reversal handoff = sid N's lifecycle-start is the reversal-confirmation idx
         of sid N-1 (`reversal_idx_by_sid[N-1]`), overriding the min-idx base.
      3. floor = raise every sid to `lifecycle_floor` when given.

    `reversal_idx_by_sid` is passed in (each caller supplies its own, kept for the
    untouched end resolution) — `{sid: reversal_confirmed_idx}` from
    `STATE_CHANGED where to=="reversal"`, MAX `ev.idx` per sid.

    `lifecycle_floor` semantics:
      - main pipeline → `None` (no extra floor; cycles still floor against this
        structure-start via the caller's per-zone `max(confirmed_idx, struct_start)`).
      - subordinate → the unique sub's real-time `start_idx` (slice-local) —
        already `max(probe_finalize_idx, trigger_idx, parent_floor_idx)` on its
        first live record (PART4 §17.4/§17.9; passed by
        `entity_df_mutation.render_sub_projection`). The zones layer stays
        parent-agnostic — it only sees one int.
    """
    struct_start_by_sid: Dict[int, int] = {}
    established_by_sid: Dict[int, int] = {}
    for ev in events:
        s = (ev.meta or {}).get("structure_id")
        if s is None:
            continue
        s = int(s)
        i = ef.stamped_idx(ev)   # the never-established fallback (see rule 1)
        if s not in struct_start_by_sid or i < struct_start_by_sid[s]:
            struct_start_by_sid[s] = i
        if ev.type == "CTS_ESTABLISHED":
            m = ef.event_moment(ev)
            if s not in established_by_sid or m < established_by_sid[s]:
                established_by_sid[s] = m
    # The lifecycle-start base is a TIME: the first CTS_ESTABLISHED moment (E3f).
    struct_start_by_sid.update(established_by_sid)
    # Reversal handoff: sid N's lifecycle-start = reversal idx of sid N-1.
    for s in list(struct_start_by_sid):
        if (s - 1) in reversal_idx_by_sid:
            struct_start_by_sid[s] = int(reversal_idx_by_sid[s - 1])
    # Floor (subordinate: trigger + parent floors; main: None => no-op).
    if lifecycle_floor is not None:
        for s in struct_start_by_sid:
            struct_start_by_sid[s] = max(struct_start_by_sid[s], int(lifecycle_floor))
    return struct_start_by_sid
