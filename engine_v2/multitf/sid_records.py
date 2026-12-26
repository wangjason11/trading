"""Per-sid record building for entity dfs.

Spec §9.2 / §17.9: each entity df carries `df.attrs["sids"]` — one `SidRecord`
per sid in that entity. For `main`, `sub_sid` == `structure_id` (increments on
reversal). For a subordinate lens df, one `SidRecord` per UNIQUE SUB rendered
on that lens (`sub_id` set, `sub_sid = None`); the record table
(`attrs["triggers"]`) carries the per-parent-cycle attribution.
"""
from __future__ import annotations

from typing import List

from engine_v2.multitf.types import LowerTFResult, SidRecord
from engine_v2.structure import event_fields as ef
from engine_v2.structure.market_structure import StructureEvent
from engine_v2.zones.structure_lifecycle import compute_main_started_by, compute_reversal_idx_by_sid


def build_sid_records_for_main(events: List[StructureEvent]) -> List[SidRecord]:
    """Derive per-sid records for a main entity from its event stream.

    For each sid present in events:
      - creation_event_idx = min `ef.stamped_idx` among events for that sid — the
        first structural ANCHOR (BOS_0's), a historical field like the sub side's
        `starting_idx` (stays the anchor: Plan E E3f user decision 2026-09-25)
      - end_event_idx = the sid's REALISED reversal, the `STATE_CHANGED(to="reversal")`
        candle (`compute_reversal_idx_by_sid`; None if the sid never reverses) — not a
        `REVERSAL_CANDIDATE`'s `apply_idx` (a scheduled apply a watch expiry could discard
        until PLAN_Y stage 2 S8; 2026-09-28, with the zone-proximity scan cap)
      - end_reason = "reversal" if that reversal exists, else None
      - starting_sd = struct_direction from any event of that sid
      - meta["started_by"] = `start_trading` | `reversal` (PLAN_I §4 N-c, R6-3 (iii);
        `compute_main_started_by` — attrs only, no main structure table is exported)
    """
    sids: dict[int, dict] = {}

    for ev in events:
        sid = ev.meta.get("structure_id")
        if sid is None:
            continue
        sid = int(sid)

        # creation_event_idx: the first structural ANCHOR — historical, pinned to the
        # stamped idx against the E4 flip (# stays: Plan E E3f decision).
        stamped = ef.stamped_idx(ev)
        rec = sids.setdefault(sid, {
            "creation_event_idx": stamped,
            "end_event_idx": None,
            "end_reason": None,
            "starting_sd": int(ev.meta.get("struct_direction", 0)),
        })
        if stamped < rec["creation_event_idx"]:
            rec["creation_event_idx"] = stamped
        if rec["starting_sd"] == 0 and ev.meta.get("struct_direction") is not None:
            rec["starting_sd"] = int(ev.meta["struct_direction"])

    for sid, reversal_idx in compute_reversal_idx_by_sid(events).items():
        if sid in sids:
            sids[sid]["end_event_idx"] = reversal_idx
            sids[sid]["end_reason"] = "reversal"

    started_by = compute_main_started_by(events)
    out: List[SidRecord] = []
    for sid in sorted(sids.keys()):
        rec = sids[sid]
        # Main entity: sub_sid == structure_id (no parent), so the identity
        # tuple (None, None, sub_sid) reduces to the structure_id.
        out.append(SidRecord(
            sub_sid=sid,
            starting_sd=rec["starting_sd"],
            creation_event_idx=rec["creation_event_idx"],
            end_event_idx=rec["end_event_idx"],
            end_reason=rec["end_reason"],
            parent_sid=None,
            parent_cycle_id=None,
            meta={"started_by": started_by[sid]},
        ))
    return out


def build_sid_records_for_subordinate(
    lower_tf_results: List[LowerTFResult],
) -> List[SidRecord]:
    """Derive per-sub records for a subordinate lens df from the per-sub
    projections (§17.9; `entity_df_mutation.render_sub_projection`).

    One `SidRecord` per unique sub on this lens, in the order given (the
    orchestrator passes them in `start_idx` order). Read off `result.meta`:
    `sub_id`, `m15_start_idx` (= `starting_idx`, the structural anchor →
    `creation_event_idx`), `start_idx` / `end_idx` (the real-time lifecycle
    window → `start_idx` / `end_event_idx`; `end_idx` None while open),
    `end_reason` (None while open — no fallback), `lenses`,
    `relative_dir_segments`, plus `natural_reversal_idx`, `n_records`,
    `first_record`, `slice_begin`, `ended_by_sub_id` / `ended_by_starting_idx`
    (the replacer of a `same_dir_replacement` end and its anchor — pool-wide,
    the chart's replacement break) into `meta`.
    `sub_sid` and the parent fields are None: parent attribution lives on the
    TriggerRecord table.
    """
    out: List[SidRecord] = []
    for result in lower_tf_results:
        m = result.meta
        trigger = result.trigger
        creation = m.get("m15_start_idx")
        start = m.get("start_idx")
        end = m.get("end_idx")
        lenses = m.get("lenses") or ()
        segs = m.get("relative_dir_segments") or ()
        out.append(SidRecord(
            sub_sid=None,
            starting_sd=int(trigger.lower_sd),
            creation_event_idx=int(creation) if creation is not None else None,
            end_event_idx=int(end) if end is not None else None,
            end_reason=m.get("end_reason"),
            parent_sid=None,
            parent_cycle_id=None,
            meta={
                "natural_reversal_idx": m.get("natural_reversal_idx"),
                "n_records": m.get("n_records"),
                "first_record": m.get("first_record"),
                "slice_begin": m.get("slice_begin"),
                "ended_by_sub_id": m.get("ended_by_sub_id"),
                "ended_by_starting_idx": m.get("ended_by_starting_idx"),
            },
            sub_id=int(m["sub_id"]) if m.get("sub_id") is not None else None,
            start_idx=int(start) if start is not None else None,
            lenses=tuple(lenses),
            relative_dir_segments=tuple((int(a), str(b)) for a, b in segs),
        ))
    return out
