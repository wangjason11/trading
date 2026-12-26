from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Dict, Any, Mapping, Optional, Tuple

import pandas as pd

from engine_v2.common.types import IMBALANCE_FILL_THRESHOLD, PatternEvent, StructureLevel, REQUIRED_CANDLE_COLS
from engine_v2.structure import event_fields as ef
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.patterns.pattern_engine import detect_patterns
from engine_v2.structure.structure_engine import compute_structure
from engine_v2.multitf.registry import StructureRegistry
from engine_v2.multitf.sid_records import (
    build_sid_records_for_main,
    build_sid_records_for_subordinate,
)
from engine_v2.multitf.first_confluence_trigger import (
    detect_first_confluence_triggers,
)
from engine_v2.multitf.subsequent_confluence_trigger import (
    detect_subsequent_confluence_triggers,
)
from engine_v2.multitf.subsequent_counter_trigger import (
    detect_subsequent_counter_triggers,
)

from engine_v2.zones.kl_zones_v1 import derive_kl_zones_v1

# Week 7: POI zones
from engine_v2.zones.poi_zones import (
    derive_ic_candidates, derive_poi_zones, is_current_pick, POIConfig, select_ic_records,
)
from engine_v2.zones.structure_lifecycle import (
    compute_cycle_lifecycle, compute_main_cross_fib_limits, compute_reversal_idx_by_sid,
)
from engine_v2.patterns.imbalance import compute_imbalance

# Week 8: Wave candle identification
from engine_v2.zones.wave_candles import identify_wave_candles, WaveCandleResult

# Week 8: WVMI
from engine_v2.zones.wvmi import WVMITracker
from engine_v2.zones.zone_proximity import check_zone_proximity, first_sd_proximity_triggers
from engine_v2.structure.structure_engine import _pip_size_from_pair

# Week 7: Fib tracking
from engine_v2.features.fibonacci import DEFAULT_FIB_LEVELS
from engine_v2.zones.fib_tracker import FibEventOrderError, FibTracker, FibTrackerConfig


@dataclass
class PipelineResult:
    df: pd.DataFrame
    patterns: List[PatternEvent]
    structure: List[StructureLevel]
    meta: Dict[str, Any]


def _prev_bos_lines(sorted_events: list, reversal_idx_by_new_sid: dict, pfx: str = "") -> list:
    """The previous structure's last BOS, drawn from its ANCHOR (START) to the
    ANCHOR of the first CTS of the next structure known at/after the reversal
    (END; PLAN_E Q6). Extracted from `_run_downstream_pipeline` (Plan E E2c
    landing review) so the START / END roles are unit-pinned.
    `reversal_idx_by_new_sid`: {new sid: the realised reversal that ended sid-1}."""
    prev_bos_lines = []
    last_bos_anchor_by_sid = {}
    for ev in sorted_events:
        if ev.type == "BOS_CONFIRMED":
            sid = ev.meta.get("structure_id", 0)
            last_bos_anchor_by_sid[sid] = (ef.bos_anchor_idx(ev), ev.price)   # the line START (location)

    for sid, rv_idx in reversal_idx_by_new_sid.items():
        prev_sid = sid - 1
        if prev_sid not in last_bos_anchor_by_sid:
            continue

        start_idx, price = last_bos_anchor_by_sid[prev_sid]

        # "The first CTS of sid known at/after the reversal": a TIME — the
        # earliest MOMENT among sid's CTS_ESTABLISHED / CTS_UPDATED with moment
        # >= the reversal (Plan E E3d; a pattern-path CTS_UPDATED's since E3·0).
        # Picked by moment, not by processing order: a pattern-path update that
        # regresses the CTS (zones-audit latent bug (a)) is stamped before a
        # raw update it is known after (E3c/E3d landing review) — MS emits no such
        # update since 2026-09-27 (a strict new extreme, anchor == apply); the
        # moment pick stays as defence in depth. `min` is stable on ties. The
        # line END is the winner's CTS anchor (a location, Q6).
        qualifying = [
            ev for ev in sorted_events
            if ev.meta.get("structure_id", 0) == sid
            and ev.type in ("CTS_ESTABLISHED", "CTS_UPDATED")
            and ef.event_moment(ev) >= rv_idx
        ]
        end_idx = ef.cts_anchor_idx(min(qualifying, key=ef.event_moment)) if qualifying else None

        if end_idx is not None:
            prev_bos_lines.append({
                "start_idx": start_idx,
                "end_idx": end_idx,
                "price": price,
                "structure_id": sid,
                "prev_structure_id": prev_sid,
            })
            print(f"{pfx}[prev_bos_line] sid={sid}: start_idx={start_idx} end_idx={end_idx} price={price:.5f}")
    return prev_bos_lines


# `_run_downstream_pipeline(wvmi=...)` (Plan G G1): the main (zone proximity
# runs; each record attributed to its cycle's first sd trigger), a sub's
# projection, or no WVMI at all. No mode gates a record ("WVMI back on the
# chart" step 2, 2026-10-26: the main's first-sd gate went; the name kept).
WVMI_MODES = ("first_sd_prox", "none", "off")


def _first_sd_prox_attribution(zone_proximity_triggers: Dict[tuple, list], structure_path_id: str) -> Dict[tuple, dict]:
    """The main's WVMI attribution (Part 4 §8.7): {(sid, cycle): record meta}
    for every cycle whose FIRST zone-proximity trigger is sd
    (`zone_proximity.first_sd_proximity_triggers`). The main's gate until
    2026-10-26 ("WVMI back on the chart" step 2) — a cycle without one now
    gets a record too, attributed to nothing (`_stamp_main_wvmi_attribution`)."""
    return {
        key: {
            "triggered_by_event_idx": first_sd.idx,
            "triggered_by_event_type": "ZONE_PROXIMITY_TRIGGER",
            "structure_path_id": structure_path_id,
            "trigger_inner": first_sd.trigger_inner,
            "proximity_pips": first_sd.proximity_pips,
        }
        for key, first_sd in first_sd_proximity_triggers(zone_proximity_triggers).items()
    }


def _stamp_main_wvmi_attribution(
    records: list, zone_proximity_triggers: Dict[tuple, list], structure_path_id: str,
) -> None:
    """The main's trigger attribution, stamped after the tracker (as a sub's
    per lens, `_stamp_sub_wvmi_trigger_meta`): every record's meta gets, as its
    FIRST keys, its cycle's `_first_sd_prox_attribution` dict — or the same
    keys with None values (`structure_path_id` kept) when the cycle's first
    zone-proximity trigger is not sd or it has none. `export_wvmi` reads
    `triggered_by_*` strictly, so every record carries them."""
    attribution = _first_sd_prox_attribution(zone_proximity_triggers, structure_path_id)
    unattributed = {
        "triggered_by_event_idx": None,
        "triggered_by_event_type": None,
        "structure_path_id": structure_path_id,
        "trigger_inner": None,
        "proximity_pips": None,
    }
    for rec in records:
        stamp = attribution.get((rec.bos_structure_id, rec.bos_cycle_id), unattributed)
        rec.meta = {**stamp, **{k: v for k, v in rec.meta.items() if k not in stamp}}


def _compute_wvmi_records(
    df: pd.DataFrame,
    events: list,
    sorted_events: list,
    wave_candle_results: list,
    kl_zones: list,
    *,
    structure_path_id: str,
    lifecycle_floor: Optional[int],
    lifecycle_cap: Optional[int],
    cap_reason: str,
) -> list:
    """The ONE WVMI tracker loop (Plan G G1) — the main and every sub projection.

    Ungated: every CTS_CONFIRMED is offered to the tracker; the record meta
    stays `{}` — trigger attribution is stamped afterwards (the main's by
    `_stamp_main_wvmi_attribution`, a sub's per lens after the mirror,
    `_stamp_sub_wvmi_trigger_meta`). The main was gated on its first sd
    zone-proximity trigger until 2026-10-26 ("WVMI back on the chart" step 2).

    Bounded by the `compute_cycle_lifecycle` table KL / POI read (the same
    events / floor / cap / reason): a temp LP never passes its cycle's
    `end - 1` (2026-09-28 on the main: H1 (0,1), ended by the sid-0 reversal at
    902, took a sid-1 candle 988; Plan G Q4 on subs), an unlocked record's last
    per-LP row (`lp_rows`) says why the cycle ended (the table's `end_reason`),
    and `cycle_collapsed` = the cycle's window is empty (`start >= end` — set
    HERE, after the tracker, so `export_wvmi_lps` drops a collapsed record's
    rows, the user 2026-10-26). With a cap the tracker's
    frame is `df.iloc[:cap + 1]`: the natural-end frame a sub projection gets
    would otherwise let FP (<= CTS_CONFIRMED moment + 10), LB (<= CTS anchor + 5)
    and the lock LP (<= BOS_{n+1} anchor + 5) read candles past the sub's end.
    Sorted by `ef.processing_order_key` (pinned, Plan E)."""
    life = compute_cycle_lifecycle(
        events, compute_reversal_idx_by_sid(events), lifecycle_floor, lifecycle_cap, cap_reason,
    )
    cycle_end_by_key = {key: end for key, (_start, end, _reason) in life.items() if end is not None}
    cycle_end_reason_by_key = {key: reason for key, (_start, end, reason) in life.items() if end is not None}
    frame = df.iloc[:lifecycle_cap + 1] if lifecycle_cap is not None else df
    tracker = WVMITracker(structure_path_id=structure_path_id, cycle_end_by_key=cycle_end_by_key,
                          cycle_end_reason_by_key=cycle_end_reason_by_key)

    for ev in sorted_events:
        if ev.type == "CTS_CONFIRMED":
            tracker.on_cts_confirmed(ev, frame, wave_candle_results, kl_zones)

    for ev in sorted_events:
        if ev.type == "BOS_CONFIRMED":
            tracker.on_bos_confirmed(ev, frame, wave_candle_results)

    tracker.update_temporary_lp(frame)

    records = tracker.get_records()
    for rec in records:
        key = (rec.bos_structure_id, rec.bos_cycle_id)
        # A record needs its cycle's CTS wave candle, so its CTS_ESTABLISHED (a
        # table row) exists — and a kept CTS_CONFIRMED implies its CTS_ESTABLISHED
        # is kept by the knowable-at clip. A row always has an end under a cap
        # (the table's cap term), so a capped record is never unbounded.
        assert key in life, f"[wvmi] {structure_path_id} record {key} has no lifecycle row (cap {lifecycle_cap})"
        start, end, _reason = life[key]
        rec.cycle_collapsed = end is not None and start >= end
    return records


def _run_downstream_pipeline(
    df: pd.DataFrame,
    events: list,
    struct_direction: int,
    *,
    source_kinds: Optional[List[str]] = None,
    length_threshold: float = 0.7,
    log_prefix: str = "",
    timeframe: str = "H1",
    structure_path_id: str = "H1.main",
    wvmi: str = "first_sd_prox",
    lifecycle_floor: Optional[int] = None,
    lifecycle_cap: Optional[int] = None,
    cap_reason: str = "lifecycle_end",
    cross_fib_limits: Optional[Mapping[int, Any]] = None,
    poi_pick_history: bool = True,
) -> Dict[str, Any]:
    """Run downstream pipeline (KL zones -> wave candles -> Fib -> POI -> WVMI).

    Extracted from run_pipeline so both H1 and lower-TF pipelines can reuse.

    Returns dict with keys: kl_zones, wave_candles, fib_states, fib_tracker,
    poi_zones, ic_candidates, wvmi_records, prev_bos_lines, sorted_events,
    zone_proximity_triggers

    `wvmi` (Plan G G1) — one of `WVMI_MODES`, anything else raises. No mode
    gates a record: every CTS_CONFIRMED is offered to the tracker.
      - `"first_sd_prox"` (the main): `check_zone_proximity` runs (it also
        feeds `first_counter`, the var3 / var4 detectors and the §8.5 trigger
        streams) and each record is attributed to its cycle's first
        zone-proximity trigger when that is sd (`_stamp_main_wvmi_attribution`;
        a gate until 2026-10-26 — "WVMI back on the chart" step 2);
      - `"none"` (a sub — `project_to_window`): record meta `{}` (the per-lens
        stamp comes after the mirror); zone proximity is never run for a sub;
      - `"off"`: no WVMI and no zone proximity (tests of the other stages).

    `cross_fib_limits` — `{sid: CrossFibLimit}` for the FibTracker (PLAN_I §9.3
    D1 / D2): the main's from `compute_main_cross_fib_limits`, a sub's `{0: P}`
    from the pool. Stamped onto every fib record (`cross_fib_limit_*`, main
    `started_by`, S2) and APPLIED — the cross limit (subs since S3, main since S4:
    ONE FibTracker logic, `CROSS_CYCLE_FIB_SPEC.md`); a tracker consulted for a
    cycle >= 1 without an entry raises `CrossFibLimitError`. None = no stamp.
    """
    if wvmi not in WVMI_MODES:
        raise ValueError(f"[downstream] wvmi={wvmi!r} not in {WVMI_MODES}")
    pfx = f"[{log_prefix}]" if log_prefix else ""

    # 5) KL zones consume structure events (not levels).
    #
    # The wave-candles + WVMI computation needs BOTH BOS and CTS zones
    # (CTS wave candles come from the CTS zone — see WVMITracker.on_cts_confirmed).
    # So derive the full set internally; the caller's `source_kinds` filter only
    # narrows what gets RETURNED (and charted). For the H1 main caller
    # `source_kinds=None` ⇒ filter is a no-op. A sub's lens projection passes
    # `("BOS", "CTS")` since PLAN_W 9c-1 (the CTS zones drawn hidden behind the
    # M15 control bar's `Sub CTS zones` button; `["BOS"]` until then); the
    # proximity overlay's views keep `("BOS",)`. Wave candles always see both
    # kinds (Part 4 §8.3 / §8.4 requirement).
    all_kl_zones = derive_kl_zones_v1(
        df,
        events,
        struct_direction=struct_direction,
        length_threshold=length_threshold,
        source_kinds=None,
        lifecycle_floor=lifecycle_floor,
        lifecycle_cap=lifecycle_cap,
        cap_reason=cap_reason,
    )
    if source_kinds is None:
        kl_zones = all_kl_zones
    else:
        kl_zones = [z for z in all_kl_zones if z.source_kind in source_kinds]

    print(f"{pfx}[kl_zones] total=", len(kl_zones))
    if kl_zones:
        from collections import Counter
        print(f"{pfx}[kl_zones] base_pattern counts:", Counter([z.meta.get("base_pattern") for z in kl_zones]).most_common(10))
        print(f"{pfx}[kl_zones] active buy:", sum(1 for z in kl_zones if z.side=="buy" and z.meta.get("status")=="active"))
        print(f"{pfx}[kl_zones] active sell:", sum(1 for z in kl_zones if z.side=="sell" and z.meta.get("status")=="active"))

    # 5b) Wave candle identification — use the full zone set so we produce
    # both BOS and CTS wave candles even when the caller filters via
    # `source_kinds`.
    wave_candle_results: List[WaveCandleResult] = []
    for zone in all_kl_zones:
        z_sid = zone.meta.get("structure_id")
        z_cycle = zone.meta.get("cycle_id")
        z_sd = zone.meta.get("struct_direction", struct_direction)
        z_anchor = zone.meta.get("anchor_idx")

        if z_sid is None or z_cycle is None or z_anchor is None:
            continue

        result = identify_wave_candles(
            anchor_idx=z_anchor,
            anchor_type=zone.source_kind,
            zone=zone,
            events=events,
            structure_id=z_sid,
            struct_direction=z_sd,
            df=df,
        )
        if result is not None:
            wave_candle_results.append(result)

    wc_with_last = sum(1 for wc in wave_candle_results if wc.last_wave_candle_idx is not None)
    wc_with_first = sum(1 for wc in wave_candle_results if wc.first_wave_candle_idx is not None)
    print(f"{pfx}[wave_candles] total={len(wave_candle_results)}, with_last={wc_with_last}, with_first={wc_with_first}")

    # The event processing order (used by WVMI, Fib tracking, prev BOS lines):
    # the pre-E4 (idx, type) — a CTS_ESTABLISHED / BOS_CONFIRMED keyed on its
    # anchor (`ef.stamped_idx`) — pinned against the Plan E E4 flip (PLAN_E Q3;
    # LANDMINES "Event Sort Order Is a Dispatch Invariant").
    sorted_events = sorted(events, key=ef.processing_order_key)

    # The REALISED reversal per NEW sid: the reversal that ended sid-1 and birthed
    # sid, from the canonical `compute_reversal_idx_by_sid` (STATE_CHANGED
    # to=reversal, keyed by the ENDED sid — KL / POI / the fib finalize / charts
    # read the same helper). Never REVERSAL_CANDIDATE.meta["apply_idx"]: one source
    # for "reversed at". (Until PLAN_Y stage 2 S8 that was a SCHEDULED apply a watch
    # expiry could discard with the event still in the list, 2026-09-27; since S8 the
    # candidate is written only when the reversal is decided.)
    reversal_idx_by_new_sid = {sid + 1: idx for sid, idx in compute_reversal_idx_by_sid(events).items()}

    # 6) Fib tracking
    fib_tracker = FibTracker(
        FibTrackerConfig(
            fib_levels=list(DEFAULT_FIB_LEVELS),
            fill_threshold=IMBALANCE_FILL_THRESHOLD,     # == MarketStructure's embedded tracker's (PLAN_I D5)
        ),
        cross_fib_limits=cross_fib_limits,
    )

    bos_anchor_by_cycle = {}  # {(sid, cycle_id): (bos_anchor_idx, bos_price)}

    for ev in sorted_events:
        sid = ev.meta.get("structure_id", 0)
        cycle_id = ev.meta.get("cycle_id", 0)
        key = (sid, cycle_id)

        if ev.type == "BOS_CONFIRMED":
            bos_anchor_by_cycle[key] = (ef.bos_anchor_idx(ev), ev.price)   # the fib's BOS point (location)

        elif ev.type == "CTS_ESTABLISHED":
            # The cycle's BOS must be handled first (PLAN_I §9.2 F17, R8-2): this used to drop the
            # establishment silently — no fib for the cycle, and the tracker's order tripwire never reached.
            # A cycle whose BOS anchor lies AFTER its CTS anchor sorts that way (0 / 34 on the reference
            # window; synthetic tails: the F14 (1) shape and a breakout whose deepest pullback follows its extreme).
            if key not in bos_anchor_by_cycle:
                raise FibEventOrderError(
                    f"[fib] sid={sid} cycle={cycle_id} CTS_ESTABLISHED (anchor {ef.cts_anchor_idx(ev)}, moment "
                    f"{int(ev.idx)}) handled before its cycle's BOS_CONFIRMED"
                )
            bos_anchor_idx, bos_price = bos_anchor_by_cycle[key]
            fib_tracker.on_cts_established(ev, df, bos_anchor_idx, bos_price)

        elif ev.type == "CTS_UPDATED":
            fib_tracker.on_cts_updated(ev, df)

        elif ev.type == "CTS_CONFIRMED":
            fib_tracker.on_cts_confirmed(ev)

        elif ev.type == "CTS_THRESHOLD_UPDATED":
            # Drives the pre-established cross-fib checks (the next cycle's phase).
            fib_tracker.on_cts_threshold_updated(ev, df)

    # Wire the reversal terminal onto the ended sid's cycles BEFORE finalize so
    # the derived `status` reflects it (FIB_LIFECYCLE_SPEC §7 / Session 2
    # deferral). Runs for the H1 main tracker and each sub tracker.
    fib_tracker.set_reversal_terminals(reversal_idx_by_new_sid)

    # Project the scalar lifecycle axes (start_idx/end_idx/end_reason/status)
    # onto FibState records. `active` is condition-only; terminals live in
    # end_idx/end_reason + derived `status`, which the POI gate and charts read.
    # Passing events + floor/cap (the same ints KL/POI get) puts fib on the
    # shared structure_lifecycle helper (FIB_LIFECYCLE_SPEC §15.6, part b):
    # start_idx clamps to the structure/parent floor and the cycle pass-through
    # end CAPS the terminal (min; PLAN_I S5b, F19). Runs for the H1 main
    # tracker (floor/cap None) and each sub (slice-local floor/cap).
    fib_tracker._finalize_lifecycle_fields(
        events=events,
        lifecycle_floor=lifecycle_floor,
        lifecycle_cap=lifecycle_cap,
        cap_reason=cap_reason,
    )
    # Every fib record's FINAL IC reference into its meta (PLAN_K A11 / §3.6): a separate step — the finalize above
    # takes no frame; the watch reads to the structure's lifecycle cap (None = the frame's last, the H1 main).
    fib_tracker.stamp_ic_references(df, lifecycle_cap)

    fib_states = fib_tracker.get_fibs_for_charting()
    print(f"{pfx}[fib_tracker] total fibs={len(fib_states)}, active={sum(1 for f in fib_states if f.active)}")

    # 7) Prev BOS lines
    prev_bos_lines = _prev_bos_lines(sorted_events, reversal_idx_by_new_sid, pfx)

    # 8) POI zones — ONE parameter source: the POIConfig defaults (PLAN_H §8.1;
    # MS's in-flight read `poi_inner_for_fib` runs the same pick with the embedded
    # tracker's fill threshold, the same value — PLAN_I S5).
    # The institutional-pattern selection is computed ONCE per POI record
    # (`select_ic_records`) and handed to both readers: the drawn POIs (one per
    # record — the pick, PLAN_H landing B) and the debug CSV (`*_ic_candidates.csv`).
    poi_config = POIConfig()
    # `poi_pick_history=False` (a proximity view of a sub): the current picks alone, PLAN_Y stage 2 S3.
    ic_records = select_ic_records(df, events, fib_tracker, poi_config, lifecycle_floor=lifecycle_floor,
                                   lifecycle_cap=lifecycle_cap, cap_reason=cap_reason,
                                   pick_history=poi_pick_history)
    poi_zones = derive_poi_zones(
        df,
        events,
        fib_tracker=fib_tracker,
        config=poi_config,
        lifecycle_floor=lifecycle_floor,
        lifecycle_cap=lifecycle_cap,
        cap_reason=cap_reason,
        ic_records=ic_records,
    )
    print(f"{pfx}[poi_zones] total=", len(poi_zones))
    earlier_picks = [r for r in ic_records if r.earlier]
    if earlier_picks:
        # The picks a cycle had before its current one (PLAN_Y stage 2 S3): each its own POI over its own stretch.
        print(f"{pfx}[poi_picks] earlier picks={len(earlier_picks)}: " + ", ".join(
            f"sid={r.fib_state.structure_id} cycle={r.fib_state.cycle_id} IC {r.selection.pick.ic_idx} picked "
            f"{r.picked_idx} " + (f"repicked {r.replaced_idx}" if r.replaced_idx is not None
                                  else f"not picked from {r.not_picked[-1][0] if r.not_picked else None}")
            for r in earlier_picks))

    # 8b) The same selection as debug records (`*_ic_candidates.csv`): every
    # Step 1 check with its pattern or failure reason + a no-IC row per record
    # without an IC.
    ic_candidates = derive_ic_candidates(
        df, events, fib_tracker, poi_config, structure_path_id=structure_path_id, ic_records=ic_records,
    )
    print(
        f"{pfx}[ic] fib records={len({(r.structure_id, r.cycle_id, r.bos_anchor_idx, r.cts_anchor_idx) for r in ic_candidates})}, "
        f"picks={sum(1 for r in ic_candidates if r.picked)}, rows={len(ic_candidates)}"
    )

    # 9) WVMI (Plan G G1) — ungated, the main and a sub (`wvmi="none"`,
    # computed here inside its projection like KL / POI / fib); the main's
    # records are attributed to each cycle's first sd zone-proximity trigger
    # (its gate until 2026-10-26). Zone proximity runs on the main only.
    wvmi_records: list = []
    zone_proximity_triggers: Dict[tuple, list] = {}

    if wvmi == "first_sd_prox":
        # Zone proximity triggers — alternating sd/opp_sd per cycle; the WVMI
        # attribution reads only each cycle's first trigger, when it is sd.
        zone_proximity_triggers = check_zone_proximity(
            df=df,
            sorted_events=sorted_events,
            kl_zones=kl_zones,
            poi_zones=poi_zones,
            pip_size=_pip_size_from_pair(df),
            timeframe=timeframe,
        )

    if wvmi != "off":
        wvmi_records = _compute_wvmi_records(
            df, events, sorted_events, wave_candle_results, kl_zones,
            structure_path_id=structure_path_id,
            lifecycle_floor=lifecycle_floor,
            lifecycle_cap=lifecycle_cap,
            cap_reason=cap_reason,
        )
        if wvmi == "first_sd_prox":
            _stamp_main_wvmi_attribution(wvmi_records, zone_proximity_triggers, structure_path_id)
        print(f"{pfx}[wvmi] total={len(wvmi_records)}, locked={sum(1 for r in wvmi_records if r.lp_locked)}")
    else:
        print(f"{pfx}[wvmi] off")

    return {
        "kl_zones": kl_zones,
        "wave_candles": wave_candle_results,
        "fib_states": fib_states,
        "fib_tracker": fib_tracker,
        "poi_zones": poi_zones,
        "ic_candidates": ic_candidates,
        "wvmi_records": wvmi_records,
        "prev_bos_lines": prev_bos_lines,
        "sorted_events": sorted_events,
        "zone_proximity_triggers": zone_proximity_triggers,
    }


def run_pipeline(
    df: pd.DataFrame,
    *,
    lower_timeframes: tuple = (),
    floor_seeds: Optional[Dict[str, pd.DataFrame]] = None,
) -> PipelineResult:
    """
    Orchestrator (Week 6 KL Zones ordering):

      input df
        -> candle classification (candles_v2 features)
        -> pattern engine
        -> imbalance patterns
        -> market structure (df + structure_events)
        -> KL zones derived from structure confirmation events (base patterns identified on-demand)
        -> attach df.attrs["kl_zones"] for charting

    Zones remain event-driven and do not add rewinds/waits.

    `floor_seeds` = {TF: the history fetched before that TF's frame} (`run_replay.fetch_floor_seed`): it fills the
    first windows of the rolling pinbar body floor of the H1 classification and the M15 one (PLAN_U §3.2); no
    network call here. None (every test) -> frame-only windows.
    """
    _validate_input(df)
    floor_seeds = floor_seeds or {}
    assert set(floor_seeds) <= {"H1", "M15"}, f"[orchestrator] floor_seeds for {sorted(floor_seeds)}: only H1 / M15 frames exist"
    timing: Dict[str, float] = {}

    # 1) Candle features
    _t0 = time.perf_counter()
    c_res = apply_candle_classification(df, floor_seed=floor_seeds.get("H1"))
    timing["candle_features"] = time.perf_counter() - _t0

    # 2) Pattern engine (structure patterns used by market structure)
    _t0 = time.perf_counter()
    p_res = detect_patterns(c_res.df)
    timing["patterns"] = time.perf_counter() - _t0

    # ✅ Debug: confirm structure-pattern markers exist
    print("[patterns]", p_res.notes)
    print(p_res.df["pat"].value_counts().head())

    # 3) Imbalance patterns (Week 7) - columns + instances in df.attrs
    _t0 = time.perf_counter()
    df_with_imbalance = compute_imbalance(p_res.df)
    timing["imbalance"] = time.perf_counter() - _t0
    imbalance_candles = int(df_with_imbalance["is_imbalance"].sum())
    imbalance_instances = len(df_with_imbalance.attrs.get("imbalances", []))
    print(f"[imbalance] candles={imbalance_candles} instances={imbalance_instances}")

    # 4) Market structure (must return events + struct_direction)
    _t0 = time.perf_counter()
    s_res = compute_structure(df_with_imbalance)
    timing["market_structure"] = time.perf_counter() - _t0

    # Propagate imbalance instances through the structure df (so downstream
    # consumers reading s_res.df.attrs see them)
    s_res.df.attrs["imbalances"] = df_with_imbalance.attrs.get("imbalances", [])

    meta: Dict[str, Any] = {
        "notes": {
            "candles": c_res.notes,
            "patterns": p_res.notes,
            "structure": s_res.notes,
        },
        "imbalances": df_with_imbalance.attrs.get("imbalances", []),
    }

    # 5-9) Downstream pipeline (KL zones -> wave candles -> Fib -> POI -> WVMI)
    _t0 = time.perf_counter()
    downstream = _run_downstream_pipeline(
        s_res.df,
        s_res.events,
        s_res.struct_direction,
        cross_fib_limits=compute_main_cross_fib_limits(s_res.events),
    )
    timing["downstream"] = time.perf_counter() - _t0

    kl_zones = downstream["kl_zones"]
    wave_candle_results = downstream["wave_candles"]
    fib_states = downstream["fib_states"]
    poi_zones = downstream["poi_zones"]
    wvmi_records = downstream["wvmi_records"]
    prev_bos_lines = downstream["prev_bos_lines"]
    sorted_events = downstream["sorted_events"]
    zone_proximity_triggers = downstream["zone_proximity_triggers"]

    meta["kl_zones"] = kl_zones
    meta["wave_candles"] = wave_candle_results
    meta["fib_states"] = fib_states
    meta["poi_zones"] = poi_zones
    meta["ic_candidates"] = downstream["ic_candidates"]
    meta["fib_tracker"] = downstream["fib_tracker"]
    meta["wvmi"] = wvmi_records
    meta["prev_bos_lines"] = prev_bos_lines
    meta["zone_proximity_triggers"] = zone_proximity_triggers

    # H1.main entity storage (PART4 §9.3): the registry entity registered
    # below owns THIS df, and both charts read these keys through it
    # (`registry.get("H1.main").df.attrs` / `registry.parent_of(...)`), so
    # these writes ARE the registry's store, not a transitional copy — §13.5.e
    # closed them as such (2026-09-30). `meta[...]` above holds the same objects.
    s_res.df.attrs["kl_zones"] = kl_zones
    s_res.df.attrs["wave_candles"] = wave_candle_results
    s_res.df.attrs["wvmi"] = wvmi_records
    s_res.df.attrs["poi_zones"] = poi_zones
    s_res.df.attrs["ic_candidates"] = downstream["ic_candidates"]
    s_res.df.attrs["zone_proximity_triggers"] = zone_proximity_triggers
    s_res.df.attrs["structure_events"] = s_res.events
    s_res.df.attrs["fib_states"] = fib_states
    s_res.df.attrs["prev_bos_lines"] = prev_bos_lines

    # Stand up the StructureRegistry. Same df reference as today's
    # monolithic flow, but charts now resolve their data through this.
    registry = StructureRegistry()
    registry.register(
        "H1.main",
        df=s_res.df,
        timeframe="H1",
        role="main",
    )
    meta["registry"] = registry

    # Part 4 Step 3a: per-sid records + first_confluence (var 1) trigger
    # detection. Dormant in 3a — no consumer reads these yet. 3b–3d will
    # build the confluence sub from these triggers and reuse the records
    # for cross-entity lookups.
    _t0 = time.perf_counter()
    main_sids = build_sid_records_for_main(s_res.events)
    s_res.df.attrs["sids"] = main_sids
    print(f"[sid_records] H1.main sids={len(main_sids)}")

    first_confluence_triggers = detect_first_confluence_triggers(
        sorted_events, parent_tf="H1",
    )
    s_res.df.attrs["first_confluence_triggers"] = first_confluence_triggers
    meta["first_confluence_triggers"] = first_confluence_triggers
    fc_pending = sum(1 for t in first_confluence_triggers if t.status == "pending")
    print(
        f"[first_confluence_trigger] detected={len(first_confluence_triggers)} "
        f"pending={fc_pending}"
    )

    # Part 4 Step 3d: subsequent_confluence (var 3) trigger detection.
    # Walks parent zone_proximity_triggers for opp_sd-after-sd patterns
    # within each parent cycle. Reference-zone resolution (§4.3.4) is
    # descriptive only — the probe derives its own BOS_0 internally.
    subsequent_confluence_triggers = detect_subsequent_confluence_triggers(
        sorted_events,
        zone_proximity_triggers,
        s_res.df,
        parent_tf="H1",
    )
    s_res.df.attrs["subsequent_confluence_triggers"] = (
        subsequent_confluence_triggers
    )
    meta["subsequent_confluence_triggers"] = subsequent_confluence_triggers
    print(
        f"[subsequent_confluence_trigger] "
        f"detected={len(subsequent_confluence_triggers)}"
    )

    # Part 4 Step 3d.iv: subsequent_counter (var 4) trigger detection.
    # Walks parent zone_proximity_triggers for sd-after-CTS-after-sd
    # (Λ/V geometry: sd → CTS → sd within a cycle's alternating list).
    # Reference-zone (active parent CTS zone) is descriptive only — the
    # probe derives its own BOS_0 internally.
    subsequent_counter_triggers = detect_subsequent_counter_triggers(
        sorted_events,
        zone_proximity_triggers,
        s_res.df,
        parent_tf="H1",
    )
    s_res.df.attrs["subsequent_counter_triggers"] = (
        subsequent_counter_triggers
    )
    meta["subsequent_counter_triggers"] = subsequent_counter_triggers
    print(
        f"[subsequent_counter_trigger] "
        f"detected={len(subsequent_counter_triggers)}"
    )
    timing["trigger_detectors"] = time.perf_counter() - _t0

    # 10) Multi-TF analysis (if configured)
    lower_tf_results = []
    confluence_results: List[Any] = []
    if lower_timeframes and "M15" in lower_timeframes:
        # Sub-structure pool driver (PART4 §17, Plan C): parent tables + the
        # lifecycle sweep + one projection per unique sub, mirrored per lens.
        # The parent-cycle floors/ends every record uses are computed inside
        # (`multitf/parent_tables.py`, on the CTS-established MOMENT).
        _t0 = time.perf_counter()
        confluence_results, lower_tf_results = _run_multi_tf_dual(
            s_res.df,
            sorted_events,
            kl_zones,
            poi_zones,
            meta,
            registry,
            first_confluence_triggers=first_confluence_triggers,
            subsequent_confluence_triggers=subsequent_confluence_triggers,
            subsequent_counter_triggers=subsequent_counter_triggers,
            main_zone_proximity_triggers=zone_proximity_triggers,
            m15_floor_seed=floor_seeds.get("M15"),
        )
        timing["multi_tf_dual"] = time.perf_counter() - _t0

    meta["lower_tf_results"] = lower_tf_results
    meta["first_confluence_results"] = confluence_results
    # §13.5.c.iii: chart consumers (M15 chart + H1 chart's M15 overlay)
    # now read sub data directly from the registered M15 entities'
    # `df.attrs[...]`. The legacy `s_res.df.attrs["lower_tf_results"]`
    # facade-list write has been removed.
    meta["timing"] = timing

    return PipelineResult(
        df=s_res.df,
        patterns=p_res.events,
        structure=s_res.levels,
        meta=meta,
    )


def _confluence_trigger_stream(
    key: tuple,
    main_first_sd_by_cycle: Dict[tuple, int],
    var4_all_sorted: list,
) -> List[Tuple[int, str]]:
    """The confluence lens's WVMI-class parent trigger stream for one parent
    cycle (§8.5's cadence classes; Plan G Q8): the sd-prox class — the main's
    first sd-prox after CTS, plus each subsequent_counter (var 4) in this
    parent cycle. Returned as `(parent_idx, event_type)` pairs in parent-df
    coords; `_stamp_sub_wvmi_trigger_meta` sorts and maps them to M15.
    Attribution only (Plan G G4) — never a gate.
    """
    stream: List[Tuple[int, str]] = []
    sd_idx = main_first_sd_by_cycle.get(key)
    if sd_idx is not None:
        stream.append((int(sd_idx), "ZONE_PROXIMITY_TRIGGER"))
    for v4 in var4_all_sorted:
        if (v4.parent_sid, v4.parent_cycle_id) == key:
            stream.append(
                (int(v4.trigger_event_idx), "SUBSEQUENT_COUNTER_TRIGGER")
            )
    return stream


def _counter_trigger_stream(
    key: tuple,
    var3_all_sorted: list,
) -> List[Tuple[int, str]]:
    """The counter lens's WVMI-class parent trigger stream for one parent
    cycle (§8.5; Plan G Q8): the opp_sd-prox class — each subsequent_confluence
    (var 3) in this parent cycle. Attribution only (Plan G G4).
    """
    stream: List[Tuple[int, str]] = []
    for v3 in var3_all_sorted:
        if (v3.parent_sid, v3.parent_cycle_id) == key:
            stream.append(
                (int(v3.trigger_event_idx), "SUBSEQUENT_CONFLUENCE_TRIGGER")
            )
    return stream


def _wvmi_trigger_streams_by_lens(
    cycles,
    main_zone_proximity_triggers: Optional[Dict[tuple, list]],
    var3_all: list,
    var4_all: list,
) -> Dict[str, List[Tuple[int, str]]]:
    """{lens: WVMI-class parent trigger stream} over every parent cycle (a
    unique sub spans cycles) — §8.5's cadence classes (Plan G Q8): the
    confluence lens reads the sd-prox class (the main's first sd-prox per
    cycle + each var 4, `ZONE_PROXIMITY_TRIGGER` / `SUBSEQUENT_COUNTER_TRIGGER`),
    the counter lens the opp_sd-prox class (each var 3,
    `SUBSEQUENT_CONFLUENCE_TRIGGER`). The ONE place the lens -> stream mapping
    is made (pinned: a swap would rewrite every sub row's trigger fields)."""
    from engine_v2.multitf.sub_structure_pool import LENS_CONFLUENCE, LENS_COUNTER

    main_first_sd_by_cycle: Dict[tuple, int] = {}
    for k, trig_list in (main_zone_proximity_triggers or {}).items():
        if trig_list and trig_list[0].direction == "sd":
            main_first_sd_by_cycle[k] = int(trig_list[0].idx)
    var4_all_sorted = sorted(var4_all, key=lambda t: t.trigger_event_idx)
    var3_all_sorted = sorted(var3_all, key=lambda t: t.trigger_event_idx)
    conf_stream: List[Tuple[int, str]] = []
    ctr_stream: List[Tuple[int, str]] = []
    for key in cycles:
        conf_stream.extend(_confluence_trigger_stream(key, main_first_sd_by_cycle, var4_all_sorted))
        ctr_stream.extend(_counter_trigger_stream(key, var3_all_sorted))
    return {LENS_CONFLUENCE: conf_stream, LENS_COUNTER: ctr_stream}


def _stamp_sub_wvmi_trigger_meta(
    results_by_lens: Dict[str, list],
    streams_by_lens: Dict[str, List[Tuple[int, str]]],
    *,
    parent_df: pd.DataFrame,
    m15_df: pd.DataFrame,
    lens_dfs: Dict[str, pd.DataFrame],
    parent_path_id: str,
) -> None:
    """Plan G G4 — trigger metadata PER LENS, a post-pass over each lens df's
    mirrored `attrs["wvmi"]` (the records exist whatever the stream says: the
    trigger is attribution, stamped retroactively, never a gate).

    Per lens: the lens's stream, each entry LOH-mapped once
    (`_map_parent_idx_to_m15_hour_end`), sorted by `(m15_idx, parent_idx)`;
    per sub on the lens, the FIRST entry inside the sub's real-time window
    `[meta["start_idx"], meta["m15_end_idx"]]` (the edge for an open sub).
    Every record of that lens df is joined to its sub on `meta["sub_id"]`
    (never position) and gets, as its FIRST meta keys:
    `triggered_by_event_idx` (the PARENT idx — H1 coords, never translated,
    LANDMINES "WVMI Records Carry Mixed-Coordinate Meta") /
    `triggered_by_event_type` — both None when no entry lands in the window —
    and `parent_path_id` (always the parent entity, Plan G Q9). On a sub row
    `triggered_by_*` means "the lens's first WVMI-class trigger inside the
    sub's window" (a declared meaning change, Plan G Q7); only that lens's copy
    is touched."""
    from engine_v2.multitf.entity_df_mutation import _map_parent_idx_to_m15_hour_end

    for lens, lens_df in lens_dfs.items():
        mapped: List[Tuple[int, int, str]] = []
        for parent_idx, event_type in streams_by_lens[lens]:
            m15_idx = _map_parent_idx_to_m15_hour_end(int(parent_idx), parent_df, m15_df)
            if m15_idx is None:
                continue
            mapped.append((int(m15_idx), int(parent_idx), event_type))
        mapped.sort(key=lambda t: (t[0], t[1]))

        trigger_by_sub: Dict[int, dict] = {}
        for res in results_by_lens[lens]:
            start, end = res.meta["start_idx"], res.meta["m15_end_idx"]
            hit = next((t for t in mapped if start <= t[0] <= end), None)
            # the join key must be unique on the lens (a pool `sub_id` is)
            assert res.meta["sub_id"] not in trigger_by_sub, (
                f"[wvmi] sub_id {res.meta['sub_id']} twice on lens {lens}"
            )
            trigger_by_sub[res.meta["sub_id"]] = {
                "triggered_by_event_idx": hit[1] if hit is not None else None,
                "triggered_by_event_type": hit[2] if hit is not None else None,
                "parent_path_id": parent_path_id,
            }
        for rec in lens_df.attrs.get("wvmi", []):
            trigger = trigger_by_sub[rec.meta["sub_id"]]
            rec.meta = {**trigger, **{k: v for k, v in rec.meta.items() if k not in trigger}}


def _count_sub_wvmi(sub_results: list) -> Dict[str, Any]:
    """The run.log summary `{"acted", "records", "by_started_by", "by_lens"}`,
    per UNIQUE sub from its projection's own `wvmi_records` (counting the lens
    dfs would count a dual-lens sub's records twice). `acted` = subs with at
    least one record; `by_lens[l]` += the sub's record count for every lens it
    is on (its records land on each)."""
    counts: Dict[str, Any] = {
        "acted": 0, "records": 0, "by_started_by": {}, "by_lens": {},
    }
    for res in sub_results:
        recs = res.wvmi_records
        if not recs:
            continue
        counts["acted"] += 1
        counts["records"] += len(recs)
        sb = res.meta.get("started_by", "?")
        counts["by_started_by"][sb] = counts["by_started_by"].get(sb, 0) + len(recs)
        # sorted: bare set iteration would fix the dict's key order per process
        # (string hash seed) — run.log prints it.
        for l in sorted(set(res.meta.get("lenses") or ())):
            counts["by_lens"][l] = counts["by_lens"].get(l, 0) + len(recs)
    return counts


def _final_proximity_triggers(
    batch: Dict[tuple, list],
    overlay: Any,
    pool: Any,
) -> Dict[tuple, list]:
    """The H1 proximity lists after the sweep (PLAN_R §5.2): each overlay-driven cycle's scan list (a sub-sourced
    trigger gets `prox_ref_sub_id` = its source sub's FINAL id — numbered after the sweep), every other cycle's batch
    list (collapsed: parent zones only). In the batch's cycle order, then any cycle only the overlay produced.

    ASSERTED (the main WVMI attribution and the `first_counter` trigger read only the first sd of each cycle —
    `zone_proximity.first_sd_proximity_triggers` — from the batch; the chart's `first_counter` lookup from these final
    lists): each cycle's first trigger is the batch's — (idx, direction, trigger_inner, zone_kind). It is on a parent
    zone in both: an sd sub zone is no candidate before the cycle's first sd trigger (PLAN_R §9.2 item 7 — with the
    gate the parent POI can be kept out, and a sub zone beyond it would otherwise pass), and the scan's first candle
    judges the sd side first, against the CTS, as the batch does (opp_sd overlay rungs are judged after it). A POI is
    passed only by a close beyond its outer, so the low reached its inner first; Rule 2 could block it only on a
    narrow cycle whose CTS was not pullback-confirmed, which Rule 1 rules out."""
    from dataclasses import replace as _replace

    def _key(t):
        return (int(t.idx), t.direction, float(t.trigger_inner), t.zone_kind)

    out: Dict[tuple, list] = {}
    keys = list(batch) + [k for k in sorted(overlay.scans) if k not in batch]
    for key in keys:
        if key not in overlay.scans:
            out[key] = list(batch[key])
            continue
        lst = []
        for t in overlay.scans[key].triggers:
            rung = overlay.used.get((key, int(t.idx)))
            if rung is not None:
                t = _replace(t, meta={**t.meta, "prox_ref_sub_id": pool.get_by_pool_idx(rung.sub_pool_idx).sub_id})
            lst.append(t)
        b = batch.get(key, [])
        assert (not b and not lst) or (b and lst and _key(b[0]) == _key(lst[0])), (
            f"[multi_tf:dual] {key}: the sweep's first proximity trigger "
            f"{_key(lst[0]) if lst else None} != the batch's {_key(b[0]) if b else None} — the main WVMI "
            f"attribution and first_counter read it"
        )
        if lst:
            out[key] = lst
    return out


def _assert_proximity_zones_in_projection(overlay: Any, pool: Any, results: list) -> None:
    """PLAN_R §5.2: every sub zone that was ever a proximity REFERENCE (the ones a trigger fired on included) has
    the same inner (kind, cycle) in its sub's REAL projection, and a BOS zone the same outer at every candle it was the
    reference (as of the close, frozen at the sub's end) — the overlay read it as of its own usable moment; a
    difference = a zone that changed after it became usable: a design question for the user, never a silent pick."""
    by_id = {int(r.meta["sub_id"]): r for r in results}
    refs: Dict[tuple, list] = {}
    for key, h, sd_ref, opp_ref, *_rest in overlay.ref_log:
        for rung in (sd_ref, opp_ref):
            if rung is not None and rung.source == "sub":
                refs.setdefault(rung.key, [rung, []])[1].append((key, h))
    for (key, h), rung in overlay.used.items():
        refs.setdefault(rung.key, [rung, []])[1].append((key, h))
    for rung, uses in refs.values():
        sub = pool.get_by_pool_idx(rung.sub_pool_idx)
        res = by_id.get(sub.sub_id)
        key, h = min(uses)
        assert res is not None, f"[multi_tf:dual] {key} H1 {h}: source pool#{sub.pool_idx} has no projection"
        sb = int(res.meta["slice_begin"])
        if rung.zone_kind == "BOS":
            zones = [z for z in res.kl_zones if z.source_kind == "BOS" and int(z.meta["cycle_id"]) == rung.sub_cycle_id]
            inners = [float(z.meta["inner"]) for z in zones]
        else:
            zones = [p for p in res.poi_zones if int(p.meta["cycle_id"]) == rung.sub_cycle_id and is_current_pick(p)]
            inners = [float(p.top) if p.side == "buy" else float(p.bottom) for p in zones]
        assert inners == [rung.inner], (
            f"[multi_tf:dual] {key} H1 {h}: sub_{sub.sub_id} c{rung.sub_cycle_id} {rung.zone_kind} {rung.inner} "
            f"read as of its moment, but the sub's projection has {inners}"
        )
        if rung.zone_kind == "BOS":
            z = zones[0]
            edge = "bottom" if z.side == "buy" else "top"
            steps = z.meta["bounds_steps"]
            for k, hh in uses:
                t = overlay.loh(hh - 1)          # the reference at candle hh was picked knowing LOH(hh - 1)
                if sub.end_idx is not None:
                    t = min(t, int(sub.end_idx))
                real = float(steps[0][edge])
                for s in steps[1:]:
                    if int(s["expanded_idx"]) + sb <= t:
                        real = float(s[edge])
                assert rung.outer_at(hh - 1) == real, (
                    f"[multi_tf:dual] {k} H1 {hh}: sub_{sub.sub_id} c{rung.sub_cycle_id} BOS outer "
                    f"{rung.outer_at(hh - 1)} vs the sub's projection {real}"
                )


def _run_multi_tf_dual(
    h1_df: pd.DataFrame,
    sorted_events: list,
    kl_zones: list,
    poi_zones: list,
    meta: Dict[str, Any],
    registry: StructureRegistry,
    *,
    first_confluence_triggers: list,
    subsequent_confluence_triggers: Optional[list] = None,
    subsequent_counter_triggers: Optional[list] = None,
    main_zone_proximity_triggers: Optional[Dict[tuple, list]] = None,
    m15_floor_seed: Optional[pd.DataFrame] = None,
) -> Tuple[list, list]:
    """Build the M15 sub-structure pool and the two lens dfs (PART4 §17,
    Plan C — replaces the Phase-1 two-entity cadence driver):

      1. detect the H1 triggers (var1 first_confluence, var2 first_counter —
         from `main_zone_proximity_triggers`, each cycle's first sd trigger —,
         var3 subsequent_confluence, var4 subsequent_counter) and tag each
         with its lens + `trigger_idx = LOH(trigger_event_idx)`;
      2. prepare ONE shared M15 feature frame (`prepare_lower_tf_data` once)
         and two lens dfs (copies — views for the chart/export readers);
      3. `build_parent_tables` (§17.6) from the H1 events;
      4. `run_lifecycle_sweep` (§17.6) with the real resolvers / geometry
         builder / reversal handoff injected — every unique sub + its
         TriggerRecords + the unresolved-trigger log land in the pool;
      5. ONE projection per sub (`render_sub_projection`, WVMI included —
         ungated, Plan G) mirrored into every lens df it belongs to, in
         `start_idx` order (later-live wins overlapping structure columns);
      6. the WVMI trigger metadata per lens (`_stamp_sub_wvmi_trigger_meta`,
         Plan G G4) + the per-unique-sub summary;
      7. `attrs["sids"]` (one SidRecord per sub), `attrs["triggers"]` (this
         lens's records incl. zero-length), `attrs["unresolved_triggers"]`
         (pool-wide) on each lens df + registry registration.

    Returns ``(confluence_results, counter_results)`` — the per-sub
    projections rendered on each lens, in `start_idx` order.
    """
    from engine_v2.multitf.first_confluence_pipeline import (
        to_multi_tf_trigger as first_confluence_to_mt,
    )
    from engine_v2.multitf.subsequent_confluence_pipeline import (
        to_multi_tf_trigger as subsequent_confluence_to_mt,
    )
    from engine_v2.multitf.subsequent_counter_pipeline import (
        to_multi_tf_trigger as subsequent_counter_to_mt,
    )
    from engine_v2.multitf.uc1_trigger import detect_uc1_triggers
    from engine_v2.multitf.data_bridge import (
        fetch_lower_tf_data, prepare_lower_tf_data,
    )
    from engine_v2.multitf.entity_df_mutation import (
        _map_parent_idx_to_m15_hour_end,
        _resolve_reversal_start,
        _resolve_trigger_m15_start,
        build_or_get_geometry,
        check_probe_sub_consistency,
        render_sub_projection,
    )
    from engine_v2.multitf.cross_fib_limit import (
        PREV_SUB_TYPES, check_cross_fib_limits, cross_fib_limit_for, first_confluence_probe_limit,
        prev_sub_at_fire,
    )
    from engine_v2.multitf.lifecycle_sweep import SweepTrigger, run_lifecycle_sweep
    from engine_v2.multitf.parent_tables import build_parent_tables
    from engine_v2.multitf.proximity_overlay import ProximityOverlay, project_sub_as_of
    from engine_v2.zones.zone_proximity import build_cycle_proximity_scans
    from engine_v2.multitf.sub_structure_pool import (
        LENS_CONFLUENCE, LENS_COUNTER, SubStructurePool, resolve_lens,
    )

    parent_path = "H1.main"
    lens_paths = {
        LENS_CONFLUENCE: "H1.main >> M15.confluence",
        LENS_COUNTER: "H1.main >> M15.counter",
    }

    # --- 1. Trigger detection ---
    var1_all = list(first_confluence_triggers or [])
    var1_finalized = [t for t in var1_all if t.status == "finalized"]
    var3_all = list(subsequent_confluence_triggers or [])
    var2_triggers = detect_uc1_triggers(
        sorted_events, h1_df, main_zone_proximity_triggers or {},
    )
    var4_all = list(subsequent_counter_triggers or [])

    # The batch var3 / var4 (parent zones only) decide this early return: with no var1 / var2 there is no sub, so
    # no proximity overlay, and the sweep would generate exactly the batch lists (PLAN_R §5.2) — every-empty here
    # means every-empty after the sweep, and a collapsed cycle's batch var3 / var4 still need their unresolved rows.
    if not var1_all and not var2_triggers and not var3_all and not var4_all:
        print(f"[multi_tf:dual] confluence var1 finalized=0/{len(var1_all)} var3=0 | counter var2=0 var4=0")
        print("[multi_tf:dual] no triggers — no subs built")
        return [], []

    # --- 2. ONE shared M15 feature frame + the two lens dfs ---
    pair = h1_df.attrs.get("pair", "NZD_USD")
    h1_start = pd.to_datetime(h1_df["time"].iloc[0], utc=True)
    h1_end = pd.to_datetime(h1_df["time"].iloc[-1], utc=True)
    # Raises on a failed or empty fetch — never a partial frame (data_bridge).
    m15_raw = fetch_lower_tf_data(pair, "M15", h1_start, h1_end)
    m15 = prepare_lower_tf_data(m15_raw, floor_seed=m15_floor_seed)
    m15.attrs["pair"] = pair
    lens_dfs = {
        LENS_CONFLUENCE: m15.copy(),
        LENS_COUNTER: m15.copy(),
    }
    for _df in lens_dfs.values():
        _df.attrs["pair"] = pair
    print(f"[multi_tf:dual] M15 data prepared: {len(m15)} candles (shared frame + 2 lens dfs)")

    # --- 3. Static parent tables (§17.6) ---
    tables = build_parent_tables(sorted_events, h1_df, m15)

    # --- Sweep triggers: lens-tagged + LOH-mapped ---
    def _loh(parent_idx: int) -> int:
        m = _map_parent_idx_to_m15_hour_end(int(parent_idx), h1_df, m15)
        assert m is not None, f"[multi_tf:dual] LOH map failed for H1 idx {parent_idx}"
        return int(m)

    sweep_triggers: List[SweepTrigger] = []
    for v1 in var1_all:
        mt = first_confluence_to_mt(v1, h1_df)
        sweep_triggers.append(SweepTrigger(
            lens=resolve_lens("first_confluence"),
            parent_sid=int(mt.parent_sid), parent_cycle_id=int(mt.parent_cycle_id),
            trigger_type="first_confluence",
            trigger_idx=_loh(v1.trigger_event_idx), direction=int(mt.lower_sd),
            trigger_event_idx=int(v1.trigger_event_idx), source=mt,
            pending=(v1.status != "finalized"),
            parent_input_idx=int(v1.input_idx),
        ))
    for v2 in var2_triggers:
        tei = v2.meta.get("trigger_event_idx")
        assert tei is not None, (
            f"[multi_tf:dual] first_counter sid={v2.parent_sid} cycle={v2.parent_cycle_id} "
            f"has no trigger_event_idx"
        )
        sweep_triggers.append(SweepTrigger(
            lens=resolve_lens("first_counter"),
            parent_sid=int(v2.parent_sid), parent_cycle_id=int(v2.parent_cycle_id),
            trigger_type="first_counter",
            trigger_idx=_loh(tei), direction=int(v2.lower_sd),
            trigger_event_idx=int(tei), source=v2,
            parent_input_idx=v2.meta["parent_input_idx"],   # uc1 always writes it — a miss fails loudly
        ))
    def _var3_sweep_trigger(v3) -> SweepTrigger:
        mt = subsequent_confluence_to_mt(v3, h1_df)
        return SweepTrigger(
            lens=resolve_lens("subsequent_confluence"),
            parent_sid=int(mt.parent_sid), parent_cycle_id=int(mt.parent_cycle_id),
            trigger_type="subsequent_confluence",
            trigger_idx=_loh(v3.trigger_event_idx), direction=int(mt.lower_sd),
            trigger_event_idx=int(v3.trigger_event_idx), source=mt,
            parent_input_idx=int(v3.input_idx),
        )

    def _var4_sweep_trigger(v4) -> SweepTrigger:
        mt = subsequent_counter_to_mt(v4, h1_df)
        return SweepTrigger(
            lens=resolve_lens("subsequent_counter"),
            parent_sid=int(mt.parent_sid), parent_cycle_id=int(mt.parent_cycle_id),
            trigger_type="subsequent_counter",
            trigger_idx=_loh(v4.trigger_event_idx), direction=int(mt.lower_sd),
            trigger_event_idx=int(v4.trigger_event_idx), source=mt,
            parent_input_idx=int(v4.input_idx),
        )

    # --- 3b. The proximity overlay (PLAN_R step 2, §5.2) ---
    # Every NON-collapsed parent cycle's proximity scan is re-driven INSIDE the sweep (the overlay reads sub zones, and
    # subs come from its triggers): the same `CycleProximityScan`s the batch built (`build_cycle_proximity_scans`, the
    # batch's own inputs), stepped per H1 candle at LOH(h − 1). Its subsequent_* triggers are generated there; only a
    # collapsed cycle's (parent zones only — no sub exists there) come from the batch lists.
    scans = build_cycle_proximity_scans(
        h1_df, sorted_events, kl_zones, poi_zones, _pip_size_from_pair(h1_df), "H1",
    )
    for key in scans:
        assert tables.has_cycle(*key), f"[multi_tf:dual] proximity cycle {key} has no parent CTS_ESTABLISHED"
    tick_scans = {k: sc for k, sc in scans.items() if not tables.is_collapsed(*k)}
    var3_batch_kept = [v for v in var3_all if (v.parent_sid, v.parent_cycle_id) not in tick_scans]
    var4_batch_kept = [v for v in var4_all if (v.parent_sid, v.parent_cycle_id) not in tick_scans]
    for v3 in var3_batch_kept:
        sweep_triggers.append(_var3_sweep_trigger(v3))
    for v4 in var4_batch_kept:
        sweep_triggers.append(_var4_sweep_trigger(v4))

    def _make_proximity_triggers(key, trig_list, h: int):
        # The detectors on the cycle's list so far (they read only list[i-1], list[i-2] and the H1 OHLC in
        # [prior.idx, h]); the entries AT candle h are the new ones.
        one = {key: list(trig_list)}
        made = []
        for v3 in detect_subsequent_confluence_triggers(sorted_events, one, h1_df, parent_tf="H1"):
            if int(v3.trigger_event_idx) == int(h):
                made.append((v3, _var3_sweep_trigger(v3)))
        for v4 in detect_subsequent_counter_triggers(sorted_events, one, h1_df, parent_tf="H1"):
            if int(v4.trigger_event_idx) == int(h):
                made.append((v4, _var4_sweep_trigger(v4)))
        return made


    # --- 4. The sweep (§17.6) ---
    sub_pool = SubStructurePool()

    def _resolve_start(t: SweepTrigger, hi: int, *, cycle0_proximity_blocked: bool):
        # The sibling window's raw-frame fallback must not reach before the parent cycle (PLAN_R §2):
        # bounded at the cycle's CTS-established MOMENT on M15 — not the real-time floor, which a
        # retroactive cycle's triggers precede (the user, 2026-10-20).
        # A first_confluence probe's Phase 2 MS reads its sub's cross-fib limit (PLAN_T T1), lazily.
        fc_limit = (first_confluence_probe_limit(t, h1_events=sorted_events, parent_tables=tables)
                    if t.trigger_type == "first_confluence" else None)
        return _resolve_trigger_m15_start(
            t.source, h1_df, m15, pool=sub_pool, hi=hi,
            m15_parent_cts_established_idx=_loh(tables.cts_moment[t.cycle]), parent_path=parent_path,
            cross_fib_limit=fc_limit, cycle0_proximity_blocked=cycle0_proximity_blocked,
        )

    def _build_geometry(key, bos0_inner, cross_fib_limit, *, cycle0_proximity_blocked):
        return build_or_get_geometry(
            sub_pool, m15, parent_path=key.parent_path, sd=key.direction,
            start_abs=key.starting_idx, bos0_inner=bos0_inner,
            cross_fib_limit=cross_fib_limit, cycle0_proximity_blocked=cycle0_proximity_blocked,
            timeframe=key.sub_tf,
        )

    def _resolve_cross_fib_limit(t: SweepTrigger, record_start: int, reversing_sub):
        # PLAN_I R6-2 (a): at the fire, x−1 = the latest sub KNOWN to start by the record's start.
        prev = (prev_sub_at_fire(sub_pool.all(), record_start)
                if t.trigger_type in PREV_SUB_TYPES else None)
        return cross_fib_limit_for(
            t.trigger_type, t.cycle, int(t.direction), int(record_start),
            h1_events=sorted_events, parent_tables=tables, reversing_sub=reversing_sub, prev_sub=prev,
        )

    def _resolve_reversal(sub, R, probe_direction):
        return _resolve_reversal_start(
            sub_pool, sub, R, probe_direction, m15, timeframe="M15", parent_path=parent_path,
        )

    overlay = ProximityOverlay(
        scans=tick_scans, pool=sub_pool, loh=_loh, project=project_sub_as_of,
        make_triggers=_make_proximity_triggers,
    )
    sweep = run_lifecycle_sweep(
        sweep_triggers, pool=sub_pool, tables=tables,
        resolve_start=_resolve_start, build_geometry=_build_geometry,
        resolve_reversal=_resolve_reversal, resolve_cross_fib_limit=_resolve_cross_fib_limit,
        parent_path=parent_path, sub_tf="M15", proximity=overlay,
        check_probe_sub_consistency=check_probe_sub_consistency,
    )
    # The R6-2 tripwire: P re-derived the §1.2 way at each sub's start (a mismatch WARNs, the stored P stays).
    check_cross_fib_limits(sub_pool, sorted_events, tables)

    # --- 4b. The FINAL H1 proximity lists (PLAN_R §5.2) replace the batch's everywhere downstream ---
    final_zpt = _final_proximity_triggers(main_zone_proximity_triggers or {}, overlay, sub_pool)
    var3_all = sorted(var3_batch_kept + [v for v, st in overlay.generated if st.trigger_type == "subsequent_confluence"],
                      key=lambda t: t.trigger_event_idx)
    var4_all = sorted(var4_batch_kept + [v for v, st in overlay.generated if st.trigger_type == "subsequent_counter"],
                      key=lambda t: t.trigger_event_idx)
    h1_df.attrs["zone_proximity_triggers"] = final_zpt
    h1_df.attrs["subsequent_confluence_triggers"] = var3_all
    h1_df.attrs["subsequent_counter_triggers"] = var4_all
    meta["zone_proximity_triggers"] = final_zpt
    meta["subsequent_confluence_triggers"] = var3_all
    meta["subsequent_counter_triggers"] = var4_all
    meta["proximity_overlay"] = overlay
    print(
        f"[multi_tf:dual] confluence var1 finalized="
        f"{len(var1_finalized)}/{len(var1_all)} "
        f"var3={len(var3_all)} | counter var2={len(var2_triggers)} "
        f"var4={len(var4_all)}"
    )
    n_records = len(sub_pool.all_records())
    print(
        f"[pool] unique subs={len(sub_pool.all())} records={n_records} "
        f"unresolved={len(sweep.unresolved)} spawned_reversals={len(sweep.spawned)}"
    )
    for _s in sub_pool.all():
        print(
            f"[pool] sub_id={_s.sub_id} pool#{_s.pool_idx} key=(M15,{_s.direction},{_s.starting_idx}) "
            f"start={_s.start_idx} end={_s.end_idx} reason={_s.end_reason} "
            f"lenses={sorted(_s.lenses())} nat_rev={_s.natural_reversal_idx} "
            f"relative_dir={_s.relative_dir_segments} "
            f"records={[(r.lens, (r.parent_sid, r.parent_cycle_id), r.trigger_sub_sid, r.trigger_type, r.trigger_idx, r.start_idx, r.end_idx, r.end_reason, 'ZL' if r.is_zero_length else '') for r in _s.records]}"
        )
    for u in sweep.unresolved:
        print(
            f"[pool] unresolved lens={u.lens} parent=({u.parent_sid},{u.parent_cycle_id}) "
            f"type={u.trigger_type} trigger_idx={u.trigger_idx} reason={u.reason} detail={u.detail}"
        )

    # --- 5. One projection per sub, mirrored per lens, in start_idx order ---
    # (= `sub_id` order: the sweep numbers the subs by (start_idx, creation), PLAN_I D4)
    rendered = [s for s in sub_pool.all() if s.start_idx is not None]
    rendered.sort(key=lambda s: (s.start_idx, s.sub_id))
    results_by_lens: Dict[str, list] = {LENS_CONFLUENCE: [], LENS_COUNTER: []}
    all_results: list = []
    for sub in rendered:
        replacer = sub_pool.get_by_id(sub.ended_by_sub_id) if sub.ended_by_sub_id is not None else None
        res = render_sub_projection(
            sub, m15, lens_paths=lens_paths, lens_dfs=lens_dfs, timeframe="M15",
            ended_by_starting_idx=(int(replacer.starting_idx) if replacer is not None else None),
        )
        all_results.append(res)
        for lens in sub.lenses():
            results_by_lens[lens].append(res)
    for sub in sub_pool.all():
        if sub.start_idx is None:
            print(
                f"[pool] pool#{sub.pool_idx} key=(M15,{sub.direction},{sub.starting_idx}) "
                f"has no live record — no sub_id, logged, not rendered"
            )
    _assert_proximity_zones_in_projection(overlay, sub_pool, all_results)

    # --- 6. WVMI trigger attribution per lens (Plan G G4) ---
    # The records were computed inside each projection (step 5, ungated) and
    # mirrored into every lens df the sub is on, each copy with its lens's path.
    _stamp_sub_wvmi_trigger_meta(
        results_by_lens,
        _wvmi_trigger_streams_by_lens(
            tables.cycles(), final_zpt, var3_all, var4_all,
        ),
        parent_df=h1_df, m15_df=m15, lens_dfs=lens_dfs, parent_path_id=parent_path,
    )
    wvmi_counts = _count_sub_wvmi(all_results)
    print(
        f"[multi_tf:dual] sub wvmi acted={wvmi_counts['acted']} "
        f"records={wvmi_counts['records']} by_started_by={wvmi_counts['by_started_by']} "
        f"by_lens={wvmi_counts['by_lens']}"
    )

    # --- 7. Sid records, record tables, registry ---
    unresolved = list(sweep.unresolved)
    for lens, lens_df in lens_dfs.items():
        lens_results = results_by_lens[lens]
        lens_df.attrs["triggers"] = [
            r for r in sub_pool.all_records() if r.lens == lens
        ]
        lens_df.attrs["unresolved_triggers"] = unresolved
        lens_df.attrs["sids"] = build_sid_records_for_subordinate(lens_results)
        print(
            f"[sid_records] {lens_paths[lens]} subs={len(lens_df.attrs['sids'])} "
            f"records={len(lens_df.attrs['triggers'])}"
        )
        if lens_results:
            registry.register(
                lens_paths[lens], df=lens_df, timeframe="M15",
                role="subordinate", starting_alignment=lens,
            )
    meta["sub_pool"] = sub_pool
    meta["parent_tables"] = tables
    # Every lens df (registered or not) for the pool-table exports — a lens
    # with records but no rendered sub is not registered (no chart) yet its
    # `_triggers.csv` and the pool-wide unresolved table must still be written.
    meta["sub_lens_dfs"] = dict(lens_dfs)
    print(
        f"[multi_tf:dual] confluence results: {len(results_by_lens[LENS_CONFLUENCE])} subs; "
        f"counter results: {len(results_by_lens[LENS_COUNTER])} subs"
    )
    return results_by_lens[LENS_CONFLUENCE], results_by_lens[LENS_COUNTER]


def _validate_input(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_CANDLE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"[pipeline] Missing required columns: {missing}")
    if df.empty:
        raise ValueError("[pipeline] Input df is empty")
