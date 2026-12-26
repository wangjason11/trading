"""The orchestrator's reversal map is the REALISED reversal (2026-09-27; zones-audit latent bug (d)).

`_run_downstream_pipeline` used to key `reversal_confirmed_by_sid` on the last `REVERSAL_CANDIDATE.meta["apply_idx"]`
per structure — a SCHEDULED apply. The candidate is emitted when the reversal is scheduled and survives rewinds; a
watch expiry (run BEFORE the pending apply in the per-candle step) discards it; and a reversal found at a step anchor
under the frozen threshold (`_best_bopb_pattern_at_anchor`) applies at R, EARLIER than the watch candidate's scheduled
apply P, which stays in the stream (the old map overshot to P). That map fed FibTracker's Scenario-1 checks (`reversal_confirmed_idx`), the ended
sid's fib terminals (`set_reversal_terminals`) and the prev-BOS line END, while KL / POI / the fib finalize / charts
read the realised `STATE_CHANGED(to=reversal)`. Now (user decision A) the map is the canonical
`structure_lifecycle.compute_reversal_idx_by_sid`, shifted to the new sid: `reversal_idx_by_new_sid`.
Reference window: every candidate realised at its apply — 0 cells (measured, 2026-09-27).

PLAN_Y stage 2 S8 (2026-12-26): a `REVERSAL_CANDIDATE` is written only when a reversal is DECIDED (its `apply_idx` =
the reversal's candle), so the engine no longer emits a discarded or an overshooting candidate. The readers' rule
stands — the map is the realised `STATE_CHANGED(to=reversal)`, never a candidate's `apply_idx` — and is pinned here
with candidates put into the stream by hand.
"""
from __future__ import annotations

import contextlib
import copy
import io

import pytest

from engine_v2.tests._cross_fib_limits import main_limits

import engine_v2.zones.fib_tracker as ft
from engine_v2.pipeline.orchestrator import _run_downstream_pipeline
from engine_v2.structure.event_fields import CTS_UPDATED_RAW_VIA
from engine_v2.structure.market_structure import StructureEvent
from engine_v2.structure.structure_engine import compute_bounded_structure
from engine_v2.tests._event_factory import make_bos_confirmed, make_cts_established, make_cts_updated
from engine_v2.tests.test_ms_stop_after_cts import _make_double_rewind_data
from engine_v2.tests.test_unified_probe import _prepare_df
from engine_v2.tests._cross_fib_limits import NO_P


def _ms(end_idx):
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_bounded_structure(_prepare_df(_make_double_rewind_data()), 0, 1, end_idx=end_idx, cross_fib_limit=NO_P)


def _downstream(res, events, cap):
    with contextlib.redirect_stdout(io.StringIO()):
        return _run_downstream_pipeline(res.df, events, 1, lifecycle_cap=cap, cross_fib_limits=main_limits(events))


def _cands(events):
    return [(e.idx, e.meta["apply_idx"]) for e in events if e.type == "REVERSAL_CANDIDATE"]


def _reversals(events):
    return [e.idx for e in events if e.type == "STATE_CHANGED" and e.meta.get("to") == "reversal"]


def _dead_candidate(anchor, apply_idx):
    """A candidate with no reversal at its `apply_idx` — not emitted since PLAN_Y stage 2 S8; the readers must
    ignore it all the same."""
    return StructureEvent(idx=anchor, category="STRUCTURE", type="REVERSAL_CANDIDATE", price=0.5998,
                          meta={"structure_id": 0, "struct_direction": 1, "apply_idx": apply_idx,
                                "pattern_anchor_idx": anchor, "expires_idx": anchor + 5, "pattern": "one_maru_opposite",
                                "bos_frozen": 0.5998, "winning_lock": 0.5998, "set_start_idx": anchor})


@pytest.mark.parametrize("end_idx", [13, 16])
def test_a_discarded_reversal_candidate_ends_no_fib(end_idx):
    """`_make_double_rewind_data` bounded at 13 / 16: candle 4 close-breaks BOS_0 and opens a watch; cycle 1 is
    established at 8 inside that watch and ends it (MARKET_STRUCTURE_SPEC "A new cycle ends an open watch") — cycle 2
    at 12, and nothing reverses: the run writes no candidate. A dead one is put in by hand (first candle 4, apply 9 —
    what the look-ahead scheduling wrote until S8): no fib may end in a phantom 'reversal' at 9 (inside cycle 1,
    8-12): cycle 1's ends at the next cycle, cycle 2's at the run's cap, like the KL zones."""
    res = _ms(end_idx)
    assert _cands(res.events) == [] and _reversals(res.events) == []                # the run writes none
    assert [(int(e.idx), e.meta["pattern_anchor_idx"], e.meta["outcome"]) for e in res.events
            if e.type == "REVERSAL_WATCH_END"] == [(8, 4, "superseded"), (10, 9, "failed")]
    res.events.append(_dead_candidate(4, 9))
    assert _cands(res.events) == [(4, 9)]                                           # a dead candidate
    assert [(e.meta["cycle_id"], e.idx) for e in res.events if e.type == "CTS_ESTABLISHED"] == [(0, 2), (1, 8), (2, 12)]
    assert [e.meta.get("ended_watch_pattern_anchor_idx") for e in res.events if e.type == "BOS_CONFIRMED"] == [None, 4, None]
    fibs = {(f.structure_id, f.cycle_id): f for f in _downstream(res, res.events, end_idx)["fib_states"]}
    assert (fibs[(0, 1)].start_idx, fibs[(0, 1)].end_idx, fibs[(0, 1)].end_reason) == (8, 12, "new_cycle")
    assert (fibs[(0, 2)].start_idx, fibs[(0, 2)].end_idx, fibs[(0, 2)].end_reason) == (12, end_idx, "lifecycle_end")


def test_the_realised_reversal_still_ends_the_fib():
    """Positive control, the full fixture: the watch opened on 14 reverses at 17 (its candidate: first candle 14,
    apply 17) -> the last cycle's fib (cycle 2, from 12) ends in 'reversal' at 17."""
    res = _ms(None)
    assert _cands(res.events) == [(14, 17)] and _reversals(res.events) == [17]
    fibs = {(f.structure_id, f.cycle_id): f for f in _downstream(res, res.events, None)["fib_states"]}
    assert (fibs[(0, 2)].start_idx, fibs[(0, 2)].end_idx, fibs[(0, 2)].end_reason) == (12, 17, "reversal")


def test_every_reader_gets_the_realised_reversal_not_the_last_candidate(monkeypatch):
    """Candidates that disagree with the realised reversal on both sides (put in by hand — the engine writes
    neither since PLAN_Y stage 2 S8): a dead one at 4 (apply 9) and the watch's candidate at 14 with its apply moved
    to 19 — while sid 0 reverses at 17, EARLIER than 19. sid 1 (down) follows —
    established
    retroactively BEFORE the reversal (as on H1: sid 1's first ESTs 703 / 748 < sid 0's reversal 902), with raw
    updates at 14 (known before 17) and 17. Every reader of the map — the ended sid's terminals and the prev-BOS
    line END (the first sid-1 CTS known at/after the reversal: the update at 17, not the EST at 13 a 9 would pick,
    nor none as 19 would) — gets 17, never the first (9) or the last (19) candidate. (FibTracker's Scenario-1
    argument, the third reader, is retired with the H1-main logic — PLAN_I S4.)"""
    res = _ms(None)
    events = copy.deepcopy(res.events)
    for e in events:
        if e.type == "REVERSAL_CANDIDATE" and e.meta["apply_idx"] == 17:
            e.meta["apply_idx"] = 19          # a candidate whose apply is later than the realised 17
    events.insert(next(k for k, e in enumerate(events) if int(e.idx) > 4), _dead_candidate(4, 9))
    assert _cands(events) == [(4, 9), (14, 19)] and _reversals(events) == [17]
    sid1 = dict(structure_id=1, cycle_id=0, struct_direction=-1)
    events += [
        make_bos_confirmed(bos_anchor_idx=11, confirmed_at=13, price=0.60720, **sid1),
        make_cts_established(cts_anchor_idx=13, confirmed_at=13, price=0.60380, **sid1),
        make_cts_updated(cts_anchor_idx=14, via=CTS_UPDATED_RAW_VIA, price=0.58980, meta=dict(sid1)),
        make_cts_updated(cts_anchor_idx=17, via=CTS_UPDATED_RAW_VIA, price=0.58780, meta=dict(sid1)),
    ]
    seen = {"terminals": []}
    real_term = ft.FibTracker.set_reversal_terminals

    def term(self, m):
        seen["terminals"].append(dict(m))
        return real_term(self, m)

    monkeypatch.setattr(ft.FibTracker, "set_reversal_terminals", term)
    out = _downstream(res, copy.deepcopy(events), None)
    assert seen["terminals"] == [{1: 17}]
    assert [(ln["structure_id"], ln["end_idx"]) for ln in out["prev_bos_lines"]] == [(1, 17)]   # 9 -> 13, 19 -> none
