"""PLAN_X X1 — `REVERSAL_CANDIDATE.meta["pattern"]` names the scheduled reversal pattern.

Until 2026-10-28 `_schedule_reversal_from_anchor` read `getattr(ev_r, "pat") or getattr(ev_r, "pattern") or "?"` on a
`PatternEvent`, whose name field is `name` — so every candidate (and the `[RV_SCHEDULE]` / `[RV_APPLY]` debug lines)
said `"?"` (GOTCHAS "`REVERSAL_CANDIDATE.meta["pattern"]` Is Always `"?"`", found by Plan A's L4 verifier). The
candidate that realises is applied by the STATE_CHANGED -> reversal, which names the same `PatternEvent` (`ev.name`),
so the two must agree. Two paths until PLAN_Y stage 2 S8 (a pending reversal applied by
`_maybe_apply_pending_reversal`, and a reversal winner applied at its own anchor's step); since S8 one: the watch set
decides the reversal on its candle and writes the candidate there, with the pattern it applies.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest

from engine_v2.structure.structure_engine import compute_bounded_structure
from engine_v2.tests import test_ms_bounded_equals_truncated as _bet
from engine_v2.tests._cross_fib_limits import NO_P
from engine_v2.tests.test_unified_probe import _make_cycle0_reversal_data, _prepare_df

_CASES = {
    # (rows, sd, the realised reversal candle, how it applies)
    "pending_reversal_applied": (_bet._make_reversing_data, -1, 11),
    "reversal_winner": (_make_cycle0_reversal_data, 1, 10),
}


def _run(rows_fn, sd):
    out = io.StringIO()
    with redirect_stdout(out):
        res = compute_bounded_structure(_prepare_df(rows_fn()), 0, sd, cross_fib_limit=NO_P,
                                        cycle0_proximity_blocked=True)
    return res, out.getvalue()


@pytest.mark.parametrize("case", sorted(_CASES))
def test_the_candidate_names_the_pattern_its_reversal_applies(case):
    rows_fn, sd, rev_idx = _CASES[case]
    res, _ = _run(rows_fn, sd)
    reversals = [e for e in res.events if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
    assert [int(e.idx) for e in reversals] == [rev_idx]
    realised = [e for e in res.events
                if e.type == "REVERSAL_CANDIDATE" and int(e.meta["apply_idx"]) == rev_idx]
    assert realised, "the fixture's reversal was scheduled as a candidate"
    for cand in realised:
        assert cand.meta["pattern"] == reversals[0].meta["pat"]
    for cand in (e for e in res.events if e.type == "REVERSAL_CANDIDATE"):
        assert cand.meta["pattern"] not in ("?", "", None)


def test_the_rv_apply_line_names_the_pattern():
    """The debug line of a decided reversal names its pattern, first candle, candle and locks. No `[RV_SCHEDULE]`
    line any more (PLAN_Y stage 2 S8): nothing is scheduled ahead."""
    res, log = _run(_bet._make_reversing_data, -1)
    pat = next(e.meta["pat"] for e in res.events if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal")
    applied = [line for line in log.splitlines() if line.startswith("[RV_APPLY]")]
    assert applied == [f"[RV_APPLY] i=11 anchor=10 apply=11 pat={pat} lock=0.61340 bos_frozen=0.61340"]
    assert not [line for line in log.splitlines() if line.startswith("[RV_SCHEDULE]")]
