"""PLAN_Y stage 2, S3 (2026-12-25): every pick a cycle's IC selection has had is kept (the user, PLAN_Y §10.5: the
CURRENT pick is the POI, live from the candle it is picked; a replaced pick ends there, "re-picked"; both stay on the
record).

Pinned here: the fib tracker's per-event record log (`FibTracker.record_history`); the pick history built from the
as-of asks (`poi_zones._cycle_pick_records`: one pick over consecutive asks, a replaced pick, a stretch with no pick,
a dropped pick, a pick that never lived, the tripwire); the activation history limited to the picked candles
(`_mask_to_picked`); the POI records (`derive_poi_zones`: the `repicked` end, `picked_idx` / `not_picked_idx`) and
the by-location readers' filter (`is_current_pick`). The measured picks of five windows:
`plans/plan_y_inputs/s3_poi_picks.txt`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
from types import SimpleNamespace

import pytest

import engine_v2.zones.poi_zones as poi_zones
from engine_v2.tests.test_plan_h_landing_b import _pipeline
from engine_v2.tests.test_unified_probe import _make_ip_multicycle_data
from engine_v2.zones.poi_zones import (
    POI_END_REPICKED,
    POI_OFF_NOT_PICKED,
    ICRecordSelection,
    POIConfig,
    _cycle_pick_records,
    _is_pick_on_a_candle,
    _mask_to_picked,
    is_current_pick,
)


# --------------------------------------------------------------------------- the pick history from the asks

def _sel(ic):
    return SimpleNamespace(pick=None if ic is None else SimpleNamespace(ic_idx=ic))


def _asks(*pairs):
    """`(t, ic)` pairs -> `_pick_asks`' rows, each with its own fib record / selection stand-ins."""
    return [(t, ic, f"fs@{t}", _sel(ic)) for t, ic in pairs]


def _current(ic):
    return ICRecordSelection(fib_state="fs@final", cts_established_idx=10, selection=_sel(ic))


def _records(asks, current, *, live_from=10, live_to=None, closing_idx=None):
    return _cycle_pick_records(asks, current, 10, live_from, live_to, "sid=0 cycle=1", closing_idx=closing_idx)


def test_one_pick_over_consecutive_asks_is_one_record_picked_at_the_first():
    earlier, current = _records(_asks((10, 7), (11, 7), (14, 7), (15, 7)), _current(7))
    assert earlier == []
    assert (current.picked_idx, current.not_picked, current.earlier, current.replaced_idx) == (10, (), False, None)
    assert current.fib_state == "fs@final"                       # the current record keeps the FINAL selection


def test_a_replaced_pick_ends_where_the_other_candle_is_picked():
    earlier, current = _records(_asks((10, 7), (11, 7), (14, 9), (15, 9)), _current(9))
    rec, = earlier
    assert (rec.selection.pick.ic_idx, rec.picked_idx, rec.replaced_idx, rec.earlier) == (7, 10, 14, True)
    assert rec.fib_state == "fs@11"                              # the record as of the LAST ask it was the pick
    assert rec.not_picked == ()
    assert (current.picked_idx, current.replaced_idx, current.earlier) == (14, None, False)


def test_two_replacements_keep_every_pick_in_order():
    earlier, current = _records(_asks((10, 7), (12, 9), (13, 9), (16, 8)), _current(8))
    assert [(r.selection.pick.ic_idx, r.picked_idx, r.replaced_idx) for r in earlier] == [(7, 10, 12), (9, 12, 16)]
    assert current.picked_idx == 16


def test_a_stretch_with_no_pick_leaves_the_pick_on_the_record_and_resumes():
    earlier, current = _records(_asks((10, 7), (12, None), (13, None), (15, 7), (16, 7)), _current(7))
    assert earlier == []
    assert (current.picked_idx, current.not_picked) == (10, ((12, 15),))


def test_a_pick_dropped_with_no_new_pick_stays_as_an_earlier_record_left_open():
    """The cycle ends with no record (`current` None): the last pick is kept, without a pick from the drop on."""
    earlier, current = _records(_asks((10, 7), (11, 7), (12, None), (13, None)), None)
    rec, = earlier
    assert current is None
    assert (rec.selection.pick.ic_idx, rec.picked_idx, rec.replaced_idx, rec.not_picked) == (7, 10, None, ((12, None),))
    assert rec.fib_state == "fs@11"


def test_no_pick_then_another_candle_ends_the_first_at_the_new_pick():
    earlier, current = _records(_asks((10, 7), (12, None), (15, 9)), _current(9))
    rec, = earlier
    assert (rec.picked_idx, rec.replaced_idx, rec.not_picked) == (10, 15, ((12, 15),))
    assert current.picked_idx == 15


def test_a_pick_counts_from_the_cycles_lifecycle_start():
    earlier, current = _records(_asks((10, 7), (11, 7), (14, 9)), _current(9), live_from=12)
    assert [(r.picked_idx, r.replaced_idx) for r in earlier] == [(12, 14)]      # picked at 10, the cycle lives from 12
    assert current.picked_idx == 14
    earlier, current = _records(_asks((10, 7), (11, None), (12, 7)), _current(7), live_from=13)
    assert (current.picked_idx, current.not_picked) == (13, ())                 # a stretch over before the start: gone


def test_a_pick_replaced_before_the_lifecycle_start_never_lived():
    earlier, current = _records(_asks((10, 7), (11, 9), (12, 9)), _current(9), live_from=11)
    assert earlier == []                                         # IC 7: [11, 11) holds no candle
    assert current.picked_idx == 11
    earlier, current = _records(_asks((10, 7), (11, 9), (12, 9)), _current(9), live_from=10)
    assert [(r.picked_idx, r.replaced_idx) for r in earlier] == [(10, 11)]


def test_a_pick_left_without_a_pick_before_it_lived_gets_no_record():
    """Reference window, sub 3 cycle 0: picked and left without a pick at the lifecycle start itself."""
    earlier, current = _records(_asks((5, 7), (6, None)), None, live_from=10)
    assert earlier == [] and current is None


def test_a_collapsed_cycles_current_record_gets_no_picked_idx():
    earlier, current = _records(_asks((10, 7), (11, 7)), _current(7), live_from=10, live_to=10)
    assert earlier == []
    assert current.picked_idx is None and current.not_picked == ()


# The final selection is tied to the cycle's last ask (the landing review, 2026-12-25): when they disagree the history
# is closed on the final selection at the cycle's last candle and a WARNING names both - never two current picks,
# never a live pick the final selection does not have, never a final pick left marked dropped.

def test_a_final_pick_that_is_another_candle_than_the_last_asks_closes_the_history_on_it(capsys):
    earlier, current = _records(_asks((10, 7), (11, 7)), _current(9), live_to=20, closing_idx=19)
    assert capsys.readouterr().out == (
        "[poi_picks] WARNING sid=0 cycle=1: the final selection's pick (IC 9) is not the pick as of the cycle's last "
        "ask (t=11: IC 7) - the history is closed on the final selection at candle 19; the candle of the change is "
        "not known\n")
    assert [(r.selection.pick.ic_idx, r.picked_idx, r.replaced_idx, r.not_picked) for r in earlier] == [(7, 10, 19, ())]
    assert (current.picked_idx, current.not_picked, current.fib_state) == (19, (), "fs@final")


def test_a_final_selection_with_no_pick_after_a_last_ask_with_one_drops_that_pick(capsys):
    """Silent before the review: IC 7 stayed live to the cycle's end, a proximity rung, with no line in the log."""
    earlier, current = _records(_asks((10, 7), (11, 7)), _current(None), live_to=20, closing_idx=19)
    assert "the final selection's pick (none) is not the pick as of the cycle's last ask (t=11: IC 7)" in capsys.readouterr().out
    assert [(r.selection.pick.ic_idx, r.picked_idx, r.replaced_idx, r.not_picked) for r in earlier] == [(7, 10, None, ((19, None),))]
    assert current.picked_idx is None
    earlier, current = _records(_asks((10, 7), (11, 7)), None, live_to=20, closing_idx=19)      # no final record at all
    assert [(r.picked_idx, r.replaced_idx, r.not_picked) for r in earlier] == [(10, None, ((19, None),))] and current is None
    assert "WARNING" in capsys.readouterr().out


def test_a_final_pick_after_a_last_ask_with_none_is_picked_again_not_left_dropped(capsys):
    """Silent before the review: the final pick was marked without a pick and left the proximity ladders."""
    earlier, current = _records(_asks((10, 7), (12, None)), _current(7), live_to=20, closing_idx=19)
    assert "the final selection's pick (IC 7) is not the pick as of the cycle's last ask (t=12: none)" in capsys.readouterr().out
    assert earlier == [] and (current.picked_idx, current.not_picked) == (10, ((12, 19),))
    earlier, current = _records(_asks((10, None), (12, None)), _current(7), live_to=20, closing_idx=19)   # never asked with a pick
    assert earlier == [] and (current.picked_idx, current.not_picked) == (19, ())
    assert "WARNING" in capsys.readouterr().out


def test_the_history_is_closed_at_the_last_asks_candle_when_no_closing_candle_is_given(capsys):
    earlier, current = _records(_asks((10, 7), (11, 7)), _current(9))
    assert "at candle 11;" in capsys.readouterr().out
    assert [(r.picked_idx, r.replaced_idx) for r in earlier] == [(10, 11)] and current.picked_idx == 11
    earlier, current = _records(_asks((10, 7), (14, 7)), _current(9), closing_idx=12)           # never before the last ask
    assert "at candle 14;" in capsys.readouterr().out and current.picked_idx == 14


def test_no_warning_when_the_history_ends_on_the_final_pick(capsys):
    _records(_asks((10, 7), (11, 9)), _current(9))
    _records(_asks((10, 7), (11, None)), None)
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("picked, until, gaps, lives", [
    (10, None, (), True),
    (10, 11, (), True),
    (10, 10, (), False),
    (10, 9, (), False),
    (10, None, ((10, None),), False),
    (10, None, ((11, None),), True),
    (10, 14, ((10, 14),), False),
    (10, 15, ((10, 14),), True),
    (10, 20, ((10, 12), (12, 20)), False),
    (10, 20, ((10, 12), (13, 20)), True),
])
def test_is_pick_on_a_candle(picked, until, gaps, lives):
    assert _is_pick_on_a_candle(picked, until, gaps) is lives


# --------------------------------------------------------------------------- the activation history, masked

def _h(*rows):
    return [{"idx": i, "active": a, "reason": r} for i, a, r in rows]


def test_the_mask_returns_the_walks_history_itself_when_nothing_is_cut():
    hist = _h((13, True, "initial"), (15, False, "imbalance_filled"))
    assert _mask_to_picked(hist, 13, (), 30) is hist             # picked at / before the first activation
    assert _mask_to_picked(hist, 11, (), 30) is hist
    assert _mask_to_picked(hist, None, (), 30) is hist           # no pick history
    assert _mask_to_picked([], 13, (), 30) == []


def test_the_mask_starts_the_history_at_the_picked_candle():
    hist = _h((13, True, "initial"), (15, False, "imbalance_filled"), (18, True, "conditions_re-met"))
    assert _mask_to_picked(hist, 14, (), 30) == _h(
        (14, True, "initial"), (15, False, "imbalance_filled"), (18, True, "conditions_re-met"))
    assert _mask_to_picked(hist, 16, (), 30) == _h((18, True, "initial"))
    assert _mask_to_picked(hist, 18, (), 30) == _h((18, True, "initial"))


def test_a_stretch_without_a_pick_is_inactive_with_its_own_reason():
    hist = _h((13, True, "initial"))
    assert _mask_to_picked(hist, 13, ((16, None),), 30) == _h((13, True, "initial"), (16, False, POI_OFF_NOT_PICKED))
    assert _mask_to_picked(hist, 13, ((16, 20),), 30) == _h(
        (13, True, "initial"), (16, False, POI_OFF_NOT_PICKED), (20, True, "conditions_re-met"))


def test_the_walks_own_off_keeps_its_reason_inside_a_stretch_without_a_pick():
    hist = _h((13, True, "initial"), (16, False, "imbalance_filled"), (18, True, "conditions_re-met"))
    # off at 16 by the walk AND by the pick history: the walk's reason; the walk's re-activation at 18 is masked.
    assert _mask_to_picked(hist, 13, ((16, None),), 30) == _h((13, True, "initial"), (16, False, "imbalance_filled"))
    # the walk turns it off first (15), the pick history at 17: one off flip, the walk's.
    hist = _h((13, True, "initial"), (15, False, "imbalance_filled"), (19, True, "conditions_re-met"))
    assert _mask_to_picked(hist, 13, ((17, 21),), 30) == _h(
        (13, True, "initial"), (15, False, "imbalance_filled"), (21, True, "conditions_re-met"))


def test_the_mask_stops_at_the_scan_end():
    hist = _h((13, True, "initial"))
    assert _mask_to_picked(hist, 13, ((16, 20),), 18) == _h((13, True, "initial"), (16, False, POI_OFF_NOT_PICKED))


def test_a_pick_never_active_while_picked_has_an_empty_history():
    hist = _h((13, True, "initial"), (15, False, "imbalance_filled"))
    assert _mask_to_picked(hist, 16, (), 30) == []


# --------------------------------------------------------------------------- the tracker's record log

@pytest.fixture(scope="module")
def multicycle():
    res, out, _ = _pipeline(_make_ip_multicycle_data)
    return res, out


def test_the_record_log_has_one_entry_per_event_that_changed_a_record(multicycle):
    _res, out = multicycle
    t = out["fib_tracker"]
    history = t.record_history()
    moments = [m for m, _records in history]
    assert moments == sorted(moments) and len(set(moments)) == len(moments)
    assert moments == [2, 3, 4, 5, 7, 10, 12, 17, 19, 22, 23, 24, 25]
    for (_m0, before), (_m1, after) in zip(history, history[1:]):
        assert set(before) <= set(after)                         # a record is never dropped from the log
        assert any(after[k] is not before.get(k) for k in after)  # each entry = a changed record object
    # The last entry = the tracker's final records up to the lifecycle stamps (written after the last event).
    final = {(fs.structure_id, fs.cycle_id): fs for fs in t.get_fibs_for_charting()}
    last = history[-1][1]
    assert set(last) == set(final)
    assert all((last[k].bos_idx, last[k].cts_idx, last[k].active, last[k].locked)
               == (final[k].bos_idx, final[k].cts_idx, final[k].active, final[k].locked) for k in final)


def test_a_log_entry_is_a_snapshot_not_the_live_table(multicycle):
    _res, out = multicycle
    history = out["fib_tracker"].record_history()
    first_keys = [set(records) for _m, records in history]
    assert first_keys[0] < first_keys[-1]                        # earlier entries did not grow with the tracker


# --------------------------------------------------------------------------- the POI records

def _poi_rows(pois):
    return [(p.ic_idx, p.meta["cycle_id"], p.meta["picked_idx"], p.meta["not_picked_idx"], p.meta["end_idx"],
             p.meta["end_reason"], [(e["idx"], e["active"], e["reason"]) for e in p.meta["activation_history"]])
            for p in pois]


def test_every_current_pick_carries_the_candle_it_was_picked(multicycle):
    """Three cycles, each picks one candle and keeps it: the history adds `picked_idx` = the first activation and
    nothing else (the fixture's POIs before S3, field for field)."""
    _res, out = multicycle
    assert _poi_rows(out["poi_zones"]) == [
        (7, 1, 10, None, 17, "next_cycle",
         [(10, True, "initial"), (15, False, "imbalance_filled"), (16, True, "conditions_re-met")]),
        (14, 2, 17, None, 22, "next_cycle", [(17, True, "initial"), (21, False, "imbalance_filled")]),
        (19, 3, 22, None, None, None, [(22, True, "initial")]),
    ]
    assert all(is_current_pick(p) for p in out["poi_zones"])


def _derive(res, out, records):
    with contextlib.redirect_stdout(io.StringIO()):
        return poi_zones.derive_poi_zones(res.df, res.events, out["fib_tracker"], POIConfig(), ic_records=records)


def _selected(res, out):
    """The fixture's records: cycle 0 (no IC), then cycles 1-3 with their picks."""
    with contextlib.redirect_stdout(io.StringIO()):
        return poi_zones.select_ic_records(res.df, res.events, out["fib_tracker"], POIConfig())


def test_the_records_handed_over_are_the_pipelines(multicycle):
    res, out = multicycle
    records = _selected(res, out)
    assert [(r.fib_state.cycle_id, None if r.selection.pick is None else r.selection.pick.ic_idx, r.picked_idx,
             r.earlier) for r in records] == [(0, None, None, False), (1, 7, 10, False), (2, 14, 17, False),
                                              (3, 19, 22, False)]
    assert _poi_rows(_derive(res, out, records)) == _poi_rows(out["poi_zones"])


def test_a_replaced_pick_ends_repicked_and_the_new_pick_is_live_from_there(multicycle):
    """Cycle 2's record (IC 14, picked 17, active 17-20) handed over as two picks of the one candle: an earlier one
    replaced at 19 and the current one picked at 19."""
    res, out = multicycle
    records = _selected(res, out)
    cur = records[2]
    earlier = dataclasses.replace(cur, earlier=True, replaced_idx=19)
    pois = _derive(res, out, [records[0], records[1], earlier, dataclasses.replace(cur, picked_idx=19), records[3]])
    assert _poi_rows(pois)[1:3] == [
        (14, 2, 17, None, 19, POI_END_REPICKED, [(17, True, "initial")]),
        (14, 2, 19, None, 22, "next_cycle", [(19, True, "initial"), (21, False, "imbalance_filled")]),
    ]
    assert [is_current_pick(p) for p in pois] == [True, False, True, True]
    assert pois[1].meta["confirmed_idx"] == 17 and pois[2].meta["confirmed_idx"] == 19


def test_a_pick_replaced_at_or_after_its_cycles_end_raises(multicycle):
    res, out = multicycle
    records = _selected(res, out)
    bad = dataclasses.replace(records[2], earlier=True, replaced_idx=22)        # cycle 2 ends at 22
    with pytest.raises(AssertionError, match="replaced at 22"):
        _derive(res, out, [records[0], records[1], bad, records[2], records[3]])


def test_a_dropped_pick_goes_inactive_and_stays_to_its_cycles_end(multicycle):
    """Cycle 1's record (IC 7: active 10-14, off 15, on again 16; the cycle ends at 17) as a pick the selection
    dropped at 13 with no new pick: inactive from 13 with the pick history's reason, never back, ends with its
    cycle — and it is no longer the cycle's pick for a by-location reader."""
    res, out = multicycle
    records = _selected(res, out)
    dropped = dataclasses.replace(records[1], earlier=True, not_picked=((13, None),))
    poi = _derive(res, out, [records[0], dropped, records[2], records[3]])[0]
    assert _poi_rows([poi]) == [
        (7, 1, 10, 13, 17, "next_cycle", [(10, True, "initial"), (13, False, POI_OFF_NOT_PICKED)])]
    assert poi.meta["status"] == "ended"                         # its cycle ended at 17; inactive from 13 to there
    assert not is_current_pick(poi)


def test_a_pick_without_a_pick_for_a_stretch_reports_no_open_stretch(multicycle):
    res, out = multicycle
    records = _selected(res, out)
    gap = dataclasses.replace(records[1], not_picked=((12, 14),))
    poi = _derive(res, out, [records[0], gap, records[2], records[3]])[0]
    assert _poi_rows([poi]) == [
        (7, 1, 10, None, 17, "next_cycle",
         [(10, True, "initial"), (12, False, POI_OFF_NOT_PICKED), (14, True, "conditions_re-met"),
          (15, False, "imbalance_filled"), (16, True, "conditions_re-met")])]
    assert is_current_pick(poi)


def test_the_ic_candidates_csv_rows_skip_the_earlier_picks(multicycle):
    res, out = multicycle
    records = _selected(res, out)
    earlier = dataclasses.replace(records[2], earlier=True, replaced_idx=19)

    def rows(recs):
        with contextlib.redirect_stdout(io.StringIO()):
            return poi_zones.derive_ic_candidates(res.df, res.events, out["fib_tracker"], POIConfig(),
                                                  structure_path_id="H1.main", ic_records=recs)

    assert rows([records[0], records[1], earlier, records[2], records[3]]) == rows(records)


# --------------------------------------------------------------------------- the by-location readers

def _zone(**meta):
    return SimpleNamespace(meta=meta)


def test_is_current_pick():
    assert is_current_pick(_zone(end_reason=None, not_picked_idx=None))
    assert is_current_pick(_zone(end_reason="next_cycle", not_picked_idx=None))
    assert not is_current_pick(_zone(end_reason=POI_END_REPICKED, not_picked_idx=None))
    assert not is_current_pick(_zone(end_reason=None, not_picked_idx=117))
    assert not is_current_pick(_zone(end_reason="next_cycle", not_picked_idx=117))
    assert is_current_pick(_zone())                              # a zone with no pick history IS its cycle's pick


def test_the_mirror_shifts_the_two_pick_indices():
    from engine_v2.multitf.entity_df_mutation import _ZONE_META_IDX_KEYS
    assert {"picked_idx", "not_picked_idx"} <= set(_ZONE_META_IDX_KEYS)


# --------------------------------------------------------------------------- where the history is not built

def test_the_cut_of_a_current_picks_active_candles_is_logged(multicycle, capsys):
    res, out = multicycle
    records = _selected(res, out)
    poi_zones.derive_poi_zones(res.df, res.events, out["fib_tracker"], POIConfig(), ic_records=records)
    assert "[poi_picks] WARNING" not in capsys.readouterr().out                   # picked at its first activation
    late = [records[0], records[1], dataclasses.replace(records[2], picked_idx=19), records[3]]
    poi_zones.derive_poi_zones(res.df, res.events, out["fib_tracker"], POIConfig(), ic_records=late)
    assert ("[poi_picks] WARNING sid=0 cycle=2: the current pick IC 14 meets its conditions on candles it is not "
            "the cycle's pick (picked 19, without a pick []) - cut from its activation history") in capsys.readouterr().out
    earlier = dataclasses.replace(records[2], earlier=True, replaced_idx=19, picked_idx=18)
    poi_zones.derive_poi_zones(res.df, res.events, out["fib_tracker"], POIConfig(),
                               ic_records=[records[0], records[1], earlier, records[2], records[3]])
    assert "[poi_picks] WARNING" not in capsys.readouterr().out                   # an earlier pick's cut is its rule


def test_without_the_history_the_records_are_the_current_picks_alone(multicycle, monkeypatch):
    res, out = multicycle
    with_history = _selected(res, out)
    monkeypatch.setattr(poi_zones, "_pick_asks", lambda *a, **k: pytest.fail("the selection was asked as of a moment"))
    with contextlib.redirect_stdout(io.StringIO()):
        bare = poi_zones.select_ic_records(res.df, res.events, out["fib_tracker"], POIConfig(), pick_history=False)
    assert bare == [dataclasses.replace(r, picked_idx=None) for r in with_history]
    assert all(r.picked_idx is None and not r.earlier and r.not_picked == () for r in bare)
    pois = _derive(res, out, bare)
    assert [(p.ic_idx, p.meta["picked_idx"], p.meta["not_picked_idx"]) for p in pois] == [
        (7, None, None), (14, None, None), (19, None, None)]
    assert all(is_current_pick(p) for p in pois)
    strip = lambda rows: [(r[0], r[1], r[4], r[5], r[6]) for r in rows]
    assert strip(_poi_rows(pois)) == strip(_poi_rows(out["poi_zones"]))          # the same zones, candle for candle


def test_the_downstream_pipeline_hands_the_switch_to_the_selection(monkeypatch):
    from engine_v2.pipeline.orchestrator import _run_downstream_pipeline
    from engine_v2.structure.structure_engine import compute_bounded_structure
    from engine_v2.tests._cross_fib_limits import main_limits
    from engine_v2.tests.test_plan_k_landing_a import NO_P
    from engine_v2.tests.test_unified_probe import _prepare_df
    seen = []
    real = poi_zones.select_ic_records

    def spy(*a, **k):
        seen.append(k["pick_history"])
        return real(*a, **k)

    import engine_v2.pipeline.orchestrator as orch
    monkeypatch.setattr(orch, "select_ic_records", spy)
    with contextlib.redirect_stdout(io.StringIO()):
        res = compute_bounded_structure(_prepare_df(_make_ip_multicycle_data()), 0, +1, cross_fib_limit=NO_P)
        for kw in ({}, {"poi_pick_history": False}):
            out = _run_downstream_pipeline(res.df, res.events, +1, wvmi="off", cross_fib_limits=main_limits(res.events), **kw)
    assert seen == [True, False]
    assert [p.meta["picked_idx"] for p in out["poi_zones"]] == [None, None, None]


def test_a_proximity_view_projects_without_the_pick_history(monkeypatch):
    import engine_v2.multitf.pooled_structure_build as psb
    import engine_v2.pipeline.orchestrator as orch
    from engine_v2.multitf.proximity_overlay import project_sub_as_of
    seen = {}

    def fake_downstream(df, events, direction, **kw):
        seen.update(kw)
        return {}

    monkeypatch.setattr(orch, "_run_downstream_pipeline", fake_downstream)
    bounded = SimpleNamespace(df=None, events=[])
    sub = SimpleNamespace(geometry=(bounded, 100), direction=1, pool_idx=3,
                          cross_fib_limit=SimpleNamespace(localized=lambda sb: ("limit", sb)))
    project_sub_as_of(sub, 140)
    assert seen["poi_pick_history"] is False
    assert (seen["lifecycle_cap"], seen["cap_reason"], seen["cross_fib_limits"]) == (40, "proximity_view", {0: ("limit", 100)})
    seen.clear()
    psb.project_to_window(bounded, floor=None, cap=None, cap_reason=None, direction=1)
    assert seen["poi_pick_history"] is True                                       # a sub's own projection keeps it


# --------------------------------------------------------------------------- the asks (`_pick_asks`)

def _fs(name, *, cycle=1, gate=True, ic=5):
    return SimpleNamespace(structure_id=0, cycle_id=cycle, name=name, gate=gate, ic=ic)


class _LogTracker:
    """A tracker that only has a record log: `history` = [(moment, [records])]."""

    def __init__(self, history):
        self._history = [(m, {(fs.structure_id, fs.cycle_id, n): fs for n, fs in enumerate(records)})
                         for m, records in history]
        self.asked = []

    def record_history(self):
        return list(self._history)

    def ic_reference(self, fs, df, *, evaluated_at):
        return ("reference", fs.name, evaluated_at)

    # {record name: the candles its IC reference changes on}; `asked` = every (record, after, until) asked for
    ref_changes: dict = {}

    def ic_reference_changes(self, fs, df, *, after, until):
        self.asked.append((fs.name, after, until))
        return [t for t in self.ref_changes.get(fs.name, ()) if after < t <= until]


def _ask(monkeypatch, history, *, est, life, n=30, formed=(3, 11, 13, 25), ref_changes=None, tracker_out=None):
    """`_pick_asks` on a scripted record log -> ({key: [(t, ic, record name)]}, the selections it ran: (record, t,
    the frame's last candle, its imbalances' formed_at, the IC reference)). `ref_changes` = {record name: the
    candles its IC reference changes on}; `tracker_out` (a list) receives the tracker."""
    import pandas as pd
    df = pd.DataFrame({"c": [1.0] * n})
    df.attrs.update(timeframe="H1", kl_zones=["a list, never copied onto an as-of frame"],
                    imbalances=[SimpleNamespace(formed_at=k) for k in formed])
    ran = []

    def select(frame, fs, config, *, ic_reference):
        assert "kl_zones" not in frame.attrs and frame.attrs["timeframe"] == "H1"
        ran.append((fs.name, ic_reference[2], int(frame.index.max()), [i.formed_at for i in frame.attrs["imbalances"]],
                    ic_reference))
        return _sel(fs.ic)

    monkeypatch.setattr(poi_zones, "select_ic", select)
    monkeypatch.setattr(poi_zones, "_poi_record_gate", lambda fs: fs.gate)
    tracker = _LogTracker(history)
    tracker.ref_changes = dict(ref_changes or {})
    if tracker_out is not None:
        tracker_out.append(tracker)
    out = poi_zones._pick_asks(df, tracker, POIConfig(), est, life)
    return {k: [(t, ic, None if fs is None else fs.name) for t, ic, fs, _sel_ in v] for k, v in out.items()}, ran


def test_the_selection_is_asked_at_each_change_and_the_candle_after_inside_the_cycles_life(monkeypatch):
    """Cycle (0,1): established at 10, ends at 20. Its record changes at 6 and 8 (before the cycle is established),
    12, 13 and 19. Asked: AT 10 on the record as it stood (the change of 8, not 6's) and at 11; 12 on its record (13
    belongs to the next change); 13 and 14; 19 (20 = the cycle's end: the next cycle's candle)."""
    a, b, c, d, e = (_fs(x) for x in "abcde")
    asks, ran = _ask(monkeypatch, [(6, [a]), (8, [b]), (12, [c]), (13, [d]), (19, [e])],
                     est={(0, 1): 10}, life={(0, 1): (10, 20, "next_cycle")})
    assert asks == {(0, 1): [(10, 5, "b"), (11, 5, "b"), (12, 5, "c"), (13, 5, "d"), (14, 5, "d"), (19, 5, "e")]}
    # each on the candles up to t, the imbalances formed by t, the IC reference as of t — on the record as it was
    assert ran == [("b", 10, 10, [3], ("reference", "b", 10)), ("b", 11, 11, [3, 11], ("reference", "b", 11)),
                   ("c", 12, 12, [3, 11], ("reference", "c", 12)), ("d", 13, 13, [3, 11, 13], ("reference", "d", 13)),
                   ("d", 14, 14, [3, 11, 13], ("reference", "d", 14)), ("e", 19, 19, [3, 11, 13], ("reference", "e", 19))]


def test_the_selection_is_also_asked_where_the_ic_reference_changes(monkeypatch):
    """The landing review, 2026-12-25: the IC reference moves on candles that change no fib record. Cycle (0,1):
    established at 10, ends at 26; its record changes at 10 (a) and 16 (b). a's reference changes at 11 (asked
    anyway: the candle after the change), 13 and 15; b's at 22 and at 26 (the cycle's end: not asked)."""
    a, b = _fs("a"), _fs("b")
    got = []
    asks, ran = _ask(monkeypatch, [(10, [a]), (16, [b])], est={(0, 1): 10}, life={(0, 1): (10, 26, "next_cycle")},
                     ref_changes={"a": [11, 13, 15, 16, 22], "b": [13, 22, 26]}, tracker_out=got)
    assert asks == {(0, 1): [(10, 5, "a"), (11, 5, "a"), (13, 5, "a"), (15, 5, "a"),
                             (16, 5, "b"), (17, 5, "b"), (22, 5, "b")]}
    # each record's reference is followed over its own stretch only: a on (10, 15], b on (16, 25]
    assert got[0].asked == [("a", 10, 15), ("b", 16, 25)]
    assert [r[4] for r in ran][2:4] == [("reference", "a", 13), ("reference", "a", 15)]


def test_an_open_cycles_reference_is_followed_to_the_frames_last_candle(monkeypatch):
    got = []
    asks, _ran = _ask(monkeypatch, [(20, [_fs("a")])], est={(0, 1): 20}, life={(0, 1): (20, None, None)},
                      ref_changes={"a": [27, 29, 30]}, tracker_out=got)
    assert asks == {(0, 1): [(20, 5, "a"), (21, 5, "a"), (27, 5, "a"), (29, 5, "a")]} and got[0].asked == [("a", 20, 29)]


def test_the_reference_of_a_record_that_fails_the_gate_is_not_followed(monkeypatch):
    got = []
    dead, live = _fs("dead", gate=False), _fs("live")
    asks, _ran = _ask(monkeypatch, [(10, [dead, live])], est={(0, 1): 10}, life={(0, 1): (10, 20, "next_cycle")},
                      ref_changes={"dead": [14], "live": [17]}, tracker_out=got)
    assert asks == {(0, 1): [(10, 5, "live"), (11, 5, "live"), (17, 5, "live")]} and got[0].asked == [("live", 10, 19)]


def test_an_ask_falls_through_to_the_cycles_next_gated_record_when_the_first_has_no_pick(monkeypatch):
    none, second = _fs("none", ic=None), _fs("second", ic=8)
    asks, ran = _ask(monkeypatch, [(10, [none, second])], est={(0, 1): 10}, life={(0, 1): (10, 12, "next_cycle")})
    assert asks == {(0, 1): [(10, 8, "second"), (11, 8, "second")]}
    assert [r[0] for r in ran] == ["none", "second", "none", "second"]


def test_a_logged_moment_that_changes_another_cycle_only_is_no_ask_of_this_one(monkeypatch):
    """Every log entry holds every record: cycle 1's record is the SAME object at 14 (only cycle 2's changed)."""
    a, z1, z2 = _fs("a"), _fs("z1", cycle=2), _fs("z2", cycle=2)
    asks, _ran = _ask(monkeypatch, [(10, [a, z1]), (14, [a, z2])], est={(0, 1): 10, (0, 2): 10},
                      life={(0, 1): (10, None, None), (0, 2): (10, None, None)})
    assert asks == {(0, 1): [(10, 5, "a"), (11, 5, "a")],
                    (0, 2): [(10, 5, "z1"), (11, 5, "z1"), (14, 5, "z2"), (15, 5, "z2")]}


def test_record_changes_that_step_back_in_time_stop_the_run(monkeypatch):
    with pytest.raises(AssertionError, match=r"sid=0 cycle=1: the fib record changes are not in time order \[12, 11\]"):
        _ask(monkeypatch, [(12, [_fs("a")]), (11, [_fs("b")])], est={(0, 1): 10}, life={(0, 1): (10, None, None)})
    asks, _ran = _ask(monkeypatch, [(12, [_fs("a")]), (12, [_fs("b")])], est={(0, 1): 10}, life={(0, 1): (10, None, None)})
    assert asks == {(0, 1): [(12, 5, "b"), (13, 5, "b")]}                      # two changes on one candle: the last


def test_a_change_at_the_established_moment_is_the_first_ask(monkeypatch):
    a, b = _fs("a"), _fs("b")
    asks, _ran = _ask(monkeypatch, [(8, [a]), (10, [b])], est={(0, 1): 10}, life={(0, 1): (10, None, None)})
    assert asks == {(0, 1): [(10, 5, "b"), (11, 5, "b")]}


def test_an_open_cycle_is_asked_to_the_frames_last_candle_and_no_further(monkeypatch):
    asks, _ran = _ask(monkeypatch, [(28, [_fs("a")]), (29, [_fs("b")])], est={(0, 1): 28}, life={(0, 1): (28, None, None)})
    assert asks == {(0, 1): [(28, 5, "a"), (29, 5, "b")]}                      # 30 = past the 30-candle frame


def test_a_record_that_fails_the_gate_is_not_asked_and_no_pick_is_a_row_too(monkeypatch):
    """Two records of one cycle at a moment (a dead version beside the live one): the selection runs on the one the
    record gate passes. A moment whose passing record has no pick is an ask with no IC."""
    dead, live, none = _fs("dead", gate=False, ic=9), _fs("live", ic=6), _fs("none", ic=None)
    asks, ran = _ask(monkeypatch, [(10, [dead, live]), (14, [dead, none])], est={(0, 1): 10},
                     life={(0, 1): (10, None, None)})
    assert asks == {(0, 1): [(10, 6, "live"), (11, 6, "live"), (14, None, None), (15, None, None)]}
    assert [r[0] for r in ran] == ["live", "live", "none", "none"]


def test_a_cycle_that_never_established_has_no_asks(monkeypatch):
    asks, ran = _ask(monkeypatch, [(10, [_fs("a", cycle=1), _fs("z", cycle=2)])], est={(0, 1): 10},
                     life={(0, 1): (10, None, None)})
    assert sorted(asks) == [(0, 1)] and {r[0] for r in ran} == {"a"}


def test_the_fixtures_asks_run_on_cut_frames(multicycle, monkeypatch):
    """The real tracker and selection: every ask of the fixture, with the candles and imbalances it saw."""
    from engine_v2.zones.structure_lifecycle import compute_cycle_lifecycle, compute_reversal_idx_by_sid
    res, out = multicycle
    real, ran = poi_zones.select_ic, []

    def spy(frame, fs, config, **kw):
        ran.append((int(frame.index.max()), fs.cycle_id, fs.cts_idx, len(frame.attrs["imbalances"])))
        return real(frame, fs, config, **kw)

    monkeypatch.setattr(poi_zones, "select_ic", spy)
    est = {(e.meta["structure_id"], e.meta["cycle_id"]): e.meta["confirmed_at"] for e in res.events if e.type == "CTS_ESTABLISHED"}
    life = compute_cycle_lifecycle(res.events, compute_reversal_idx_by_sid(res.events), None, None, "lifecycle_end")
    asks = poi_zones._pick_asks(res.df, out["fib_tracker"], POIConfig(), est, life)
    assert {k: [(t, ic) for t, ic, _fs_, _s in v] for k, v in asks.items()} == {
        (0, 0): [(t, None) for t in (2, 3, 4, 5, 6, 7, 8)],
        (0, 1): [(10, 7), (11, 7), (12, 7), (13, 7)],
        (0, 2): [(17, 14), (18, 14), (19, 14), (20, 14)],
        (0, 3): [(22, 19), (23, 19), (24, 19), (25, 19)]}
    assert len(res.df) == 26 and len(res.df.attrs["imbalances"]) == 6
    assert ran == [(2, 0, 2, 1), (3, 0, 3, 1), (4, 0, 4, 1), (5, 0, 5, 1), (6, 0, 5, 1), (7, 0, 5, 1), (8, 0, 5, 1),
                   (10, 1, 10, 2), (11, 1, 10, 2), (12, 1, 10, 3), (13, 1, 10, 3),
                   (17, 2, 17, 4), (18, 2, 17, 4), (19, 2, 17, 5), (20, 2, 17, 5),
                   (22, 3, 22, 6), (23, 3, 23, 6), (24, 3, 24, 6), (25, 3, 25, 6)]


# --------------------------------------------------------------------------- the history in `select_ic_records`

def _selected_with(monkeypatch, res, out, asks, *, life=None, gate=None):
    monkeypatch.setattr(poi_zones, "_pick_asks", lambda *a, **k: asks)
    if life is not None:
        real_life = poi_zones.compute_cycle_lifecycle
        monkeypatch.setattr(poi_zones, "compute_cycle_lifecycle", lambda *a, **k: {**real_life(*a, **k), **life})
    if gate is not None:
        monkeypatch.setattr(poi_zones, "_poi_record_gate", gate)
    with contextlib.redirect_stdout(io.StringIO()):
        return poi_zones.select_ic_records(res.df, res.events, out["fib_tracker"], POIConfig())


def _row(r):
    return (r.fib_state if isinstance(r.fib_state, str) else r.fib_state.cycle_id,
            None if r.selection.pick is None else r.selection.pick.ic_idx, r.picked_idx, r.earlier, r.replaced_idx,
            r.not_picked)


def test_an_earlier_pick_is_placed_before_its_cycles_current_record(multicycle, monkeypatch):
    res, out = multicycle
    records = _selected_with(monkeypatch, res, out, {(0, 2): _asks((17, 5), (19, 14), (20, 14))})
    assert [_row(r) for r in records] == [
        (0, None, None, False, None, ()), (1, 7, None, False, None, ()),
        ("fs@17", 5, 17, True, 19, ()), (2, 14, 19, False, None, ()), (3, 19, None, False, None, ())]


def test_a_pick_counts_from_its_cycles_lifecycle_start_not_the_established_moment(multicycle, monkeypatch):
    """Cycle 2 is established at 17; with its lifecycle starting at 18 a pick asked at 17 is picked at 18."""
    res, out = multicycle
    records = _selected_with(monkeypatch, res, out, {(0, 2): _asks((17, 14))}, life={(0, 2): (18, 22, "next_cycle")})
    assert _row(records[2]) == (2, 14, 18, False, None, ())


def test_a_pick_at_or_after_its_cycles_lifecycle_end_never_lived(multicycle, monkeypatch):
    res, out = multicycle
    collapsed = _selected_with(monkeypatch, res, out, {(0, 2): _asks((17, 14))}, life={(0, 2): (18, 18, "next_cycle")})
    assert _row(collapsed[2]) == (2, 14, None, False, None, ())


def test_a_cycle_that_ends_with_no_record_keeps_its_picks_after_the_others(multicycle, monkeypatch):
    """Cycle 1's final record fails the record gate (no current record): the pick it had, dropped at 12, is still a
    record — placed after every cycle's current one."""
    res, out = multicycle
    real_gate = poi_zones._poi_record_gate
    records = _selected_with(monkeypatch, res, out, {(0, 1): _asks((10, 7), (12, None))},
                             gate=lambda fs: fs.cycle_id != 1 and real_gate(fs))
    assert [_row(r) for r in records] == [
        (0, None, None, False, None, ()), (2, 14, None, False, None, ()), (3, 19, None, False, None, ()),
        ("fs@10", 7, 10, True, None, ((12, None),))]


def test_a_cycle_with_two_gated_records_is_left_without_a_history(multicycle, monkeypatch):
    res, out = multicycle
    tracker = out["fib_tracker"]
    fibs = list(tracker.get_fibs_for_charting())
    twice = fibs[:3] + [fibs[2]] + fibs[3:]                                 # cycle 2's record listed twice
    monkeypatch.setattr(type(tracker), "get_fibs_for_charting", lambda self: twice)
    records = _selected_with(monkeypatch, res, out, {(0, 2): _asks((17, 5), (19, 14)), (0, 3): _asks((22, 19))})
    assert [_row(r) for r in records] == [
        (0, None, None, False, None, ()), (1, 7, None, False, None, ()), (2, 14, None, False, None, ()),
        (2, 14, None, False, None, ()), (3, 19, 22, False, None, ())]


def test_a_cycle_with_two_gated_records_says_so_in_the_log(multicycle, monkeypatch, capsys):
    res, out = multicycle
    tracker = out["fib_tracker"]
    fibs = list(tracker.get_fibs_for_charting())
    monkeypatch.setattr(type(tracker), "get_fibs_for_charting", lambda self: fibs[:3] + [fibs[2]] + fibs[3:])
    monkeypatch.setattr(poi_zones, "_pick_asks", lambda *a, **k: {(0, 2): _asks((17, 14)), (0, 3): _asks((22, 19))})
    poi_zones.select_ic_records(res.df, res.events, tracker, POIConfig())
    assert capsys.readouterr().out == ("[poi_picks] sid=0 cycle=2: 2 gated fib records - no pick history (the history "
                                       "is written for one current record per cycle)\n")


def test_the_history_is_closed_at_the_cycles_last_candle(multicycle, monkeypatch, capsys):
    """Cycle 2 lives 17..21 (cycle 3 starts at 22), cycle 3 to the frame's last candle (25): a final pick the last
    ask did not have is picked on the cycle's LAST candle - the candle before its end, the frame's last while open."""
    res, out = multicycle
    records = _selected_with(monkeypatch, res, out, {(0, 2): _asks((17, 5), (18, 5)), (0, 3): _asks((22, 4))})
    assert [_row(r) for r in records][2:] == [("fs@18", 5, 17, True, 21, ()), (2, 14, 21, False, None, ()),
                                               ("fs@22", 4, 22, True, 25, ()), (3, 19, 25, False, None, ())]


def test_the_cycles_lifecycle_floor_and_cap_reach_the_history(multicycle, monkeypatch):
    """A sub's projection hands its lifecycle floor / cap: the cycles' lives the history is cut on are bounded by
    them (a pick counts from the floor; an open cycle's last candle is the cap's)."""
    res, out = multicycle
    seen = []
    real = poi_zones.compute_cycle_lifecycle
    monkeypatch.setattr(poi_zones, "compute_cycle_lifecycle", lambda *a, **k: seen.append(a[2:]) or real(*a, **k))
    monkeypatch.setattr(poi_zones, "_pick_asks", lambda df, tr, cfg, est, life: seen.append(life[(0, 2)]) or {})
    poi_zones.select_ic_records(res.df, res.events, out["fib_tracker"], POIConfig(), lifecycle_floor=19,
                                lifecycle_cap=24, cap_reason="parent_end")
    assert seen == [(19, 24, "parent_end"), (19, 22, "next_cycle")]


def test_the_poi_derivations_own_selection_gets_its_lifecycle_bounds(multicycle, monkeypatch):
    """`derive_poi_zones` called without the records (its fallback) hands its floor / cap / reason to the selection -
    the pick history is cut on the same cycle lives as the zones."""
    res, out = multicycle
    seen = []
    real = poi_zones.select_ic_records
    monkeypatch.setattr(poi_zones, "select_ic_records", lambda *a, **k: seen.append(k) or real(*a, **k))
    with contextlib.redirect_stdout(io.StringIO()):
        poi_zones.derive_poi_zones(res.df, res.events, out["fib_tracker"], POIConfig(), lifecycle_floor=19,
                                   lifecycle_cap=24, cap_reason="parent_end")
    assert seen == [dict(lifecycle_floor=19, lifecycle_cap=24, cap_reason="parent_end")]


def test_an_earlier_picks_stretch_without_a_pick_that_holds_no_candle_is_dropped():
    """Lifecycle start 10: picked (asked at 5), no pick (6) and picked again (7) all land on candle 10 - the stretch
    without a pick is empty. Then another candle is picked at 12."""
    earlier, current = _records(_asks((5, 5), (6, None), (7, 5), (12, 6)), _current(6))
    assert [(r.selection.pick.ic_idx, r.picked_idx, r.replaced_idx, r.not_picked) for r in earlier] == [(5, 10, 12, ())]
    assert (current.picked_idx, current.not_picked) == (12, ())


# --------------------------------------------------------------------------- the record log's writes

def _tracker_copy(tracker):
    import copy
    t = copy.copy(tracker)
    t._fibs, t._record_log, t._handled = dict(tracker._fibs), list(tracker._record_log), list(tracker._handled)
    return t


def test_an_event_that_changes_no_record_adds_no_log_entry(multicycle):
    res, out = multicycle
    t = _tracker_copy(out["fib_tracker"])
    t._log_records(res.events[-1])               # the end-of-run stamps replaced the records: one entry for them
    before = t.record_history()
    t._log_records(res.events[-1])
    assert len(before) == len(out["fib_tracker"].record_history()) + 1 and t.record_history() == before


def test_a_threshold_update_that_changes_a_record_is_logged_at_its_moment(multicycle, monkeypatch):
    res, out = multicycle
    t = _tracker_copy(out["fib_tracker"])
    key = next(iter(t._fibs))
    ev = dataclasses.replace(next(e for e in res.events if e.type == "CTS_UPDATED"), type="CTS_THRESHOLD_UPDATED", idx=25)
    ev.meta.update(confirmed_at=25) if "confirmed_at" in ev.meta else None

    def change(event, df):
        t._fibs[key] = dataclasses.replace(t._fibs[key])

    monkeypatch.setattr(t, "_on_cts_threshold_updated", change, raising=False)
    n = len(t.record_history())
    t.on_cts_threshold_updated(ev, res.df)
    history = t.record_history()
    assert len(history) == n + 1 and history[-1][0] == 25 and history[-1][1][key] is t._fibs[key]
    assert history[-2][1][key] is not t._fibs[key]


# --------------------------------------------------------------------------- the candles an IC reference changes on

def _ref_changes(step, *, moves=(), after, until, has_limit=True):
    """`FibTracker.ic_reference_changes` on a scripted reference: `step(t)` = the reference as of t; `moves` = the
    candles the structure's limit price moves on. -> (the change candles, how many candles were read)."""
    from engine_v2.zones.fib_tracker import FibTracker
    read = []

    def ic_reference(fs, df, *, evaluated_at):
        read.append(evaluated_at)
        return step(evaluated_at)

    limits = {0: SimpleNamespace(price_moves=tuple((m, 1.0) for m in moves))} if has_limit else {}
    stub = SimpleNamespace(_limits=limits, ic_reference=ic_reference)
    return FibTracker.ic_reference_changes(stub, SimpleNamespace(structure_id=0), None, after=after, until=until), len(set(read))


def test_a_reference_that_never_changes_is_read_at_its_two_ends_only():
    assert _ref_changes(lambda t: "A", after=10, until=500) == ([], 2)
    assert _ref_changes(lambda t: "A", after=10, until=500, has_limit=False) == ([], 2)
    assert _ref_changes(lambda t: "A", after=10, until=10) == ([], 0)
    assert _ref_changes(lambda t: "A", after=10, until=9) == ([], 0)


@pytest.mark.parametrize("known", [11, 12, 137, 499, 500])
def test_a_break_becoming_known_is_found_by_halving(known):
    """One limit price: the reference changes once, on the candle its break is confirmed."""
    changes, read = _ref_changes(lambda t: "break" if t >= known else "none", after=10, until=500)
    assert changes == [known] and read <= 12                      # 490 candles: at most 2 + 9 halvings


def test_each_move_of_the_limit_price_is_compared_with_the_candle_before_it():
    """The limit moves at 100 and 300 (the reference changes at both); between them its break becomes known at 180,
    and the first price's at 40. A move that changes nothing (200) adds no candle."""
    def step(t):
        return ("p1", t >= 40) if t < 100 else ("p2", t >= 180) if t < 300 else ("p3", False)
    assert _ref_changes(step, moves=(100, 200, 300), after=10, until=500)[0] == [40, 100, 180, 300]
    assert _ref_changes(step, moves=(100, 200, 300), after=100, until=299)[0] == [180]          # (after, until] only
    assert _ref_changes(step, moves=(100, 200, 300), after=99, until=100)[0] == [100]
    # a reference back on its first value between two moves: found at the move, not skipped as "the same ends"
    back = lambda t: "A" if t < 100 or t >= 300 else "B"
    assert _ref_changes(back, moves=(100, 300), after=10, until=500)[0] == [100, 300]
    # ... and a move on the LAST candle asked about, after a break became known at 150: both are found
    last = lambda t: "A" if t < 150 or t >= 200 else "B"
    assert _ref_changes(last, moves=(200,), after=10, until=200)[0] == [150, 200]


def test_the_real_tracker_finds_no_reference_change_on_the_fixture(multicycle):
    """The fixture has no cross limit: cycle 2's reference (cycle 1's CTS) is one value over its whole life."""
    res, out = multicycle
    tracker = out["fib_tracker"]
    fs = next(f for f in tracker.get_fibs_for_charting() if f.cycle_id == 2)
    assert tracker.ic_reference_changes(fs, res.df, after=17, until=21) == []
    assert tracker.ic_reference(fs, res.df, evaluated_at=17) == tracker.ic_reference(fs, res.df, evaluated_at=21)


# --------------------------------------------------------------------------- a REAL change of pick, end to end

def _make_repick_data():
    """The fixture's first 13 candles, then a cycle 2 whose selection really changes its pick (crafted + verified by
    running the pipeline, 2026-12-25 - the landing review: every other test scripts the asks). Two down candles
    stand before the breakout, each with its own unfilled gap: 14 (low, in the 61.8-80 band of the first fib) and
    16 (high, out of it). Cycle 2 is established at 19 -> the pick is 14. The CTS update of 20 moves the fib up:
    14 falls out of the band, 16 enters it -> the pick is 16 from candle 20."""
    from engine_v2.tests.test_unified_probe import _R
    return list(_make_ip_multicycle_data()[:13]) + [
        _R(0.61150, 0.61370, 0.61140, 0.61350),            # 13 up
        _R(0.61350, 0.61360, 0.61270, 0.61280),            # 14 down - the first pick
        _R(0.61280, 0.61650, 0.61270, 0.61630),            # 15 up maru
        _R(0.61630, 0.61640, 0.61560, 0.61570),            # 16 down - the second pick
        _R(0.61570, 0.61660, 0.61560, 0.61650),            # 17 up, inside the range
        _R(0.61650, 0.61990, 0.61640, 0.61970),            # 18 big bull maru above the range's high
        _R(0.61970, 0.62190, 0.61950, 0.62170),            # 19 follow-through: CTS_ESTABLISHED (0, 2)
        _R(0.62170, 0.62820, 0.62150, 0.62800),            # 20 CTS_UPDATED
        _R(0.62800, 0.63000, 0.62780, 0.62980),            # 21 CTS_UPDATED
    ]


@pytest.fixture(scope="module")
def repick():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res, out, _ = _pipeline(_make_repick_data)
    return res, out, buf.getvalue()


def test_a_real_change_of_pick_runs_through_the_whole_chain(repick):  # noqa: C901
    """The real MS, tracker, selection and activation walk - nothing scripted."""
    from engine_v2.zones.structure_lifecycle import compute_cycle_lifecycle, compute_reversal_idx_by_sid
    res, out, log = repick
    assert [(e.type, e.idx) for e in res.events if e.meta.get("cycle_id") == 2 and e.type.startswith("CTS")] == [
        ("CTS_ESTABLISHED", 19), ("CTS_UPDATED", 20), ("CTS_UPDATED", 21)]
    est = {(e.meta["structure_id"], e.meta["cycle_id"]): e.meta["confirmed_at"] for e in res.events if e.type == "CTS_ESTABLISHED"}
    life = compute_cycle_lifecycle(res.events, compute_reversal_idx_by_sid(res.events), None, None, "lifecycle_end")
    asks = poi_zones._pick_asks(res.df, out["fib_tracker"], POIConfig(), est, life)[(0, 2)]
    assert [(t, ic) for t, ic, _fs_, _sel_ in asks] == [(19, 14), (20, 16), (21, 16)]
    # why: at 19 candle 16 is out of the band and 14 in it; from 20 the other way round
    by = lambda n: {c.ic_idx: (c.is_ic_candidate, c.touches_zone) for c in asks[n][3].checks}
    assert (by(0)[14], by(0)[16]) == ((True, True), (False, False))
    assert (by(1)[14], by(1)[16]) == ((False, False), (True, True))
    pois = [(int(z.ic_idx), z.meta["picked_idx"], z.meta["not_picked_idx"], z.meta["end_idx"], z.meta["end_reason"],
             [(a["idx"], a["active"], a["reason"]) for a in z.meta["activation_history"]], is_current_pick(z))
            for z in out["poi_zones"] if z.meta["cycle_id"] == 2]
    assert pois == [(14, 19, None, 20, "repicked", [(19, True, "initial")], False),
                    (16, 20, None, None, None, [(20, True, "initial")], True)]
    assert "WARNING" not in log


def test_a_real_change_of_pick_ends_on_the_final_selections_pick_with_no_warning(repick, capsys):
    res, out, _log = repick
    records = poi_zones.select_ic_records(res.df, res.events, out["fib_tracker"], POIConfig())
    assert [(r.selection.pick.ic_idx, r.picked_idx, r.earlier, r.replaced_idx) for r in records
            if r.fib_state.cycle_id == 2] == [(14, 19, True, 20), (16, 20, False, None)]
    assert capsys.readouterr().out == ""
