"""PLAN_Y stage 2, landing S3b (2026-12-25): MarketStructure's own POI read is asked AS OF its candle.

The user (viewer case `stage2-ms-read-one-candle-early`): "Yes: the read asks as of its own candle, like every other
gap question". Until S3b `poi_zones.poi_inner_for_fib` ran the IC selection on MS's whole frame and its whole gap
list: asked on the CTS anchor's own candle it could count a gap that forms on the NEXT candle (measured: 1 of 1,350
reads on five windows, `plans/plan_y_inputs/s3b_ms_read.txt`).

Pinned here:
- the ONE as-of cut (`poi_zones._as_of_frames`): the candles up to the asked candle, the frame's scalar stamps, the
  gaps formed by it — shared with the pick history's asks (`_pick_asks`);
- `poi_inner_for_fib` runs the selection on that cut; the IC reference keeps the whole frame + `evaluated_at`;
- a gap that forms on the candle after the asked one does not count, and counts one candle later;
- MS asks again on the first candle after the CTS anchor that uses a snapshot asked on or before the anchor
  (`market_structure._maybe_confirm_cts_via_proximity`), so the snapshot the zone-proximity test reads was always
  asked AFTER the anchor; the asked candle is part of the state a frozen look-ahead's undo restores;
- MS's read at a candle = the pick history's ask at that candle (the real MS, tracker and selection).
"""
from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import pytest

import engine_v2.structure.structure_engine as se
import engine_v2.zones.poi_zones as poi_zones
from engine_v2.features.fibonacci import DEFAULT_FIB_LEVELS, create_fib_retracement
from engine_v2.pipeline.orchestrator import _run_downstream_pipeline
from engine_v2.structure.market_structure import MarketStructure
from engine_v2.tests._cross_fib_limits import NO_P, NO_REF_TRACKER, main_limits
from engine_v2.tests.test_imbalance_c3_knowability import _df, _gap, _ip_ready
from engine_v2.tests.test_plan_y_s3_poi_picks import _make_repick_data
from engine_v2.tests.test_unified_probe import _make_ip_multicycle_data, _prepare_df
from engine_v2.zones.poi_zones import POIConfig


# --------------------------------------------------------------------------- the one as-of cut

def test_the_as_of_frame_is_the_candles_up_to_the_asked_candle_and_the_gaps_formed_by_it():
    early, on_it, late = _gap(5), _gap(9), _gap(10)                 # formed at 6, 10, 11
    df = _df(20, [early, on_it, late])
    df.attrs.update(timeframe="M15", pair="NZD_USD", kl_zones=[object()], events=[object(), object()])
    frame_at = poi_zones._as_of_frames(df)
    f10 = frame_at(10)
    assert list(f10.index) == list(range(11)) and list(f10.columns) == list(df.columns)
    assert f10.attrs == {"timeframe": "M15", "pair": "NZD_USD", "imbalances": [early, on_it]}
    assert frame_at(11).attrs["imbalances"] == [early, on_it, late] and len(frame_at(11)) == 12
    assert frame_at(5).attrs["imbalances"] == [] and frame_at(6).attrs["imbalances"] == [early]
    # the frame it was cut from keeps everything
    assert len(df) == 20 and df.attrs["imbalances"] == [early, on_it, late] and len(df.attrs["events"]) == 2


def test_an_as_of_frame_does_not_copy_the_frames_lists_again():
    """pandas deep-copies `attrs` onto every derived object: the bare copy is made once per frame, so cutting it
    per asked candle copies nothing (GOTCHAS "Per-cell .iloc[] on a df with heavy .attrs" - a sub frame carries its
    zones and events)."""
    copies = []

    class _Heavy:
        def __deepcopy__(self, memo):
            copies.append(1)
            return self

    df = _df(20, [_gap(5)])
    df.attrs.update(timeframe="M15", kl_zones=[_Heavy()])
    frame_at = poi_zones._as_of_frames(df)
    made_by_the_bare_copy = len(copies)
    for t in (3, 9, 15, 19):
        frame_at(t)
    assert len(copies) == made_by_the_bare_copy


def test_the_pick_historys_asks_and_the_market_structures_read_share_the_one_cut(monkeypatch):
    """Both as-of consumers build their frame with `_as_of_frames` — one cut, so MS's read at a candle and the
    history's ask at that candle see the same candles and gaps."""
    made = []
    real = poi_zones._as_of_frames

    def spy(df):
        frame_at = real(df)

        def at(t):
            made.append(int(t))
            return frame_at(t)

        return at

    monkeypatch.setattr(poi_zones, "_as_of_frames", spy)
    monkeypatch.setattr(poi_zones, "select_ic", lambda frame, fs, cfg, **kw: SimpleNamespace(pick=None))
    df = _ip_ready(_df(30, []))
    assert poi_zones.poi_inner_for_fib(df, _fib(cts_idx=20), 0.65, tracker=NO_REF_TRACKER, evaluated_at=22) is None
    assert made == [22]


# --------------------------------------------------------------------------- the read on the cut

def _fib(*, cts_idx):
    return poi_zones.FibState(
        structure_id=0, cycle_id=1, struct_direction=1, bos_idx=30 if cts_idx > 30 else 0, bos_price=1.00,
        cts_idx=cts_idx, cts_price=1.35, active=True, locked=False,
        fib=create_fib_retracement(anchor_high=1.35, anchor_low=1.00, direction=1, levels=DEFAULT_FIB_LEVELS))


def test_the_read_runs_the_selection_on_the_cut_and_the_reference_on_the_whole_frame(monkeypatch):
    seen = {}

    class _Tracker:
        def ic_reference(self, fib_state, frame, *, evaluated_at):
            seen["ref"] = (frame, evaluated_at)
            return "the reference"

    def select(frame, fs, cfg, *, ic_reference):
        seen["sel"] = (len(frame), int(frame.index.max()), [i.start_idx for i in frame.attrs["imbalances"]],
                       frame.attrs["timeframe"], cfg.fill_threshold, ic_reference)
        return SimpleNamespace(pick=SimpleNamespace(ic_idx=18))

    monkeypatch.setattr(poi_zones, "select_ic", select)
    df = _ip_ready(_df(40, [_gap(12), _gap(24), _gap(25), _gap(33)]))
    df.loc[18, "h"], df.loc[18, "l"] = 1.777, 1.222
    fib = _fib(cts_idx=24)
    assert poi_zones.poi_inner_for_fib(df, fib, 0.42, tracker=_Tracker(), evaluated_at=25) == 1.777
    # the selection: candles 0..25, the gaps formed by 25 (first gap candle <= 24); the fill threshold handed on
    assert seen["sel"] == (26, 25, [12, 24], df.attrs["timeframe"], 0.42, "the reference")
    # the reference: the WHOLE frame with the asked candle (its watch counts a break once confirmed by then)
    assert seen["ref"][0] is df and seen["ref"][1] == 25
    assert poi_zones.poi_inner_for_fib(df, fib, 0.42, tracker=_Tracker(), evaluated_at=26) == 1.777
    assert seen["sel"][:3] == (27, 26, [12, 24, 25])


def _one_candle_early_frame():
    """BOS 30 (1.00) -> CTS 34 (1.35), buying. The only IC candidate is 32 (bearish, in the 61.8-80 band, pattern
    `2A.i`: initial 31, IC 32, continuation 33), and it qualifies only through its immediate gap whose first gap
    candle is 34 = the CTS anchor: the gap exists from the close of 35."""
    df = _df(60, [_gap(34, top=1.30, bottom=1.20)])
    for i, base in zip(range(25, 30), (1.00, 1.02, 1.04, 1.06, 1.08)):
        df.loc[i, ["o", "h", "l", "c"]] = [base, base + 0.021, base - 0.001, base + 0.02]
    df.loc[31, ["o", "h", "l", "c"]] = [1.10, 1.121, 1.099, 1.12]
    df.loc[32, ["o", "h", "l", "c"]] = [1.12, 1.13, 1.08, 1.09]
    df.loc[33, ["o", "h", "l", "c"]] = [1.09, 1.201, 1.089, 1.20]
    return _ip_ready(df)


def test_a_gap_that_forms_on_the_next_candle_does_not_count_and_counts_one_candle_later():
    """The measured case in small (02-03 2026, M15 3132 / 3133): asked on the CTS anchor's own candle the read must
    not see the gap the next candle completes. Before S3b both reads answered 1.13."""
    df, fib = _one_candle_early_frame(), _fib(cts_idx=34)
    assert poi_zones.poi_inner_for_fib(df, fib, 0.70, tracker=NO_REF_TRACKER, evaluated_at=34) is None
    assert poi_zones.poi_inner_for_fib(df, fib, 0.70, tracker=NO_REF_TRACKER, evaluated_at=35) == 1.13
    assert poi_zones.poi_inner_for_fib(df, fib, 0.70, tracker=NO_REF_TRACKER, evaluated_at=59) == 1.13


# --------------------------------------------------------------------------- MS asks again after the anchor

def _run_spied(maker, monkeypatch):
    """The real MS + downstream on a fixture, with every read, every refresh and every zone-proximity test logged."""
    log = SimpleNamespace(reads=[], refreshes=[], tested=[])
    real_read = se.poi_inner_for_fib
    real_refresh, real_check = MarketStructure._refresh_poi_inners_for_cycle, MarketStructure._check_proximity_at_candle

    def read(df, fib, ft, *, tracker, evaluated_at):
        out = real_read(df, fib, ft, tracker=tracker, evaluated_at=evaluated_at)
        if fib is not None:
            log.reads.append((int(fib.cycle_id), int(fib.cts_idx), int(evaluated_at), out))
        return out

    def refresh(self, moment):
        st = self.state
        log.refreshes.append((int(st.cts_cycle_id), int(st.cts.idx), st.poi_inners_evaluated_at, int(moment)))
        return real_refresh(self, moment)

    def check(self, i):
        st = self.state
        log.tested.append((int(st.cts_cycle_id), int(st.cts.idx), st.poi_inners_evaluated_at, int(i)))
        return real_check(self, i)

    monkeypatch.setattr(se, "poi_inner_for_fib", read)
    monkeypatch.setattr(MarketStructure, "_refresh_poi_inners_for_cycle", refresh)
    monkeypatch.setattr(MarketStructure, "_check_proximity_at_candle", check)
    with contextlib.redirect_stdout(io.StringIO()):
        res = se.compute_bounded_structure(_prepare_df(maker()), 0, +1, cross_fib_limit=NO_P)
        out = _run_downstream_pipeline(res.df, res.events, +1, wvmi="off", cross_fib_limits=main_limits(res.events))
    return res, out, log


@pytest.fixture(params=[_make_ip_multicycle_data, _make_repick_data], ids=["multicycle", "repick"])
def spied(request, monkeypatch):
    return _run_spied(request.param, monkeypatch)


def test_the_snapshot_the_proximity_test_reads_was_always_asked_after_the_cts_anchor(spied):
    """The rule: a gap on the CTS anchor exists from the candle after it, so the snapshot the zone-proximity test
    reads at candle i was asked on a candle AFTER the anchor and no later than i."""
    _res, _out, log = spied
    assert len(log.tested) >= 2
    for cycle, anchor, asked_at, i in log.tested:
        assert asked_at is not None and anchor < asked_at <= i, (cycle, anchor, asked_at, i)


def test_a_snapshot_asked_on_the_anchor_is_asked_again_on_the_first_candle_that_uses_it_and_only_once(spied):
    _res, _out, log = spied
    again = [r for r in log.refreshes if r[3] > r[1] and r[2] is not None and r[2] <= r[1] and (r[0], r[1], r[3]) in
             {(c, a, i) for c, a, _asked, i in log.tested}]
    assert again, "the fixture has no second ask"
    for cycle, anchor, asked_before, moment in again:
        # asked on (or before) the anchor, asked again as of the tested candle - the first tested one after the anchor
        assert asked_before <= anchor < moment
        assert moment == min(i for c, a, _asked, i in log.tested if (c, a) == (cycle, anchor))
    # once per anchor: every other tested candle of that anchor reads the snapshot as it stands
    assert len({(c, a) for c, a, _b, _m in again}) == len(again)
    # and a snapshot asked AFTER its anchor (a new cycle established by a pattern that applies later) is not asked again
    later = [(c, a) for c, a, _before, m in log.refreshes if m > a and (c, a) not in {(c2, a2) for c2, a2, _b, _m in again}]
    for cycle, anchor in later:
        assert sum(1 for c, a, _before, _m in log.refreshes if (c, a) == (cycle, anchor)) == 1


def test_every_read_is_asked_as_of_the_candle_the_market_structure_names(spied):
    """A read's `evaluated_at` is the refresh's candle: the CTS event's moment or the tested candle of a second ask —
    never before the fib's CTS anchor."""
    _res, _out, log = spied
    assert log.reads and all(asked >= anchor for _c, anchor, asked, _inner in log.reads)
    assert {r[2] for r in log.reads} <= {m for _c, _a, _b, m in log.refreshes}


def test_the_market_structures_read_is_the_pick_historys_ask_at_that_candle(spied):
    """One selection, two consumers, the same cut: where MS reads at a candle the pick history asks at, MS's inner is
    the edge of the history's pick as of that candle (the real MS, tracker, selection)."""
    from engine_v2.zones.structure_lifecycle import compute_cycle_lifecycle, compute_reversal_idx_by_sid
    res, out, log = spied
    est = {(e.meta["structure_id"], e.meta["cycle_id"]): e.meta["confirmed_at"] for e in res.events
           if e.type == "CTS_ESTABLISHED"}
    life = compute_cycle_lifecycle(res.events, compute_reversal_idx_by_sid(res.events), None, None, "lifecycle_end")
    asks = poi_zones._pick_asks(res.df, out["fib_tracker"], POIConfig(), est, life)
    by = {(cycle, t): ic for (_sid, cycle), lst in asks.items() for t, ic, _fs, _sel in lst}
    matched = 0
    for cycle, _anchor, asked, inner in log.reads:
        if (cycle, asked) in by:
            ic = by[(cycle, asked)]
            assert inner == (None if ic is None else float(res.df.loc[ic, "h"])), (cycle, asked, ic, inner)
            matched += 1
    assert matched >= 8


def test_the_asked_candle_is_part_of_the_state_a_look_ahead_undo_restores():
    ms = MarketStructure(_prepare_df(_make_ip_multicycle_data()), 1)
    assert ms.state.poi_inners_evaluated_at is None                  # never asked: nothing to ask again
    ms._out = {}                                                     # the output rows: made by `run`
    ms.state.poi_inners_evaluated_at, ms.state.poi_inners_for_cycle = 5, [1.1]
    snap = ms._snapshot_state(0, 1)
    ms.state.poi_inners_evaluated_at, ms.state.poi_inners_for_cycle = 9, [2.2]
    ms._restore_state(snap)
    assert (ms.state.poi_inners_evaluated_at, ms.state.poi_inners_for_cycle) == (5, [1.1])


def test_a_refresh_records_the_candle_it_was_asked_as_of_with_or_without_a_tracker():
    ms = MarketStructure(_prepare_df(_make_ip_multicycle_data()), 1)      # direct construction: no tracker
    ms._refresh_poi_inners_for_cycle(7)
    assert (ms.state.poi_inners_evaluated_at, ms.state.poi_inners_for_cycle) == (7, [])
    with contextlib.redirect_stdout(io.StringIO()):
        ms.run()                                                         # the second ask needs no tracker either
    assert ms.state.poi_inners_for_cycle == []


# --------------------------------------------------------------------------- the second ask, candle by candle

def _at_a_tested_candle(monkeypatch, *, asked_at, anchor=5):
    """An MS whose proximity gates pass on every candle after the CTS anchor (a wide cycle, cycle 1, pre-confirm),
    its snapshot asked as of `asked_at`; every refresh and every test logged."""
    from engine_v2.structure.market_structure import Point
    ms = MarketStructure(_prepare_df(_make_ip_multicycle_data()), 1)
    st = ms.state
    st.cts, st.bos_threshold = Point(idx=anchor, price=2.0), 1.0
    st.cts_phase, st.cts_cycle_id, st.bos_inner_for_cycle = "EST_OR_UPD", 1, 1.0
    st.poi_inners_evaluated_at = asked_at
    asked, tested = [], []
    real = ms._refresh_poi_inners_for_cycle
    monkeypatch.setattr(ms, "_refresh_poi_inners_for_cycle", lambda m: asked.append(m) or real(m))
    monkeypatch.setattr(ms, "_check_proximity_at_candle",
                        lambda i: tested.append((i, st.poi_inners_evaluated_at)) and None)
    return ms, asked, tested


def test_a_snapshot_asked_on_the_anchor_is_asked_again_once_as_of_the_first_tested_candle(monkeypatch):
    ms, asked, tested = _at_a_tested_candle(monkeypatch, asked_at=5)          # a raw CTS update: asked on the anchor
    for i in (5, 6, 7, 8):
        ms._maybe_confirm_cts_via_proximity(i)
    assert asked == [6]                                    # not on the anchor (no test there), once, as of candle 6
    assert tested == [(6, 6), (7, 6), (8, 6)]              # each test reads a snapshot asked after the anchor


def test_the_second_ask_waits_for_the_first_candle_the_test_runs_on(monkeypatch):
    ms, asked, tested = _at_a_tested_candle(monkeypatch, asked_at=5)
    ms.state.cts_phase = "CONFIRMED"                       # the gates are closed on 6 and 7
    ms._maybe_confirm_cts_via_proximity(6)
    ms._maybe_confirm_cts_via_proximity(7)
    assert asked == [] and tested == []
    ms.state.cts_phase = "EST_OR_UPD"
    ms._maybe_confirm_cts_via_proximity(8)
    ms._maybe_confirm_cts_via_proximity(9)
    assert asked == [8] and tested == [(8, 8), (9, 8)]


@pytest.mark.parametrize("asked_at, again", [(4, [6]), (5, [6]), (6, []), (None, [])],
                         ids=["before the anchor", "on the anchor", "after the anchor", "never asked"])
def test_only_a_snapshot_asked_on_or_before_the_anchor_is_asked_again(monkeypatch, asked_at, again):
    """Asked after the anchor (a new cycle established by a pattern that applies later): every gap on the anchor
    existed already. Never asked: nothing to ask again."""
    ms, asked, tested = _at_a_tested_candle(monkeypatch, asked_at=asked_at)
    ms._maybe_confirm_cts_via_proximity(6)
    ms._maybe_confirm_cts_via_proximity(7)
    assert asked == again and [i for i, _at in tested] == [6, 7]
