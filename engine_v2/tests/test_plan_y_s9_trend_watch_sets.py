"""PLAN_Y stage 2, S9 - the TREND-SIDE watch sets (PLAN_Y sec. 10.8.6 "S9 the build"; MARKET_STRUCTURE_SPEC
"Trend-side watch sets"), behind the switch `market_structure.TREND_WATCH_SETS` (ON by default since 2026-12-26,
the user's yes; `ENGINE_V2_TREND_WATCH_SETS=0` = the engine before S9): the mirror of the
reversal watch sets (S8, `test_plan_y_s8_watch_sets.py`) on the active range's breakout bound.

  * a close beyond the bound, with a breakout pattern still possible from the candle, opens a watch that HOLDS the
    bound; the tracker = the furthest wick since the set's first candle;
  * a later candle closing beyond the tracker opens a watch of its own, locked on the tracker's value before it;
  * the bound = the earliest open watch's lock; a failed watch drops its lock ON THE CANDLE IT FAILS;
  * the first success IS the breakout, applied on that candle: the earliest-started watch, then the pattern order;
    a watch that fails on that candle gives up its lock first;
  * a wick beyond the bound without a close, or a close from which no pattern can start, moves the bound at once;
  * every read takes the candles up to the current one only; the pullback-side bound keeps its own behaviour.
The rules are driven candle by candle through `_trend_watch_read` + `_update_active_range` with a scripted pattern
reader (the patterns themselves are pinned in the S4-S7 files), then on whole runs of real candles. Both directions.
"""
from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import pytest

import engine_v2.structure.market_structure as msmod
from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import FAIL, PATTERN_ORDER, PENDING, SUCCESS
from engine_v2.structure.market_structure import MarketState
from engine_v2.tests import test_ms_reversal_on_expiry as RV

EDGE = 1.0000                       # the range's breakout bound of the up-structure script
FAR = 0.9800                        # its pullback bound
SD = pytest.mark.parametrize("sd", [1, -1])
ALL_FAIL = {p: FAIL for p in PATTERN_ORDER}


def _p(price, sd):
    """A price of the up-structure script, mirrored for a down structure."""
    return price if sd == 1 else round(2.0 - price, 5)


class Trend:
    """An MS in a range whose breakout bound is `EDGE`, candles 10.. given as (close, wick on the breakout side[,
    wick on the pullback side]), and a pattern reader answering from `table[(first candle, read candle)] = {pattern:
    status}` (a pattern not listed there: `continuous` pending, the others failed). Every read is logged."""

    def __init__(self, sd, candles, table, confirmed=True):
        self.sd, self.table, self.reads, self.applied, self.fed = sd, table, [], [], []
        ms = self.ms = RV._ms(sd)
        ms.trend_watch_sets = True
        n = 10 + len(candles)
        c, w, far = np.full(n, _p(0.99, sd)), np.full(n, _p(0.995, sd)), np.full(n, _p(0.985, sd))
        for k, row in enumerate(candles):
            c[10 + k], w[10 + k] = _p(row[0], sd), _p(row[1], sd)
            if len(row) > 2:
                far[10 + k] = _p(row[2], sd)
        ms._c = c
        ms._h, ms._l = (w, far) if sd == 1 else (far, w)
        ms.events.clear()
        st = ms.state
        st.state, st.range_active = MarketState.RANGE, True
        st.range_hi, st.range_lo = (EDGE, FAR) if sd == 1 else (_p(FAR, sd), _p(EDGE, sd))
        st.cts_phase, st.cts_threshold = ("CONFIRMED", _p(EDGE, sd)) if confirmed else ("EST_OR_UPD", None)
        ms._bp = SimpleNamespace(status_at=self._status, detect_best_for_anchor=self._best)
        ms._apply_pattern_at_apply_idx = self._apply
        ms._feed_fib_tracker = lambda method, event, df: self.fed.append((method, event))

    def _status(self, pattern, start, direction, lock, k):
        self.reads.append((pattern, int(start), int(direction), round(float(lock), 5), int(k)))
        return self.table.get((int(start), int(k)), {}).get(pattern, PENDING if pattern == "continuous" else FAIL)

    def _best(self, start, direction, lock):
        k = next(k for (s, k), row in sorted(self.table.items()) if s == start and SUCCESS in row.values())
        name = next(p for p in PATTERN_ORDER if self.table[(start, k)].get(p) == SUCCESS)
        return SimpleNamespace(name=name, start_idx=start, status=PatternStatus.CONFIRMED, confirmation_idx=k, end_idx=k)

    def _apply(self, ev, i, kind):
        st = self.ms.state
        self.applied.append((int(i), int(ev.start_idx), ev.name, kind, self.up(st.winner_break_th), self.bound))
        return False

    def step(self, i, frozen=False):
        """One candle, as `_replay_step_no_patterns` orders it: the open watches first, then the bound."""
        with redirect_stdout(io.StringIO()):
            out = self.ms._trend_watch_read(i)
            if not out:
                self.ms._update_active_range(i, trend_side_only=frozen)
        assert all(r[4] <= i for r in self.reads), f"a read past candle {i}: {self.reads}"      # nothing after `i`
        return out

    def run(self, last):
        return [self.step(i) for i in range(10, last + 1)]

    def up(self, x):
        return None if x is None else round(_p(float(x), self.sd), 5)

    @property
    def bound(self):
        st = self.ms.state
        return self.up(st.range_hi if self.sd == 1 else st.range_lo)

    @property
    def far(self):
        st = self.ms.state
        return self.up(st.range_lo if self.sd == 1 else st.range_hi)

    @property
    def tracker(self):
        st = self.ms.state
        return None if st.trend_watch_tracker is None else (self.up(st.trend_watch_tracker), st.trend_watch_tracker_idx)

    @property
    def open(self):
        return [(s, self.up(lock)) for s, lock in self.ms.state.trend_watch_set]

    def lines(self):
        return _lines(self.ms.events, self.sd)


def _lines(events, sd, offset=0):
    """The trend-side rows of a run, prices un-mirrored to the up structure's: watch starts and ends, the bound's
    moves (`RANGE_UPDATED`: the breakout bound, its reason) and the CTS threshold's."""
    up = lambda x: None if x is None else round(_p(float(x), sd), 5)
    out = []
    for e in events:
        m, i = e.meta, int(e.idx) + offset
        if e.type == "BREAKOUT_WATCH_START":
            assert int(m["pattern_anchor_idx"]) == int(e.idx) and float(e.price) == float(m["lock"])
            out.append(("START", i, up(m["lock"]), int(m["expires_idx"]) + offset, int(m["set_start_idx"]) + offset))
        elif e.type == "BREAKOUT_WATCH_END":
            assert float(e.price) == float(m["lock"])
            out.append(("END", i, int(m["pattern_anchor_idx"]) + offset, up(m["lock"]), m["outcome"], m["pattern"],
                        int(m["set_start_idx"]) + offset))
        elif e.type == "RANGE_UPDATED":
            out.append(("BOUND", i, up(m["hi"] if sd == 1 else m["lo"]), m.get("reason"), up(m.get("prev")),
                        None if "set_start_idx" not in m else int(m["set_start_idx"]) + offset))
        elif e.type == "CTS_THRESHOLD_UPDATED":
            out.append(("THRESHOLD", i, up(e.price), up(m["prev"])))
    return out


# --- the switch -------------------------------------------------------------------------------------------------

def test_the_switch_is_on_unless_the_environment_turns_it_off_and_a_run_can_override_it(monkeypatch):
    """ON by default since 2026-12-26 (the user's yes after seeing the build); `ENGINE_V2_TREND_WATCH_SETS=0` is the
    way back to the engine before S9 for a comparison run."""
    assert msmod.TREND_WATCH_SETS == (os.environ.get("ENGINE_V2_TREND_WATCH_SETS", "1") == "1")
    if "ENGINE_V2_TREND_WATCH_SETS" not in os.environ:
        assert msmod.TREND_WATCH_SETS is True
    monkeypatch.setattr(msmod, "TREND_WATCH_SETS", False)
    assert RV._ms(1).trend_watch_sets is False
    monkeypatch.setattr(msmod, "TREND_WATCH_SETS", True)
    assert RV._ms(1).trend_watch_sets is True           # read when the run is built


@SD
def test_switched_off_the_bound_follows_every_wick_and_nothing_is_watched(sd):
    """The engine as it was: a close beyond the bound moves it to the wick at once; no reader is asked."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007)], {})
    t.ms.trend_watch_sets = False
    assert t.run(11) == [False, False]
    assert t.lines() == [("BOUND", 10, 1.004, None, None, None), ("THRESHOLD", 10, 1.004, 1.0),
                         ("BOUND", 11, 1.007, None, None, None), ("THRESHOLD", 11, 1.007, 1.004)]
    assert t.reads == [] and t.open == [] and t.tracker is None


# --- the bound, candle by candle ------------------------------------------------------------------------------

@SD
def test_a_close_beyond_the_bound_opens_a_watch_that_holds_it_and_the_tracker_follows_the_wicks(sd):
    """10 closes beyond the bound: watch 10, locked on 1.0; the bound stays. 11 only wicks further: the tracker.
    On 12 the watch's patterns have all failed: its lock is dropped, the set has failed, the bound moves to the
    tracker (the furthest wick since the set's first candle) on that candle - and the CTS threshold with it."""
    t = Trend(sd, [(1.002, 1.004), (1.001, 1.006), (1.000, 1.003)], {(10, 12): ALL_FAIL})
    assert t.step(10) is False
    assert (t.bound, t.tracker, t.open) == (1.0, (1.004, 10), [(10, 1.0)])
    assert t.step(11) is False
    assert (t.bound, t.tracker, t.open) == (1.0, (1.006, 11), [(10, 1.0)])
    assert t.step(12) is False
    assert (t.bound, t.tracker, t.open) == (1.006, None, [])
    assert t.lines() == [("START", 10, 1.0, 15, 10), ("END", 12, 10, 1.0, "failed", None, 10),
                         ("BOUND", 12, 1.006, "watch_set_failed", 1.0, 10), ("THRESHOLD", 12, 1.006, 1.0)]
    assert t.ms.state.trend_watch_set_start_idx is None


@SD
def test_each_watch_is_read_against_its_own_lock_in_the_breakout_direction_with_the_candles_so_far(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.003, 1.0035)], {})
    t.run(12)
    assert t.open == [(10, 1.0), (11, 1.004)]
    assert {(r[1], r[2], _p(r[3], sd)) for r in t.reads} == {(10, sd, 1.0), (11, sd, 1.004)}   # 12 opens no watch
    assert all(r[4] >= r[1] for r in t.reads)                      # a watch is read from its first candle on
    assert {r[0] for r in t.reads} == set(PATTERN_ORDER)


@SD
def test_a_wick_beyond_the_bound_without_a_close_moves_it_and_opens_no_watch(sd):
    t = Trend(sd, [(0.999, 1.003)], {})
    assert t.run(10) == [False]
    assert t.lines() == [("BOUND", 10, 1.003, None, None, None), ("THRESHOLD", 10, 1.003, 1.0)]
    assert t.open == [] and t.tracker is None and t.reads == []


@SD
def test_a_close_beyond_the_bound_from_which_no_pattern_can_start_opens_no_watch_and_no_set(sd):
    """The user, 2026-12-26 (on the reversal side; S9 is its mirror): "the watch does not start" - the bound moves
    at once, to the wick, with a reason that says why; the next close beyond it starts the FIRST set."""
    t = Trend(sd, [(1.002, 1.004), (1.006, 1.008)], {(10, 10): ALL_FAIL})
    assert t.step(10) is False
    assert (t.bound, t.open, t.tracker, t.ms.state.trend_watch_set_start_idx) == (1.004, [], None, None)
    assert t.step(11) is False
    assert t.lines() == [("BOUND", 10, 1.004, "close_break_no_pattern", 1.0, None), ("THRESHOLD", 10, 1.004, 1.0),
                         ("START", 11, 1.004, 16, 11)]
    assert (t.bound, t.tracker) == (1.004, (1.008, 11))


@SD
def test_the_first_lock_released_moves_the_bound_to_the_next_lock_on_that_candle_then_the_set_fails_to_the_tracker(sd):
    """Watches 10 (lock 1.0) and 11 (lock = the tracker before it, 1.004). Watch 10 fails on 12: the bound moves to
    the next open lock, 1.004 - not to the tracker 1.007. Watch 11 fails on 13: the set has failed, the bound moves
    to the tracker."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.003, 1.0035), (1.003, 1.0036)],
              {(10, 12): ALL_FAIL, (11, 13): ALL_FAIL})
    t.run(12)
    assert (t.bound, t.open, t.tracker) == (1.004, [(11, 1.004)], (1.007, 11))
    assert t.ms.state.trend_watch_set_start_idx == 10                    # the set is still the one opened on 10
    t.step(13)
    assert t.lines() == [("START", 10, 1.0, 15, 10), ("START", 11, 1.004, 16, 10),
                         ("END", 12, 10, 1.0, "failed", None, 10), ("BOUND", 12, 1.004, "watch_lock_released", 1.0, 10),
                         ("THRESHOLD", 12, 1.004, 1.0),
                         ("END", 13, 11, 1.004, "failed", None, 10), ("BOUND", 13, 1.007, "watch_set_failed", 1.004, 10),
                         ("THRESHOLD", 13, 1.007, 1.004)]
    assert (t.bound, t.open, t.tracker) == (1.007, [], None)


@SD
def test_a_later_watch_failing_first_moves_nothing(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.003, 1.0035)], {(11, 12): ALL_FAIL})
    t.run(12)
    assert t.lines() == [("START", 10, 1.0, 15, 10), ("START", 11, 1.004, 16, 10),
                         ("END", 12, 11, 1.004, "failed", None, 10)]
    assert (t.bound, t.open, t.tracker) == (1.0, [(10, 1.0)], (1.007, 11))


@SD
@pytest.mark.parametrize("why", ["its patterns have all failed on it", "it closes at the tracker"])
def test_a_later_candle_that_cannot_start_a_pattern_opens_no_watch(sd, why):
    close = 1.004 if why == "it closes at the tracker" else 1.005
    t = Trend(sd, [(1.002, 1.004), (close, 1.007)], {} if why == "it closes at the tracker" else {(11, 11): ALL_FAIL})
    t.run(11)
    assert t.lines() == [("START", 10, 1.0, 15, 10)]
    assert (t.bound, t.open, t.tracker) == (1.0, [(10, 1.0)], (1.007, 11))       # the tracker still follows the wick


@SD
def test_with_three_watches_the_first_lock_released_moves_the_bound_to_the_second_lock_not_the_last(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.008, 1.009), (1.003, 1.0035)], {(10, 13): ALL_FAIL})
    t.run(13)
    assert t.open == [(11, 1.004), (12, 1.007)] and t.bound == 1.004
    assert t.lines()[-2:] == [("BOUND", 13, 1.004, "watch_lock_released", 1.0, 10), ("THRESHOLD", 13, 1.004, 1.0)]


# --- the breakout ---------------------------------------------------------------------------------------------

@SD
def test_two_watches_succeeding_on_one_candle_the_earlier_started_breaks_out_with_the_first_pattern_in_order(sd):
    """Both watches succeed on 12: the earliest-started one is the breakout, with the first pattern of the tie
    order; the other is closed. Applied ON 12, against the knowable bound (the CTS threshold = the earliest lock)."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.010, 1.011)],
              {(10, 12): {"double_maru": SUCCESS, "continuous": SUCCESS}, (11, 12): {"one_maru_opposite": SUCCESS}})
    assert t.run(12) == [False, False, True]
    assert t.applied == [(12, 10, "continuous", "breakout", 1.0, 1.0)]
    assert t.lines() == [("START", 10, 1.0, 15, 10), ("START", 11, 1.004, 16, 10),
                         ("END", 12, 10, 1.0, "broke_out", "continuous", 10), ("END", 12, 11, 1.004, "closed", None, 10)]
    st = t.ms.state
    assert (t.open, t.tracker, st.trend_breakout_applied_idx, st.winner_break_th) == ([], None, 12, None)


@SD
def test_a_later_watch_succeeding_first_breaks_out_while_the_bound_is_still_the_first_lock(sd):
    """Watch 11 succeeds on 12 with watch 10 still open: the breakout is watch 11's (read against its own lock
    1.004); the threshold it is recorded against is the knowable bound, watch 10's lock 1.0; watch 10 is closed."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.010, 1.011)], {(11, 12): {"one_maru_continuous": SUCCESS}})
    assert t.run(12) == [False, False, True]
    assert t.applied == [(12, 11, "one_maru_continuous", "breakout", 1.0, 1.0)]
    assert t.lines()[2:] == [("END", 12, 10, 1.0, "closed", None, 10),
                             ("END", 12, 11, 1.004, "broke_out", "one_maru_continuous", 10)]


@SD
@pytest.mark.parametrize("confirmed", [True, False])
def test_a_watch_that_fails_on_the_breakouts_candle_gives_up_its_lock_first(sd, confirmed):
    """The user's "fail first" (2026-12-26, on the reversal side). On 12 watch 10's patterns have all failed and
    watch 11 succeeds: watch 10 ends `failed`, the bound moves to watch 11's lock, THEN the breakout - recorded
    against the earliest lock still open. With the CTS confirmed its threshold moves too, and that row is not fed
    to the embedded fib tracker (the breakout starts the next cycle on this candle: downstream the row is handled
    after the establishment, where it asks nothing). Before the confirmation there is no threshold to move."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.010, 1.011)],
              {(10, 12): ALL_FAIL, (11, 12): {"double_maru": SUCCESS}}, confirmed=confirmed)
    assert t.run(12) == [False, False, True]
    assert t.applied == [(12, 11, "double_maru", "breakout", 1.004, 1.004)]
    assert t.lines() == [("START", 10, 1.0, 15, 10), ("START", 11, 1.004, 16, 10),
                         ("END", 12, 10, 1.0, "failed", None, 10), ("BOUND", 12, 1.004, "watch_lock_released", 1.0, 10),
                         *([("THRESHOLD", 12, 1.004, 1.0)] if confirmed else []),
                         ("END", 12, 11, 1.004, "broke_out", "double_maru", 10)]
    assert t.fed == []
    assert t.up(t.ms.state.cts_threshold) == (1.004 if confirmed else None)


@SD
def test_a_released_lock_before_the_breakouts_candle_is_fed_to_the_fib_tracker(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.003, 1.0035)], {(10, 12): ALL_FAIL})
    t.run(12)
    assert [(m, e.type, int(e.idx), t.up(e.price)) for m, e in t.fed] == [
        ("on_cts_threshold_updated", "CTS_THRESHOLD_UPDATED", 12, 1.004)]


@SD
def test_no_breakout_is_written_before_the_candle_that_decides_it(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (1.010, 1.011)], {(10, 12): {"continuous": SUCCESS}})
    t.run(11)
    assert t.applied == [] and [x[0] for x in t.lines()] == ["START", "START"]
    assert t.ms.state.trend_breakout_applied_idx is None


# --- the pullback-side bound, the scan, the range's end --------------------------------------------------------

@SD
def test_the_pullback_side_bound_follows_the_wick_in_a_live_step_and_stays_in_a_frozen_one(sd):
    """A frozen step (a pullback winner's back-fill) still reads the trend side - a watch opens, the tracker
    follows - and leaves the pullback-side bound alone, as it always did."""
    t = Trend(sd, [(1.002, 1.004, 0.97), (0.99, 0.995, 0.96)], {})
    t.step(10, frozen=True)
    assert (t.bound, t.far, t.open, t.tracker) == (1.0, 0.98, [(10, 1.0)], (1.004, 10))
    t.step(11)
    assert (t.bound, t.far) == (1.0, 0.96)


@SD
def test_the_scan_asks_no_breakout_from_an_active_range(sd, monkeypatch):
    """A breakout from an active range is the watch set's: `_best_bopb_pattern_at_anchor` never picks one ahead.
    Switched off it asks, as before; with no range active it asks either way."""
    asked = []
    for on, active in ((True, True), (False, True), (True, False)):
        ms = RV._ms(sd)
        ms.trend_watch_sets = on
        st = ms.state
        st.state, st.range_active, st.range_hi, st.range_lo = MarketState.PULLBACK, active, 0.61, 0.59
        st.cts = SimpleNamespace(idx=3, price=0.6)
        monkeypatch.setattr(ms._bp, "detect_best_for_anchor", lambda i, d, thr, on=on, active=active: asked.append((on, active, d)))
        ms._best_bopb_pattern_at_anchor(i=8, breakout_th=0.61 if sd == 1 else 0.59, pullback_th=None, D=13)
    assert (True, True, sd) not in asked
    assert (False, True, sd) in asked and (True, False, sd) in asked


@SD
def test_the_range_ending_ends_the_open_watches(sd):
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007)], {})
    t.run(11)
    with redirect_stdout(io.StringIO()):
        t.ms._deactivate_range(12, meta={"reason": "x"})
    assert t.lines()[2:] == [("END", 12, 10, 1.0, "superseded", None, 10), ("END", 12, 11, 1.004, "superseded", None, 10)]
    assert (t.open, t.tracker, t.ms.state.trend_watch_set_start_idx) == ([], None, None)


def test_the_snapshot_keeps_the_set_and_restoring_it_puts_the_set_back():
    """A frozen look-ahead's undo restores the trend-side set with the rest of the state, events included."""
    t = Trend(1, [(1.002, 1.004), (1.005, 1.007), (1.003, 1.0035)], {(10, 12): ALL_FAIL})
    t.step(10)
    snap = t.ms._snapshot_state(11, 13)
    before = (t.open, t.tracker, t.bound, len(t.ms.events))
    t.step(11), t.step(12)
    assert t.open == [(11, 1.004)] and t.bound == 1.004
    t.ms._restore_state(snap)
    assert (t.open, t.tracker, t.bound, len(t.ms.events)) == before


# --- whole runs on real candles (NZD_USD H1, 2025-12-29 16:00 -> 2025-12-31 20:00; the reference window's H1
#     candles 700 - 752, a sell structure there: mirrored here for the up direction) ------------------------------

_H1 = [(0.5829, 0.58336, 0.58253, 0.58314), (0.58313, 0.5833, 0.5828, 0.583), (0.583, 0.58318, 0.5825, 0.58252),
       (0.58252, 0.58254, 0.58195, 0.58196), (0.58196, 0.58221, 0.58166, 0.58194), (0.58196, 0.58251, 0.58156, 0.58186),
       (0.58184, 0.58186, 0.58078, 0.58136), (0.58136, 0.58144, 0.5803, 0.58075), (0.58076, 0.58109, 0.58042, 0.58046),
       (0.58044, 0.5805, 0.57989, 0.57998), (0.57998, 0.57998, 0.57902, 0.57958), (0.57961, 0.58002, 0.57932, 0.57981),
       (0.57981, 0.58088, 0.57929, 0.58051), (0.58052, 0.58098, 0.57952, 0.58098), (0.58098, 0.58108, 0.5803, 0.58055),
       (0.58056, 0.58064, 0.58017, 0.58032), (0.58032, 0.58064, 0.57993, 0.57994), (0.57993, 0.58073, 0.57983, 0.58064),
       (0.58064, 0.58074, 0.58025, 0.58042), (0.58042, 0.58076, 0.58034, 0.58037), (0.57999, 0.58086, 0.5798, 0.58048),
       (0.58043, 0.58082, 0.58038, 0.58078), (0.58076, 0.58098, 0.58041, 0.58059), (0.58058, 0.58096, 0.58023, 0.58092),
       (0.58093, 0.58116, 0.5803, 0.58086), (0.58086, 0.5811, 0.58048, 0.58076), (0.58076, 0.5814, 0.58076, 0.58132),
       (0.58132, 0.5818, 0.58122, 0.58165), (0.58166, 0.58196, 0.58148, 0.58174), (0.58174, 0.5818, 0.58116, 0.58136),
       (0.58139, 0.58158, 0.58086, 0.58098), (0.58098, 0.5815, 0.58066, 0.5807), (0.5807, 0.58118, 0.58068, 0.58083),
       (0.58084, 0.5809, 0.57992, 0.58004), (0.58004, 0.58007, 0.57968, 0.57982), (0.57983, 0.5801, 0.57942, 0.57974),
       (0.57974, 0.58029, 0.57964, 0.58026), (0.58026, 0.5805, 0.57902, 0.58048), (0.58048, 0.58066, 0.58002, 0.58024),
       (0.58025, 0.5804, 0.57996, 0.58036), (0.58036, 0.5805, 0.57958, 0.57965), (0.57964, 0.57976, 0.57899, 0.57919),
       (0.57921, 0.57944, 0.57886, 0.5789), (0.5789, 0.57932, 0.5789, 0.57932), (0.57913, 0.57927, 0.57894, 0.57896),
       (0.579, 0.57918, 0.57892, 0.57904), (0.57904, 0.57922, 0.57856, 0.57881), (0.5788, 0.57915, 0.57809, 0.5781),
       (0.57808, 0.57835, 0.57764, 0.57818), (0.57818, 0.57841, 0.57791, 0.57802), (0.57801, 0.57814, 0.5777, 0.57772),
       (0.57774, 0.57799, 0.57703, 0.57726), (0.57726, 0.57726, 0.57675, 0.57704)]


def _mirror(rows):
    """The same candles for the other direction: every price reflected (highs and lows swap)."""
    return [tuple(round(1.16 - x, 5) for x in (o, lo, hi, c)) for o, hi, lo, c in rows]


def _run(rows, sd, on, monkeypatch, first=0):
    """A whole bounded MS run on `rows` (given for a DOWN structure; mirrored for an up one)."""
    from engine_v2.structure.structure_engine import compute_bounded_structure
    from engine_v2.tests.test_unified_probe import _prepare_df
    from engine_v2.zones.cross_cycle_fib import CrossFibLimit
    monkeypatch.setattr(msmod, "TREND_WATCH_SETS", on)
    use = rows if sd == -1 else _mirror(rows)
    with redirect_stdout(io.StringIO()):
        return compute_bounded_structure(_prepare_df([dict(zip("ohlc", r)) for r in use]), 0, sd,
                                         cross_fib_limit=CrossFibLimit(None, "none")).events


def _down(x, sd):
    """A price of the run, read as the DOWN structure's (the candles as they were)."""
    return None if x is None else round(float(x) if sd == -1 else 1.16 - float(x), 5)


def _real_lines(events, sd, lo, offset=700):
    out = []
    for e in events:
        m, i = e.meta, int(e.idx) + offset
        if i < lo:
            continue
        if e.type == "BREAKOUT_WATCH_START":
            out.append(("START", i, _down(m["lock"], sd), int(m["expires_idx"]) + offset, int(m["set_start_idx"]) + offset))
        elif e.type == "BREAKOUT_WATCH_END":
            out.append(("END", i, int(m["pattern_anchor_idx"]) + offset, _down(m["lock"], sd), m["outcome"], m["pattern"]))
        elif e.type == "RANGE_UPDATED" and "reason" in m:
            out.append(("BOUND", i, _down(m["lo"] if sd == -1 else m["hi"], sd), m["reason"], _down(m["prev"], sd)))
        elif e.type == "CTS_THRESHOLD_UPDATED":
            out.append(("THRESHOLD", i, _down(e.price, sd), _down(m["prev"], sd)))
        elif e.type == "CTS_ESTABLISHED":
            out.append(("NEW CYCLE", i, m["via"], int(m["pattern_anchor_idx"]) + offset, _down(m["cts_frozen"], sd)))
    return out


@SD
def test_real_candles_a_set_fails_then_the_second_watch_of_the_next_set_breaks_out_as_the_first_fails(sd, monkeypatch):
    """H1 742 closes below the bound .57899: watch 742; it fails on 743 and the bound moves to the tracker .57886
    (today: on 742, with the wick). 746 closes below .57886 (watch 746), 747 below the tracker .57856 (watch 747).
    On 748 watch 746's patterns have all failed and watch 747's `one_maru_opposite` succeeds: watch 746 gives up its
    lock first, the bound moves to .57856, then the breakout starts cycle 1 on 748 - against .57856, the value the
    engine records today. 751 closes below the new range's bound: the next set."""
    ev = _run(_H1, sd, True, monkeypatch)
    assert _real_lines(ev, sd, 742) == [
        ("START", 742, 0.57899, 747, 742), ("END", 743, 742, 0.57899, "failed", None),
        ("BOUND", 743, 0.57886, "watch_set_failed", 0.57899), ("THRESHOLD", 743, 0.57886, 0.57899),
        ("START", 746, 0.57886, 751, 746), ("START", 747, 0.57856, 752, 746),
        ("END", 748, 746, 0.57886, "failed", None), ("BOUND", 748, 0.57856, "watch_lock_released", 0.57886),
        ("THRESHOLD", 748, 0.57856, 0.57886), ("END", 748, 747, 0.57856, "broke_out", "one_maru_opposite"),
        ("NEW CYCLE", 748, "one_maru_opposite", 747, 0.57856),
        ("START", 751, 0.57764, 756, 751)]


@SD
def test_real_candles_switched_on_every_decision_is_the_one_made_with_the_switch_off(sd, monkeypatch):
    """On these candles the watch sets change WHEN the bound moves, never what is decided: every row that is not a
    watch row or a move of the bound / the threshold is the same with the switch off and on (measured on five
    windows the same way, PLAN_Y 10.8.6 - a measurement, not a law: a pullback read inside a forming breakout
    could differ). Switched off, no watch row is written."""
    edge = ("RANGE_UPDATED", "CTS_THRESHOLD_UPDATED", "BREAKOUT_WATCH_START", "BREAKOUT_WATCH_END")
    rows = lambda ev: [(int(e.idx), e.type, e.price, sorted((k, str(v)) for k, v in e.meta.items()))
                       for e in ev if e.type not in edge]
    off, on = _run(_H1, sd, False, monkeypatch), _run(_H1, sd, True, monkeypatch)
    assert rows(off) == rows(on) and len(rows(off)) > 15
    assert not [e for e in off if e.type.startswith("BREAKOUT_WATCH")]
    assert [e for e in on if e.type.startswith("BREAKOUT_WATCH")]
    last = lambda ev: [e for e in ev if e.type == "CTS_THRESHOLD_UPDATED" and int(e.idx) <= 48][-1]
    assert float(last(off).price) == float(last(on).price)             # the same final threshold for cycle 0


# ---------------------------------------------------------------------------------------------------------------
# The pins the mutation run asked for (2026-12-26, `plans/plan_y_inputs/mutants_s9.py`)
# ---------------------------------------------------------------------------------------------------------------

def test_one_run_can_be_built_with_the_switch_on_or_off_whatever_the_module_says(monkeypatch):
    build = lambda **kw: RV._make_market_structure(RV._prepare_df(RV._p3_rows()), struct_direction=1, start_idx=0,
                                                   cycle0_proximity_blocked=True, cross_fib_limit=RV.NO_P, **kw)
    with redirect_stdout(io.StringIO()):
        monkeypatch.setattr(msmod, "TREND_WATCH_SETS", False)
        assert build(trend_watch_sets=True).trend_watch_sets is True
        monkeypatch.setattr(msmod, "TREND_WATCH_SETS", True)
        assert build(trend_watch_sets=False).trend_watch_sets is False
        assert build(trend_watch_sets=None).trend_watch_sets is True


def test_a_breakout_read_inside_a_scan_winners_frozen_backfill_is_applied_there_and_ends_the_backfill(monkeypatch):
    """PLAN_J J2's 410 / 230 candles. On 24 no range is active, so the scan may still pick a breakout: `continuous`
    from 24, applying on 28 - and steps 24 .. 27 frozen. In 24's step the proximity confirmation creates the range;
    the frozen step of 25 still reads the trend side (25 closes beyond the new bound: a watch); on 26 that watch's
    `one_maru_continuous` succeeds: the breakout is applied on 26 and the back-fill ends - it came first in real
    time. The winner picked at 24 is never applied (28 is an ordinary new extreme), so nothing is VOID. Switched
    off, the same establishment is reached by voiding the 24 winner and re-scanning (`test_410_230...`)."""
    from engine_v2.tests import test_plan_j_j2_new_cycle_break as J2
    monkeypatch.setattr(msmod, "TREND_WATCH_SETS", True)
    ms, log = J2._run(J2._ROWS_410_230, 1)
    assert "VOID" not in log
    rows = [(int(e.idx), e.type, e.meta.get("via", e.meta.get("outcome"))) for e in ms.events
            if 25 <= int(e.idx) <= 29 and e.type.startswith(("BREAKOUT_WATCH", "CTS_"))]
    assert rows == [(25, "BREAKOUT_WATCH_START", None), (26, "BREAKOUT_WATCH_END", "broke_out"),
                    (26, "CTS_ESTABLISHED", "one_maru_continuous"), (27, "CTS_UPDATED", "replay_raw"),
                    (28, "CTS_UPDATED", "replay_raw"), (29, "CTS_UPDATED", "replay_raw")]
    est = J2._est(ms)[2]
    assert (int(est.idx), est.meta["pattern_anchor_idx"], est.price) == (26, 25, 0.63389)


@SD
def test_a_pullback_applied_while_a_watch_is_open_leaves_the_held_bound_alone(sd):
    """A pullback pattern never resets the range; applied with a range active it widens the range to its own
    candles (its back-fill stepped them frozen, so the pullback side has not followed their wicks). Switched on,
    only on the pullback side: the pattern's candles include the watch's first candle, whose wick is beyond the held
    bound - the bound stays the watch's lock (it moves when the watch is decided), and the watch can still fail and
    release it."""
    t = Trend(sd, [(1.002, 1.004, 0.99), (0.995, 0.999, 0.975), (0.99, 0.992, 0.97), (0.99, 0.992), (0.99, 0.992)],
              {(10, 14): {"continuous": FAIL}})
    t.step(10), t.step(11, frozen=True)
    assert (t.bound, t.far, t.open) == (EDGE, FAR, [(10, EDGE)])
    st = t.ms.state
    st.cts = SimpleNamespace(price=_p(EDGE, sd), idx=5)
    ev = SimpleNamespace(name="one_maru_opposite", start_idx=10, end_idx=11, confirmation_idx=12, status=PatternStatus.CONFIRMED)
    with redirect_stdout(io.StringIO()):
        t.ms._ensure_range_on_pullback(12, ev)
    assert (t.bound, t.far, t.open) == (EDGE, 0.975, [(10, EDGE)])
    assert [e.meta["reason"] for e in t.ms.events if e.type == "RANGE_UPDATED"][-1] == "pullback_expand"
    t.step(12), t.step(13), t.step(14)
    assert (t.bound, t.open) == (1.004, []) and ("END", 14, 10, 1.0, "failed", None, 10) in t.lines()


@SD
def test_a_reversal_ends_the_open_trend_watches(sd):
    """The structure is over on a reversal: every trend-side watch still open ends `superseded` on that candle."""
    t = Trend(sd, [(1.002, 1.004), (1.005, 1.007), (0.99, 0.992)], {})
    t.run(11)
    ev = SimpleNamespace(name="double_maru", start_idx=11, end_idx=12, confirmation_idx=12, status=PatternStatus.CONFIRMED)
    with redirect_stdout(io.StringIO()):
        assert msmod.MarketStructure._apply_pattern_at_apply_idx(t.ms, ev, 12, "reversal") is False
    assert t.ms.state.state == MarketState.REVERSAL
    assert t.lines()[2:] == [("END", 12, 10, 1.0, "superseded", None, 10), ("END", 12, 11, 1.004, "superseded", None, 10)]
    assert (t.open, t.tracker) == ([], None)


def test_the_watch_rows_first_candle_is_read_through_the_event_fields_helper():
    import engine_v2.structure.event_fields as ef
    for kind in ("BREAKOUT_WATCH_START", "BREAKOUT_WATCH_END"):
        assert ef.pattern_anchor_idx(SimpleNamespace(type=kind, idx=14, meta={"pattern_anchor_idx": 11})) == 11
