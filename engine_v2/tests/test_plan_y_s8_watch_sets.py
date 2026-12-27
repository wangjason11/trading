"""PLAN_Y stage 2, S8 - the reversal WATCH SETS (PLAN_Y sec. 10.6c / 10.8.5; MARKET_STRUCTURE_SPEC "Reversal watch
sets"). The rules of a set, each driven candle by candle through `MarketStructure._bos_barrier_step` with a scripted
pattern reader (the patterns themselves are pinned in the S4-S7 files; the same rules on whole runs in
`test_ms_reversal_on_expiry`, `test_ms_new_cycle_ends_watch`, `test_ms_bounded_equals_truncated`):

  * a close beyond the BOS edge opens a watch that LOCKS the edge; the tracker = the furthest wick since the set's
    first candle (value and candle);
  * a later candle closing beyond the tracker opens a watch of its own, locked on the tracker's value before it;
  * the knowable edge = the earliest open watch's lock; a failed watch drops its lock ON THE CANDLE IT FAILS;
  * the first success decides the reversal on that candle: the earliest-started watch, then the pattern order;
  * every read takes the candles up to the current one only.
Both directions: a down structure is the up one mirrored.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import FAIL, PATTERN_ORDER, PENDING, SUCCESS, WAIT
from engine_v2.structure.market_structure import MarketState
from engine_v2.tests import test_ms_reversal_on_expiry as RV

EDGE = 1.0000
SD = pytest.mark.parametrize("sd", [1, -1])


def _p(price, sd):
    """A price of the up-structure script, mirrored for a down structure."""
    return price if sd == 1 else round(2.0 - price, 5)


class Script:
    """An MS in a pullback with the BOS edge at `EDGE`, candles 10.. given as (close, wick on the reversal side), and
    a pattern reader answering from `table[(first candle, read candle)] = {pattern: status}` (a pattern not listed
    there: `continuous` pending, the others failed). Every read is logged."""

    def __init__(self, sd, candles, table, state=MarketState.PULLBACK):
        self.sd, self.table, self.reads, self.applied = sd, table, [], []
        ms = self.ms = RV._ms(sd)
        n = 10 + len(candles)
        c, w = np.full(n, _p(1.01, sd)), np.full(n, _p(1.005, sd))
        for k, (close, wick) in enumerate(candles):
            c[10 + k], w[10 + k] = _p(close, sd), _p(wick, sd)
        ms._c = c
        ms._l, ms._h = (w, np.full(n, 9.0)) if sd == 1 else (np.full(n, 0.0), w)
        ms.events.clear()
        ms.state.state, ms.state.bos_threshold = state, _p(EDGE, sd)
        ms._bp = SimpleNamespace(status_at=self._status, detect_best_for_anchor=self._best)
        ms._apply_pattern_at_apply_idx = lambda ev, i, kind: self.applied.append((int(i), int(ev.start_idx), ev.name, kind))

    def _status(self, pattern, start, direction, lock, k):
        self.reads.append((pattern, int(start), int(direction), round(float(lock), 5), int(k)))
        return self.table.get((int(start), int(k)), {}).get(pattern, PENDING if pattern == "continuous" else FAIL)

    def _best(self, start, direction, lock):
        k = next(k for (s, k), row in sorted(self.table.items()) if s == start and SUCCESS in row.values())
        name = next(p for p in PATTERN_ORDER if self.table[(start, k)].get(p) == SUCCESS)
        return SimpleNamespace(name=name, start_idx=start, status=PatternStatus.CONFIRMED, confirmation_idx=k, end_idx=k)

    def step(self, i):
        self.now = i
        with redirect_stdout(io.StringIO()):
            out = self.ms._bos_barrier_step(i)
        assert all(r[4] <= i for r in self.reads), f"a read past candle {i}: {self.reads}"      # nothing after `i`
        return out

    def run(self, last):
        return [self.step(i) for i in range(10, last + 1)]

    @property
    def watches(self):
        return [(int(s), round(float(lock), 5)) for s, lock in self.ms.state.watch_set]

    @property
    def edge(self):
        return round(float(self.ms.state.bos_threshold), 5)

    @property
    def tracker(self):
        st = self.ms.state
        return None if st.watch_tracker is None else (round(float(st.watch_tracker), 5), int(st.watch_tracker_idx))

    def events(self, *types):
        out = []
        for e in self.ms.events:
            if e.type in types:
                m = e.meta
                out.append((e.type, int(e.idx), round(float(e.price), 5))
                           + tuple(m[key] for key in ("pattern_anchor_idx", "outcome", "reason", "apply_idx", "pattern") if key in m))
        return out


# candles 10..: (close, wick). 10 closes beyond the edge; 11 only wicks beyond the tracker; 12 closes beyond it.
_THREE = [(0.9990, 0.9985), (0.9988, 0.9980), (0.9975, 0.9970), (0.9990, 0.9972), (0.9992, 0.9974)]


@SD
def test_a_close_beyond_the_edge_opens_a_watch_that_locks_it_and_the_tracker_follows_the_wicks(sd):
    s = Script(sd, _THREE, {})
    assert s.step(10) is False
    assert s.watches == [(10, _p(EDGE, sd))] and s.tracker == (_p(0.9985, sd), 10) and s.edge == _p(EDGE, sd)
    (start,) = [e for e in s.ms.events if e.type == "REVERSAL_WATCH_START"]
    assert (int(start.idx), start.price, start.meta["bos_frozen"], start.meta["expires_idx"], start.meta["set_start_idx"],
            start.meta["pattern_anchor_idx"]) == (10, _p(EDGE, sd), _p(EDGE, sd), 15, 10, 10)
    st = s.ms.state
    assert (st.reversal_watch_active, st.reversal_watch_start_idx, st.reversal_bos_th_frozen) == (True, 10, _p(EDGE, sd))

    # 11: a wick beyond the tracker, no close beyond it -> the tracker moves, no watch, the edge is HELD
    assert s.step(11) is False
    assert s.watches == [(10, _p(EDGE, sd))] and s.tracker == (_p(0.9980, sd), 11) and s.edge == _p(EDGE, sd)
    assert s.events("BOS_THRESHOLD_UPDATED") == []

    # 12: a close beyond the tracker -> its own watch, locked on the tracker's value BEFORE this candle
    assert s.step(12) is False
    assert s.watches == [(10, _p(EDGE, sd)), (12, _p(0.9980, sd))] and s.tracker == (_p(0.9970, sd), 12)
    assert s.edge == _p(EDGE, sd) and st.reversal_bos_th_frozen == _p(EDGE, sd) and st.reversal_watch_start_idx == 10
    second = [e for e in s.ms.events if e.type == "REVERSAL_WATCH_START"][1]
    assert (int(second.idx), second.meta["bos_frozen"], second.meta["expires_idx"], second.meta["set_start_idx"]) == (
        12, _p(0.9980, sd), 17, 10)

    # 13: inside the tracker -> nothing moves
    assert s.step(13) is False and s.tracker == (_p(0.9970, sd), 12) and len(s.watches) == 2


@SD
def test_each_watch_is_read_against_its_own_lock_in_the_reversal_direction_with_the_candles_so_far(sd):
    s = Script(sd, _THREE, {})
    s.run(13)
    by_watch = {(r[1], r[3]) for r in s.reads}
    assert by_watch == {(10, _p(EDGE, sd)), (12, _p(0.9980, sd))}                  # never the knowable edge for watch 12
    assert {r[2] for r in s.reads} == {-sd}
    assert {r[4] for r in s.reads if r[1] == 10} == {10, 11, 12, 13} and {r[4] for r in s.reads if r[1] == 12} == {12, 13}


@SD
def test_a_wick_beyond_the_edge_without_a_close_moves_the_edge_and_opens_no_watch(sd):
    s = Script(sd, [(1.0010, 0.9990), (1.0010, 0.9995), (1.0010, 0.9980)], {})
    assert s.run(12) == [False, False, False]
    assert s.watches == [] and s.tracker is None and s.edge == _p(0.9980, sd)
    assert s.events("BOS_THRESHOLD_UPDATED") == [("BOS_THRESHOLD_UPDATED", 10, _p(0.9990, sd), "probe_no_break"),
                                                 ("BOS_THRESHOLD_UPDATED", 12, _p(0.9980, sd), "probe_no_break")]
    assert s.reads == []


@SD
def test_the_first_lock_released_moves_the_edge_to_the_next_lock_on_that_candle_then_the_set_fails_to_the_tracker(sd):
    """Watch 10 fails on 13: the knowable edge moves from its lock to watch 12's (`watch_lock_released`) - on 13, not
    before. Watch 12 fails on 14: the set is over and the edge moves to the tracker (`watch_set_failed`)."""
    all_fail = {p: FAIL for p in PATTERN_ORDER}
    s = Script(sd, _THREE, {(10, 13): all_fail, (10, 14): all_fail, (12, 14): all_fail})
    s.run(12)
    assert s.edge == _p(EDGE, sd)
    s.step(13)
    assert s.watches == [(12, _p(0.9980, sd))] and s.edge == _p(0.9980, sd)
    st = s.ms.state
    assert (st.reversal_watch_start_idx, st.reversal_bos_th_frozen, st.watch_set_start_idx) == (12, _p(0.9980, sd), 10)
    s.step(14)
    assert s.watches == [] and s.tracker is None and s.edge == _p(0.9970, sd) and st.reversal_watch_active is False
    assert s.events("REVERSAL_WATCH_END", "BOS_THRESHOLD_UPDATED") == [
        ("REVERSAL_WATCH_END", 13, _p(EDGE, sd), 10, "failed"),
        ("BOS_THRESHOLD_UPDATED", 13, _p(0.9980, sd), "watch_lock_released"),
        ("REVERSAL_WATCH_END", 14, _p(0.9980, sd), 12, "failed"),
        ("BOS_THRESHOLD_UPDATED", 14, _p(0.9970, sd), "watch_set_failed"),
    ]
    moves = [e for e in s.ms.events if e.type == "BOS_THRESHOLD_UPDATED"]
    assert [(e.meta["prev"], e.meta["set_start_idx"]) for e in moves] == [(_p(EDGE, sd), 10), (_p(0.9980, sd), 10)]
    assert s.applied == []


@SD
def test_a_later_watch_failing_first_moves_nothing(sd):
    s = Script(sd, _THREE, {(12, 13): {p: FAIL for p in PATTERN_ORDER}})
    s.run(13)
    assert s.watches == [(10, _p(EDGE, sd))] and s.edge == _p(EDGE, sd) and s.tracker == (_p(0.9970, sd), 12)
    assert s.events("REVERSAL_WATCH_END", "BOS_THRESHOLD_UPDATED") == [("REVERSAL_WATCH_END", 13, _p(0.9980, sd), 12, "failed")]


@SD
@pytest.mark.parametrize("why", ["its patterns have all failed on it", "the state is NONE"])
def test_a_close_beyond_the_edge_from_which_no_pattern_can_start_opens_no_watch_and_no_set(sd, why):
    """The user (2026-12-24): "If must have c0 conditions fail for all patterns, then reversal watch does not start
    (pattern check fail), and BOS would immediately update at the candidate candle's end"; (2026-12-26, the case
    `stage2-s8-review-close-break-no-pattern`): no watch, and "it should be considered that the set ... has not
    started". The edge moves to that candle's wick on the candle, with its own reason. (Until then: a watch that
    opened and failed on one candle - a START, a `failed` END and `watch_set_failed`.)"""
    table = {(10, 10): {p: FAIL for p in PATTERN_ORDER}} if why == "its patterns have all failed on it" else {}
    s = Script(sd, _THREE, table, MarketState.PULLBACK if table else MarketState.NONE)
    assert s.step(10) is False
    assert s.watches == [] and s.edge == _p(0.9985, sd) and s.tracker is None
    assert s.ms.state.watch_set_start_idx is None and s.ms.state.reversal_watch_active is False
    assert s.events("REVERSAL_WATCH_START", "REVERSAL_WATCH_END", "BOS_THRESHOLD_UPDATED") == [
        ("BOS_THRESHOLD_UPDATED", 10, _p(0.9985, sd), "close_break_no_pattern")]
    moved, = [e for e in s.ms.events if e.type == "BOS_THRESHOLD_UPDATED"]
    assert "set_start_idx" not in moved.meta and moved.meta["prev"] == _p(EDGE, sd)


@SD
@pytest.mark.parametrize("why", ["its patterns have all failed on it", "the state is NONE", "it closes at the tracker"])
def test_a_later_candle_that_cannot_start_a_pattern_opens_no_watch(sd, why):
    candles = list(_THREE)
    table, state = {}, MarketState.PULLBACK
    if why == "its patterns have all failed on it":
        table[(12, 12)] = {p: FAIL for p in PATTERN_ORDER}
    elif why == "it closes at the tracker":
        candles[2] = (0.9980, 0.9970)                    # the close EQUALS the tracker: not beyond it
    s = Script(sd, candles, table, state)
    s.run(11)
    if why == "the state is NONE":
        s.ms.state.state = MarketState.NONE
    s.step(12)
    assert [w for w in s.watches if w[0] == 12] == [] and len([e for e in s.ms.events if e.type == "REVERSAL_WATCH_START"]) == 1
    # the tracker still follows the wick, and the watch already open stays open (a state of NONE with a watch open
    # cannot happen in a run - no watch opens in NONE; it is forced here to pin the candle's own gate)
    assert s.tracker == (_p(0.9970, sd), 12) and [w[0] for w in s.watches] == [10]


@SD
def test_two_watches_succeeding_on_one_candle_the_earlier_started_reverses_with_the_first_pattern_in_order(sd):
    """The tie on a winning candle: watch 10 and watch 12 both succeed on 14 -> watch 10; of its two succeeding
    patterns the first in the tie order. The candidate is written HERE (idx = the winner's first candle, known from
    its `apply_idx`); the other watch is closed; no watch opens on the deciding candle though it closes beyond the
    tracker."""
    candles = _THREE[:4] + [(0.9960, 0.9950)]
    table = {(10, 14): {"double_maru": SUCCESS, "one_maru_opposite": SUCCESS}, (12, 14): {"continuous": SUCCESS}}
    s = Script(sd, candles, table)
    assert s.run(14) == [False, False, False, False, True]
    first = next(p for p in PATTERN_ORDER if p in ("double_maru", "one_maru_opposite"))
    assert first == "one_maru_opposite"                                  # the user's order: before `double_maru`
    assert s.applied == [(14, 10, first, "reversal")]
    assert s.events("REVERSAL_CANDIDATE", "REVERSAL_WATCH_END") == [
        ("REVERSAL_CANDIDATE", 10, _p(EDGE, sd), 10, 14, first),
        ("REVERSAL_WATCH_END", 14, _p(EDGE, sd), 10, "reversed"),
        ("REVERSAL_WATCH_END", 14, _p(0.9980, sd), 12, "closed"),
    ]
    (cand,) = [e for e in s.ms.events if e.type == "REVERSAL_CANDIDATE"]
    assert (cand.meta["bos_frozen"], cand.meta["winning_lock"], cand.meta["set_start_idx"], cand.meta["expires_idx"]) == (
        _p(EDGE, sd), _p(EDGE, sd), 10, 15)
    assert [int(e.idx) for e in s.ms.events if e.type == "REVERSAL_WATCH_START"] == [10, 12]      # none on 14
    assert s.tracker == (_p(0.9970, sd), 12)                              # the deciding candle moves no tracker


@SD
def test_a_later_watch_succeeding_first_reverses_on_the_knowable_edge_with_its_own_lock_as_the_winning_lock(sd):
    """Watch 12 succeeds on 13 while watch 10 still waits: the reversal is watch 12's; its barrier = the knowable edge
    (the earliest open lock, watch 10's), `winning_lock` = watch 12's own; watch 10 is closed."""
    s = Script(sd, _THREE, {(10, 13): {"continuous": WAIT}, (12, 13): {"one_maru_continuous": SUCCESS}})
    assert s.run(13) == [False, False, False, True]
    assert s.applied == [(13, 12, "one_maru_continuous", "reversal")]
    (cand,) = [e for e in s.ms.events if e.type == "REVERSAL_CANDIDATE"]
    assert (int(cand.idx), cand.price, cand.meta["bos_frozen"], cand.meta["winning_lock"], cand.meta["apply_idx"]) == (
        12, _p(EDGE, sd), _p(EDGE, sd), _p(0.9980, sd), 13)
    assert s.events("REVERSAL_WATCH_END") == [("REVERSAL_WATCH_END", 13, _p(EDGE, sd), 10, "closed"),
                                              ("REVERSAL_WATCH_END", 13, _p(0.9980, sd), 12, "reversed")]


@SD
def test_no_candidate_is_written_before_the_candle_that_decides_the_reversal(sd):
    """The look-ahead S8 removes: until then the candidate was written on the watch's FIRST candle."""
    s = Script(sd, _THREE, {(10, 13): {"continuous": SUCCESS}})
    for i in (10, 11, 12):
        assert s.step(i) is False and s.events("REVERSAL_CANDIDATE") == [] and s.applied == []
    assert s.step(13) is True and s.events("REVERSAL_CANDIDATE") == [("REVERSAL_CANDIDATE", 10, _p(EDGE, sd), 10, 13, "continuous")]


def test_nothing_is_read_in_the_reversal_state_or_without_an_edge():
    s = Script(1, _THREE, {})
    s.ms.state.state = MarketState.REVERSAL
    assert s.step(10) is False and s.watches == [] and s.ms.events == []
    s = Script(1, _THREE, {})
    s.ms.state.bos_threshold = None
    assert s.step(10) is False and s.watches == [] and s.ms.events == []


# --- the set's state survives a look-ahead's undo ------------------------------------------------------------------

def test_the_snapshot_keeps_the_set_and_restoring_it_puts_the_set_back():
    """A range back-fill's look-ahead is undone (LANDMINES "A Range Back-fill's Look-ahead Is Undone"): the set's
    state - the watches, the set's first candle, the tracker - is part of the snapshot, and what the look-ahead does
    to the live set (a watch opened in place, the tracker moved, the whole set cleared) does not reach it."""
    s = Script(1, _THREE, {})
    s.run(11)
    ms, st = s.ms, s.ms.state
    ms._init_output_arrays(len(ms._c))
    before = (s.watches, s.tracker, st.watch_set_start_idx, st.reversal_bos_th_frozen, s.edge, len(ms.events))
    snap = ms._snapshot_state(11, 14)
    s.step(12)                                           # opens watch 12 (appended in place), moves the tracker
    assert len(s.watches) == 2 and s.tracker == (0.9970, 12)
    ms._clear_reversal_watch()
    ms._restore_state(snap)
    assert (s.watches, s.tracker, st.watch_set_start_idx, st.reversal_bos_th_frozen, s.edge, len(ms.events)) == before
    assert ms.state is st                                # restored in place: the callers' aliases stay valid


# --- one candle, two outcomes: the step's order -------------------------------------------------------------------

def _step_with_a_pullback_winner(first, watch_start, succeeds):
    """`_step_anchor(first)` with a pullback from `first` taking effect on 13 and a watch open from `watch_start`
    that succeeds on 13 (or not); returns the order of what the step did."""
    s = Script(1, _THREE, {(watch_start, 13): {"continuous": SUCCESS}} if succeeds else {})
    ms, did = s.ms, []
    ms.state.watch_set, ms.state.watch_set_start_idx = [(watch_start, EDGE)], watch_start
    ms.state.watch_tracker, ms.state.watch_tracker_idx = 0.9985, watch_start
    ms._sync_watch_state()
    ev = SimpleNamespace(name="continuous", start_idx=first, status=PatternStatus.CONFIRMED, confirmation_idx=13, end_idx=13)
    ms._best_bopb_pattern_at_anchor = lambda **kw: (ev, 13, "pullback")
    ms._replay_step_no_patterns = lambda k, freeze_range=False: did.append(("step", k, freeze_range))
    ms._apply_pattern_at_apply_idx = lambda e, i, kind: did.append(("apply", kind, i)) and False
    with redirect_stdout(io.StringIO()):
        nxt = ms._step_anchor(first)
    return nxt, did


def test_a_pullback_and_a_reversal_from_one_first_candle_on_one_candle_are_both_written():
    """The user (2026-12-26): the pullback confirmation and the reversal watch are "2 separate and independent
    processes that are running concurrently ... there shouldn't be a reason 1 has to write over the other". The
    pullback applies, then the candle's own step reads the set - as from different first candles. (Until then the
    same first candle wrote the reversal only: the pre-S8 scan picked one winner per first candle.)"""
    assert _step_with_a_pullback_winner(11, 11, True) == (
        14, [("step", 11, True), ("step", 12, True), ("apply", "pullback", 13), ("step", 13, False)])


def test_a_pullback_from_another_first_candle_applies_then_the_candles_own_step_reads_the_set():
    """Case (c): the winner applies, then the candle is stepped - where the set is read and the reversal applies."""
    want = (14, [("step", 11, True), ("step", 12, True), ("apply", "pullback", 13), ("step", 13, False)])
    assert _step_with_a_pullback_winner(11, 10, True) == want
    assert _step_with_a_pullback_winner(11, 11, False) == want          # the same first candle, no success on 13


# --- the columns of a run ------------------------------------------------------------------------------------------

@SD
def test_the_runs_columns_show_the_held_edge_and_the_tracker_candle_by_candle(sd):
    """`_p3_rows`: candle 4 closes beyond BOS_0 (.5998) and the structure reverses on 9. While the watch is open the
    edge column holds the lock, `watch_tracker` / `watch_tracker_idx` the furthest wick so far; before the watch the
    tracker columns are empty (NaN / -1). The two `pending_reversal_*` columns are gone: they showed a reversal
    before its candle."""
    res = RV._run(RV._rows(RV._p3_rows, sd), sd)
    df = res.df
    assert "pending_reversal_apply_idx" not in df.columns and "pending_reversal_pattern_anchor_idx" not in df.columns
    lock = RV._price(0.5998, sd)
    wick = df["l" if sd == 1 else "h"]
    for i in range(0, 4):
        assert int(df["reversal_watch_active"].iloc[i]) == 0 and int(df["watch_tracker_idx"].iloc[i]) == -1
        assert np.isnan(df["watch_tracker"].iloc[i])
    furthest = None
    for i in range(4, 9):
        furthest = i if furthest is None or (wick.iloc[i] < wick.iloc[furthest] if sd == 1 else wick.iloc[i] > wick.iloc[furthest]) else furthest
        assert int(df["reversal_watch_active"].iloc[i]) == 1, i
        assert float(df["bos_threshold"].iloc[i]) == lock and float(df["reversal_bos_th_frozen"].iloc[i]) == lock, i
        assert (int(df["watch_tracker_idx"].iloc[i]), float(df["watch_tracker"].iloc[i])) == (furthest, float(wick.iloc[furthest])), i
    assert RV._reversals(res) == [(9, RV._reversals(res)[0][1], lock)]


# candles 10..: three closes in a row, each beyond the tracker -> three watches; then two candles inside it.
_STAIRS = [(0.9990, 0.9985), (0.9984, 0.9980), (0.9975, 0.9970), (0.9990, 0.9972), (0.9992, 0.9974)]


@SD
def test_with_three_watches_the_first_lock_released_moves_the_edge_to_the_second_lock_not_the_last(sd):
    """Watch 10 (lock = the edge), 11 (lock .9985), 12 (lock .9980). Watch 10 fails on 13 with the other two open:
    the knowable edge is the EARLIEST lock still open, .9985 - and on 14, when watch 11 fails, .9980."""
    s = Script(sd, _STAIRS, {(10, 13): {"continuous": FAIL}, (11, 14): {"continuous": FAIL}})
    s.run(12)
    assert s.watches == [(10, _p(EDGE, sd)), (11, _p(0.9985, sd)), (12, _p(0.9980, sd))] and s.edge == _p(EDGE, sd)
    assert s.step(13) is False
    assert s.watches == [(11, _p(0.9985, sd)), (12, _p(0.9980, sd))] and s.edge == _p(0.9985, sd)
    st = s.ms.state
    assert (st.reversal_watch_start_idx, st.reversal_bos_th_frozen) == (11, _p(0.9985, sd))
    assert s.events("BOS_THRESHOLD_UPDATED") == [("BOS_THRESHOLD_UPDATED", 13, _p(0.9985, sd), "watch_lock_released")]
    assert s.step(14) is False
    assert s.watches == [(12, _p(0.9980, sd))] and s.edge == _p(0.9980, sd)
    assert s.events("BOS_THRESHOLD_UPDATED")[-1] == ("BOS_THRESHOLD_UPDATED", 14, _p(0.9980, sd), "watch_lock_released")
    assert s.events("REVERSAL_WATCH_END") == [("REVERSAL_WATCH_END", 13, _p(EDGE, sd), 10, "failed"),
                                              ("REVERSAL_WATCH_END", 14, _p(0.9985, sd), 11, "failed")]


@SD
def test_the_reversals_own_state_change_carries_the_knowable_edge_and_the_winning_watchs_lock(sd):
    """The REAL terminal apply (not the script's stub): watch 12 succeeds on 13 while watch 10 is still open. The
    `STATE_CHANGED(to=reversal)` has `bos_frozen` = the knowable edge (watch 10's lock), `winning_lock` = watch 12's
    own, `pattern_anchor_idx` = 12; the set is gone after it."""
    s = Script(sd, _THREE, {(12, 13): {"one_maru_opposite": SUCCESS}})
    del s.ms._apply_pattern_at_apply_idx                      # the class's own apply
    s.run(12)
    assert s.step(13) is True
    (rev,) = [e for e in s.ms.events if e.type == "STATE_CHANGED" and e.meta.get("to") == "reversal"]
    assert (int(rev.idx), rev.meta["pat"], rev.meta["pattern_anchor_idx"], rev.meta["bos_frozen"], rev.meta["winning_lock"]) == (
        13, "one_maru_opposite", 12, _p(EDGE, sd), _p(0.9980, sd))
    st = s.ms.state
    assert st.state == MarketState.REVERSAL and st.watch_set == [] and st.reversal_watch_active is False
    assert st.watch_tracker is None and st.reversal_bos_th_frozen is None
    assert s.step(14) is False and [e.type for e in s.ms.events][-1] == "STATE_CHANGED"      # terminal: nothing after it


# --- the landing review (2026-12-26): the multi-watch paths on REAL candles --------------------------------------
# The tests above script the pattern reader; these run MarketStructure end to end on candle rows (found by the
# review's random search over real pattern reads), so the lock a watch is read against, the direction and the
# winner's own detection are the engine's. Expected values: the review's independent one-pass restatement of the rule.

_HEAD = [(0.603, 0.6032, 0.5998, 0.6), (0.6, 0.6022, 0.5999, 0.602), (0.602, 0.6042, 0.6019, 0.604),
         (0.604, 0.6041, 0.6013, 0.6015), (0.6015, 0.6016, 0.598, 0.5982)]       # BOS edge .5998; 4 closes below it
_LATER_WINS = _HEAD + [(0.5982, 0.5996, 0.5978, 0.599), (0.599, 0.6022, 0.5988, 0.602), (0.602, 0.6056, 0.6018, 0.6054),
                       (0.6054, 0.6066, 0.6052, 0.6064), (0.6064, 0.60979, 0.59863, 0.6004),
                       (0.6004, 0.60168, 0.59488, 0.5969), (0.597, 0.59733, 0.59074, 0.591), (0.591, 0.591, 0.59057, 0.5906)]
_RELEASED_THEN_MIDDLE_WINS = _HEAD + [(0.5982, 0.60026, 0.59806, 0.6002), (0.6001, 0.6004, 0.5999, 0.6004),
                                      (0.6004, 0.60083, 0.60039, 0.6008), (0.6008, 0.60164, 0.59618, 0.5973),
                                      (0.5972, 0.59729, 0.59516, 0.5952), (0.5951, 0.5976, 0.58684, 0.5891),
                                      (0.589, 0.58916, 0.58686, 0.587), (0.587, 0.58744, 0.58553, 0.5858)]
_TWO_SUCCEED = _HEAD + [(0.5982, 0.60033, 0.59807, 0.6002), (0.6002, 0.60063, 0.60018, 0.6006),
                        (0.6006, 0.60269, 0.59148, 0.5946), (0.5946, 0.59518, 0.58798, 0.5886),
                        (0.5887, 0.58908, 0.58517, 0.5852), (0.5851, 0.5857, 0.58243, 0.5831), (0.5832, 0.58329, 0.58119, 0.5812)]
_FAILS_ON_ITS_LAST_CANDLE = _HEAD + [(0.5982, 0.5996, 0.5978, 0.599), (0.5989, 0.59897, 0.59845, 0.59896),
                                     (0.59896, 0.60237, 0.59833, 0.59844), (0.59844, 0.59894, 0.59844, 0.59864),
                                     (0.59874, 0.59884, 0.59854, 0.59864), (0.59874, 0.59909, 0.59217, 0.59274),
                                     (0.59284, 0.59285, 0.59239, 0.59244)]


def _real(rows, sd):
    """The watch events of a whole MS run on `rows` (written for an up structure; mirrored for a down one), every
    price un-mirrored back to the up structure's: starts, ends, watch edge moves, the candidate, the reversal."""
    from engine_v2.tests.test_unified_probe import _R
    res = RV._run(RV._rows(lambda: [_R(*r) for r in rows], sd), sd)
    up = lambda x: round(float(RV._price(float(x), sd)), 5)
    out = []
    for e in res.events:
        m = e.meta
        if e.type == "REVERSAL_WATCH_START":
            out.append(("START", int(e.idx), up(m["bos_frozen"]), int(m["expires_idx"]), int(m["set_start_idx"])))
            assert int(m["pattern_anchor_idx"]) == int(e.idx) and up(e.price) == up(m["bos_frozen"])
        elif e.type == "REVERSAL_WATCH_END":
            out.append(("END", int(e.idx), int(m["pattern_anchor_idx"]), up(m["bos_frozen"]), m["outcome"], int(m["set_start_idx"])))
        elif e.type == "BOS_THRESHOLD_UPDATED" and m["reason"].startswith("watch_"):
            out.append(("EDGE", int(e.idx), up(e.price), m["reason"], up(m["prev"]), int(m["set_start_idx"])))
        elif e.type == "REVERSAL_CANDIDATE":
            out.append(("CANDIDATE", int(e.idx), int(m["apply_idx"]), m["pattern"], up(m["bos_frozen"]), up(m["winning_lock"]),
                        int(m["set_start_idx"]), int(m["expires_idx"])))
            assert int(m["pattern_anchor_idx"]) == int(e.idx) and up(e.price) == up(m["bos_frozen"])
        elif e.type == "STATE_CHANGED" and m.get("to") == "reversal":
            out.append(("REVERSAL", int(e.idx), m["pat"], int(m["pattern_anchor_idx"]), up(m["bos_frozen"]), up(m["winning_lock"])))
    assert res.events[-1].type == "STATE_CHANGED" and res.events[-1].meta["to"] == "reversal"      # terminal
    return out


@SD
def test_real_candles_a_later_watch_wins_the_barrier_is_the_first_lock_the_winning_lock_its_own(sd):
    """Watch 4 is ended by a new cycle at 8. Then 10 closes below the new edge .5978 (watch 10) and 11 below the
    tracker .59488 (watch 11, its own lock). On 12 only watch 11's `one_maru_continuous` succeeds: the reversal, on
    the knowable edge .5978 (watch 10 still open), `winning_lock` .59488; the candidate counts its expiry and its
    first candle from watch 11, the set from 10; watch 10 is closed."""
    assert _real(_LATER_WINS, sd) == [
        ("START", 4, 0.5998, 9, 4), ("END", 8, 4, 0.5998, "superseded", 4),
        ("START", 10, 0.5978, 15, 10), ("START", 11, 0.59488, 16, 10),
        ("CANDIDATE", 11, 12, "one_maru_continuous", 0.5978, 0.59488, 10, 16),
        ("END", 12, 10, 0.5978, "closed", 10), ("END", 12, 11, 0.59488, "reversed", 10),
        ("REVERSAL", 12, "one_maru_continuous", 11, 0.5978, 0.59488)]


@SD
def test_real_candles_the_first_lock_is_released_then_the_middle_of_three_watches_reverses(sd):
    """Watches 8 (.598), 9 (.59618) and 10 (.59516) in one set. Watch 8 fails on 10: the edge moves to the NEXT
    lock, watch 9's .59618 (`watch_lock_released`). On 12 watch 9's `continuous` succeeds: the reversal on .59618 -
    not the released .598. Watch 10's last pattern fails on that same candle: it fails FIRST (`failed`, not
    `closed` - the user, 2026-12-26); it was not the earliest lock, so no edge moves."""
    assert _real(_RELEASED_THEN_MIDDLE_WINS, sd) == [
        ("START", 4, 0.5998, 9, 4), ("END", 5, 4, 0.5998, "failed", 4), ("EDGE", 5, 0.598, "watch_set_failed", 0.5998, 4),
        ("START", 8, 0.598, 13, 8), ("START", 9, 0.59618, 14, 8), ("START", 10, 0.59516, 15, 8),
        ("END", 10, 8, 0.598, "failed", 8), ("EDGE", 10, 0.59618, "watch_lock_released", 0.598, 8),
        ("END", 12, 10, 0.59516, "failed", 8),
        ("CANDIDATE", 9, 12, "continuous", 0.59618, 0.59618, 8, 14),
        ("END", 12, 9, 0.59618, "reversed", 8),
        ("REVERSAL", 12, "continuous", 9, 0.59618, 0.59618)]


# --- the three corners of the S8 landing review, answered by the user 2026-12-26 (the cases `stage2-s8-review-*`),
# on the constructed candles of those cases (`tests/_s8_corner_candles.py`) -------------------------------------------

def _corner(name):
    """One MS run (as the tests and the review's search run it) on a corner case's constructed candles: the events."""
    from engine_v2.structure.structure_engine import compute_bounded_structure
    from engine_v2.tests._s8_corner_candles import CORNERS
    from engine_v2.tests.test_unified_probe import _prepare_df
    from engine_v2.zones.cross_cycle_fib import CrossFibLimit
    sd, candles = CORNERS[name]
    rows = [dict(zip("ohlc", r)) for r in candles]
    with redirect_stdout(io.StringIO()):
        return compute_bounded_structure(_prepare_df(rows), 0, sd, cross_fib_limit=CrossFibLimit(None, "none")).events


def _watch_lines(events, lo, hi):
    keys = ("pattern_anchor_idx", "outcome", "reason", "prev", "bos_frozen", "winning_lock", "set_start_idx")
    return [(e.type, int(e.idx)) + tuple((k, e.meta[k]) for k in keys if k in e.meta) for e in events
            if lo <= int(e.idx) <= hi and (e.type in ("REVERSAL_WATCH_START", "REVERSAL_WATCH_END", "REVERSAL_CANDIDATE",
                                                       "BOS_THRESHOLD_UPDATED") or
                                           (e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"))]


def test_corner_a_watch_that_fails_on_the_reversals_candle_gives_up_its_lock_first():
    """Watch 6 (lock .60207) and watch 7 (lock .60269). On 8 watch 6's only pattern fails and watch 7's
    `one_maru_opposite` succeeds. The user: "Fail first: watch A reads failed, its lock is released, the reversal's
    barrier is the earliest lock still open". (Until then: watch 6 `closed`, the barrier its .60207.)"""
    from engine_v2.zones.structure_lifecycle import compute_main_cross_fib_limit
    events = _corner("fail_on_reversal_candle")
    assert _watch_lines(events, 6, 8) == [
        ("REVERSAL_WATCH_START", 6, ("pattern_anchor_idx", 6), ("bos_frozen", 0.60207), ("set_start_idx", 6)),
        ("REVERSAL_WATCH_START", 7, ("pattern_anchor_idx", 7), ("bos_frozen", 0.60269), ("set_start_idx", 6)),
        ("REVERSAL_WATCH_END", 8, ("pattern_anchor_idx", 6), ("outcome", "failed"), ("bos_frozen", 0.60207), ("set_start_idx", 6)),
        ("BOS_THRESHOLD_UPDATED", 8, ("reason", "watch_lock_released"), ("prev", 0.60207), ("set_start_idx", 6)),
        ("REVERSAL_CANDIDATE", 7, ("pattern_anchor_idx", 7), ("bos_frozen", 0.60269), ("winning_lock", 0.60269), ("set_start_idx", 6)),
        ("REVERSAL_WATCH_END", 8, ("pattern_anchor_idx", 7), ("outcome", "reversed"), ("bos_frozen", 0.60269), ("set_start_idx", 6)),
        ("STATE_CHANGED", 8, ("pattern_anchor_idx", 7), ("reason", "reversal_pattern"), ("bos_frozen", 0.60269), ("winning_lock", 0.60269)),
    ]
    moved, = [e for e in events if e.type == "BOS_THRESHOLD_UPDATED" and int(e.idx) == 8]
    assert float(moved.price) == 0.60269
    # the structure this reversal starts takes the barrier as its cross-fib limit; the guard accepts it
    assert compute_main_cross_fib_limit(events, 1).price == 0.60269


def test_corner_the_cross_fib_guard_refuses_the_lock_of_a_watch_that_failed_on_the_reversals_candle():
    from engine_v2.zones.structure_lifecycle import compute_main_cross_fib_limit
    events = _corner("fail_on_reversal_candle")
    rev, = [e for e in events if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
    rev.meta["bos_frozen"] = 0.60207
    with pytest.raises(AssertionError, match="not the lock of the earliest watch still open"):
        compute_main_cross_fib_limit(events, 1)


def test_corner_a_close_beyond_the_edge_with_no_possible_pattern_writes_an_edge_move_only():
    """Candle 26 closes beyond the edge .6222 and every pattern fails on the candle itself (its candle and volume
    directions disagree): no watch, no set - the edge moves to its wick .6232 on 26. Candle 27 then opens a real
    watch on .6232: the FIRST candle of its set."""
    events = _corner("close_break_no_pattern")
    assert _watch_lines(events, 26, 28) == [
        ("BOS_THRESHOLD_UPDATED", 26, ("reason", "close_break_no_pattern"), ("prev", 0.6222)),
        ("REVERSAL_WATCH_START", 27, ("pattern_anchor_idx", 27), ("bos_frozen", 0.6232), ("set_start_idx", 27)),
        ("REVERSAL_WATCH_END", 28, ("pattern_anchor_idx", 27), ("outcome", "failed"), ("bos_frozen", 0.6232), ("set_start_idx", 27)),
        ("BOS_THRESHOLD_UPDATED", 28, ("reason", "watch_set_failed"), ("prev", 0.6232), ("set_start_idx", 27)),
    ]


def test_corner_a_pullback_confirmation_and_a_reversal_on_one_candle_are_both_written():
    """Different first candles (the pullback pattern from 6, the watch from 8), both complete on 10: the user,
    2026-12-26 - "Keep both, as built: the low is confirmed and the structure reverses on the same candle"."""
    events = _corner("confirm_and_reverse")
    at_10 = [(e.type, e.meta.get("via") or e.meta.get("to") or e.meta.get("outcome")) for e in events
             if int(e.idx) == 10 and e.type in ("CTS_CONFIRMED", "STATE_CHANGED", "REVERSAL_WATCH_END")]
    assert at_10 == [("CTS_CONFIRMED", "continuous"), ("STATE_CHANGED", "pullback"),
                     ("REVERSAL_WATCH_END", "reversed"), ("STATE_CHANGED", "reversal")]


@SD
def test_real_candles_two_watches_succeed_on_one_candle_and_the_earlier_started_one_reverses(sd):
    """Watches 7 (.598) and 8 (.59148) both have a pattern succeeding on 9: the earlier-started watch 7 reverses
    (`continuous`), watch 8 is closed."""
    assert _real(_TWO_SUCCEED, sd) == [
        ("START", 4, 0.5998, 9, 4), ("END", 5, 4, 0.5998, "failed", 4), ("EDGE", 5, 0.598, "watch_set_failed", 0.5998, 4),
        ("START", 7, 0.598, 12, 7), ("START", 8, 0.59148, 13, 7),
        ("CANDIDATE", 7, 9, "continuous", 0.598, 0.598, 7, 12),
        ("END", 9, 7, 0.598, "reversed", 7), ("END", 9, 8, 0.59148, "closed", 7),
        ("REVERSAL", 9, "continuous", 7, 0.598, 0.598)]


@SD
def test_real_candles_a_watch_fails_on_its_last_candle_and_the_next_close_break_starts_a_new_set(sd):
    """Watch 4 waits until its last candle, 9 = 4 + 5, and fails there: the edge moves to the set's tracker .5978
    (`watch_set_failed`). Candle 10 closes below it: a NEW set (its own `set_start_idx`), which reverses on 11."""
    assert _real(_FAILS_ON_ITS_LAST_CANDLE, sd) == [
        ("START", 4, 0.5998, 9, 4), ("END", 9, 4, 0.5998, "failed", 4), ("EDGE", 9, 0.5978, "watch_set_failed", 0.5998, 4),
        ("START", 10, 0.5978, 15, 10),
        ("CANDIDATE", 10, 11, "one_maru_continuous", 0.5978, 0.5978, 10, 15),
        ("END", 11, 10, 0.5978, "reversed", 10),
        ("REVERSAL", 11, "one_maru_continuous", 10, 0.5978, 0.5978)]
