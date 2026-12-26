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
def test_a_first_candle_whose_patterns_all_fail_on_it_is_a_set_of_one_candle(sd):
    """The user's rule: every close beyond the edge opens a watch; with nothing left to wait for on that very candle
    the edge moves at once - to that candle's wick."""
    s = Script(sd, _THREE, {(10, 10): {p: FAIL for p in PATTERN_ORDER}})
    assert s.step(10) is False
    assert s.watches == [] and s.edge == _p(0.9985, sd) and s.tracker is None
    assert s.events("REVERSAL_WATCH_START", "REVERSAL_WATCH_END", "BOS_THRESHOLD_UPDATED") == [
        ("REVERSAL_WATCH_START", 10, _p(EDGE, sd), 10),
        ("REVERSAL_WATCH_END", 10, _p(EDGE, sd), 10, "failed"),
        ("BOS_THRESHOLD_UPDATED", 10, _p(0.9985, sd), "watch_set_failed"),
    ]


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
    # the tracker still follows the wick - except in NONE, where the open watch fails at once and the set is over
    assert s.tracker == (None if why == "the state is NONE" else (_p(0.9970, sd), 12))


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


def test_a_pullback_and_a_reversal_from_one_first_candle_on_one_candle_the_pullback_is_not_applied():
    """Case (b): the apply candle's own step decides - the watch set reverses there."""
    assert _step_with_a_pullback_winner(11, 11, True) == (14, [("step", 11, True), ("step", 12, True), ("step", 13, False)])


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
