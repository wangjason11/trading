"""PLAN_Y stage 2, landing S4 — the patterns in real time: the first success wins.

The user's rule (PLAN_Y §10.6c / §10.6d): at every close each pattern still possible is read with the candles known
then; "The first pattern to succeed in realtime will always be the winning pattern"; two on the same candle: the
earliest first candle, then `continuous`, `one_maru_opposite`, `one_maru_continuous`, `double_maru`.

Pinned here, on HAND-BUILT candles (the reader takes only `structure_patterns._ROW_FIELDS`) and on seeded random
frames:

- `BreakoutPatterns.status_at`: the table of §10.6d candle by candle (pending / wait / success / fail), for a
  two-candle pattern and for `continuous`; a status at k reads no candle after k; a decided status never changes;
- `detect_best_for_anchor` = the first candle on which a pattern has succeeded, ties by `PATTERN_ORDER` — the case S4
  changes (a two-candle pattern on the second candle wins over a `continuous` on the third) and the user's two
  overlap examples; its answer on a frame cut at t = its answer when that wins by t, else none;
- the ONE confirming-candle test and the ONE reach (`WATCH_REACH` = MarketStructure's horizon);
- the cross-limit watch: the whole frame read as of t = the frame cut at t.

The first-breakout routine's order: `test_true_first_breakout.py`. A market-structure run on the case S4 changes:
`test_ms_bounded_equals_truncated.py::test_l3_the_first_success_wins_at_every_bound`.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.patterns import structure_patterns as sp
from engine_v2.patterns.cross_limit_watch import find_cross_limit_break
from engine_v2.patterns.structure_patterns import (
    FAIL,
    PATTERN_CANDLES,
    PATTERN_ORDER,
    PENDING,
    SUCCESS,
    WAIT,
    WATCH_REACH,
    BreakoutPatterns,
)
from engine_v2.structure.market_structure import MarketStructure

_FLAGS = ("is_big_normal_as0", "is_big_normal_as1", "is_big_normal_as2", "is_big_maru_as0", "is_big_maru_as1")
ALL_BIG = {f: 1 for f in _FLAGS}


def _k(o, h, l, c, candle_type, **flags):
    """One hand-built candle. Its `vol_dir` (the close against the previous close) is left open (None) unless the
    case states it: `_frame` derives it from the closes of the rows it is given, as the feature step does - so a
    frame of these candles is a sequence real candles can make (the S4-S7 landing review: with `vol_dir` stated as
    the candle's own direction, eleven tests held a confirming candle that closed UNDER the candle before it)."""
    row = dict(o=o, h=h, l=l, c=c, candle_type=candle_type, direction=int(np.sign(c - o)), candle_len=h - l,
               body_len=abs(c - o), mid_price=(h + l) / 2.0)
    row["vol_dir"] = None
    row.update({f: 0 for f in _FLAGS})
    row.update(flags)
    return row


def _frame(*rows):
    """The rows as a frame; an open `vol_dir` = sign(close - the previous row's close), 0 on the first row
    (`candles_v2.compute_volume_features`)."""
    rows = [dict(r) for r in rows]
    for j, r in enumerate(rows):
        if r.get("vol_dir") is None:
            r["vol_dir"] = 0 if j == 0 else int(np.sign(round(r["c"] - rows[j - 1]["c"], 9)))
    df = pd.DataFrame(rows)
    df["vol_dir"] = df["vol_dir"].astype(int)
    return df


def _statuses(df, pattern, i, d=1, T=None):
    bp = BreakoutPatterns(df)
    return [bp.status_at(pattern, i, d, T, k) for k in range(i, min(i + WATCH_REACH, len(df) - 1) + 1)]


# a pinbar that does nothing: against the direction, far from any threshold
_REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")
_UP_PIN = _k(1.200, 1.206, 1.199, 1.201, "pinbar")           # up and beyond every threshold here: only its TYPE keeps it from confirming


# ---- the constants -------------------------------------------------------------------------------------------------

def test_the_order_and_the_reach_are_the_users():
    assert PATTERN_ORDER == ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")
    assert PATTERN_CANDLES == {"continuous": 3, "one_maru_opposite": 2, "one_maru_continuous": 2, "double_maru": 2}
    assert WATCH_REACH == 5
    # one horizon, not two: MarketStructure decides a pattern within the same number of candles
    assert inspect.signature(MarketStructure.__init__).parameters["range_max_k"].default == WATCH_REACH


# ---- the status table, a two-candle pattern (one_maru_continuous) ---------------------------------------------------

_C0_BIG = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)     # mid 1.124
_C0_SMALL = _k(1.100, 1.150, 1.098, 1.148, "maru")
_C1_ABOVE_MID = _k(1.148, 1.156, 1.140, 1.152, "pinbar")                                     # low 1.140 > mid 1.124
_CONFIRMS = _k(1.202, 1.215, 1.200, 1.210, "normal")       # closes >= 1.156 - and above `_UP_PIN`'s close (up by both directions)


def test_a_two_candle_pattern_is_pending_then_succeeds_on_its_second_candle():
    df = _frame(_REST, _C0_BIG, _C1_ABOVE_MID, _REST, _REST, _REST, _REST)
    assert _statuses(df, "one_maru_continuous", 1) == [PENDING, SUCCESS, SUCCESS, SUCCESS, SUCCESS, SUCCESS]


def test_a_two_candle_pattern_waits_and_succeeds_on_its_confirming_candle():
    df = _frame(_REST, _C0_SMALL, _C1_ABOVE_MID, _UP_PIN, _CONFIRMS, _REST, _REST)
    assert _statuses(df, "one_maru_continuous", 1) == [PENDING, WAIT, WAIT, SUCCESS, SUCCESS, SUCCESS]
    ev = BreakoutPatterns(df).detect_best_for_anchor(1, 1)
    assert (ev.name, ev.status, ev.end_idx, ev.confirmation_idx) == ("one_maru_continuous", PatternStatus.CONFIRMED, 2, 4)


def test_a_two_candle_pattern_that_is_never_confirmed_fails_on_the_last_candle_of_its_watch():
    df = _frame(_REST, _C0_SMALL, _C1_ABOVE_MID, _UP_PIN, _UP_PIN, _UP_PIN, _UP_PIN, _CONFIRMS)
    assert _statuses(df, "one_maru_continuous", 1) == [PENDING, WAIT, WAIT, WAIT, WAIT, FAIL]
    assert BreakoutPatterns(df).detect_best_for_anchor(1, 1) is None      # candle 7 confirms, but past first + 5


@pytest.mark.parametrize("pattern", ["one_maru_opposite", "one_maru_continuous", "double_maru"])
@pytest.mark.parametrize("first, T", [
    (_k(1.100, 1.150, 1.098, 1.148, "normal", **ALL_BIG), None),        # not a maru
    (_k(1.148, 1.150, 1.098, 1.100, "maru", **ALL_BIG), None),          # against the direction
    (_k(1.100, 1.150, 1.098, 1.148, "maru", **ALL_BIG), 1.148),         # its close does not break the edge
])
def test_a_two_candle_pattern_fails_on_its_first_candle(pattern, first, T):
    df = _frame(_REST, first, _C1_ABOVE_MID, _CONFIRMS, _REST)
    assert _statuses(df, pattern, 1, T=T) == [FAIL] * 4
    assert getattr(BreakoutPatterns(df), pattern)(1, 1, T) is None


def test_a_two_candle_pattern_is_pending_on_a_first_candle_that_breaks_the_edge():
    df = _frame(_REST, _C0_BIG, _C1_ABOVE_MID, _REST)
    for pattern in ("one_maru_opposite", "one_maru_continuous", "double_maru"):
        assert BreakoutPatterns(df).status_at(pattern, 1, 1, 1.147, 1) == PENDING
    # one_maru_opposite's second candle must be against the direction: decided on that candle, not before
    assert _statuses(df, "one_maru_opposite", 1) == [PENDING, FAIL, FAIL]


# ---- the status table, `continuous` ---------------------------------------------------------------------------------

_N0 = _k(1.100, 1.112, 1.099, 1.110, "normal", is_big_normal_as0=1)
_P1 = _k(1.110, 1.116, 1.108, 1.112, "pinbar")
_M2 = _k(1.112, 1.140, 1.111, 1.138, "maru", is_big_normal_as2=1)        # closes above both highs
_M2_SMALL = _k(1.112, 1.140, 1.111, 1.138, "maru")                        # the third condition fails: 2 of 3
_CONT_CONFIRMS = _k(1.202, 1.215, 1.200, 1.211, "normal")                 # closes >= the three candles' high 1.140, above `_UP_PIN`'s close


def test_continuous_is_pending_for_two_candles_then_succeeds_on_its_third():
    df = _frame(_REST, _N0, _P1, _M2, _REST, _REST, _REST)
    assert _statuses(df, "continuous", 1) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS, SUCCESS]


def test_continuous_waits_and_succeeds_on_its_confirming_candle():
    df = _frame(_REST, _N0, _P1, _M2_SMALL, _UP_PIN, _CONT_CONFIRMS, _REST)
    assert _statuses(df, "continuous", 1) == [PENDING, PENDING, WAIT, WAIT, SUCCESS, SUCCESS]


def test_continuous_that_is_never_confirmed_fails_on_the_last_candle_of_its_watch():
    df = _frame(_REST, _N0, _P1, _M2_SMALL, _UP_PIN, _UP_PIN, _UP_PIN, _CONT_CONFIRMS)
    assert _statuses(df, "continuous", 1) == [PENDING, PENDING, WAIT, WAIT, WAIT, FAIL]
    assert BreakoutPatterns(df).continuous(1, 1).status == PatternStatus.FAIL_NEEDS_CONFIRM


def test_continuous_fails_on_its_second_candle_when_that_candle_breaks_a_must_have():
    """The user (§10.6d): "it can fail by the second candle … when we are on c1, we should recheck c0 along with c1"."""
    against = _k(1.112, 1.113, 1.104, 1.105, "pinbar")
    assert _statuses(_frame(_REST, _N0, against, _M2, _REST), "continuous", 1) == [PENDING, FAIL, FAIL, FAIL]
    # a candle type that is none of the three: no shape takes it
    unknown_second = _k(1.110, 1.118, 1.109, 1.117, "doji")
    assert _statuses(_frame(_REST, _N0, unknown_second, _M2, _REST), "continuous", 1) == [PENDING, FAIL, FAIL, FAIL]
    # a normal first candle and a maru second is shape 3 since S6 (until then no shape took it: it failed here)
    maru_second = _k(1.110, 1.118, 1.109, 1.117, "maru")
    assert _statuses(_frame(_REST, _N0, maru_second, _M2, _REST), "continuous", 1)[:2] == [PENDING, PENDING]
    # a pinbar first candle leaves shape 2 open whatever the second candle is
    pin_first = _k(1.100, 1.112, 1.099, 1.110, "pinbar", is_big_normal_as0=1)
    assert _statuses(_frame(_REST, pin_first, maru_second, _M2, _REST), "continuous", 1)[:2] == [PENDING, PENDING]


def test_continuous_fails_on_its_first_candle():
    down = _k(1.110, 1.112, 1.099, 1.100, "normal", is_big_normal_as0=1)
    assert _statuses(_frame(_REST, down, _P1, _M2, _REST), "continuous", 1) == [FAIL] * 4
    assert _statuses(_frame(_REST, _N0, _P1, _M2, _REST), "continuous", 1, T=1.110) == [FAIL] * 4     # close AT the edge


def test_a_status_is_asked_about_a_visible_candle_at_or_after_the_first():
    df = _frame(_REST, _N0, _P1, _M2, _REST)
    bp = BreakoutPatterns(df, end_idx=3)
    assert bp.status_at("continuous", 1, 1, None, 3) == SUCCESS
    for k in (0, 4):
        with pytest.raises(ValueError, match="visible candle at or after the first candle"):
            bp.status_at("continuous", 1, 1, None, k)


# ---- the first success wins ----------------------------------------------------------------------------------------

def _won(df, i, d=1, T=None, **kw):
    ev = BreakoutPatterns(df, **kw).detect_best_for_anchor(i, d, T)
    if ev is None:
        return None
    apply_idx = ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx
    return ev.name, ev.status, int(apply_idx)


def test_a_two_candle_pattern_on_the_second_candle_wins_over_a_continuous_on_the_third():
    """THE change of S4: until it, `continuous` succeeding on the third candle was returned — the answer at the
    second candle changed one candle later."""
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
    c2 = _k(1.152, 1.190, 1.151, 1.188, "maru", is_big_normal_as2=1)
    df = _frame(_REST, c0, _C1_ABOVE_MID, c2, _REST, _REST)
    bp = BreakoutPatterns(df)
    assert bp.continuous(1, 1).status == PatternStatus.SUCCESS and bp.continuous(1, 1).end_idx == 3
    assert bp.one_maru_continuous(1, 1).status == PatternStatus.SUCCESS and bp.one_maru_continuous(1, 1).end_idx == 2
    assert _won(df, 1) == ("one_maru_continuous", PatternStatus.SUCCESS, 2)
    for end in (2, 3, 4):                                         # the same answer however much is visible
        assert _won(df, 1, end_idx=end) == ("one_maru_continuous", PatternStatus.SUCCESS, 2)
    assert _won(df, 1, end_idx=1) is None


def test_two_successes_on_one_candle_follow_the_order():
    """`one_maru_continuous` and `double_maru` both succeed on the second candle (the user's overlap 1)."""
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
    c1 = _k(1.148, 1.190, 1.140, 1.188, "maru")
    df = _frame(_REST, c0, c1, _REST, _REST)
    bp = BreakoutPatterns(df)
    assert bp.double_maru(1, 1).status == bp.one_maru_continuous(1, 1).status == PatternStatus.SUCCESS
    assert _won(df, 1) == ("one_maru_continuous", PatternStatus.SUCCESS, 2)


def test_the_users_first_overlap_example_continuous_before_a_confirmed_two_candle_pattern():
    """§10.6d "Ex 1": `continuous` succeeds on the candle that confirms `one_maru_continuous` -> `continuous`."""
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_normal_as0=1)                 # not a big maru: omc waits
    c2 = _k(1.152, 1.190, 1.151, 1.188, "maru", is_big_normal_as2=1)                 # closes above both highs
    df = _frame(_REST, c0, _C1_ABOVE_MID, c2, _REST, _REST)
    bp = BreakoutPatterns(df)
    omc = bp.one_maru_continuous(1, 1)
    assert (omc.status, omc.confirmation_idx) == (PatternStatus.CONFIRMED, 3)
    assert _won(df, 1) == ("continuous", PatternStatus.SUCCESS, 3)


def test_the_users_second_overlap_example_two_confirmations_on_one_candle():
    """§10.6d "Ex 2": `continuous` confirmed at +2 and a two-candle pattern confirmed at +3 fall on one candle -> the
    order by the base pattern: `continuous` first. (With today's shapes `double_maru` cannot wait beside a waiting
    `continuous` on these candles: its second candle is a maru or a normal one, the shape that takes a maru first
    candle wants a pinbar — the three-way tie of the user's example needs S6's maru.)"""
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_normal_as0=1)                 # not a big maru: omc waits
    c2 = _k(1.152, 1.156, 1.150, 1.155, "maru")                                      # under c1's high: confirms nothing
    conf = _k(1.202, 1.215, 1.200, 1.210, "normal")                                  # >= 1.156, both thresholds
    df = _frame(_REST, c0, _C1_ABOVE_MID, c2, _UP_PIN, conf, _REST)
    bp = BreakoutPatterns(df)
    each = {p: getattr(bp, p)(1, 1) for p in ("continuous", "one_maru_continuous")}
    assert {p: (e.status, e.confirmation_idx) for p, e in each.items()} == {
        p: (PatternStatus.CONFIRMED, 5) for p in each}
    assert _won(df, 1) == ("continuous", PatternStatus.CONFIRMED, 5)
    assert [bp.status_at(p, 1, 1, None, 4) for p in each] == [WAIT] * 2
    assert bp.one_maru_opposite(1, 1) is None and bp.double_maru(1, 1) is None


def test_two_confirmations_on_one_candle_follow_the_order():
    """`one_maru_continuous` and `double_maru` both wait and are confirmed by the same candle."""
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_normal_as0=1)                 # big, not a big maru
    c1 = _k(1.148, 1.156, 1.140, 1.152, "maru")                                      # short; low above c0's mid
    df = _frame(_REST, c0, c1, _UP_PIN, _CONFIRMS, _REST)
    bp = BreakoutPatterns(df)
    each = {p: getattr(bp, p)(1, 1) for p in ("one_maru_continuous", "double_maru")}
    assert {p: (e.status, e.confirmation_idx) for p, e in each.items()} == {
        p: (PatternStatus.CONFIRMED, 4) for p in each}
    assert _won(df, 1) == ("one_maru_continuous", PatternStatus.CONFIRMED, 4)


def test_an_earlier_confirmation_wins_over_a_better_ranked_later_one():
    """The order only breaks a tie: `double_maru` confirmed on the third candle wins over `continuous` confirmed on
    the fifth."""
    c0 = _k(1.100, 1.130, 1.098, 1.128, "maru")
    c1 = _k(1.128, 1.170, 1.105, 1.166, "normal", is_big_maru_as1=1, is_big_normal_as1=1)   # low under c0's mid: no omc
    c2 = _k(1.166, 1.200, 1.165, 1.198, "maru", is_big_normal_as2=1)                 # confirms double_maru (>= 1.170)
    conf = _k(1.198, 1.215, 1.196, 1.205, "normal")                                  # >= the three candles' high 1.200
    df = _frame(_REST, c0, c1, c2, _UP_PIN, conf, _REST)
    bp = BreakoutPatterns(df)
    assert bp.one_maru_continuous(1, 1) is None
    assert (bp.continuous(1, 1).status, bp.continuous(1, 1).confirmation_idx) == (PatternStatus.CONFIRMED, 5)
    assert _won(df, 1) == ("double_maru", PatternStatus.CONFIRMED, 3)


# ---- one confirming-candle test, one reach --------------------------------------------------------------------------

def test_the_confirming_candle_is_the_first_normal_or_maru_candle_in_the_direction_that_reaches_the_threshold():
    up = lambda c, t="normal": _k(c - 0.004, c + 0.001, c - 0.005, c, t)            # noqa: E731
    down = _k(1.300, 1.301, 1.200, 1.205, "maru")
    df = _frame(_REST, up(1.10), up(1.25, "pinbar"), down, up(1.19), up(1.20), up(1.26, "maru"), up(1.30))
    bp = BreakoutPatterns(df)
    assert bp._confirming_idx(1, 1, 1.20, 7) == 5                 # a close AT the threshold counts; 2 = a pinbar,
    assert bp._confirming_idx(1, 1, 1.2001, 7) == 6               # 3 against the direction, 4 short of it
    assert bp._confirming_idx(1, 1, 1.20, 4) is None              # nothing by `last`
    assert bp._confirming_idx(5, 1, 1.20, 7) == 6                 # candles AFTER the pattern's last only
    assert BreakoutPatterns(df, end_idx=4)._confirming_idx(1, 1, 1.20, 7) is None    # nor past the visible end
    mirror = df.copy()
    for col in ("o", "h", "l", "c"):
        mirror[col] = 2.5 - df[{"h": "l", "l": "h"}.get(col, col)]
    mirror["direction"], mirror["vol_dir"] = -df["direction"], -df["vol_dir"]
    assert BreakoutPatterns(mirror)._confirming_idx(1, -1, 2.5 - 1.20, 7) == 5


@pytest.mark.parametrize("pattern, frame, last_candle", [
    ("one_maru_continuous", (_REST, _C0_SMALL, _C1_ABOVE_MID), 2),
    ("continuous", (_REST, _N0, _P1, _M2_SMALL), 3),
])
def test_every_pattern_is_confirmed_by_its_first_candle_plus_the_reach_at_the_latest(pattern, frame, last_candle):
    conf = _CONFIRMS if pattern == "one_maru_continuous" else _CONT_CONFIRMS
    for at in range(last_candle + 1, 9):
        rows = list(frame) + [_UP_PIN] * (at - last_candle - 1) + [conf, _REST]
        bp = BreakoutPatterns(_frame(*rows))
        ev = getattr(bp, pattern)(1, 1)
        if at <= 1 + WATCH_REACH:
            assert (ev.status, ev.confirmation_idx) == (PatternStatus.CONFIRMED, at), at
            assert bp.status_at(pattern, 1, 1, None, at) == SUCCESS, at
        else:
            assert (ev.status, ev.confirmation_idx) == (PatternStatus.FAIL_NEEDS_CONFIRM, None), at
            # asked ON the late confirming candle, and on the one after it: the watch closed at first + 5
            assert bp.status_at(pattern, 1, 1, None, at) == FAIL, at
            assert bp.status_at(pattern, 1, 1, None, at + 1) == FAIL, at


def test_the_success_candle_is_none_when_it_lies_after_the_last_candle_read():
    # a pattern that succeeds on its own last candle (2) has not succeeded for a reader that stops at candle 1
    bp = BreakoutPatterns(_frame(_REST, _C0_BIG, _C1_ABOVE_MID, _REST))
    ev = bp.one_maru_continuous(1, 1, do_confirm=False)
    assert ev.status == PatternStatus.SUCCESS and ev.end_idx == 2
    assert bp._success_idx(ev, 1) is None
    assert bp._success_idx(ev, 2) == 2
    assert bp._success_idx(None, 5) is None


# ---- seeded random frames: the properties ---------------------------------------------------------------------------

def _random_frame(seed, n=70):
    rng = np.random.default_rng(seed)
    rows, price, trend = [], 1.0, 1
    while len(rows) < n:
        if rng.random() < 0.18:
            trend = -trend
        d = trend if rng.random() < 0.8 else -trend
        body = float(rng.choice([0.0002, 0.001, 0.003]))
        o, c = price, price + d * body
        h, l = max(o, c) + float(rng.choice([0.0, 0.0002, 0.0015])), min(o, c) - float(rng.choice([0.0, 0.0002, 0.0015]))
        flags = {f: int(rng.random() < 0.6) for f in _FLAGS}
        rows.append(_k(o, h, l, c, str(rng.choice(["normal", "maru", "maru", "pinbar"])), **flags))
        price = c + float(rng.choice([0.0, 0.0001, -0.0001]))
        if rng.random() < 0.04 and len(rows) + 3 <= n:      # a maru, a small pinbar above its mid, a maru beyond both
            for body, kind in ((0.003, "maru"), (0.0002, "pinbar"), (0.003, "maru")):
                o, c = price, price + trend * body
                rows.append(_k(o, max(o, c) + 0.0001, min(o, c) - 0.0001, c, kind, **ALL_BIG))
                price = c
    return _frame(*rows)


_SEEDS = range(40)


def _thresholds(df, i, d):
    c = float(df.at[i, "c"])
    return (None, c - d * 0.0005, c + d * 0.0005)


def test_a_status_reads_no_candle_after_the_one_it_is_asked_at_and_a_decided_status_stays():
    seen = {s: 0 for s in (PENDING, WAIT, SUCCESS, FAIL)}
    for seed in _SEEDS:
        df = _random_frame(seed)
        full = BreakoutPatterns(df)
        cut = [BreakoutPatterns(df.iloc[: k + 1]) for k in range(len(df))]
        bounded = [BreakoutPatterns(df, end_idx=k) for k in range(len(df))]
        for i in range(len(df) - 1):
            for d in (1, -1):
                T = _thresholds(df, i, d)[seed % 3]
                for pattern in PATTERN_ORDER:
                    last = min(i + WATCH_REACH, len(df) - 1)
                    row = [full.status_at(pattern, i, d, T, k) for k in range(i, last + 1)]
                    for k, st in zip(range(i, last + 1), row):
                        seen[st] += 1
                        assert cut[k].status_at(pattern, i, d, T, k) == st
                        assert bounded[k].status_at(pattern, i, d, T, k) == st
                        assert (st == PENDING) <= (k < i + PATTERN_CANDLES[pattern] - 1)
                        assert (st == WAIT) <= (i + PATTERN_CANDLES[pattern] - 1 <= k < i + WATCH_REACH)
                    for a, b in zip(row, row[1:]):
                        assert not (a in (FAIL, SUCCESS) and b != a), (seed, i, d, pattern, row)
    assert all(v > 500 for v in seen.values()), seen


def test_the_winner_is_the_first_pattern_to_succeed_candle_by_candle():
    """`detect_best_for_anchor` against the definition spelled out with `status_at`, on every anchor; counts keep the
    comparison from being empty — including the case S4 changes."""
    wins = {p: 0 for p in PATTERN_ORDER}
    s4_case = confirmed = 0
    for seed in _SEEDS:
        df = _random_frame(seed)
        bp = BreakoutPatterns(df)
        bounded = [BreakoutPatterns(df, end_idx=k) for k in range(len(df))]
        for i in range(len(df) - 1):
            for d in (1, -1):
                for T in _thresholds(df, i, d):
                    expect = None
                    for k in range(i, min(i + WATCH_REACH, len(df) - 1) + 1):
                        won = [p for p in PATTERN_ORDER if bp.status_at(p, i, d, T, k) == SUCCESS]
                        if won:
                            expect = (won[0], k)
                            break
                    ev = bp.detect_best_for_anchor(i, d, T)
                    if expect is None:
                        assert ev is None
                        continue
                    name, k = expect
                    assert ev.name == name and ev.start_idx == i and ev.direction == d
                    if k == ev.end_idx:
                        assert (ev.status, ev.confirmation_idx) == (PatternStatus.SUCCESS, None)
                    else:
                        assert (ev.status, ev.confirmation_idx) == (PatternStatus.CONFIRMED, k)
                        confirmed += 1
                    wins[name] += 1
                    cont = bp.continuous(i, d, T, do_confirm=False)
                    if name != "continuous" and cont is not None and cont.status == PatternStatus.SUCCESS:
                        assert k == i + 1
                        s4_case += 1
                    # the answer on a frame cut at t: this one once it has won, nothing before
                    for t in (k - 1, k, len(df) - 1):
                        cut = bounded[t].detect_best_for_anchor(i, d, T)
                        assert (cut is None) if t < k else (cut == ev)
    assert all(v >= 20 for v in wins.values()), wins
    assert s4_case >= 10 and confirmed >= 50, (s4_case, confirmed)


def test_a_pattern_function_with_its_confirmation_agrees_with_its_status():
    for seed in _SEEDS:
        df = _random_frame(seed)
        bp = BreakoutPatterns(df)
        for i in range(len(df) - WATCH_REACH - 1):
            for d in (1, -1):
                for pattern in PATTERN_ORDER:
                    ev = getattr(bp, pattern)(i, d, None, do_confirm=True)
                    st = bp.status_at(pattern, i, d, None, i + WATCH_REACH)
                    ok = ev is not None and ev.status in (PatternStatus.SUCCESS, PatternStatus.CONFIRMED)
                    assert (st == SUCCESS) == ok
                    assert st in (SUCCESS, FAIL)


def test_the_cross_limit_watch_on_the_whole_frame_as_of_a_candle_is_the_watch_on_the_frame_cut_there():
    """PLAN_K's K-Q6 chose between the two readings because they could differ (a `continuous` on the whole frame
    against a two-candle pattern on the cut one). With the first success winning they are one answer."""
    found = 0
    for seed in _SEEDS:
        df = _random_frame(seed)
        for sd in (1, -1):
            thr = float(df["c"].iloc[10]) + sd * 0.002
            final = find_cross_limit_break(df, thr, sd, 5)
            for t in range(5, len(df)):
                as_of = find_cross_limit_break(df, thr, sd, 5, known_at=t)
                assert as_of == find_cross_limit_break(df, thr, sd, 5, end_idx=t)
                assert as_of == find_cross_limit_break(df.iloc[: t + 1], thr, sd, 5)
                assert as_of in (None, final)
                found += as_of is not None
    assert found > 500


def test_the_module_keeps_one_confirmation_helper():
    assert not hasattr(BreakoutPatterns, "_price_confirmation")
    assert not hasattr(BreakoutPatterns, "_price_confirmation_1step")
    assert not hasattr(BreakoutPatterns, "detect_first_success")
    assert sp.SUCCESS == "success" and sp.PENDING == "pending" and sp.WAIT == "wait" and sp.FAIL == "fail"
