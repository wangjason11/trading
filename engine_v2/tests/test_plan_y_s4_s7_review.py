"""PLAN_Y stage 2 — the landing review of S4-S7 (2026-12-26): the pins it asked for.

Three read-only reviewers (`plans/plan_y_inputs/s4_s7_landing_review/`) found no rule broken and no look-ahead in
S4-S7; they found behaviour NO test held. Each test here names the reviewer's mutant it kills
(`plans/plan_y_inputs/mutants_s4_s7_review.py`):

- the cross-limit watch's tie: two first candles that take effect on ONE candle -> the EARLIER first candle (the pin
  S4's rewrite of the PLAN_K tests had removed), by hand and against a brute-force reading on random frames;
- a waiting `continuous` is confirmed against the extreme of ALL THREE of its candles, the second included;
- `continuous` shape 2: "within 1.5 pips" holds at 1.4 pips and not at 1.6 on every price, going down as going up
  (exactly 1.5 pips is decided by float noise today - its own landing, see the test);
- a first candle closing AT the edge does not break it, and a tie with the earlier extreme is not a first breakout
  - going DOWN (both were pinned going up only);
- eleven rules of the three two-candle patterns that could change with no test failing (older than S4; S4 says "the
  four pattern functions keep their rules");
- the volume direction is written from the closes whether or not the frame has a `volume` column, and the reader
  refuses a frame with one of the two direction columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.features.candles_v2 import compute_volume_features
from engine_v2.patterns.cross_limit_watch import find_cross_limit_break
from engine_v2.patterns.structure_patterns import BreakoutPatterns
from engine_v2.structure.true_first_breakout import find_true_first_breakout
from engine_v2.tests.test_plan_y_s4_first_success import _SEEDS, _frame, _k, _random_frame
from engine_v2.tests.test_plan_y_s5_own_shape import _mirror
from engine_v2.tests.test_true_first_breakout import FakeBP, _df_from_highs_lows, _pat

OK, WAITS = PatternStatus.SUCCESS, PatternStatus.FAIL_NEEDS_CONFIRM
REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")


def _rows(d, *rows):
    return _frame(*rows) if d == 1 else _frame(*map(_mirror, rows))


def _status(ev):
    return None if ev is None else ev.status


# ---- the cross-limit watch: a tie on the effect candle goes to the EARLIER first candle (B104) ------------------------

def _apply(ev):
    return int(ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx)


@pytest.mark.parametrize("d", [1, -1])
def test_two_first_candles_that_take_effect_on_one_candle_the_watch_returns_the_earlier(d):
    """Candle 1's two-candle pattern waits and is CONFIRMED by candle 3; candle 2's `double_maru` SUCCEEDS on candle
    3. One effect candle, two first candles: the earlier one (cross_limit_watch: "ties -> the earlier anchor")."""
    a = _k(1.100, 1.150, 1.098, 1.148, "maru")                                  # not big: its patterns wait
    b = _k(1.148, 1.190, 1.146, 1.188, "maru", is_big_normal_as0=1)             # low above a's mid; big as a FIRST candle
    c = _k(1.188, 1.232, 1.186, 1.230, "maru")                                  # closes beyond both highs
    df = _rows(d, REST, a, b, c, REST, REST)
    edge = 1.095 if d == 1 else 2.0 - 1.095
    bp = BreakoutPatterns(df)
    first, second = bp.detect_best_for_anchor(1, d, edge), bp.detect_best_for_anchor(2, d, edge)
    assert (first.status, _apply(first)) == (PatternStatus.CONFIRMED, 3)
    assert (second.name, second.status, _apply(second)) == ("double_maru", OK, 3)
    assert find_cross_limit_break(df, edge, d, 0) == (1, 3)
    assert find_cross_limit_break(df, edge, d, 0, known_at=3) == (1, 3)
    assert find_cross_limit_break(df, edge, d, 0, known_at=2) is None
    assert find_cross_limit_break(df, edge, d, 2) == (2, 3)                      # asked from candle 2 on: its own


def test_the_cross_limit_watch_is_the_earliest_effect_then_the_earliest_first_candle_on_random_frames():
    """Against a reading that asks EVERY first candle (no early stop) and takes the smallest (effect candle, first
    candle) - an oracle that shares only the pattern reader with the watch."""
    asked = ties = 0
    for seed in _SEEDS:
        df = _random_frame(seed)
        closes = df["c"].to_numpy()
        bp = BreakoutPatterns(df)
        for d in (1, -1):
            for start in range(0, len(df) - 2, 7):
                edge = float(closes[start]) - d * 0.0005
                found = []
                for i in range(start, len(df)):
                    if not (closes[i] > edge if d == 1 else closes[i] < edge):
                        continue
                    ev = bp.detect_best_for_anchor(i, d, edge)
                    if ev is not None:
                        found.append((_apply(ev), i))
                want = None if not found else (min(found)[1], min(found)[0])
                assert find_cross_limit_break(df, edge, d, start) == want, (seed, d, start)
                asked += 1
                ties += bool(found) and sum(f[0] == min(found)[0] for f in found) > 1
    assert asked > 700 and ties > 20, (asked, ties)


# ---- `continuous`: the confirmation threshold is the extreme of all three candles (B29) -------------------------------

@pytest.mark.parametrize("d", [1, -1])
def test_a_waiting_continuous_is_confirmed_against_its_second_candles_wick_too(d):
    """normal (high 1.112) / pinbar (high 1.118, the highest) / maru closing 1.116: it waits. A candle closing 1.117
    - over the first and third candles' highs, under the second's - confirms nothing; one closing AT 1.118 does."""
    n0 = _k(1.100, 1.112, 1.099, 1.110, "normal", is_big_normal_as0=1)
    p1 = _k(1.110, 1.118, 1.108, 1.115, "pinbar")
    m2 = _k(1.112, 1.1165, 1.111, 1.116, "maru", is_big_normal_as2=1)
    short = _k(1.116, 1.1175, 1.1155, 1.117, "normal")
    at = _k(1.117, 1.1185, 1.1165, 1.118, "normal")
    waits = BreakoutPatterns(_rows(d, REST, n0, p1, m2, REST)).continuous(1, d, do_confirm=False)
    assert waits.status == WAITS
    assert waits.confirmation_threshold == pytest.approx(1.118 if d == 1 else 2.0 - 1.118)
    assert BreakoutPatterns(_rows(d, REST, n0, p1, m2, short, REST)).detect_best_for_anchor(1, d) is None
    ev = BreakoutPatterns(_rows(d, REST, n0, p1, m2, short, at, REST)).detect_best_for_anchor(1, d)
    assert (ev.name, ev.status, ev.confirmation_idx) == ("continuous", PatternStatus.CONFIRMED, 5)


# ---- `continuous` shape 2: within 1.5 pips, 1.5 included, on every price (B33, B34, the float boundary) ---------------

def _shape2_second_condition(extreme, ticks, d):
    """Shape 2 with the first candle's extreme (its high going up, its low going down) at `extreme` and the second
    candle closing `ticks` five-decimal steps beyond it (negative: short of it): the shape's second condition."""
    s = float(d)
    px = lambda v: round(extreme + s * v, 5)                                    # noqa: E731

    def k(o, far, near, c, kind, **flags):
        h, l = (px(far), px(near)) if d == 1 else (px(near), px(far))
        return _k(px(o), h, l, px(c), kind, **flags)

    c0 = k(-0.012, 0.0, -0.013, -0.008, "pinbar", is_big_normal_as0=1)
    c1 = k(-0.002, 0.006, -0.004, ticks * 0.00001, "pinbar")
    c2 = k(0.008, 0.028, 0.007, 0.026, "maru", is_big_normal_as2=1)
    # the candle before: closes on the far side of these prices (0.55 - 0.62), so the first candle is in the direction
    before = _k(0.500, 0.501, 0.490, 0.492, "pinbar") if d == 1 else _k(0.700, 0.710, 0.699, 0.708, "pinbar")
    df = _frame(before, c0, c1, c2)
    assert float(df.at[1, "h" if d == 1 else "l"]) == extreme
    ev = BreakoutPatterns(df).continuous(1, d, do_confirm=False)
    assert ev.debug["variant"] == "pattern2"
    return ev.debug["conds"]["c1"]


@pytest.mark.parametrize("d", [1, -1])
def test_shape_2_within_one_and_a_half_pips_on_every_price(d):
    """1.4 pips: within; 1.6 pips: not - on 190 prices, either side of the extreme, both directions.
    EXACTLY 1.5 pips is not pinned: today the float subtraction decides it by the price (the review's finding A4 -
    about one price in seven reads "not within"; one real M15 read on five windows, `plans/plan_y_inputs/
    shape2_float_boundary.txt`). Making it exact changes that read, so it is its own landing (register D.3)."""
    extremes = [round(0.55 + j * 0.00037, 5) for j in range(190)]              # 0.55000 ... 0.61993
    wrong = [(e, t) for e in extremes for t in (-16, -14, -1, 0, 1, 14, 16)
             if _shape2_second_condition(e, t, d) != (abs(t) <= 15)]
    assert wrong == []


# ---- going DOWN: a close AT the edge does not break it (B82); a tie is not a new extreme (B91) ------------------------

@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("pattern", ["one_maru_continuous", "double_maru", "one_maru_opposite", "continuous"])
def test_a_first_candle_closing_at_the_edge_does_not_break_it_in_either_direction(pattern, d):
    c0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
    second = {"one_maru_opposite": _k(1.148, 1.149, 1.140, 1.146, "normal")}.get(
        pattern, _k(1.148, 1.200, 1.146, 1.198, "maru", is_big_maru_as1=1, is_big_normal_as1=1))
    c2 = _k(1.198, 1.250, 1.196, 1.248, "maru", is_big_normal_as2=1)
    df = _rows(d, REST, c0, second, c2, REST)
    close = float(df.at[1, "c"])
    bp = BreakoutPatterns(df)
    assert getattr(bp, pattern)(1, d, close - d * 0.00001) is not None           # one step short of the close: broken
    assert getattr(bp, pattern)(1, d, close) is None                             # AT the close: not broken
    assert bp.detect_best_for_anchor(1, d, close) is None


def test_a_tie_with_the_earlier_low_is_not_a_first_breakout_going_down():
    """`test_true_first_breakout.test_strict_new_extreme_rejects_a_tie`, going down: the pattern's low 0.40 ties the
    earlier low 0.40 -> no first breakout; one step lower -> one."""
    tie = _df_from_highs_lows(highs=[1, 1, 1, 1, 1], lows=[0.50, 0.40, 0.45, 0.44, 0.40])
    table = {(3, "double_maru"): _pat("double_maru", start_idx=3, end_idx=4, direction=-1)}
    assert find_true_first_breakout(FakeBP(tie, table), current_start=0, upper_idx=4, direction=-1, bos0_inner=2.0) is None
    lower = _df_from_highs_lows(highs=[1, 1, 1, 1, 1], lows=[0.50, 0.40, 0.45, 0.44, 0.39999])
    res = find_true_first_breakout(FakeBP(lower, table), current_start=0, upper_idx=4, direction=-1, bos0_inner=2.0)
    assert res is not None and res.pattern_extreme_idx == 4


# ---- the two-candle patterns' rules (older than S4; S4 kept them) ------------------------------------------------------

C0 = _k(1.100, 1.150, 1.098, 1.148, "maru")                                    # length 0.052, mid 1.124
C0_BIG_NORMAL = dict(C0, is_big_normal_as0=1)
C0_BIG_MARU = dict(C0, is_big_maru_as0=1)


def _two(d, c0, c1, pattern, T=None):
    df = _rows(d, REST, c0, c1, REST)
    edge = None if T is None else (T if d == 1 else 2.0 - T)
    return _status(getattr(BreakoutPatterns(df), pattern)(1, d, edge, do_confirm=False))


@pytest.mark.parametrize("d", [1, -1])
def test_double_maru_a_maru_second_candle_is_at_least_seven_tenths_of_the_first_and_closes_beyond_it(d):
    long_enough = _k(1.148, 1.186, 1.147, 1.185, "maru")                       # 0.039 = 0.75 x the first
    too_short = _k(1.148, 1.1808, 1.147, 1.180, "maru")                        # 0.0338 = 0.65 x the first (B41)
    not_beyond = _k(1.110, 1.1485, 1.108, 1.148, "maru")                       # long, closes AT the first's close (B42)
    assert _two(d, C0_BIG_NORMAL, long_enough, "double_maru") == OK
    assert _two(d, C0_BIG_NORMAL, too_short, "double_maru") == WAITS           # one of its two conditions
    assert _two(d, C0_BIG_NORMAL, not_beyond, "double_maru") == WAITS
    assert _two(d, C0, too_short, "double_maru") is None                       # neither


@pytest.mark.parametrize("d", [1, -1])
def test_double_maru_a_normal_second_candle_must_be_a_big_one_as_long_as_the_first(d):
    big = dict(is_big_maru_as1=1)
    longer = _k(1.148, 1.205, 1.147, 1.200, "normal", **big)                   # 0.058 >= 0.052
    shorter = _k(1.148, 1.190, 1.147, 1.185, "normal", **big)                  # 0.043 < 0.052 (B48)
    no_flag = _k(1.148, 1.205, 1.147, 1.200, "normal")
    assert _two(d, C0_BIG_MARU, longer, "double_maru") == OK
    assert _two(d, C0, longer, "double_maru") == WAITS                         # the second condition without the first
    assert _two(d, C0_BIG_MARU, shorter, "double_maru") is None
    assert _two(d, C0_BIG_MARU, no_flag, "double_maru") is None                # the first without the second: no wait (B45)
    assert _two(d, C0, shorter, "double_maru") is None


@pytest.mark.parametrize("d", [1, -1])
def test_one_maru_continuous_the_second_candle_stays_strictly_beyond_the_firsts_mid(d):
    above = _k(1.148, 1.156, 1.1241, 1.152, "pinbar")
    at_mid = dict(_k(1.148, 1.156, 1.124, 1.152, "pinbar"), l=C0["mid_price"])  # low AT the mid (B52, B53)
    assert _two(d, C0_BIG_MARU, above, "one_maru_continuous") == OK
    assert _two(d, C0_BIG_MARU, at_mid, "one_maru_continuous") == WAITS
    assert _two(d, C0, at_mid, "one_maru_continuous") is None


@pytest.mark.parametrize("d", [1, -1])
def test_one_maru_continuous_with_an_edge_a_big_normal_or_maru_second_candle_closing_beyond_the_first(d):
    """The second way to succeed, only with an edge: the second candle stays beyond the EDGE (not the mid), is a big
    normal / maru candle and closes beyond the first candle's extreme. `body_check` is kept false (the edge sits in
    the top fifth of the first candle's body), so only this way can succeed."""
    beyond = _k(1.148, 1.160, 1.1005, 1.158, "normal", is_big_normal_as1=1)    # low under the mid 1.124, above the edge 1.095
    edge = 1.095
    assert _two(d, C0_BIG_MARU, beyond, "one_maru_continuous", T=edge) == OK
    assert _two(d, C0_BIG_MARU, beyond, "one_maru_continuous") == WAITS        # no edge: this way does not exist
    pinbar = dict(beyond, candle_type="pinbar")                                # (B57)
    inside = _k(1.130, 1.1495, 1.1005, 1.149, "normal", is_big_normal_as1=1)   # closes under the first's high 1.150 (B58)
    not_big = dict(beyond, is_big_normal_as1=0)
    for second in (pinbar, inside, not_big):
        assert _two(d, C0_BIG_MARU, second, "one_maru_continuous", T=edge) == WAITS


@pytest.mark.parametrize("d", [1, -1])
def test_one_maru_opposite_the_second_candle_is_small_and_stays_strictly_beyond_half_the_first(d):
    small = _k(1.148, 1.149, 1.134, 1.140, "normal")                           # 0.015 < 0.35 x 0.052; low over 1.124
    under = _k(1.126, 1.127, 1.112, 1.118, "normal")                           # small, under the level (B66)
    assert _two(d, C0_BIG_MARU, small, "one_maru_opposite") == OK
    # its wick AT the level (B73): the level as the code computes it on this frame's own first candle
    first, second = (C0_BIG_MARU, _k(1.140, 1.141, 1.124, 1.130, "normal"))
    first, second = (first, second) if d == 1 else (_mirror(first), _mirror(second))
    second = dict(second, **{"l" if d == 1 else "h": first["l"] + 0.5 * first["candle_len"]})
    rest = REST if d == 1 else _mirror(REST)
    at_level = BreakoutPatterns(_frame(rest, first, second, rest)).one_maru_opposite(1, d, do_confirm=False)
    assert _status(at_level) == WAITS
    assert _two(d, C0_BIG_MARU, under, "one_maru_opposite") == WAITS
    assert _two(d, C0, under, "one_maru_opposite") is None


@pytest.mark.parametrize("d", [1, -1])
def test_one_maru_opposite_a_strong_opposing_maru_is_no_pattern(d):
    as_long = _k(1.148, 1.149, 1.097, 1.099, "maru")                           # 0.052 = the first's length, no flag (B62)
    flagged = _k(1.148, 1.149, 1.134, 1.140, "maru", is_big_maru_as1=1)        # short, flagged big
    weak = _k(1.148, 1.149, 1.134, 1.140, "maru")
    assert _two(d, C0_BIG_MARU, as_long, "one_maru_opposite") is None
    assert _two(d, C0_BIG_MARU, flagged, "one_maru_opposite") is None
    assert _two(d, C0_BIG_MARU, weak, "one_maru_opposite") == OK


# ---- the two direction columns ----------------------------------------------------------------------------------------

def test_the_volume_direction_is_written_from_the_closes_with_or_without_a_volume_column():
    rng = np.random.default_rng(7)
    c = np.round(1.0 + np.cumsum(rng.choice([-0.0003, 0.0, 0.0002], size=60)), 5)
    df = pd.DataFrame({"o": c, "h": c + 0.001, "l": c - 0.001, "c": c, "volume": rng.integers(1, 99, size=60)})
    with_volume = compute_volume_features(df)["vol_dir"].to_numpy()
    without = compute_volume_features(df.drop(columns=["volume"]))
    want = np.sign(np.diff(c, prepend=c[0])).astype(int)
    assert (with_volume == want).all() and (without["vol_dir"].to_numpy() == want).all()
    assert set(want) == {-1, 0, 1} and want[0] == 0                             # a frame's first candle: no previous close
    assert without["vol_ema20"].isna().all() and not without["is_vol_spike"].any()


def test_the_reader_refuses_a_frame_with_one_of_the_two_direction_columns():
    df = _frame(REST, C0_BIG_MARU, _k(1.148, 1.156, 1.140, 1.152, "pinbar"), REST)
    assert BreakoutPatterns(df).one_maru_continuous(1, 1).status == OK
    with pytest.raises(ValueError, match="no `vol_dir` column"):
        BreakoutPatterns(df.drop(columns=["vol_dir"]))
    with pytest.raises(ValueError, match="no `direction` column"):
        BreakoutPatterns(df.drop(columns=["direction"]))
