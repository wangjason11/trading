"""PLAN_Y stage 2, landing S6 — `continuous` shape 3 takes a maru.

The user's rules:

- PLAN_Y §10.6d (item 3): a maru second candle passes shape 3's must-haves (until S6 a normal / maru first candle
  followed by a maru had NO shape: the pattern failed on its second candle);
- PLAN_Y §10.6e: "v3_c0 = (c0.candle_type in ["normal", "maru"]) and (int(getattr(c0, "is_big_normal_as0", 0)) == 1)"
  and the same for the second candle with `is_big_normal_as1` — "Now there's a path for shape 3 to be successful
  without needing confirmation. If only 2 of the conditions are true, then pattern is allowed to wait for
  confirmation." (until S6 only a NORMAL candle counted in either condition).

So shape 3 = a normal / maru first candle, a normal / maru second candle, the maru third candle; its three
conditions: the first candle is big, the second candle is big, the third candle is big and closes beyond both.

Each case says what the answer was before S6. Hand-built candles in both directions; the random frames against the
rule written as a table are `test_plan_y_s5_own_shape.py`'s (its table reads S6's shape 3).
"""
from __future__ import annotations

import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import FAIL, PENDING, SUCCESS, WAIT, WATCH_REACH, BreakoutPatterns
from engine_v2.tests.test_plan_y_s4_first_success import _frame, _k
from engine_v2.tests.test_plan_y_s5_own_shape import M0, M2, M2_SMALL, N0, N0_SMALL, N1, N1_SMALL, N2, REST, _mirror, _read

OK, WAITS, CONFIRMED = PatternStatus.SUCCESS, PatternStatus.FAIL_NEEDS_CONFIRM, PatternStatus.CONFIRMED

M0_SMALL = _k(1.100, 1.112, 1.099, 1.111, "maru")                             # a maru first candle that is not big
# maru second candles (the first candle's high is 1.112, its close 1.110 / 1.111)
M1 = _k(1.110, 1.118, 1.109, 1.117, "maru", is_big_normal_as1=1)
M1_SMALL = _k(1.110, 1.118, 1.109, 1.117, "maru")
# a big maru third candle that closes above the maru second candle's close 1.117 and under its high 1.118 (inside)
M2_INSIDE_M1 = _k(1.1165, 1.119, 1.116, 1.1175, "maru", is_big_normal_as2=1)
# a maru second candle that only the OTHER flags call big: shape 3's second condition reads `is_big_normal_as1`
M1_OTHER_FLAGS = _k(1.110, 1.118, 1.109, 1.117, "maru", is_big_normal_as0=1, is_big_normal_as2=1, is_big_maru_as0=1,
                    is_big_maru_as1=1)

CASES = [
    # name, c0, c1, c2 -> status, (c0, c1, c2) conditions
    # ---- a maru SECOND candle: until S6 no shape (no pattern at all) ----
    ("normal, maru, maru: all three", N0, M1, M2, OK, (True, True, True)),
    ("maru, maru, maru: all three", M0, M1, M2, OK, (True, True, True)),
    ("a maru second candle that is not big", N0, M1_SMALL, M2, WAITS, (True, False, True)),
    ("a maru second candle big only by the other flags", N0, M1_OTHER_FLAGS, M2, WAITS, (True, False, True)),
    ("a maru second candle, the first candle not big", N0_SMALL, M1, M2, WAITS, (False, True, True)),
    ("a maru second candle, the third candle not big", N0, M1, M2_SMALL, WAITS, (True, True, False)),
    ("a maru second candle, the third candle closes inside", N0, M1, M2_INSIDE_M1, WAITS, (True, True, False)),
    ("a maru second candle, one condition only", N0_SMALL, M1_SMALL, M2, None, None),
    ("a maru second candle, the third candle is not a maru", N0, M1, N2, None, None),
    # ---- a maru FIRST candle: until S6 its condition was never met (a perfect one waited; 2 of 3 was no pattern) ----
    ("maru, normal, maru: all three", M0, N1, M2, OK, (True, True, True)),
    ("a maru first candle, the second candle not big", M0, N1_SMALL, M2, WAITS, (True, False, True)),
    ("a maru first candle, the third candle not big", M0, N1, M2_SMALL, WAITS, (True, True, False)),
    ("a maru first candle that is not big", M0_SMALL, N1, M2, WAITS, (False, True, True)),            # as before S6
    ("a maru first candle that is not big, one condition only", M0_SMALL, N1_SMALL, M2, None, None),   # as before S6
]


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("name, c0, c1, c2, status, conds", CASES, ids=[c[0] for c in CASES])
def test_shape_3_takes_a_maru_first_or_second_candle(name, c0, c1, c2, status, conds, d):
    bp, ev = _read(c0, c1, c2, d)
    assert bp._continuous_shape(bp._row(1), bp._row(2)) == 3
    if status is None:
        assert ev is None
        return
    assert (ev.name, ev.status, ev.start_idx, ev.end_idx) == ("continuous", status, 1, 3)
    assert ev.debug["variant"] == "pattern3"
    assert tuple(ev.debug["conds"][k] for k in ("c0", "c1", "c2")) == conds


def _rows(d, *rows):
    return _frame(*rows) if d == 1 else _frame(*map(_mirror, rows))


@pytest.mark.parametrize("d", [1, -1])
def test_the_status_candle_by_candle_with_a_maru_second_candle(d):
    def statuses(c0, c1, c2, *after):
        df = _rows(d, REST, c0, c1, c2, *after)
        bp = BreakoutPatterns(df)
        return [bp.status_at("continuous", 1, d, None, k) for k in range(1, min(1 + WATCH_REACH, len(df) - 1) + 1)]

    confirms = _k(1.138, 1.150, 1.136, 1.141, "normal")           # closes beyond the three candles' extreme 1.140
    # until S6: [PENDING, FAIL, FAIL, FAIL, FAIL] - it failed on the maru second candle
    assert statuses(N0, M1, M2, REST, REST) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS]
    assert statuses(M0, M1, M2, REST, REST) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS]
    # 2 of 3 waits and the confirming candle confirms; 1 of 3 fails on the third candle
    assert statuses(N0, M1_SMALL, M2, REST, confirms) == [PENDING, PENDING, WAIT, WAIT, SUCCESS]
    assert statuses(N0_SMALL, M1_SMALL, M2, confirms, REST) == [PENDING, PENDING, FAIL, FAIL, FAIL]
    # a maru first candle: until S6 [PENDING, PENDING, WAIT, WAIT, WAIT] (its first condition never met)
    assert statuses(M0, N1, M2, REST, REST) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS]


@pytest.mark.parametrize("d", [1, -1])
def test_a_continuous_that_succeeds_on_the_candle_a_two_candle_pattern_is_confirmed_on_wins(d):
    """The tie the user's order decides (PLAN_Y §10.6c: `continuous` first). M0 is a maru that is no BIG maru and N1's
    low is above its mid: `one_maru_continuous` waits on the second candle and the third candle confirms it; shape 3 -
    a big maru first candle, a big normal second, the big maru beyond both - succeeds on that same third candle.
    Until S6 the maru first candle did not count, `continuous` only waited, and `one_maru_continuous` won."""
    df = _rows(d, REST, M0, N1, M2, REST, REST)
    bp = BreakoutPatterns(df)
    assert [bp.status_at("one_maru_continuous", 1, d, None, k) for k in (1, 2, 3)] == [PENDING, WAIT, SUCCESS]
    assert [bp.status_at("continuous", 1, d, None, k) for k in (1, 2, 3)] == [PENDING, PENDING, SUCCESS]
    ev = bp.detect_best_for_anchor(1, d)
    assert (ev.name, ev.status, ev.end_idx, ev.confirmation_idx) == ("continuous", OK, 3, None)
    # the two-candle pattern alone is still what it was
    two = bp.one_maru_continuous(1, d)
    assert (two.status, two.end_idx, two.confirmation_idx) == (CONFIRMED, 2, 3)


@pytest.mark.parametrize("d", [1, -1])
def test_a_two_candle_pattern_that_succeeds_on_the_second_candle_still_wins_over_shape_3(d):
    """The first success wins (S4): a big maru and a maru above its mid is `one_maru_continuous` on the second candle,
    one candle before shape 3 succeeds on the third."""
    big_maru = dict(M0, is_big_maru_as0=1)
    df = _rows(d, REST, big_maru, M1, M2, REST, REST)
    bp = BreakoutPatterns(df)
    assert bp.status_at("one_maru_continuous", 1, d, None, 2) == SUCCESS
    assert [bp.status_at("continuous", 1, d, None, k) for k in (2, 3)] == [PENDING, SUCCESS]
    ev = bp.detect_best_for_anchor(1, d)
    assert (ev.name, ev.status, ev.end_idx) == ("one_maru_continuous", OK, 2)
