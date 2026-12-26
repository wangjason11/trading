"""PLAN_Y stage 2, landing S5 — `continuous` is read on its OWN shape.

The user's rule (PLAN_Y §10.6d, question 2): "When we evaluate in realtime, we'll get to the final shape we should be
evaluating by the 2nd candle. From there, only this shape is possible and so we only need to evaluate this shape's 3
conditions. By evaluating sequentially and in realtime, we don't need the ordering and scoring."

The shape is fixed by the first two candles (`BreakoutPatterns._continuous_shape`): a pinbar first candle = shape 2;
a normal / maru first candle with a pinbar second = shape 1, with a normal second = shape 3 (since S6 with a normal
OR maru second, and a maru counts in shape 3's first two conditions: `test_plan_y_s6_shape3_maru.py` — the three
places below that pinned shape 3 without a maru read S6's rule now). Until S5 the three
shapes' conditions were ALL scored on any three candles that passed the gate, and the first shape with 2 or 3 was
taken (1, then 2, then 3). Each case below that S5 changes says what the answer was before:

- a perfect shape 3, and a perfect shape 2 whose second candle is a pinbar, WAITED for a confirming candle (shape 1's
  score of 2 was read first); they succeed on their third candle;
- three candles with 1 of their own shape's 3 conditions waited on ANOTHER shape's conditions; they are no pattern.

Hand-built candles in both directions, and seeded random frames against a table-driven oracle. The status table and
the first success: `test_plan_y_s4_first_success.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import FAIL, PENDING, SUCCESS, WAIT, WATCH_REACH, BreakoutPatterns
from engine_v2.tests.test_plan_y_s4_first_success import _FLAGS, _SEEDS, _frame, _k, _random_frame, _thresholds

OK, WAITS = PatternStatus.SUCCESS, PatternStatus.FAIL_NEEDS_CONFIRM

# ---- the candles, direction up (the first candle's high is 1.112) --------------------------------------------------
N0 = _k(1.100, 1.112, 1.099, 1.110, "normal", is_big_normal_as0=1)
N0_SMALL = _k(1.100, 1.112, 1.099, 1.110, "normal")
M0 = _k(1.100, 1.112, 1.099, 1.111, "maru", is_big_normal_as0=1)
P0 = _k(1.100, 1.112, 1.099, 1.104, "pinbar", is_big_normal_as0=1)
P0_SMALL = _k(1.100, 1.112, 1.099, 1.104, "pinbar")
# second candles: NEAR = closes within 1.5 pips of the first candle's high, FAR = 30 pips and more beyond it
P1_NEAR = _k(1.110, 1.116, 1.108, 1.112, "pinbar")
P1_FAR = _k(1.110, 1.118, 1.108, 1.115, "pinbar")
N1 = _k(1.110, 1.118, 1.109, 1.116, "normal", is_big_normal_as1=1)
N1_SMALL = _k(1.110, 1.118, 1.109, 1.116, "normal")
N1_NEAR = _k(1.110, 1.118, 1.109, 1.1121, "normal", is_big_normal_as1=1)
N1_SMALL_NEAR = _k(1.110, 1.118, 1.109, 1.1121, "normal")
M1_NEAR = _k(1.110, 1.118, 1.109, 1.1121, "maru")
P1_2_5_PIPS = _k(1.110, 1.118, 1.108, 1.11225, "pinbar")                     # 2.5 pips beyond the first candle's high
P1_UNDER = _k(1.1095, 1.1115, 1.109, 1.1105, "pinbar")                       # its high 1.1115 is under the first one's (1.112); closes above its close
# third candles: every shape wants a big maru that closes beyond the first two candles' highs (1.118 at most)
M2 = _k(1.116, 1.140, 1.115, 1.138, "maru", is_big_normal_as2=1)
M2_SMALL = _k(1.116, 1.140, 1.115, 1.138, "maru")
M2_INSIDE = _k(1.112, 1.119, 1.111, 1.1155, "maru", is_big_normal_as2=1)      # under the pinbar's high 1.116
M2_AT = _k(1.112, 1.119, 1.111, 1.116, "maru", is_big_normal_as2=1)           # AT the pinbar's high 1.116: not beyond
M2_BETWEEN = _k(1.110, 1.1119, 1.1098, 1.1117, "maru", is_big_normal_as2=1)   # over P1_UNDER's high, under the first's
N2 = _k(1.116, 1.140, 1.115, 1.138, "normal", **{f: 1 for f in _FLAGS})
REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")


def _mirror(row):
    """The same candle in the other direction (prices mirrored on 2.0)."""
    out = dict(row)
    out.update(o=2.0 - row["o"], h=2.0 - row["l"], l=2.0 - row["h"], c=2.0 - row["c"], direction=-row["direction"],
               vol_dir=None if row["vol_dir"] is None else -row["vol_dir"], mid_price=2.0 - row["mid_price"])
    return out


def _read(c0, c1, c2, d):
    rows = (REST, c0, c1, c2, REST)
    df = _frame(*rows) if d == 1 else _frame(*map(_mirror, rows))
    return BreakoutPatterns(df), BreakoutPatterns(df).continuous(1, d, do_confirm=False)


CASES = [
    # name, c0, c1, c2 -> status, shape, (c0, c1, c2) conditions
    ("shape 1, all three", N0, P1_NEAR, M2, OK, 1, (True, True, True)),
    ("shape 1, a maru first candle counts", M0, P1_FAR, M2, OK, 1, (True, True, True)),
    ("shape 1, the first candle not big", N0_SMALL, P1_NEAR, M2, WAITS, 1, (False, True, True)),
    ("shape 1, the third candle not big", N0, P1_NEAR, M2_SMALL, WAITS, 1, (True, True, False)),
    ("shape 1, the third candle closes inside", N0, P1_NEAR, M2_INSIDE, WAITS, 1, (True, True, False)),
    ("shape 1, the third candle closes AT the first two's extreme", N0, P1_NEAR, M2_AT, WAITS, 1, (True, True, False)),
    ("shape 1, the third candle closes beyond the second only", N0, P1_UNDER, M2_BETWEEN, WAITS, 1, (True, True, False)),
    ("shape 1, one condition only", N0_SMALL, P1_NEAR, M2_SMALL, None, 1, None),
    # S5: was waiting (shape 1 read first: its pinbar second candle + the third = 2)
    ("shape 2, all three, a pinbar second candle", P0, P1_NEAR, M2, OK, 2, (True, True, True)),
    ("shape 2, all three, a normal second candle", P0, N1_SMALL_NEAR, M2, OK, 2, (True, True, True)),
    ("shape 2, all three, a maru second candle", P0, M1_NEAR, M2, OK, 2, (True, True, True)),
    ("shape 2, the second candle closes far", P0, P1_FAR, M2, WAITS, 2, (True, False, True)),
    ("shape 2, the second candle closes 2.5 pips away", P0, P1_2_5_PIPS, M2, WAITS, 2, (True, False, True)),
    ("shape 2, the first candle not big", P0_SMALL, N1_SMALL_NEAR, M2, WAITS, 2, (False, True, True)),
    # S5: was waiting on shape 1's conditions (a pinbar second candle + the third)
    ("shape 2 with 1 of 3 is not read as shape 1", P0_SMALL, P1_FAR, M2, None, 2, None),
    # S5: was waiting on shape 3's conditions (a big normal second candle + the third)
    ("shape 2 with 1 of 3 is not read as shape 3", P0_SMALL, N1, M2, None, 2, None),
    # S5: was waiting (shape 1 read first: its big first candle + the third = 2)
    ("shape 3, all three", N0, N1, M2, OK, 3, (True, True, True)),
    ("shape 3, the second candle not big", N0, N1_SMALL, M2, WAITS, 3, (True, False, True)),
    ("shape 3, the first candle not big", N0_SMALL, N1, M2, WAITS, 3, (False, True, True)),
    ("shape 3, a maru first candle counts (since S6; S5: it waited)", M0, N1, M2, OK, 3, (True, True, True)),
    # S5: was waiting on shape 2's conditions (the second candle closes near + the third)
    ("shape 3 with 1 of 3 is not read as shape 2", N0_SMALL, N1_SMALL_NEAR, M2, None, 3, None),
    ("shape 3, a maru second candle that is not big (since S6; S5: no shape)", N0, M1_NEAR, M2, WAITS, 3,
     (True, False, True)),
    ("the third candle is not a maru (shape 1)", N0, P1_NEAR, N2, None, 1, None),
    ("the third candle is not a maru (shape 2)", P0, P1_NEAR, N2, None, 2, None),
    ("the third candle is not a maru (shape 3)", N0, N1, N2, None, 3, None),
]


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("name, c0, c1, c2, status, shape, conds", CASES, ids=[c[0] for c in CASES])
def test_continuous_reads_only_its_own_shapes_conditions(name, c0, c1, c2, status, shape, conds, d):
    bp, ev = _read(c0, c1, c2, d)
    assert bp._continuous_shape(bp._row(1), bp._row(2)) == shape
    if status is None:
        assert ev is None
        return
    assert (ev.name, ev.status, ev.start_idx, ev.end_idx) == ("continuous", status, 1, 3)
    assert ev.debug["variant"] == f"pattern{shape}"
    assert tuple(ev.debug["conds"][k] for k in ("c0", "c1", "c2")) == conds
    # a waiting pattern's threshold = the three candles' extreme
    high = max(c["h"] for c in (c0, c1, c2))
    assert ev.confirmation_threshold == (None if status == OK else pytest.approx(high if d == 1 else 2.0 - high))


@pytest.mark.parametrize("first, second, shape", [
    ("pinbar", "pinbar", 2), ("pinbar", "normal", 2), ("pinbar", "maru", 2),
    ("normal", "pinbar", 1), ("maru", "pinbar", 1),
    ("normal", "normal", 3), ("maru", "normal", 3),
    ("normal", "maru", 3), ("maru", "maru", 3),                    # since S6 (S5: no shape)
    ("doji", "pinbar", None), ("doji", "normal", None), ("normal", "doji", None),
])
def test_the_shape_is_fixed_by_the_first_two_candles(first, second, shape):
    row = lambda kind: _k(1.100, 1.112, 1.099, 1.110, kind)        # noqa: E731
    bp = BreakoutPatterns(_frame(row(first), row(second)))
    assert bp._continuous_shape(bp._row(0), bp._row(1)) == shape


@pytest.mark.parametrize("d", [1, -1])
def test_the_status_candle_by_candle_on_the_cases_s5_changes(d):
    def statuses(c0, c1, c2, *after):
        rows = (REST, c0, c1, c2) + after
        df = _frame(*rows) if d == 1 else _frame(*map(_mirror, rows))
        bp = BreakoutPatterns(df)
        return [bp.status_at("continuous", 1, d, None, k) for k in range(1, min(1 + WATCH_REACH, len(df) - 1) + 1)]

    confirms = _k(1.138, 1.150, 1.136, 1.141, "normal")           # closes beyond the three candles' extreme 1.140
    # a perfect shape 3 and a perfect shape 2: a success on the third candle, with a confirming candle or without
    assert statuses(N0, N1, M2, REST, confirms) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS]
    assert statuses(P0, P1_NEAR, M2, REST, REST) == [PENDING, PENDING, SUCCESS, SUCCESS, SUCCESS]
    # 1 of its own shape's 3: it fails on its third candle, whatever comes after (it waited, and was confirmed here)
    assert statuses(P0_SMALL, P1_FAR, M2, REST, confirms) == [PENDING, PENDING, FAIL, FAIL, FAIL]
    assert statuses(N0_SMALL, N1_SMALL_NEAR, M2, confirms, REST) == [PENDING, PENDING, FAIL, FAIL, FAIL]
    # 2 of its own shape's 3 still waits, and the confirming candle still confirms
    assert statuses(P0, P1_FAR, M2, REST, confirms) == [PENDING, PENDING, WAIT, WAIT, SUCCESS]
    # no shape (a candle type that is none of the three): it fails on its second candle
    unknown = _k(1.110, 1.118, 1.109, 1.1121, "doji")
    assert statuses(N0, unknown, M2, REST, REST) == [PENDING, FAIL, FAIL, FAIL, FAIL]


@pytest.mark.parametrize("d", [1, -1])
def test_the_winner_of_a_watch_on_the_cases_s5_changes(d):
    def winner(c0, c1, c2):
        rows = (REST, c0, c1, c2, REST, REST)
        ev = BreakoutPatterns(_frame(*rows) if d == 1 else _frame(*map(_mirror, rows))).detect_best_for_anchor(1, d)
        return None if ev is None else (ev.name, ev.status, ev.end_idx)

    assert winner(N0, N1, M2) == ("continuous", OK, 3)
    assert winner(P0, P1_NEAR, M2) == ("continuous", OK, 3)
    assert winner(P0_SMALL, P1_FAR, M2) is None
    assert winner(N0_SMALL, N1_SMALL_NEAR, M2) is None


# ---- seeded random frames against the rule written as a table --------------------------------------------------------

def _expected(df, i, d, T):
    """`continuous` from candle i, by the rule's own words -> (status, shape) or None."""
    if i + 2 >= len(df):
        return None
    c = [df.iloc[i + j] for j in range(3)]
    if any(int(x.direction) != d for x in c):
        return None
    if T is not None and not (c[0].c > T if d == 1 else c[0].c < T):
        return None
    shape = {("pinbar", "pinbar"): 2, ("pinbar", "normal"): 2, ("pinbar", "maru"): 2, ("normal", "pinbar"): 1,
             ("maru", "pinbar"): 1, ("normal", "normal"): 3, ("maru", "normal"): 3, ("normal", "maru"): 3,
             ("maru", "maru"): 3}.get((c[0].candle_type, c[1].candle_type))
    if shape is None or c[2].candle_type != "maru":
        return None
    far_side = (lambda x: x.h) if d == 1 else (lambda x: x.l)
    beyond = c[2].c > max(c[0].h, c[1].h) if d == 1 else c[2].c < min(c[0].l, c[1].l)
    third = bool(c[2].is_big_normal_as2) and beyond
    first_big = bool(c[0].is_big_normal_as0)
    met = {1: [first_big, True, third],
           2: [first_big, abs(c[1].c - far_side(c[0])) <= 0.00015, third],
           3: [first_big, bool(c[1].is_big_normal_as1), third]}[shape]
    return {3: (OK, shape), 2: (WAITS, shape)}.get(sum(met))


def test_continuous_is_its_own_shapes_count_on_random_frames():
    seen = {(st, sh): 0 for st in (OK, WAITS) for sh in (1, 2, 3)}
    none = 0
    for seed in _SEEDS:
        df = _random_frame(seed)
        bp = BreakoutPatterns(df)
        for i in range(len(df)):
            for d in (1, -1):
                for T in _thresholds(df, i, d):
                    ev = bp.continuous(i, d, T, do_confirm=False)
                    want = _expected(df, i, d, T)
                    got = None if ev is None else (ev.status, int(ev.debug["variant"][-1]))
                    assert got == want, (seed, i, d, T)
                    if want is None:
                        none += 1
                    else:
                        seen[want] += 1
    assert all(v >= 10 for v in seen.values()) and none > 1000, (seen, none)
