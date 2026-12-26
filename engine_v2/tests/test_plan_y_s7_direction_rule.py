"""PLAN_Y stage 2, landing S7 — the direction rule of the breakout patterns.

The user's rules:

- PLAN_Y §10.6e (item 3): "Whenever we reference a candle direction required to equal a specific reference direction,
  to meet the condition, both the candle direction & volume direction must both equal the reference direction and
  each other... This change will need to be updated across all our breakout pattern logic";
- PLAN_Y §10.8.10 (item 2), the 0 cases: "Yes we use the earlier definition where if one is 0 and the other is in a
  particular direction, we take that direction" — the AGREED direction (`candles_v2.agreed_direction`, GLOSSARY);
- PLAN_Y §10.8.10 (item 3), `one_maru_opposite`'s second candle ("not in the breakout direction"): "3 variants can
  meet this (assuming breakout direction is up): volume & candle both down, volume is down and candle not, candle is
  down and volume not. The 2nd & 3rd one technically would have their direction undefined, which then meets the
  condition of not = breakout direction. Here even when we deal with 0s, 0+0 and 0+down both would qualify." — the
  second candle is tested on the agreed direction ALONE.

The volume direction (`vol_dir`) = the close against the previous close. A candle is in direction d when

    candle d, volume d or 0   -> in d
    candle 0, volume d        -> in d (a doji that closed beyond the previous close)
    candle d, volume -d       -> in NO direction (a split candle)
    candle 0, volume 0        -> in no direction

Until S7 every test read the candle direction alone. Hand-built candles in both directions (their `vol_dir` is
stated, `_k`'s default = the candle's own direction); the random frames carry a volume direction drawn apart from
the candle direction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engine_v2.common.types import PatternStatus
from engine_v2.features.candles_v2 import AGREED_SPLIT, agreed_direction
from engine_v2.patterns import structure_patterns as sp
from engine_v2.patterns.structure_patterns import (FAIL, PATTERN_CANDLES, PATTERN_ORDER, PENDING, SUCCESS, WAIT,
                                                   WATCH_REACH, BreakoutPatterns, in_direction)
from engine_v2.tests.test_plan_y_s4_first_success import (_FLAGS, _SEEDS, _frame, _k, _random_frame, _thresholds,
                                                          _won)
from engine_v2.tests.test_plan_y_s5_own_shape import M2, N0, N1, REST, _mirror

OK, WAITS, CONFIRMED = PatternStatus.SUCCESS, PatternStatus.FAIL_NEEDS_CONFIRM, PatternStatus.CONFIRMED

# every (candle direction, volume direction) pair, with the direction the two agree on (None = no direction)
PAIRS = {(1, 1): 1, (1, 0): 1, (0, 1): 1, (-1, -1): -1, (-1, 0): -1, (0, -1): -1, (1, -1): None, (-1, 1): None,
         (0, 0): None}


def _dirs(row, direction, vol_dir):
    """`row` with a stated candle direction and volume direction (the prices stay: the rule reads the two columns)."""
    out = dict(row)
    out.update(direction=direction, vol_dir=vol_dir)
    return out


def _rows(d, *rows):
    return _frame(*rows) if d == 1 else _frame(*map(_mirror, rows))


# ---- the test itself -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("pair, agreed", PAIRS.items(), ids=[f"candle {p[0]:+d} volume {p[1]:+d}" for p in PAIRS])
def test_a_candle_is_in_a_direction_when_candle_and_volume_agree_on_it(pair, agreed):
    df = _frame(_dirs(REST, *pair))
    candle = BreakoutPatterns(df)._row(0)
    assert in_direction(candle, 1) is (agreed == 1)
    assert in_direction(candle, -1) is (agreed == -1)
    # the reader's `agreed` IS the engine's one agreed direction (wave candles, WVMI, the institutional pattern)
    want = int(agreed_direction(pair[0], pair[1]))
    assert int(candle.agreed) == want == (AGREED_SPLIT if pair in ((1, -1), (-1, 1)) else (agreed or 0))


def test_the_reader_needs_the_volume_direction():
    df = _frame(REST, N0, N1, M2)
    with pytest.raises(ValueError, match="vol_dir"):
        BreakoutPatterns(df.drop(columns=["vol_dir"]))
    # a frame with no candle direction either (the price-only helper frames): no candle is in any direction
    bare = BreakoutPatterns(df.drop(columns=["vol_dir", "direction"]))
    assert [int(bare._row(i).agreed) for i in range(len(df))] == [0, 0, 0, 0]
    assert all(bare.detect_best_for_anchor(1, d, None) is None for d in (1, -1))
    assert BreakoutPatterns(df).continuous(1, 1).status == OK


# ---- every candle of the four patterns -------------------------------------------------------------------------------

BIG0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)       # mid 1.124, length 0.052
UP1 = _k(1.148, 1.156, 1.140, 1.152, "pinbar")                    # small, low above the first candle's mid: up
DOWN1 = _k(1.152, 1.156, 1.140, 1.148, "pinbar")                  # the same candle, down
MARU1 = _k(1.148, 1.190, 1.146, 1.188, "maru")                    # closes higher, 0.044 long (>= 0.7 x 0.052)

# pattern -> its candles (up), all in the direction where the pattern asks for it
BASE = {
    "continuous": (N0, N1, M2),
    "double_maru": (BIG0, MARU1),
    "one_maru_continuous": (BIG0, UP1),
    "one_maru_opposite": (BIG0, DOWN1),
}


def _read(pattern, d, *rows):
    bp = BreakoutPatterns(_rows(d, REST, *rows, REST))
    return getattr(bp, pattern)(1, d, None, do_confirm=False)


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("pattern", PATTERN_ORDER)
def test_the_base_candles_succeed(pattern, d):
    ev = _read(pattern, d, *BASE[pattern])
    assert (ev.name, ev.status, ev.end_idx) == (pattern, OK, PATTERN_CANDLES[pattern])


IN_DIRECTION_CANDLES = [(p, j) for p in PATTERN_ORDER for j in range(PATTERN_CANDLES[p])
                        if (p, j) != ("one_maru_opposite", 1)]


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("pattern, j", IN_DIRECTION_CANDLES, ids=[f"{p} candle {j + 1}" for p, j in IN_DIRECTION_CANDLES])
@pytest.mark.parametrize("pair, agreed", PAIRS.items(), ids=[f"candle {p[0]:+d} volume {p[1]:+d}" for p in PAIRS])
def test_every_candle_that_must_be_in_the_direction_is_read_on_candle_and_volume(pattern, j, pair, agreed, d):
    """One candle of the pattern given each (candle, volume) pair: the pattern is there exactly when the two agree on
    the direction. Until S7: exactly when the candle direction was the direction (so `+1 / -1`, a split candle,
    passed, and `0 / +1`, a doji closing beyond the previous close, did not)."""
    rows = list(BASE[pattern])
    rows[j] = _dirs(rows[j], *pair)                           # stated for the up frame; `_rows` mirrors both
    ev = _read(pattern, d, *rows)
    assert (ev is not None) is (agreed == 1), (pattern, j, pair)
    if ev is not None:
        assert (ev.name, ev.status) == (pattern, OK)


# ---- `one_maru_opposite`'s second candle: not in the breakout direction ----------------------------------------------

# (candle, volume) of the second candle, breakout up -> is it "not in the breakout direction"? / what it was until S7
OPPOSITE_SECOND = [
    ((-1, -1), True, True),      # both down                       (the user's variant 1)
    ((1, -1), True, False),      # volume down, the candle not     (variant 2: a split candle - NEW with S7)
    ((0, -1), True, True),       # volume down, a doji             ("0+down")
    ((-1, 1), True, True),       # the candle down, volume not     (variant 3: a split candle)
    ((-1, 0), True, True),       # the candle down, volume flat
    ((0, 0), True, True),        # "0+0"
    ((0, 1), False, True),       # a doji closing above the previous close: UP by the rule - gone with S7
    ((1, 0), False, False),      # up
    ((1, 1), False, False),      # up
]


@pytest.mark.parametrize("d", [1, -1])
@pytest.mark.parametrize("pair, qualifies, before", OPPOSITE_SECOND,
                         ids=[f"candle {p[0]:+d} volume {p[1]:+d}" for p, _, _ in OPPOSITE_SECOND])
def test_one_maru_opposites_second_candle_is_any_candle_not_in_the_breakout_direction(pair, qualifies, before, d):
    second = _dirs(DOWN1, *pair)
    opposite = _read("one_maru_opposite", d, BIG0, second)
    continuous = _read("one_maru_continuous", d, BIG0, second)
    assert (opposite is not None) is qualifies
    # the same second candle is `one_maru_continuous`'s exactly when it is NOT `one_maru_opposite`'s: every second
    # candle belongs to one of the two (until S7 a doji closing beyond the previous close was the opposite's, and a
    # split candle with its body in the direction was the continuous one's)
    assert (continuous is not None) is (not qualifies)
    assert qualifies is (PAIRS[pair] != 1)
    assert before is (pair[0] != 1)


@pytest.mark.parametrize("d", [1, -1])
def test_the_two_reads_that_change_pattern(d):
    """The plan's nine `one_maru_opposite` -> `one_maru_continuous` reads and its eight new `one_maru_opposite` ones,
    as the watch sees them: the winner of the watch from the first candle."""
    doji_up = _dirs(_k(1.152, 1.156, 1.140, 1.152, "pinbar"), 0, 1)      # o = c, closes above the previous close
    split = _dirs(UP1, 1, -1)                                             # an up body that closes under it
    assert _won(_rows(d, REST, BIG0, doji_up, REST), 1, d) == ("one_maru_continuous", OK, 2)      # until S7: opposite
    assert _won(_rows(d, REST, BIG0, split, REST), 1, d) == ("one_maru_opposite", OK, 2)          # until S7: continuous


# ---- the confirming candle -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [1, -1])
def test_the_confirming_candle_is_in_the_direction_by_candle_and_volume(d):
    up = lambda c, **kw: _k(c - 0.004, c + 0.001, c - 0.005, c, "normal", **kw)            # noqa: E731
    reach = up(1.30)
    cases = [
        (reach, True),                                  # up by both
        (_dirs(reach, 1, 0), True),                     # closes ON the previous close: the candle's direction
        (_dirs(reach, 0, 1), True),                     # a doji closing above the previous close
        (_dirs(reach, 1, -1), False),                   # a split candle: until S7 it confirmed
        (_dirs(reach, -1, 1), False),
        (_dirs(reach, 0, 0), False),
        (_dirs(reach, -1, -1), False),
    ]
    for candle, confirms in cases:
        df = _rows(d, REST, up(1.10), up(1.12), candle, reach)
        th = 1.20 if d == 1 else 2.0 - 1.20
        assert BreakoutPatterns(df)._confirming_idx(2, d, th, 4) == (3 if confirms else 4), (candle["direction"], candle["vol_dir"])


@pytest.mark.parametrize("d", [1, -1])
def test_a_waiting_pattern_is_not_confirmed_by_a_split_candle(d):
    """`one_maru_continuous` that waits (its first candle is no big maru) and the candle that reaches its threshold
    (the two candles' high 1.156): confirmed by it only when it is in the direction by candle AND volume."""
    small0 = _k(1.100, 1.150, 1.098, 1.148, "maru")
    reach = _k(1.152, 1.170, 1.150, 1.160, "normal")
    for candle, k in ((reach, 3), (_dirs(reach, 1, 0), 3), (_dirs(reach, 1, -1), 4)):
        df = _rows(d, REST, small0, UP1, candle, reach, REST)
        ev = BreakoutPatterns(df).one_maru_continuous(1, d)
        assert (ev.status, ev.confirmation_idx) == (CONFIRMED, k)
        bp = BreakoutPatterns(df)
        assert [bp.status_at("one_maru_continuous", 1, d, None, j) for j in (1, 2, 3, 4)] == (
            [PENDING, WAIT, SUCCESS, SUCCESS] if k == 3 else [PENDING, WAIT, WAIT, SUCCESS])


# ---- the status candle by candle -------------------------------------------------------------------------------------

@pytest.mark.parametrize("d", [1, -1])
def test_a_pattern_fails_on_the_first_candle_that_is_not_in_the_direction(d):
    def statuses(pattern, *rows):
        df = _rows(d, REST, *rows, REST, REST, REST)
        bp = BreakoutPatterns(df)
        return [bp.status_at(pattern, 1, d, None, k) for k in range(1, 1 + PATTERN_CANDLES[pattern])]

    split = lambda row: _dirs(row, 1, -1)                                                  # noqa: E731
    assert statuses("continuous", N0, N1, M2) == [PENDING, PENDING, SUCCESS]
    assert statuses("continuous", split(N0), N1, M2) == [FAIL, FAIL, FAIL]                 # until S7: P, P, SUCCESS
    assert statuses("continuous", N0, split(N1), M2) == [PENDING, FAIL, FAIL]              # (the plan's example:
    assert statuses("continuous", N0, N1, split(M2)) == [PENDING, PENDING, FAIL]           #  M15 2025-11-25 21:45)
    for pattern in ("double_maru", "one_maru_continuous", "one_maru_opposite"):
        first, second = BASE[pattern]
        assert statuses(pattern, first, second) == [PENDING, SUCCESS]
        assert statuses(pattern, split(first), second) == [FAIL, FAIL]
    assert statuses("double_maru", BIG0, split(MARU1)) == [PENDING, FAIL]
    assert statuses("one_maru_continuous", BIG0, split(UP1)) == [PENDING, FAIL]
    assert statuses("one_maru_opposite", BIG0, split(UP1)) == [PENDING, SUCCESS]           # a split second candle


# ---- seeded random frames: the answers depend on the two columns only through the agreed direction ---------------------

def _two_direction_frame(seed):
    """`_random_frame` with a candle direction and a volume direction drawn apart: about 1 candle in 4 is split,
    flat or a doji."""
    df = _random_frame(seed)
    rng = np.random.default_rng(1000 + seed)
    direction = df["direction"].to_numpy().copy()
    vol = direction.copy()
    for i in range(len(df)):
        r = rng.random()
        if r < 0.10:
            vol[i] = -direction[i]                    # split
        elif r < 0.18:
            vol[i] = 0                                # closes on the previous close
        elif r < 0.26:
            vol[i], direction[i] = direction[i], 0    # a doji that takes its volume direction
        elif r < 0.29:
            vol[i] = direction[i] = 0
    df["direction"], df["vol_dir"] = direction, vol
    return df


def _agreed_frame(df):
    """The same candles with BOTH columns set to the direction the two agree on (0 where they agree on none)."""
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    agreed = np.where(agreed == AGREED_SPLIT, 0, agreed)
    out = df.copy()
    out["direction"], out["vol_dir"] = agreed, agreed
    return out


def _answers(bp, n, i, d, T):
    out = []
    for pattern in PATTERN_ORDER:
        ev = getattr(bp, pattern)(i, d, T, do_confirm=True)
        out.append(None if ev is None else (ev.status, ev.end_idx, ev.confirmation_idx))
        out.append(tuple(bp.status_at(pattern, i, d, T, k) for k in range(i, min(i + WATCH_REACH, n - 1) + 1)))
    won = bp.detect_best_for_anchor(i, d, T)
    out.append(None if won is None else (won.name, won.status, won.end_idx, won.confirmation_idx))
    return out


def test_the_patterns_read_the_two_columns_only_through_the_agreed_direction(monkeypatch):
    compared = differs_from_the_candle_direction = 0
    for seed in _SEEDS:
        df = _two_direction_frame(seed)
        bp, twin = BreakoutPatterns(df), BreakoutPatterns(_agreed_frame(df))
        # the reading until S7, on the same frame: the candle direction alone
        with monkeypatch.context() as m:
            m.setattr(sp, "in_direction", lambda candle, direction: int(candle.direction) == int(direction))
            old = {(i, d, T): _answers(bp, len(df), i, d, T)
                   for i in range(len(df)) for d in (1, -1) for T in _thresholds(df, i, d)}
        for key, was in old.items():
            got = _answers(bp, len(df), *key)
            assert got == _answers(twin, len(df), *key), (seed, key)
            compared += 1
            differs_from_the_candle_direction += got != was
    assert compared == 40 * 70 * 2 * 3
    assert differs_from_the_candle_direction > 1000          # the frames do exercise the rule
