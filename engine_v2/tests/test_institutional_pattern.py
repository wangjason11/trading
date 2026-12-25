"""Week 9 Part 1 item 1, landing A — the institutional-pattern (IP) IC selector
(`plans/PLAN_H_institutional_pattern_poi.md` §1 the reading, §6 the decisions,
§8 the plan). Landing A computes and EXPORTS the selection; nothing draws it yet.

Each test pins ONE rule and names the mutant it kills. Structural rules run on
`leg_variants` over a bare agreed-direction array (U = sd, D = opp, Z = a true
doji, S = a split candle); ranking rules on synthetic candle frames classified by
the real `apply_candle_classification` (with the fixture floors `_FIXTURE_FLOOR_PIPS`); selection rules through
`select_ic` with a hand-built fib and hand-built imbalance instances.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io

import numpy as np
import pandas as pd
import pytest

from engine_v2.tests._cross_fib_limits import main_limits

from engine_v2.common.types import IMBALANCE_FILL_THRESHOLD, ImbalanceInstance
from engine_v2.features.candle_classifier import apply_candle_classification
from engine_v2.features.candle_params import CandleParams
from engine_v2.features.candles_v2 import (
    AGREED_SPLIT,
    agreed_direction,
    big_ratio_flags,
    compute_candle_features,
)
from engine_v2.features.fibonacci import DEFAULT_FIB_LEVELS, create_fib_retracement
from engine_v2.patterns.imbalance import has_unfilled_imbalance, iter_unfilled_imbalances
from engine_v2.patterns.institutional_pattern import (
    MULTI_OPP_RANK,
    SINGLE_OPP_RANK,
    classify_ics,
    classify_ip,
    leg_variants,
)
from engine_v2.zones.fib_tracker import FibState
from engine_v2.zones.poi_zones import (
    TIEBREAK_IC_CANDLE_TYPE as CANDLE_TYPE,
    TIEBREAK_MOST_RECENT_BEFORE_IMBALANCE as MOST_RECENT,
    ICCandidateRecord,
    POIConfig,
    derive_ic_candidates,
    derive_poi_zones,
    fib_zone_bounds,
    find_ic_variant_candidates,
    ic_touches_zone,
    immediate_unfilled_imbalance_first_c2_idx,
    select_ic_variants,
    select_ic,
    select_ic_records,
)
from engine_v2.tests._cross_fib_limits import NO_P
from engine_v2.zones.cross_cycle_fib import ICReference

U, D, Z, S = 1, -1, 0, AGREED_SPLIT
PIP = 0.0001
PARAMS = CandleParams()          # every frame's candle params (no per-TF params since PLAN_U U2)
# The fixture frames are too short for the rolling floor's window (90 pinbars), so each carries an explicit floor
# through the `body_floor` seam: U1's fixed per-TF floors, in pips (PLAN_U §8 A5).
_FIXTURE_FLOOR_PIPS = {"H1": 2.2, "M15": 1.0}


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------

def _variants(seq, ic, *, sd=1, bos=0, cts=None, cap=3):
    a = np.array(seq)
    return leg_variants(a, ic, sd, bos_anchor_idx=bos, cts_anchor_idx=len(seq) - 1 if cts is None else cts, cap=cap)


_SHAPE = {"M": (0.9, 0.05, 0.05), "N": (0.5, 0.25, 0.25), "P": (0.2, 0.7, 0.1)}


def _ohlc(o, kind, d, r_pips):
    """A candle opening at `o`: M maru (body 90 % of the range), N normal (50 %),
    P pinbar (20 %, long open-side wick), Z true doji (o == c)."""
    r = r_pips * PIP
    if kind == "Z":
        return o, o + r / 2, o - r / 2, o
    body, open_wick, close_wick = _SHAPE[kind]
    c = o + d * body * r
    if d == 1:
        return o, c + close_wick * r, o - open_wick * r, c
    return o, o + open_wick * r, c - close_wick * r, c


_PREFIX = tuple(("M", U if k % 2 == 0 else D, 10) for k in range(6))


def _frame(specs, *, prefix=_PREFIX, start=0.6000, timeframe="H1"):
    """Candles from specs (kind, dir, range pips[, gap pips]) or ("raw", o, h, l, c); each opens at the previous
    close + gap, so a gapless candle's volume direction equals its candle direction. `prefix` = the default 6
    marus of 10 pips (U/D alternating, last D) → the big-ratio reference at the pattern is 10 pips."""
    rows, c_prev = [], start
    for sp in list(prefix) + list(specs):
        if sp[0] == "raw":
            o, h, l, c = sp[1:]
        else:
            kind, d, r = sp[:3]
            gap = sp[3] if len(sp) > 3 else 0.0
            o, h, l, c = _ohlc(c_prev + gap * PIP, kind, d, r)
        rows.append({"o": o, "h": h, "l": l, "c": c})
        c_prev = c
    df = pd.DataFrame(rows)
    df.insert(0, "time", pd.date_range("2026-01-05", periods=len(df), freq="h", tz="UTC"))
    df["volume"] = 1.0
    df.attrs["pair"] = "NZD_USD"
    return apply_candle_classification(df, timeframe=timeframe,
                                       body_floor=np.full(len(df), _FIXTURE_FLOOR_PIPS[timeframe] * PIP)).df


N_PREFIX = 6


def _ip(specs, ic, *, prefix=None, bos=N_PREFIX, cts=None, params=PARAMS, sd=1, cap=3):
    """The IP of the IC at pattern position `ic` (0 = the first spec)."""
    df = _frame(specs) if prefix is None else _frame(specs, prefix=prefix)
    n_pre = len(df) - len(specs)
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    return classify_ip(
        df, n_pre + ic, sd, bos_anchor_idx=(n_pre if bos == N_PREFIX else bos),
        cts_anchor_idx=len(df) - 1 if cts is None else cts, agreed=agreed, cap=cap, params=params,
    ), n_pre


def _fib_over(df, bos, cts, zone_lo, zone_hi):
    """A buy fib (sd +1) on [bos, cts] whose 61.8–80 zone is exactly [zone_lo, zone_hi]."""
    r = (zone_hi - zone_lo) / 0.182
    cts_price = zone_hi + 0.618 * r
    bos_price = cts_price - r
    fib = create_fib_retracement(anchor_high=cts_price, anchor_low=bos_price, direction=1, levels=DEFAULT_FIB_LEVELS)
    return FibState(structure_id=0, cycle_id=0, struct_direction=1, bos_idx=bos, bos_price=bos_price, cts_idx=cts,
                    cts_price=cts_price, active=True, locked=False, fib=fib)


def _far_gap(start, end=None):
    """A buy imbalance instance far below every price — never filled."""
    return ImbalanceInstance(start_idx=start, end_idx=start if end is None else end, direction=1,
                             gap_top=0.5000, gap_bottom=0.4990, gap_size=0.0010)


def _filled_gap(df, start, fill_idx):
    """A buy instance at `start` that candle `fill_idx` two-stroke-fills: an EARLIER candle in `(start, fill_idx)`
    arms stroke 1, `fill_idx`'s close ≥ the gap top (= that close) is stroke 2 — the strokes on separate candles
    (PLAN_S step 2), so the gap is filled AT `fill_idx`, not before (asserted)."""
    top = float(df.loc[fill_idx, "c"])
    bottom = float(df.loc[fill_idx, "l"]) - 0.00001
    inst = ImbalanceInstance(start_idx=start, end_idx=start, direction=1, gap_top=top, gap_bottom=bottom,
                             gap_size=top - bottom)
    assert (inst.is_filled(df, fill_idx, IMBALANCE_FILL_THRESHOLD)
            and not inst.is_filled(df, fill_idx - 1, IMBALANCE_FILL_THRESHOLD))
    return inst


def _bos_gap(bos):
    """A never-filled sd gap AT the BOS anchor (PLAN_S step 3): every IC candidate after it has a prior gap that stays
    unfilled, so Step 1B (the prior-imbalance preference) passes them all and decides nothing — the fixtures built to
    pin Steps 1–3 stay neutral to it. It touches no other IC read: condition 3, the retired condition 3, the
    most-recent-before-imbalance reference and the POI sweep all read gaps AFTER a candidate (≥ the BOS anchor)."""
    return _far_gap(bos)


# A hand-built POI meta's Step 1B keys (PLAN_S step 3) when the test is not about 1B: no candidate passed (the
# fallback) — the hovers add nothing (`prior_imbalance_narrowed` False).
NO_1B_META = {"prior_imbalance_outcome": "fallback_no_passer", "prior_imbalance_first_c2_idx": None,
              "prior_imbalance_passer_count": 0, "ic_candidate_count": 1,
              "prior_imbalance_outranked_ic_idx": None, "prior_imbalance_outranked_ip_rank": None}


def _select(df, bos, cts, imbalances, *, zone=(0.5, 0.7), neutral_1b=True, **kw):
    """`select_ic` on a buy fib `[bos, cts]` with `imbalances`. `neutral_1b` (PLAN_S step 3): `_bos_gap(bos)` is added
    and the selection asserted 1B-neutral (every IC candidate passes); the Step 1B tests pass `neutral_1b=False`."""
    df.attrs["imbalances"] = ([_bos_gap(bos)] if neutral_1b else []) + list(imbalances)
    kw.setdefault("ic_reference", ICReference.NONE)
    sel = select_ic(df, _fib_over(df, bos, cts, *zone), POIConfig(), **kw)
    if neutral_1b:
        assert sel.prior_imbalance_passer_count == sel.ic_candidate_count, (
            "[test] the fixture is not neutral to Step 1B", sel.prior_imbalance_passer_count, sel.ic_candidate_count)
    return sel


# ---------------------------------------------------------------------------
# the agreed direction (V1a) + the frame's params
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("direction, vol_dir, agreed", [
    (1, 1, 1), (1, 0, 1), (-1, -1, -1), (-1, 0, -1),       # agreed / one of them 0
    (1, -1, AGREED_SPLIT), (-1, 1, AGREED_SPLIT),          # opposite → a split candle
    (0, 1, 1), (0, -1, -1),                                # a volume-only doji
    (0, 0, 0),                                             # a true doji
])
def test_agreed_direction_table(direction, vol_dir, agreed):
    assert int(agreed_direction(direction, vol_dir)) == agreed
    assert list(agreed_direction(np.array([direction] * 3), np.array([vol_dir] * 3))) == [agreed] * 3


def test_qualified_rule_is_the_agreed_direction_incl_the_volume_only_doji():
    """`wave_candles._is_qualified` = the agreed direction == the required one (PLAN_V 8c, 2026-10-28 — the user:
    "Apply it"). Until then it ALSO required the candle direction (PLAN_H Q-W kept the old rule for wave candles + WVMI;
    this test pinned that equality): the only cell that changes is the volume-only doji, qualified in its vol_dir. A
    split candle never qualifies; a frame without `vol_dir` reads vol 0 (the candle direction decides)."""
    from engine_v2.zones.wave_candles import _is_qualified
    grid = [(d, v) for d in (-1, 0, 1) for v in (-1, 0, 1)]
    df = pd.DataFrame({"direction": [d for d, _ in grid], "vol_dir": [v for _, v in grid]})
    no_vol = df[["direction"]]
    qualified_in = {(1, 1): 1, (1, 0): 1, (-1, -1): -1, (-1, 0): -1,     # direction, vol the same or 0
                    (0, 1): 1, (0, -1): -1,                              # the volume-only doji (new in 8c)
                    (0, 0): 0}                                           # a true doji: agreed 0 (no caller asks 0)
    for i, (d, v) in enumerate(grid):
        for req in (-1, 0, 1):
            assert _is_qualified(df, i, req) == (qualified_in.get((d, v)) == req), (d, v, req)
            assert _is_qualified(no_vol, i, req) == (d == req), (d, req)


def test_classification_stamps_the_frame_timeframe_and_it_survives_slicing():
    df = _frame([("M", U, 10)])
    assert df.attrs["timeframe"] == "H1"
    m15 = _frame([("M", U, 10)], timeframe="M15")
    assert m15.attrs["timeframe"] == "M15"
    # the sub-slice shape (iloc → reset_index → compute_imbalance) and a lens copy keep it
    from engine_v2.patterns.imbalance import compute_imbalance
    sub = compute_imbalance(m15.iloc[2:].reset_index(drop=True))
    assert sub.attrs["timeframe"] == "M15" and m15.copy().attrs["timeframe"] == "M15"


def test_prepare_lower_tf_data_stamps_m15():
    from engine_v2.multitf.data_bridge import prepare_lower_tf_data
    raw = _frame([("M", U, 10)])[["time", "o", "h", "l", "c", "volume"]].copy()
    raw.attrs = {"pair": "NZD_USD"}
    assert prepare_lower_tf_data(raw).attrs["timeframe"] == "M15"


def test_select_ic_fails_loudly_on_an_unstamped_frame():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10)])
    del df.attrs["timeframe"]
    with pytest.raises(KeyError):
        _select(df, 6, 8, [_far_gap(8)])


def test_unknown_timeframe_cap_raises():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10)])
    df.attrs["timeframe"] = "M5"        # no M5 cap until the M5 lens (PLAN_H §8.1)
    with pytest.raises(KeyError):
        _select(df, 6, 8, [_far_gap(8)])


def test_big_ratio_flags_is_classify_big_flags_per_candle():
    df = _frame([("M", U, 7), ("N", D, 4), ("M", U, 12), ("P", D, 3), ("M", U, 5)])
    for i in range(len(df)):
        got = big_ratio_flags(float(df.loc[i, "candle_len"]), float(df.loc[i, "prior_maru_max_len_as0"]), PARAMS)
        if got is None:
            assert df.loc[i, "big_ratio_as0"] == 0.0 and not df.loc[i, "is_big_maru_as0"]
            continue
        assert (got[0], bool(got[1]), bool(got[2])) == (
            df.loc[i, "big_ratio_as0"], bool(df.loc[i, "is_big_maru_as0"]), bool(df.loc[i, "is_big_normal_as0"]))


def test_big_ratio_is_rounded_before_the_thresholds():
    assert big_ratio_flags(0.000649, 0.001, PARAMS) == (0.65, True, True)      # 0.649 → 0.65 ≥ 0.65 (big maru)
    assert big_ratio_flags(0.000644, 0.001, PARAMS) == (0.64, False, True)
    assert big_ratio_flags(0.0005, 0.0, PARAMS) is None                        # no prior maru → no flag


def test_iter_unfilled_imbalances_is_has_unfilled_imbalance():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10)])
    insts = [_far_gap(7), _filled_gap(df, 8, 10), _far_gap(9, 10),
             ImbalanceInstance(start_idx=8, end_idx=8, direction=-1, gap_top=0.70, gap_bottom=0.69, gap_size=0.01)]
    df.attrs["imbalances"] = insts
    seen = 0
    for lo in range(6, 11):
        for hi in range(lo, 11):
            for direction in (None, 1, -1):
                for at in (None, 8, 10):
                    got = list(iter_unfilled_imbalances(df, lo, hi, 10, 0.70, direction=direction, evaluated_at=at))
                    assert has_unfilled_imbalance(df, lo, hi, 10, 0.70, direction=direction,
                                                  evaluated_at=at) == bool(got)
                    seen += bool(got)
    assert seen > 10
    assert list(iter_unfilled_imbalances(df, 7, 10, 10, direction=1, evaluated_at=None)) == [insts[0], insts[2]]


# ---------------------------------------------------------------------------
# legs (structure only — `leg_variants`)
# ---------------------------------------------------------------------------

def test_ic_must_be_the_last_opp_candle():
    assert _variants([U, D, D, U], 1)[3] == "ic_not_last_opp"
    assert _variants([U, D, Z, D, U], 1)[3] == "ic_not_last_opp"            # a doji then opp
    assert _variants([U, D, D, U], 2)[0]                                     # the last one is


def test_no_continuation_after_a_split_or_only_dojis_to_the_cts():
    assert _variants([U, D, S, U], 1)[3] == "no_continuation"
    assert _variants([U, D, Z, Z], 1)[3] == "no_continuation"


def test_a_split_candle_breaks_the_initial_run():
    variants = _variants([U, S, U, D, U], 3)[0]
    assert {v.initial for v in variants} == {(2,)}


def test_doji_after_the_ic_joins_the_continuation_and_makes_it_multi():
    (v,) = _variants([U, D, Z, U, D], 1)[0]
    assert v.continuation == (2, 3)


def test_caps_initial_most_recent_continuation_first():
    variants, _, confirmed, _ = _variants([U, U, U, U, D, U, U, U, U], 4)
    main = [v for v in variants if not v.only_3d]
    assert [v.initial for v in main] == [(1, 2, 3)] and main[0].continuation == (5, 6, 7)
    assert confirmed == 7                                   # the run reached the cap: its last candle


@pytest.mark.parametrize("seq, cts, cont, confirmed", [
    ([U, D, U, U, D], None, (2, 3), 4),                     # shorter than the cap → the next candle
    ([U, D, U, U, U], 3, (2, 3), 4),                        # cut at the CTS anchor (a member) → the next candle
    ([U, D, U, Z, D], None, (2,), 4),                       # E1-trimmed end doji, below the cap → after the doji
    ([U, D, U, U, Z, U], None, (2, 3), 4),                  # E1 at the cap (3464–3466): the doji closes the leg
])
def test_continuation_cut_trim_and_pattern_confirmed_idx(seq, cts, cont, confirmed):
    variants, _, got_confirmed, _ = _variants(seq, 1, cts=cts)
    assert {v.continuation for v in variants} == {cont}
    assert got_confirmed == confirmed


def test_a_true_doji_inside_the_initial_run_never_breaks_it():
    assert [v.initial for v in _variants([U, Z, U, D, U], 3)[0] if not v.only_3d] == [(0, 1, 2)]


def test_initial_cut_at_the_bos_anchor_which_is_a_member():
    variants = _variants([U, U, U, D, U], 3, bos=1)[0]
    assert [v.initial for v in variants if not v.only_3d] == [(1, 2)]
    assert _variants([U, D, D, U], 2, bos=1)[3] == "initial_before_bos_anchor"


def test_no_initial_candle_before_the_opp_run():
    assert _variants([S, D, U], 1)[3] == "no_initial_candle"
    assert _variants([D, U], 0)[3] == "no_initial_candle"


def test_e1_trims_a_doji_off_the_initial_start():
    assert {v.initial for v in _variants([Z, U, D, U], 2)[0]} == {(1,)}
    # ↑ ↑ ⊖ ↑ ↑ · opp → ↑ ↑ (the cap window [⊖ ↑ ↑], then the trim — E1-confirm)
    assert [v.initial for v in _variants([U, U, Z, U, U, D, U], 5)[0] if not v.only_3d] == [(3, 4)]


def test_a_continuation_of_only_dojis_within_the_cap_fails():
    assert _variants([U, D, Z, Z, Z, U], 1)[3] == "continuation_no_sd_candle"


def test_the_opp_run_is_never_cut_and_an_inner_doji_stays_in_it():
    for v in _variants([U, D, D, D, U], 3)[0]:
        assert v.opp == (1, 2, 3)
    for v in _variants([U, D, Z, D, U], 3)[0]:
        assert v.opp == (1, 2, 3)                           # P6c: the doji makes the opp leg multi


def test_junction_doji_is_tried_in_each_leg_and_never_a_3d_initial():
    variants, rule_ab, _, _ = _variants([U, Z, D, U], 2)
    assert sorted((v.placement, v.initial, v.opp, v.only_3d) for v in variants) == [
        (0, (0,), (1, 2), False), (1, (0, 1), (2,), False)]       # no cap-1 (1,) — a doji
    assert rule_ab == 1


def test_junction_at_the_cap_slides_the_initial_window():
    variants, rule_ab, _, _ = _variants([U, U, U, Z, D, U], 4)
    assert {v.initial for v in variants if v.placement == 1 and not v.only_3d} == {(1, 2, 3)}
    assert rule_ab == 0


def test_two_junction_dojis_give_every_split_and_the_initial_keeps_an_sd_candle():
    variants = _variants([U, Z, Z, D, U], 3)[0]
    assert sorted({(v.placement, v.opp) for v in variants if not v.only_3d}) == [
        (0, (1, 2, 3)), (1, (2, 3)), (2, (3,))]
    # 1 initial candle + 3 junction dojis at cap 3: placing all 3 leaves no sd candle in the window
    assert {v.placement for v in _variants([U, Z, Z, Z, D, U], 4)[0]} == {0, 1, 2}


def test_d3c_cap1_initial_is_offered_next_to_the_cap3():
    variants = _variants([U, U, D, U], 2)[0]
    assert sorted((v.initial, v.only_3d) for v in variants) == [((0, 1), False), ((1,), True)]


# ---------------------------------------------------------------------------
# ranks (candle frames)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("specs, ic, rank", [
    ([("M", U, 10), ("M", D, 6), ("M", U, 10)], 1, "1A.i"),
    ([("M", U, 5), ("M", D, 4), ("M", U, 10)], 1, "1B.i"),       # a maru initial, not big (0.5 < 0.65)
    ([("M", U, 10), ("N", D, 6), ("M", U, 10)], 1, "2A.i"),
    ([("N", U, 10), ("M", D, 6), ("M", U, 10)], 1, "2B.i"),
    ([("N", U, 10), ("N", D, 6), ("M", U, 10)], 1, "2C.i"),
    ([("M", U, 10), ("P", D, 6), ("M", U, 10)], 1, "3A.i"),
    ([("N", U, 10), ("P", D, 6), ("M", U, 10)], 1, "3B.i"),
    ([("M", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 2, "3C.i"),
    ([("N", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 2, "3D.i"),
    ([("N", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 6), ("M", U, 6)], 2, "3D.ii"),
    ([("M", U, 6), ("M", U, 6), ("M", D, 6), ("M", U, 10)], 2, "1A.ii"),
    ([("M", U, 10), ("M", D, 6), ("M", U, 6), ("M", U, 6)], 1, "1A.iii"),
    ([("M", U, 6), ("M", U, 6), ("M", D, 6), ("M", U, 6), ("M", U, 6)], 2, "1A.iv"),
    ([("M", U, 10), ("M", D, 6), ("Z", 0, 2), ("M", U, 10)], 1, "1A.iii"),   # a doji after the IC: multi
    ([("M", U, 10), ("P", D, 3), ("P", D, 3), ("M", U, 10)], 2, "3C.i"),     # P8a: a pinbar-type opp stack
])
def test_rank_table(specs, ic, rank):
    res, _ = _ip(specs, ic)
    assert res.ip_rank == rank, (res.reason, res.detail)


def test_rank_table_constants_cover_every_listed_rank():
    assert sorted(set(SINGLE_OPP_RANK.values()) | set(MULTI_OPP_RANK.values())) == [
        "1A", "1B", "2A", "2B", "2C", "3A", "3B", "3C", "3D"]


@pytest.mark.parametrize("specs, ic, reason", [
    ([("P", U, 10), ("M", D, 6), ("M", U, 10)], 1, "initial_fails"),            # N2: a big pinbar is not big_normal
    ([("N", U, 4.8), ("M", D, 6), ("M", U, 10)], 1, "initial_fails"),          # a normal under 0.5: unlisted
    ([("M", U, 10), ("M", D, 6), ("N", U, 20)], 1, "continuation_not_big_maru"),  # N2: big normal ≠ big maru
    ([("M", U, 10), ("M", D, 6), ("M", U, 5)], 1, "continuation_not_big_maru"),   # a maru under 0.65
    ([("P", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 2, "initial_fails_multi_opp"),
])
def test_no_pattern(specs, ic, reason):
    res, _ = _ip(specs, ic)
    assert res.ip_rank is None and res.reason == reason


def test_continuation_body_must_be_strictly_greater_float_exact():
    """Equal bodies (|0.60040 − 0.60100| on both legs, exact in float) fail; one tenth of a pip more passes."""
    ic = ("raw", 0.60100, 0.60105, 0.60035, 0.60040)
    equal, _ = _ip([("M", U, 10), ic, ("raw", 0.60040, 0.60105, 0.60035, 0.60100)], 1)
    assert equal.reason == "continuation_body_not_greater"
    more, _ = _ip([("M", U, 10), ic, ("raw", 0.60040, 0.60106, 0.60035, 0.60101)], 1)
    assert more.ip_rank == "1A.i"


_SMALL = tuple(("M", U if k % 2 == 0 else D, 2.5) for k in range(6))
_TINY_CONT = [("M", U, 2.5), ("P", D, 1), ("M", U, 1.2), ("M", U, 1.2)]   # 6 initial, 7 IC, 8..9 the continuation


def _ip_with_floor(floor_at):
    """The IC 7 of `_TINY_CONT` with the frame's `pinbar_body_floor` overridden at {idx: floor} (NaN = no floor)."""
    df = _frame(_TINY_CONT, prefix=_SMALL)
    for i, f in floor_at.items():
        df.loc[i, "pinbar_body_floor"] = f
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    return classify_ip(df, 7, 1, bos_anchor_idx=6, cts_anchor_idx=9, agreed=agreed, cap=3, params=PARAMS)


def test_stacks_use_the_frame_body_floor():
    """Two tiny up marus stack to a 90 % body of 2.16 pips — under the frame's 2.2-pip floor → a pinbar (not
    big_maru). Without the floor the same stack is a big maru and the pattern passes (the floor is what fails it)."""
    res, _ = _ip(_TINY_CONT, 1, prefix=_SMALL)
    assert res.reason == "continuation_not_big_maru" and res.detail["continuation_type"] == "pinbar"
    no_floor = _ip_with_floor({8: np.nan, 9: np.nan})
    assert no_floor.ip_rank == "3A.iii"


def test_a_stack_takes_the_floor_of_its_last_candle():
    """PLAN_U §3.3: the continuation stack 8..9 is judged against candle 9's floor (the moment the leg is
    complete), never candle 8's."""
    assert _ip_with_floor({8: 0.00022, 9: np.nan}).ip_rank == "3A.iii"                 # the last has none → maru
    late = _ip_with_floor({8: np.nan, 9: 0.00022})                                    # the last has 2.2 → pinbar
    assert late.reason == "continuation_not_big_maru" and late.detail["continuation_type"] == "pinbar"


def test_big_ratio_reference_is_at_the_pattern_anchor():
    """A 20-pip initial maru: the continuation (8 pips) is big against the 10-pip marus before the PATTERN's
    first candle (0.8), not against a reference that includes the initial leg (0.4)."""
    res, n = _ip([("M", U, 20), ("N", D, 6), ("M", U, 8)], 1)
    assert res.ip_rank == "2A.i" and res.pattern_anchor_idx == n


def test_d3c_reference_moves_with_the_cap1_anchor():
    """The cap-3 initial (5, 6) is measured against the 20-pip maru (ratio 0.4 → the continuation fails); the D3c
    cap-1 initial (6,) against the five 5-pip marus before IT → a big normal and a big continuation → 3D.i."""
    prefix = (("M", D, 20), ("M", U, 5), ("M", D, 5), ("M", U, 5), ("M", D, 5))
    res, n = _ip([("M", U, 5), ("N", U, 5), ("M", D, 3), ("M", D, 3), ("M", U, 8)], 3, prefix=prefix)
    assert res.ip_rank == "3D.i" and res.pattern_anchor_idx == n + 1


def test_d3c_3c_beats_3d_and_3d_when_the_stack_fails():
    both, n = _ip([("M", U, 10), ("N", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 3)
    assert both.ip_rank == "3C.ii" and both.pattern_anchor_idx == n
    only_3d, n = _ip([("P", U, 10), ("N", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 3)
    assert only_3d.ip_rank == "3D.i" and only_3d.pattern_anchor_idx == n + 1


def test_cap1_only_for_3d_a_2a_ii_stays_ii():
    res, n = _ip([("M", U, 6), ("M", U, 6), ("N", D, 6), ("M", U, 10)], 2)
    assert res.ip_rank == "2A.ii" and res.ip_leg_candle_counts == "2-1-1"


def test_junction_best_placement_wins_over_rule_ab():
    """At the cap (rule A/B → the doji to opp = 3C.ii) the doji in the initial leg slides the window and gives
    1A.ii — the better pattern wins (J1)."""
    res, n = _ip([("M", U, 6), ("M", U, 6), ("M", U, 6), ("Z", 0, 2), ("M", D, 6), ("M", U, 10)], 4)
    assert res.ip_rank == "1A.ii" and res.ip_leg_candle_counts == "3-1-1" and res.pattern_anchor_idx == n + 1


@pytest.mark.parametrize("specs, ic, counts", [
    # below the cap: rule A/B gives the doji to the initial leg
    ([("M", U, 6), ("M", U, 6), ("Z", 0, 2), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 4, "3-2-1"),
    # at the cap: to the opp leg
    ([("M", U, 6), ("M", U, 6), ("M", U, 6), ("Z", 0, 2), ("M", D, 3), ("M", D, 3), ("M", U, 10)], 5, "3-3-1"),
])
def test_full_tie_rule_ab(specs, ic, counts):
    res, _ = _ip(specs, ic)
    assert res.ip_rank == "3C.ii" and res.ip_leg_candle_counts == counts


def test_classify_ics_batches_and_keeps_order():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("N", D, 6), ("M", U, 10), ("P", D, 6), ("M", U, 10)])
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    got = classify_ics(df, [11, 7, 9], 1, bos_anchor_idx=6, cts_anchor_idx=12, agreed=agreed, cap=3, params=PARAMS)
    assert [(r.ic_idx, r.ip_rank) for r in got] == [(11, "3A.i"), (7, "1A.i"), (9, "2A.i")]


# ---------------------------------------------------------------------------
# selection (select_ic)
# ---------------------------------------------------------------------------

def test_fib_zone_bounds_is_the_fib_price_formula():
    df = _frame([("M", U, 10)])
    fib = _fib_over(df, 0, 6, 0.6, 0.61)
    lo, hi = fib_zone_bounds(fib.fib.anchor_high, fib.fib.anchor_low, 1, POIConfig())
    assert (lo, hi) == (min(fib.fib.price_at_pct(61.8), fib.fib.price_at_pct(80.0)),
                        max(fib.fib.price_at_pct(61.8), fib.fib.price_at_pct(80.0)))
    assert lo == pytest.approx(0.6) and hi == pytest.approx(0.61)


@pytest.mark.parametrize("h, l, touches", [
    (0.60, 0.59, True),      # h == zone_lo
    (0.62, 0.61, True),      # l == zone_hi
    (0.5999, 0.59, False),
    (0.62, 0.6101, False),
    (0.605, 0.604, True),
])
def test_touch_is_inclusive_at_both_edges(h, l, touches):
    assert ic_touches_zone(h, l, 0.60, 0.61) is touches


def test_best_rank_wins_over_three_candidates():
    df = _frame([("M", U, 10), ("P", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10), ("N", D, 6), ("M", U, 10)])
    sel = _select(df, 6, 12, [_far_gap(8), _far_gap(10), _far_gap(12)])     # each IC's immediate gap (PLAN_P)
    assert [(c.ic_idx, c.pattern.ip_rank) for c in sel.ic_candidates] == [(7, "3A.i"), (9, "1A.i"), (11, "2A.i")]
    assert sel.pick.ic_idx == 9 and sel.tiebreak is None


def test_shape_breaks_a_rank_tie_before_any_tiebreaker():
    """1A.i (the NEWEST) beats 1A.ii and 1A.iii: the order is the rank letter, then the shape — a selector that
    compared the letter only would tie all three and the tiebreak rules would take the OLDEST (7: every candidate
    has its immediate gap, so the most recent before the imbalance is the oldest — PLAN_P)."""
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6),
                 ("M", U, 10)])
    sel = _select(df, 6, 13, [_far_gap(8), _far_gap(11), _far_gap(13)])
    assert [(c.ic_idx, c.pattern.ip_rank) for c in sel.ic_candidates] == [(7, "1A.iii"), (10, "1A.ii"), (12, "1A.i")]
    assert sel.pick.ic_idx == 12 and sel.tiebreak is None


def test_touch_filters_the_pick_and_misses_are_listed_only_on_request():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("N", D, 6), ("M", U, 10)])
    lo = float(df.loc[7, "h"]) + 0.00001             # a zone touching IC 9 (2A) but not IC 7 (1A, lower)
    hi = float(df.loc[9, "h"])
    assert float(df.loc[9, "l"]) <= hi
    sel = _select(df, 6, 10, [_far_gap(10)], zone=(lo, hi))
    assert [c.ic_idx for c in sel.ic_candidates] == [9] and sel.pick.ic_idx == 9
    full = _select(df, 6, 10, [_far_gap(10)], zone=(lo, hi), classify_all=True)
    assert [(c.ic_idx, c.touches_zone, c.pattern.ip_rank) for c in full.checks] == [
        (7, False, "1A.i"), (9, True, "2A.i")]
    assert full.pick.ic_idx == 9


def test_volume_only_doji_is_a_candidate_and_a_split_candle_is_not():
    # 7: a volume-only doji (gaps 3 pips down, o == c); 9: a split candle (a down candle closing above 8's close)
    df = _frame([("M", U, 10), ("Z", 0, 2, -3), ("M", U, 10), ("M", D, 3, 5), ("M", U, 10)])
    assert (int(df.loc[7, "direction"]), int(df.loc[7, "vol_dir"])) == (0, -1)
    assert (int(df.loc[9, "direction"]), int(df.loc[9, "vol_dir"])) == (-1, 1)
    df.attrs["imbalances"] = [_far_gap(8), _far_gap(10)]                 # 7's immediate gap 8 (PLAN_P)
    fib = _fib_over(df, 6, 10, 0.5, 0.7)
    assert find_ic_variant_candidates(df, fib, POIConfig()) == [9]    # the V path: candle direction
    sel = select_ic(df, fib, POIConfig(), classify_all=True, ic_reference=ICReference.NONE)
    assert [c.ic_idx for c in sel.checks] == [7]                   # VD: the agreed direction
    assert sel.pick.ic_idx == 7 and sel.pick.ip_rank == "3A.i"        # a doji IC is a pinbar


def _tb2_frame():
    # ICs 7, 9, 11 — all 1A.i with maru ICs (a full rank + candle-type tie); each IC's continuation is ONE candle, so a
    # gap candle at 8 / 10 / 12 is IMMEDIATELY after the IC before it (IC condition 3 since PLAN_P)
    return _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10)])


def test_most_recent_before_imbalance_ic_may_be_the_reference_c1():
    """7 has no gap immediately after it (8, 9 empty) → it fails IC condition 3 (PLAN_P; its later gaps would have
    passed the retired one); 9 and 11 are tied; the reference = the earliest unfilled gap after 9 (first c2 10, IC 9
    is its c1) → 9."""
    df = _tb2_frame()
    sel = _select(df, 6, 12, [_far_gap(10), _far_gap(12)])
    assert [(c.ic_idx, c.immediate_imbalance_first_c2_idx, c.has_unfilled_imbalance_after) for c in sel.checks] == [
        (7, None, True), (9, 10, True), (11, 12, True)]
    assert [(c.ic_idx, c.pattern.ip_rank) for c in sel.ic_candidates] == [(9, "1A.i"), (11, "1A.i")]
    assert sel.pick.ic_idx == 9 and sel.tiebreak == (MOST_RECENT, 11, 2, 10)


def test_most_recent_before_imbalance_excludes_ics_at_or_after_the_reference_first_c2():
    df = _tb2_frame()
    sel = _select(df, 6, 12, [_far_gap(11), _far_gap(12)])
    assert sel.pick.ic_idx == 9 and sel.tiebreak == (MOST_RECENT, 11, 2, 11)


def test_a_filled_gap_is_neither_immediate_nor_the_reference():
    df = _tb2_frame()
    sel = _select(df, 6, 12, [_filled_gap(df, 8, 10), _far_gap(10), _far_gap(12)])
    assert [c.immediate_imbalance_first_c2_idx for c in sel.checks] == [None, 10, 12]    # 7's gap 8 filled
    assert [c.ic_idx for c in sel.ic_candidates] == [9, 11]                               # → 7 fails condition 3
    assert sel.pick.ic_idx == 9 and sel.tiebreak == (MOST_RECENT, 11, 2, 10)
    unfilled = _select(_tb2_frame(), 6, 12, [_far_gap(8), _far_gap(10), _far_gap(12)])
    assert unfilled.pick.ic_idx == 7 and unfilled.tiebreak == (MOST_RECENT, 11, 3, 8)        # all three pass → oldest


def test_no_gap_straddles_an_ic():
    """Structural (an IC is never an sd c2): a hand-built instance that would straddle one fails loudly."""
    df = _tb2_frame()
    with pytest.raises(AssertionError, match="straddles the IC 7"):
        _select(df, 6, 12, [_far_gap(7, 8), _far_gap(12)])


def _type_frame():
    # three 3C.i patterns (the IC type does not change a multi-opp rank): ICs 8 maru, 11 pinbar, 14 normal
    return _frame([("M", U, 10), ("M", D, 3), ("M", D, 3),
                   ("M", U, 10), ("M", D, 3), ("P", D, 5),
                   ("M", U, 10), ("M", D, 3), ("N", D, 5), ("M", U, 10)])


def test_ic_candle_type_maru_over_normal_over_pinbar():
    """Every IC has an unfilled gap immediately after it (9 / 12 / 15): the maru IC wins although it is the OLDEST;
    the runner-up = the most recent IC of the best LOSING type — the normal (14), not the pinbar (11)."""
    df = _type_frame()
    sel = _select(df, 6, 15, [_far_gap(9), _far_gap(12), _far_gap(15)])
    picks = [(c.ic_idx, c.pattern.ip_rank) for c in sel.ic_candidates if c.pattern.ip_rank]
    assert picks == [(8, "3C.i"), (11, "3C.i"), (14, "3C.i")]
    assert [str(df.loc[i, "candle_type"]) for i, _ in picks] == ["maru", "pinbar", "normal"]
    assert sel.pick.ic_idx == 8 and sel.tiebreak == (CANDLE_TYPE, 14, 3, None)


# ---------------------------------------------------------------------------
# the immediate unfilled imbalance — IC condition 3 since PLAN_P (until then the first tiebreak rule, PLAN_H §6
# TBU-1 … TBU-5; the window and the test are the same — `immediate_unfilled_imbalance_first_c2_idx`)
# ---------------------------------------------------------------------------

def test_only_the_immediate_imbalance_ics_are_ic_candidates():
    """Only 14 (a normal) has an unfilled gap immediately after it (15): the maru 8 and the pinbar 11 fail IC
    condition 3 although the gap 15 is after them (the retired condition 3 — `has_unfilled_imbalance_after` — passes
    for all three): 14 is the ONLY IC candidate, picked with no tiebreak (until PLAN_P: the tie of three, broken by
    the immediate-unfilled-imbalance tiebreaker)."""
    sel = _select(_type_frame(), 6, 15, [_far_gap(15)])
    assert [(c.ic_idx, c.has_unfilled_imbalance_after, c.is_ic_candidate) for c in sel.checks if c.ic_idx in
            (8, 11, 14)] == [(8, True, False), (11, True, False), (14, True, True)]
    assert sel.pick.ic_idx == 14 and sel.tiebreak is None


def test_the_candle_type_runs_over_the_ic_candidates_only():
    """11 (pinbar) and 14 (normal) pass IC condition 3, 8 (maru) does not: the candle type picks 14 over 11 — a tie
    that included 8 would pick the maru."""
    sel = _select(_type_frame(), 6, 15, [_far_gap(12), _far_gap(15)])
    assert sel.pick.ic_idx == 14 and sel.tiebreak == (CANDLE_TYPE, 11, 2, None)


def _wide_frame():
    # ICs 9 / 13 / 17 — all 1A.iv maru, each with a 3-candle initial and continuation: IC + 1, IC + 2 are its
    # immediate window, IC + 3 is outside it (and before the next IC)
    return _frame([("M", U, 10)] * 3 + [("M", D, 6)] + [("M", U, 10)] * 3 + [("M", D, 6)] + [("M", U, 10)] * 3
                  + [("M", D, 6)] + [("M", U, 10)] * 3)


def test_the_users_sequence_imbalance1_ic1_ic2_imbalance2_imbalance3_ic3_imbalance4():
    """The user's example (`plans/plan_h_inputs/ip_tiebreaker_update_spec.md`): imbalance1 7, IC1 9, IC2 13,
    imbalance2 14, imbalance3 16, IC3 17, imbalance4 18. All unfilled: IC1 has no immediate gap → no IC candidate
    (PLAN_P; until then out at the immediate tiebreaker); IC2 / IC3 tied; the oldest is IC2, the earliest unfilled gap
    after it imbalance2 → IC2. Imbalance2 filled: IC2 fails condition 3 too → IC3, the only IC candidate."""
    sel = _select(_wide_frame(), 6, 20, [_far_gap(7), _far_gap(14), _far_gap(16), _far_gap(18)])
    assert [(c.ic_idx, c.pattern.ip_rank) for c in sel.ic_candidates] == [(13, "1A.iv"), (17, "1A.iv")]
    assert sel.pick.ic_idx == 13 and sel.tiebreak == (MOST_RECENT, 17, 2, 14)
    df = _wide_frame()
    # imbalance2 filled at 16 (15 arms it; at 15 alone — the candle right after the gap — no earlier candle could
    # arm it: separate candles, PLAN_S step 2); still before the CTS anchor 20, the condition-3 horizon
    filled = _select(df, 6, 20, [_far_gap(7), _filled_gap(df, 14, 16), _far_gap(16), _far_gap(18)])
    assert [c.ic_idx for c in filled.ic_candidates] == [17]
    assert filled.pick.ic_idx == 17 and filled.tiebreak is None


def test_no_immediate_gap_means_no_ic_candidate():
    """No IC has a gap at IC + 1 / IC + 2 (12 / 16 / 20 are each IC + 3): every IC fails condition 3 — no IC
    candidate, no IC (PLAN_P; until then all three went on and the most recent before the imbalance took 9), though
    the retired condition 3 passes for all three. Step 1A runs (no candidate in 61.8–80) and finds none either —
    condition 3 does not depend on the zone."""
    sel = _select(_wide_frame(), 6, 20, [_far_gap(12), _far_gap(16), _far_gap(20)])
    assert [(c.ic_idx, c.immediate_imbalance_first_c2_idx, c.has_unfilled_imbalance_after) for c in sel.checks] == [
        (9, None, True), (13, None, True), (17, None, True)]
    assert (sel.pick, sel.no_ic_reason, sel.ic_zone_band) == (None, "no_ic_candidate", "80-100")


@pytest.mark.parametrize("gap, want", [
    ((10, 10), 10),          # the gap candle at IC + 1 (the IC is the gap's c1)
    ((11, 12), 11),          # a merged gap whose FIRST gap candle is IC + 2 (its c3 is IC + 4) — TBU-2
    ((12, 12), None),        # the gap candle at IC + 3 (its c1 at IC + 2) — outside
])
def test_immediate_window_counts_the_first_gap_candle(gap, want):
    df = _wide_frame()
    df.attrs["imbalances"] = [_far_gap(*gap)]
    assert immediate_unfilled_imbalance_first_c2_idx(df, 9, _fib_over(df, 6, 20, 0.5, 0.7), POIConfig()) == want


def test_immediate_window_stops_at_the_cts_anchor():
    df = _wide_frame()
    df.attrs["imbalances"] = [_far_gap(11)]
    assert immediate_unfilled_imbalance_first_c2_idx(df, 9, _fib_over(df, 6, 10, 0.5, 0.7), POIConfig()) is None
    assert immediate_unfilled_imbalance_first_c2_idx(df, 9, _fib_over(df, 6, 11, 0.5, 0.7), POIConfig()) == 11


def test_immediate_window_counts_raw_candles_a_true_doji_takes_a_slot():
    """IC 7, a true doji at 8 (candle AND volume direction 0): the gap candle at 9 (IC + 2) counts, at 10 (IC + 3)
    it does not — no skipping the doji (TBU-5)."""
    df = _frame([("M", U, 10), ("M", D, 6), ("Z", 0, 2), ("M", U, 10), ("M", U, 10)])
    assert (int(df.loc[8, "direction"]), int(df.loc[8, "vol_dir"])) == (0, 0)
    fib = _fib_over(df, 6, 10, 0.5, 0.7)
    for gap, want in ((9, 9), (10, None)):
        df.attrs["imbalances"] = [_far_gap(gap)]
        assert immediate_unfilled_imbalance_first_c2_idx(df, 7, fib, POIConfig()) == want


def test_immediate_window_counts_only_sd_gaps():
    """A sell gap (never filled, far above every price) at IC + 1 is no immediate imbalance for a buy fib — IC
    condition 3's sd-strict test."""
    df = _wide_frame()
    df.attrs["imbalances"] = [ImbalanceInstance(start_idx=10, end_idx=10, direction=-1, gap_top=0.7010,
                                                gap_bottom=0.7000, gap_size=0.0010)]
    assert immediate_unfilled_imbalance_first_c2_idx(df, 9, _fib_over(df, 6, 20, 0.5, 0.7), POIConfig()) is None


def test_v_path_characterization():
    """The kept V30 / V60 / V90 path (X1) on a fixture: the candidate list and the variant dict (no direct test
    pinned them before landing A)."""
    df = _tb2_frame()
    df.attrs["imbalances"] = [_far_gap(10), _far_gap(12)]
    fib = _fib_over(df, 6, 12, float(df.loc[9, "l"]), float(df.loc[9, "h"]))
    cands = find_ic_variant_candidates(df, fib, POIConfig())
    assert cands == [7, 9, 11]
    # V30 = the MOST RECENT candidate overlapping >= 30 % (11); V60 / V90 the most recent at those (9)
    assert select_ic_variants(cands, df, fib, POIConfig()) == {9: ["V60", "V90"], 11: ["V30"]}


# ---------------------------------------------------------------------------
# the records, the gate, the export, the mirror
# ---------------------------------------------------------------------------

class _Tracker:
    def __init__(self, fibs):
        self.fibs = fibs

    def get_fibs_for_charting(self):
        return list(self.fibs)

    def record_history(self):
        return []                                  # a stub of final records: no pick history (PLAN_Y stage 2 S3)

    def ic_reference(self, fib_state, df, *, evaluated_at):
        return ICReference.NONE                    # PLAN_K A3 / A20 e: no IC reference — the condition passes


def _est(sid, cycle):
    from engine_v2.tests._event_factory import make_cts_established
    return make_cts_established(cts_anchor_idx=12, confirmed_at=12, price=0.61, structure_id=sid, cycle_id=cycle)


def test_records_gate_none_rows_and_tiebreak_on_the_pick():
    df = _tb2_frame()
    df.attrs["imbalances"] = [_bos_gap(6), _far_gap(10), _far_gap(12)]       # 1B-neutral (PLAN_S step 3)
    live = _fib_over(df, 6, 12, 0.5, 0.7)
    no_touch = dataclasses.replace(_fib_over(df, 6, 12, 0.70, 0.71), cycle_id=1)  # a zone above every IC
    # active, its cycle ended before it locked → a record like a live one (PLAN_W 9b, the user: "Full POI record";
    # was gated out — no IC rows, no POI)
    ended = dataclasses.replace(live, cycle_id=2, end_idx=12, end_reason="parent_end")
    no_est = dataclasses.replace(live, cycle_id=3)                               # no CTS_ESTABLISHED → skipped
    inactive = dataclasses.replace(live, cycle_id=4, active=False, end_idx=12)   # condition-inactive, unlocked → none
    recs = derive_ic_candidates(df, [_est(0, 0), _est(0, 1), _est(0, 2), _est(0, 4)],
                                _Tracker([live, no_touch, ended, no_est, inactive]),
                                POIConfig(), structure_path_id="H1.main")
    assert recs, "the gate kept the live records"
    assert [(r.cycle_id, r.ic_idx, r.touches_zone, r.picked, r.reason) for r in recs] == [
        (0, 7, True, False, None), (0, 9, True, True, None), (0, 11, True, False, None),
        (1, 7, False, False, None), (1, 9, False, False, None), (1, 11, False, False, None),   # misses: never picked
        (1, None, None, False, "no_ic_candidate"),          # nothing touches: no IC candidate (PLAN_H RX1-N)
        (2, 7, True, False, None), (2, 9, True, True, None), (2, 11, True, False, None)]   # the ended one = cycle 0
    recs = recs[:7]
    pick = recs[1]
    assert (pick.ip_tiebreak, pick.ip_tb_runner_up_ic_idx, pick.ip_tied_count, pick.ip_tb_imbalance_first_c2_idx) \
        == (MOST_RECENT, 11, 2, 10)
    assert all(r.ip_tiebreak is None for r in recs if not r.picked)
    # the per-candidate immediate gap, on every candidate row (misses too), none on the no-IC row
    assert [r.immediate_imbalance_first_c2_idx for r in recs] == [None, 10, 12, None, 10, 12, None]
    assert pick.meta == {"structure_path_id": "H1.main"} and pick.pattern_confirmed_idx == 11   # 10 + the next candle


def test_a_cycle_that_ends_before_its_fib_locks_gets_a_poi_ending_at_the_cycle_end():
    """PLAN_W 9b (the user 2026-10-28: "Full POI record"): a fib whose cycle ENDS before its CTS confirms — active,
    never locked — gets its POI like a live fib on the same bounds (IC 9, the pick of the test above), ending at its
    cycle's end (here the sub's lifecycle cap, `parent_end`). Before 9b the record gate skipped it — no IC rows and no
    POI for a cycle that was live until its end (Aug–Sep 2025 sub 2 cycle 1: 8 days, `plan_w_inputs/w9b_census/`). A
    condition-inactive record still gets none, and so does a cycle without CTS_ESTABLISHED (the user kept it)."""
    df = _tb2_frame()
    df.attrs["imbalances"] = [_bos_gap(6), _far_gap(10), _far_gap(12)]       # 1B-neutral (PLAN_S step 3)
    ended = dataclasses.replace(_fib_over(df, 6, 12, 0.5, 0.7), end_idx=12, end_reason="parent_end")

    def pois(fib, est):
        with contextlib.redirect_stdout(io.StringIO()):
            return derive_poi_zones(df, est, fib_tracker=_Tracker([fib]), config=POIConfig(), lifecycle_cap=12,
                                    cap_reason="parent_end")

    (poi,) = pois(ended, [_est(0, 0)])
    assert (poi.ic_idx, poi.meta["cycle_id"], poi.meta["end_idx"], poi.meta["end_reason"]) == (9, 0, 12, "parent_end")
    assert pois(dataclasses.replace(ended, active=False), [_est(0, 0)]) == []
    assert pois(ended, []) == []


def test_export_header_none_row_and_legs(tmp_path):
    from engine_v2.debug.export_zones import IC_CANDIDATE_COLUMNS, export_ic_candidates
    empty = tmp_path / "empty.csv"
    export_ic_candidates([], empty)
    assert list(pd.read_csv(empty).columns) == IC_CANDIDATE_COLUMNS
    df = _tb2_frame()
    df.attrs["imbalances"] = [_bos_gap(6), _far_gap(10), _far_gap(12)]       # 1B-neutral (PLAN_S step 3)
    live = _fib_over(df, 6, 12, 0.5, 0.7)
    recs = derive_ic_candidates(df, [_est(0, 0), _est(0, 1)],
                                _Tracker([live, dataclasses.replace(_fib_over(df, 6, 12, 0.70, 0.71), cycle_id=1)]),
                                POIConfig(), structure_path_id="H1.main")
    out = tmp_path / "ip.csv"
    export_ic_candidates(recs, out)
    got = pd.read_csv(out)
    assert len(got) == 7 and list(got.cycle_id) == [0, 0, 0, 1, 1, 1, 1]
    assert got.ic_idx.isna().tolist() == [False] * 6 + [True]                        # the no-IC row last
    assert got.loc[6, "reason"] == "no_ic_candidate" and not got.loc[3:5, "touches_zone"].any()
    assert got.loc[1, "legs"] == "8..8|9..9|10..10" and got.loc[1, "ip_rank"] == "1A.i"
    assert bool(got.loc[1, "picked"]) and got.loc[1, "ip_tiebreak"] == MOST_RECENT
    assert got.immediate_imbalance_first_c2_idx.isna().tolist() == [True, False, False, True, False, False, True]
    assert got.immediate_imbalance_first_c2_idx.dropna().tolist() == [10, 12, 10, 12]
    # Step 1B (PLAN_S step 3): the test on EVERY check row (classify_all — misses too), empty on the no-IC row;
    # the outcome + counts on every row of the record (cycle 1 has no IC candidate: 1B never ran -> empty)
    assert got.prior_imbalance_first_c2_idx.tolist()[:6] == [6, 6, 10, 6, 6, 10]
    assert got.prior_imbalance_first_c2_idx.isna().tolist() == [False] * 6 + [True]
    assert got.prior_imbalance_unfilled.tolist()[:6] == [True] * 6 and pd.isna(got.loc[6, "prior_imbalance_unfilled"])
    assert got.prior_imbalance_outcome.tolist()[:3] == ["preferred"] * 3 and got.prior_imbalance_outcome[3:].isna().all()
    assert got.prior_imbalance_passer_count.tolist()[:3] == [2] * 3 and got.ic_candidate_count.tolist()[:3] == [2] * 3
    assert got.prior_imbalance_passer_count[3:].isna().all() and got.ic_candidate_count[3:].isna().all()


def test_mirror_shifts_every_index_field_once_per_lens():
    from engine_v2.multitf import entity_df_mutation as edm
    from engine_v2.multitf.types import LowerTFResult, MultiTFTrigger
    idx_fields = [f.name for f in dataclasses.fields(ICCandidateRecord) if f.name.endswith("_idx")]
    assert sorted(idx_fields) == sorted(edm._IC_CANDIDATE_IDX_FIELDS)
    vals = {f: 10 + k for k, f in enumerate(idx_fields)}
    rec = ICCandidateRecord(structure_id=0, cycle_id=1, struct_direction=1, candle_type="maru", agreed_dir=-1,
                            touches_zone=True, ip_rank="1A.i", reason=None, ip_leg_candle_counts="1-1-1",
                            picked=True, ip_tiebreak="TB2", ip_tied_count=2, meta={"structure_path_id": "src"},
                            **vals)
    none_row = dataclasses.replace(rec, ic_idx=None, pattern_anchor_idx=None, picked=False)
    trig = MultiTFTrigger(parent_tf="H1", parent_sid=0, parent_cycle_id=1, parent_sd=1, use_case="first_counter",
                          lower_tf="M15", lower_sd=-1)
    res = LowerTFResult(trigger=trig, df=pd.DataFrame({"o": [0.0]}), events=[], kl_zones=[], wave_candles=[],
                        fib_states=[], poi_zones=[], wvmi_records=[], prev_bos_lines=[], status="finalized",
                        meta={"slice_begin": 100, "sub_id": 7}, ic_candidates=[rec, none_row])
    lenses = {"H1.main >> M15.counter": pd.DataFrame({"o": [0.0] * 200}),
              "H1.main >> M15.confluence": pd.DataFrame({"o": [0.0] * 200})}
    for path, lens_df in lenses.items():
        edm.mirror_lower_tf_result_to_entity_df(lens_df, res, structure_path_id=path)
    for path, lens_df in lenses.items():
        got, got_none = lens_df.attrs["ic_candidates"]
        assert {f: getattr(got, f) for f in idx_fields} == {f: v + 100 for f, v in vals.items()}
        assert got_none.ic_idx is None and got_none.pattern_anchor_idx is None and got_none.pattern_end_idx == \
            vals["pattern_end_idx"] + 100
        assert got.meta["structure_path_id"] == path and got.meta["sub_id"] == 7
    assert rec.ic_idx == vals["ic_idx"] and rec.meta == {"structure_path_id": "src"}     # the source untouched
    a, b = (d.attrs["ic_candidates"][0] for d in lenses.values())
    assert a is not b and a.meta is not b.meta


def test_downstream_pipeline_reads_the_poi_config_defaults(monkeypatch):
    """PLAN_H §8.1 one parameter source: the selection, the drawn POIs and the debug CSV all get `POIConfig()`
    (the re-typed literals are gone; the leg cap is the default table) — and (landing B, §8.5) the selection is
    computed ONCE: the SAME `select_ic_records` list is handed to both readers."""
    import engine_v2.pipeline.orchestrator as orch
    from engine_v2.structure.structure_engine import compute_bounded_structure
    from engine_v2.tests.test_unified_probe import _make_ip_multicycle_data, _prepare_df
    seen = []
    real_sel, real_poi, real_ip = orch.select_ic_records, orch.derive_poi_zones, orch.derive_ic_candidates

    def sel(*a, **k):
        out = real_sel(*a, **k)
        seen.append(("sel", a[3], out))
        return out

    monkeypatch.setattr(orch, "select_ic_records", sel)
    monkeypatch.setattr(orch, "derive_poi_zones",
                        lambda *a, **k: seen.append(("poi", k["config"], k["ic_records"])) or real_poi(*a, **k))
    monkeypatch.setattr(orch, "derive_ic_candidates",
                        lambda *a, **k: seen.append(("ip", a[3], k["ic_records"])) or real_ip(*a, **k))
    df = _prepare_df(_make_ip_multicycle_data())
    res = compute_bounded_structure(df, 0, +1, cross_fib_limit=NO_P)
    with contextlib.redirect_stdout(io.StringIO()):
        out = orch._run_downstream_pipeline(res.df, res.events, res.struct_direction, wvmi="off",
                                            cross_fib_limits=main_limits(res.events))
    assert out["poi_zones"], "the fixture draws a POI"
    assert [k for k, _, _ in seen] == ["sel", "poi", "ip"]
    assert all(cfg == POIConfig() for _, cfg, _ in seen)
    assert seen[1][2] is seen[0][2] and seen[2][2] is seen[0][2]


def test_downstream_pipeline_returns_the_selection_of_its_own_fibs():
    """The pipeline call site (the real collaborator): `_run_downstream_pipeline` hands back exactly
    `derive_ic_candidates` over its own fib tracker — one or more rows per gated record — and (landing B, D2)
    draws exactly the picked rows: one POI per picked row, the same IC; a PATTERN pick's rank / legs / tiebreak equal
    its row's, a RANKED pick's (PLAN_L L2) are None on the POI while its row keeps the pattern diagnostics (ICR-15)."""
    from engine_v2.pipeline.orchestrator import _run_downstream_pipeline
    from engine_v2.structure.structure_engine import compute_bounded_structure
    from engine_v2.tests.test_unified_probe import _make_ip_multicycle_data, _prepare_df
    df = _prepare_df(_make_ip_multicycle_data())
    res = compute_bounded_structure(df, 0, +1, cross_fib_limit=NO_P)
    with contextlib.redirect_stdout(io.StringIO()):
        out = _run_downstream_pipeline(res.df, res.events, res.struct_direction, wvmi="off",
                                       cross_fib_limits=main_limits(res.events))
    assert out["ic_candidates"], "the fixture has gated fib records"
    again = derive_ic_candidates(res.df, res.events, out["fib_tracker"], POIConfig(), structure_path_id="H1.main")
    assert [dataclasses.astuple(r) for r in out["ic_candidates"]] == [dataclasses.astuple(r) for r in again]
    assert {r.meta["structure_path_id"] for r in out["ic_candidates"]} == {"H1.main"}
    picked = [r for r in out["ic_candidates"] if r.picked]
    assert picked, "the fixture has a pick"
    # cycle 0 (main's single since PLAN_I S4, Q6): no IC candidate — no POI; cycles 1 / 3: IC candidates, no pattern
    # -> ranked (PLAN_L L2; one candidate each — no ranking rule)
    assert [(r.cycle_id, r.reason) for r in out["ic_candidates"] if r.ic_idx is None] == [(0, "no_ic_candidate")]
    assert [(r.cycle_id, r.ic_idx, r.ip_outcome, r.ranking_rule) for r in picked] == [
        (1, 7, "no_pattern", None), (2, 14, "pattern", None), (3, 19, "no_pattern", None)]
    assert {r.ip_outcome for r in out["ic_candidates"] if r.cycle_id == 2} == {"pattern"}   # every row of the record
    assert [z.ic_idx for z in out["poi_zones"]] == [r.ic_idx for r in picked]
    for z, r in zip(out["poi_zones"], picked):
        assert (z.meta["structure_id"], z.meta["cycle_id"], z.meta["ip_outcome"], z.meta["ranking_rule"]) == (
            r.structure_id, r.cycle_id, r.ip_outcome, r.ranking_rule)
        pattern = (z.meta["ip_rank"], z.meta["ip_leg_candle_counts"], z.meta["pattern_anchor_idx"],
                   z.meta["opp_leg_first_idx"], z.meta["pattern_end_idx"], z.meta["pattern_confirmed_idx"],
                   z.meta["ip_tiebreak"])
        if r.ip_outcome == "pattern":       # the drawn == picked-row check: pattern picks only
            assert pattern == (r.ip_rank, r.ip_leg_candle_counts, r.pattern_anchor_idx, r.opp_leg_first_idx,
                               r.pattern_end_idx, r.pattern_confirmed_idx, r.ip_tiebreak)
        else:                               # a ranked pick: no pattern on the POI; its row keeps the diagnostics
            assert pattern == (None,) * 7 and r.reason is not None

# ---------------------------------------------------------------------------
# the landing review's test-gap lens (2026-10-06): each kills a mutant the first suite let survive
# (`plans/plan_h_inputs/mutants_plan_h_a.py`, ids N*)
# ---------------------------------------------------------------------------

# N01 — rule A/B with 2 junction dojis below the cap: fill the initial leg UP TO the cap (1 doji), the rest to opp
def test_rule_ab_fills_the_initial_leg_only_up_to_the_cap():
    _, rule_ab, _, _ = _variants([U, U, Z, Z, D, U], 4)
    assert rule_ab == 1


# N05 — a continuation run of EXACTLY cap candles is known complete at its last candle
def test_pattern_confirmed_when_the_run_is_exactly_the_cap():
    variants, _, confirmed, _ = _variants([U, D, U, U, U, D], 1)
    assert {v.continuation for v in variants} == {(2, 3, 4)} and confirmed == 4


# N10 / N11 — a SELL pattern: down stacks have their max high on the FIRST candle, min low on the LAST
def test_sell_direction_stacks():
    res, n = _ip([("M", D, 6), ("M", D, 6), ("M", U, 6), ("M", D, 10)], 2, sd=-1)
    assert res.ip_rank == "1A.ii", (res.reason, res.detail)
    res, n = _ip([("M", D, 10), ("M", U, 6), ("M", D, 6), ("M", D, 6)], 1, sd=-1)
    assert res.ip_rank == "1A.iii", (res.reason, res.detail)


# N13 — a stack is classified with the frame's PAIR (JPY pip 0.01): the floor test on a USD_JPY frame (its fixture
# floor 2.2 JPY pips = 0.022 in price units — the floor itself is in price units, the pair's pip is the stacks')
def _frame_jpy(specs, prefix):
    rows, c_prev = [], 60.0
    for kind, d, r in list(prefix) + list(specs):
        o, h, l, c = _ohlc(c_prev / 100.0, kind, d, r)
        o, h, l, c = o * 100, h * 100, l * 100, c * 100
        rows.append({"o": o, "h": h, "l": l, "c": c})
        c_prev = c
    df = pd.DataFrame(rows)
    df.insert(0, "time", pd.date_range("2026-01-05", periods=len(df), freq="h", tz="UTC"))
    df["volume"] = 1.0
    df.attrs["pair"] = "USD_JPY"
    return apply_candle_classification(df, timeframe="H1", body_floor=np.full(len(df), _FIXTURE_FLOOR_PIPS["H1"] * 0.01)).df


def test_jpy_stack_uses_the_frame_pair_pip():
    small = tuple(("M", U if k % 2 == 0 else D, 2.5) for k in range(6))
    df = _frame_jpy([("M", U, 2.5), ("P", D, 1), ("M", U, 1.2), ("M", U, 1.2)], small)
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    res = classify_ip(df, 7, 1, bos_anchor_idx=6, cts_anchor_idx=9, agreed=agreed, cap=3, params=PARAMS)
    assert res.reason == "continuation_not_big_maru" and res.detail["continuation_type"] == "pinbar"


# N14 — a no-pattern candidate reports its FIRST failing variant (the cap-3 initial), not the D3c cap-1's
def test_first_failing_variant_is_reported():
    res, _ = _ip([("N", U, 2), ("N", U, 2), ("M", D, 6), ("M", U, 10)], 2)
    assert res.ip_rank is None
    assert (res.reason, res.ip_leg_candle_counts) == ("initial_fails", "2-1-1")


# N15 — the tiebreakers run over the RANK TIE only: a worse-ranked pattern never joins it — the maru IC 16 (3D.i)
# never reaches the candle type (joined, the maru tie 8 / 16 would go to the most recent before the imbalance).
# Every IC has its immediate gap (9 / 12 / 17 — IC condition 3, PLAN_P).
def test_tiebreak_group_is_the_rank_tie():
    df = _frame([("M", U, 10), ("M", D, 3), ("M", D, 3),          # 6..8: IC 8 maru, 3C.i
                 ("M", U, 10), ("M", D, 3), ("P", D, 5),          # 9..11: IC 11 pinbar, 3C.i
                 ("M", U, 10), ("M", D, 3, 5),                    # 12 cont; 13 a split candle (breaks the run)
                 ("N", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)])  # 14..17: IC 16 maru, 3D.i
    assert (int(df.loc[13, "direction"]), int(df.loc[13, "vol_dir"])) == (-1, 1)
    sel = _select(df, 6, 17, [_far_gap(9), _far_gap(12), _far_gap(17)])
    ranks = {c.ic_idx: c.pattern.ip_rank for c in sel.ic_candidates}
    assert ranks[8] == "3C.i" and ranks[11] == "3C.i" and ranks[16] == "3D.i", ranks
    assert sel.pick.ic_idx == 8 and sel.tiebreak == (CANDLE_TYPE, 11, 2, None)


# N16 — IC condition 3's gap may be the one whose first gap candle IS the CTS anchor (the window ends there,
# inclusive; fill / formed test as of no moment): 11 (gap 12 = the anchor) is the only IC candidate
def test_the_immediate_gap_may_sit_at_the_cts_anchor():
    sel = _select(_tb2_frame(), 6, 12, [_far_gap(12)])
    assert [(c.ic_idx, c.immediate_imbalance_first_c2_idx) for c in sel.checks] == [(7, None), (9, None), (11, 12)]
    assert sel.pick.ic_idx == 11 and sel.tiebreak is None


# N17 — the fill horizon is the CTS anchor: gap 10 fills only AFTER the CTS (at 14) — still IC 9's immediate unfilled
# gap (a horizon at 14 would leave 11 alone) and the reference
def test_the_fill_horizon_is_the_cts_anchor():
    specs = [("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 10),
             ("M", D, 40), ("M", U, 40)]
    df = _frame(specs)
    c11 = float(df.loc[11, "c"])
    gap = ImbalanceInstance(start_idx=10, end_idx=10, direction=1, gap_top=c11 - 5 * PIP,
                            gap_bottom=c11 - 8 * PIP, gap_size=3 * PIP)
    assert not gap.is_filled(df, 12, IMBALANCE_FILL_THRESHOLD) and gap.is_filled(df, 14, IMBALANCE_FILL_THRESHOLD)
    sel = _select(df, 6, 12, [gap, _far_gap(12)])
    assert [c.immediate_imbalance_first_c2_idx for c in sel.checks] == [None, 10, 12]
    assert [c.ic_idx for c in sel.ic_candidates] == [9, 11]
    assert sel.pick.ic_idx == 9 and sel.tiebreak == (MOST_RECENT, 11, 2, 10)


# N19 — after the candle type removes a type, the last tiebreaker's tied count is the candle type's survivors
def test_most_recent_before_imbalance_count_is_the_candle_type_survivors():
    df = _frame([("M", U, 10), ("M", D, 3), ("M", D, 3),
                 ("M", U, 10), ("M", D, 3), ("P", D, 5),
                 ("M", U, 10), ("M", D, 3), ("M", D, 3), ("M", U, 10)])
    sel = _select(df, 6, 15, [_far_gap(9), _far_gap(12), _far_gap(15)])       # every IC passes the immediate one
    assert [str(df.loc[i, "candle_type"]) for i in (8, 11, 14)] == ["maru", "pinbar", "maru"]
    assert sel.pick.ic_idx == 8 and sel.tiebreak == (MOST_RECENT, 14, 2, 9)


# N20 — a gated record with no IC candidate gets the `no_ic_candidate` none row (was `no_candidates` until PLAN_K
# landing B — PLAN_H §6 RX1-N: one reason for "no candle passes every IC condition"). Since PLAN_L L1 every
# agreed-opposite candle of the window is listed with its condition outcomes (PLAN_H §6 ICR-4 / ICR-11): here
# 7 / 9 / 11, each failing condition 3 (no imbalance at all) — not IC candidates, classified, never picked.
def test_no_candidates_row():
    df = _tb2_frame()
    df.attrs["imbalances"] = []
    recs = derive_ic_candidates(df, [_est(0, 0)], _Tracker([_fib_over(df, 6, 12, 0.5, 0.7)]), POIConfig(),
                                structure_path_id="H1.main")
    assert [(r.ic_idx, r.picked, r.reason is None and r.ip_rank is not None, r.has_unfilled_imbalance_after,
             r.is_ic_candidate) for r in recs[:-1]] == [(i, False, True, False, False) for i in (7, 9, 11)]
    assert [r.immediate_imbalance_first_c2_idx for r in recs[:-1]] == [None, None, None]
    none = recs[-1]
    assert (none.ic_idx, none.picked, none.reason, none.has_unfilled_imbalance_after, none.is_ic_candidate) == (
        None, False, "no_ic_candidate", None, None)


# N22 — every gated record is its own selection (two records of one cycle → both)
def test_two_gated_records_of_one_cycle_are_both_selected():
    df = _tb2_frame()
    df.attrs["imbalances"] = [_far_gap(10), _far_gap(12)]
    live = _fib_over(df, 6, 12, 0.5, 0.7)
    other = dataclasses.replace(live, bos_idx=8, active=False, locked=True)
    recs = derive_ic_candidates(df, [_est(0, 0)], _Tracker([live, other]), POIConfig(), structure_path_id="H1.main")
    assert sorted({r.bos_anchor_idx for r in recs}) == [6, 8]


# N23 / N24 / N25 — the record's index fields and agreed_dir, on a volume-only doji IC
def test_record_index_fields_and_agreed_dir():
    df = _frame([("M", U, 10), ("Z", 0, 2, -3), ("M", U, 10), ("M", D, 3, 5), ("M", U, 10)])
    df.attrs["imbalances"] = [_far_gap(8), _far_gap(10)]                 # 7's immediate gap 8 (PLAN_P)
    recs = derive_ic_candidates(df, [_est(0, 0)], _Tracker([_fib_over(df, 6, 10, 0.5, 0.7)]), POIConfig(),
                                structure_path_id="H1.main")
    (pick,) = [r for r in recs if r.picked]
    assert (pick.ic_idx, pick.bos_anchor_idx, pick.cts_anchor_idx) == (7, 6, 10)
    assert (pick.pattern_anchor_idx, pick.opp_leg_first_idx, pick.pattern_end_idx) == (6, 7, 8)
    assert (pick.candle_type, pick.agreed_dir) == ("pinbar", -1)


# N26 / N27 / N28 / N30 — the CSV equals the records, column by column, as RAW text
def test_export_round_trip_raw_text(tmp_path):
    from engine_v2.debug.export_zones import export_ic_candidates
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10), ("M", D, 6), ("M", U, 6), ("M", U, 6), ("M", D, 6),
                 ("M", U, 10)])
    df.attrs["imbalances"] = [_far_gap(13)]
    live = _fib_over(df, 6, 13, 0.5, 0.7)
    miss = dataclasses.replace(_fib_over(df, 6, 13, 0.70, 0.71), cycle_id=1)
    recs = derive_ic_candidates(df, [_est(0, 0), _est(0, 1)], _Tracker([live, miss]), POIConfig(),
                                structure_path_id="H1.main")
    assert len(recs) >= 3 and any(r.ic_idx is None for r in recs)
    out = tmp_path / "ip.csv"
    export_ic_candidates(recs, out)
    lines = out.read_text().splitlines()
    head = lines[0].split(",")
    rows = [dict(zip(head, l.split(","))) for l in lines[1:]]
    assert [r["touches_zone"] for r in rows] == [str(x.touches_zone) if x.touches_zone is not None else "" for x in recs]
    assert [r["picked"] for r in rows] == [str(x.picked) for x in recs]
    assert [r["ic_idx"] for r in rows] == ["" if x.ic_idx is None else str(x.ic_idx) for x in recs]  # no "7.0"
    by_ic = {(r["cycle_id"], r["ic_idx"]): r for r in rows}
    assert by_ic[("0", "9")]["ip_leg_candle_counts"] == "1-1-2" and by_ic[("0", "9")]["legs"] == "8..8|9..9|10..11"
    assert by_ic[("0", "12")]["legs"] == "10..11|12..12|13..13"


# N31 — two subs mirrored into ONE lens df: both kept, in order
def test_mirror_extends_across_subs_of_one_lens():
    from engine_v2.multitf import entity_df_mutation as edm
    from engine_v2.multitf.types import LowerTFResult, MultiTFTrigger
    from engine_v2.zones.poi_zones import ICCandidateRecord
    trig = MultiTFTrigger(parent_tf="H1", parent_sid=0, parent_cycle_id=1, parent_sd=1, use_case="first_counter",
                          lower_tf="M15", lower_sd=-1)
    lens = pd.DataFrame({"o": [0.0] * 300})
    for sub_id, begin in ((7, 100), (8, 150), (9, 200)):
        rec = ICCandidateRecord(structure_id=0, cycle_id=1, struct_direction=1, bos_anchor_idx=1, cts_anchor_idx=5,
                                ic_idx=3, candle_type="maru", agreed_dir=-1, touches_zone=True, ip_rank="1A.i",
                                reason=None, pattern_anchor_idx=2, opp_leg_first_idx=3, pattern_end_idx=4,
                                pattern_confirmed_idx=5, ip_leg_candle_counts="1-1-1", picked=True,
                                meta={"structure_path_id": "src"})
        res = LowerTFResult(trigger=trig, df=pd.DataFrame({"o": [0.0]}), events=[], kl_zones=[], wave_candles=[],
                            fib_states=[], poi_zones=[], wvmi_records=[], prev_bos_lines=[], status="finalized",
                            meta={"slice_begin": begin, "sub_id": sub_id}, ic_candidates=[rec])
        edm.mirror_lower_tf_result_to_entity_df(lens, res, structure_path_id="H1.main >> M15.counter")
    assert [(r.meta["sub_id"], r.ic_idx) for r in lens.attrs["ic_candidates"]] == [(7, 103), (8, 153), (9, 203)]


# N32 — select_ic classifies stacks against the FRAME's `pinbar_body_floor` (PLAN_U U2: no per-TF params — the same
# candles with a 1.0-pip floor pass the pattern, with a 2.2-pip floor the stack 8..9 is a pinbar)
def test_select_uses_the_frame_body_floor():
    small = tuple(("M", U if k % 2 == 0 else D, 2.5) for k in range(6))
    specs = [("M", U, 2.5), ("P", D, 1), ("M", U, 1.2), ("M", U, 1.2)]
    df = _frame(specs, prefix=small, timeframe="M15")
    assert list(df["pinbar_body_floor"]) == pytest.approx([1.0 * PIP] * len(df))
    sel = _select(df, 6, 9, [_far_gap(9)])
    assert sel.pick is not None and sel.pick.ic_idx == 7 and sel.pick.ip_rank == "3A.iii"
    df.loc[:, "pinbar_body_floor"] = 2.2 * PIP                       # the frame's column, nothing else, changes
    again = _select(df, 6, 9, [_far_gap(9)])
    assert again.pick is None or again.pick.ip_rank != "3A.iii"


# N33 — the zone of a SELL fib is measured up from the low
def test_sell_zone_bounds():
    lo, hi = fib_zone_bounds(1.1, 1.0, -1, POIConfig())
    assert lo == pytest.approx(1.0618) and hi == pytest.approx(1.08)
    lo, hi = fib_zone_bounds(1.1, 1.0, 1, POIConfig())
    assert lo == pytest.approx(1.02) and hi == pytest.approx(1.0382)


def test_pattern_confirmed_past_the_frame_when_the_data_ends_below_the_cap():
    """R1: a continuation that runs into the frame's last candle below the cap is not known complete yet —
    `pattern_confirmed_idx` = one past the frame (a POI on it would never activate)."""
    assert _variants([U, D, U], 1)[2] == 3


def test_a_mirrored_record_exports_entity_absolute_legs(tmp_path):
    """§8.3a deviation 3: `legs` is located from the SHIFTED `ic_idx` + the counts — a mirrored sub record (slice
    begin 100) exports entity-absolute legs (the first replay had a stored slice-local legs string)."""
    from engine_v2.debug.export_zones import export_ic_candidates
    from engine_v2.multitf import entity_df_mutation as edm
    from engine_v2.multitf.types import LowerTFResult, MultiTFTrigger
    trig = MultiTFTrigger(parent_tf="H1", parent_sid=0, parent_cycle_id=1, parent_sd=1, use_case="first_counter",
                          lower_tf="M15", lower_sd=-1)
    rec = ICCandidateRecord(structure_id=0, cycle_id=1, struct_direction=1, bos_anchor_idx=1, cts_anchor_idx=5,
                            ic_idx=3, candle_type="maru", agreed_dir=-1, touches_zone=True, ip_rank="1A.i",
                            reason=None, pattern_anchor_idx=2, opp_leg_first_idx=3, pattern_end_idx=4,
                            pattern_confirmed_idx=5, ip_leg_candle_counts="1-1-1", picked=True,
                            meta={"structure_path_id": "src"})
    lens = pd.DataFrame({"o": [0.0] * 200})
    edm.mirror_lower_tf_result_to_entity_df(
        lens, LowerTFResult(trigger=trig, df=pd.DataFrame({"o": [0.0]}), events=[], kl_zones=[], wave_candles=[],
                            fib_states=[], poi_zones=[], wvmi_records=[], prev_bos_lines=[], status="finalized",
                            meta={"slice_begin": 100, "sub_id": 7}, ic_candidates=[rec]),
        structure_path_id="H1.main >> M15.counter")
    out = tmp_path / "ip.csv"
    export_ic_candidates(lens.attrs["ic_candidates"], out)
    assert pd.read_csv(out).loc[0, "legs"] == "102..102|103..103|104..104"


# ---------------------------------------------------------------------------
# the landing review's code lens (2026-10-06) — the fail-loud reads (F* mutants)
# ---------------------------------------------------------------------------

def test_a_non_contiguous_index_fails_loudly():
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10)])
    bad = df.set_axis([0, 1, 1] + list(range(3, len(df))))       # first 0, last n-1, monotonic — not contiguous
    agreed = agreed_direction(bad["direction"].to_numpy(), bad["vol_dir"].to_numpy())
    with pytest.raises(AssertionError, match="0-based contiguous"):
        classify_ip(bad, 7, 1, bos_anchor_idx=6, cts_anchor_idx=8, agreed=agreed, cap=3, params=PARAMS)


def test_a_frame_without_its_pair_fails_loudly():
    """The stacks' pip size is the frame's own (P2): no silent non-JPY default."""
    df = _frame([("M", U, 10), ("M", D, 6), ("M", U, 10)])
    del df.attrs["pair"]
    agreed = agreed_direction(df["direction"].to_numpy(), df["vol_dir"].to_numpy())
    with pytest.raises(KeyError):
        classify_ip(df, 7, 1, bos_anchor_idx=6, cts_anchor_idx=8, agreed=agreed, cap=3, params=PARAMS)


def test_a_locked_fib_without_its_cts_established_fails_loudly():
    """As `derive_poi_zones`: a locked fib always has its CTS_ESTABLISHED (the event contract)."""
    df = _tb2_frame()
    df.attrs["imbalances"] = [_far_gap(12)]
    locked = dataclasses.replace(_fib_over(df, 6, 12, 0.5, 0.7), active=False, locked=True)
    with pytest.raises(AssertionError, match="has no CTS_ESTABLISHED"):
        derive_ic_candidates(df, [], _Tracker([locked]), POIConfig(), structure_path_id="H1.main")


def test_the_locked_fib_assert_runs_before_the_selection():
    """`select_ic_records` checks the event contract BEFORE it selects (PLAN_H §8.5a deviation 2): on an unstamped
    frame the selection would raise KeyError first (landing review G02)."""
    df = _tb2_frame()
    df.attrs["imbalances"] = [_far_gap(12)]
    locked = dataclasses.replace(_fib_over(df, 6, 12, 0.5, 0.7), active=False, locked=True)
    del df.attrs["timeframe"]
    with pytest.raises(AssertionError, match="has no CTS_ESTABLISHED"):
        select_ic_records(df, [], _Tracker([locked]), POIConfig())
