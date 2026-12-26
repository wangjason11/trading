"""A reversal whose pattern confirms ON its watch's expiry candle applies — on every path (F3b; user decision
2026-09-29, option I "E inclusive").

MARKET_STRUCTURE_SPEC "A reversal confirming on E applies": a close-break at anchor A opens a watch expiring at
E = min(A + range_max_k, effective_end) with a pending reversal applying at p <= E (no pending -> `rv_anchor_failed`
clears the watch at once). A + 5 is also the LAST candle a reversal pattern anchored at A may confirm on (2-candle
patterns: 4 candles after their end; `continuous`: 3), and E is inclusive for the pattern rules, the scheduler (only
`apply > E` is dropped) and the later-anchor cap. But the per-candle step ran the expiry BEFORE the pending apply, so
the same kind of pattern confirming on E was
  P1  applied when A was its own step anchor (the pattern won step A; the H1 main reversal @902 of the reference
      window is one),
  P2  applied when a later anchor's reversal won at E (pinned below),
  P3  DISCARDED as a false break when the pattern never won a step — A was processed inside another step, or A's
      own step chose an earlier-applying winner — so it lived only as the pending: the expiry rewound to A + 1 and
      re-ran those candles with a barrier decided at E.
Now the pending applies first (`_replay_step_no_patterns`): P3 reverses at E like P1 and P2. At the data edge the
result is prefix-stable (before, the edge false break turned into a reversal at the old edge candle as soon as one more
candle arrived). No expiry fires any more — every clear of the pending also ends the watch — so the expiry, its rewind
+ seed restore and the stop-at-expiry returns were removed (2026-09-29, the commit after the rule); the per-candle
step asserts instead that a watch is never open at its expiry candle.

Measured before (review_scripts/reversal_shadow.py + random_tail_search.py F3b counters, scratch variants): reference
window 0 expiries and 3 of its 5 reversals already P1 at E -> byte-identical; suite 30 expiries; 42k random tails per
tree: HEAD 813 P3 discards vs 1,179 P1 + 36 P2 applied, the rule changes exactly the expiry trials, 0 errors, 0
expiries left. "E exclusive" instead would have removed the H1 main reversal (sid 0 never reversing in the window).

PLAN_Y stage 2 S8 (2026-12-26) — the reversal WATCH SETS: nothing is scheduled ahead any more. A close beyond the BOS
edge opens a watch that LOCKS the edge; the open watches are read candle by candle (`BreakoutPatterns.status_at`), a
success reverses the structure on that candle, a watch whose patterns have all failed drops its lock. P1 / P2 / P3
are ONE path now (the BOS barrier step of the deciding candle), so what this file pins is the rule itself: a pattern
of a watch opened on A may succeed up to A + range_max_k inclusive (E inclusive, unchanged), and a watch that has not
succeeded by then FAILS on that candle. Two fixtures read differently than before S8, both by the watch-set rule "a
later candle reverses only through a watch of its own, which needs a close beyond the tracker":
  P2            the reversal at 9 is watch 4's own pattern (`one_maru_opposite` 4-5), not anchor 8's — 8 does not
                close beyond the tracker (.59771), so it opens no watch; the same candle, the same barrier;
  later winner  REVERSAL @9, not @8: anchor 7 closes .59792, short of the tracker .5978 — no watch of its own, so
                its `one_maru_opposite` 7-8 is not read against the first lock any more.
"""
from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest

from engine_v2.patterns.structure_patterns import PENDING
from engine_v2.structure.market_structure import MarketState, MarketStructure
from engine_v2.structure.structure_engine import _make_market_structure, compute_bounded_structure
from engine_v2.tests import test_ms_cts_update_no_regress as _noreg
from engine_v2.tests.test_ms_stop_after_cts import _make_double_rewind_data
from engine_v2.tests.test_unified_probe import _R, _prepare_df
from engine_v2.tests._cross_fib_limits import NO_P


# Candle 8 of `_make_double_rewind_data` completes a breakout (cycle 1 @8) inside the watch opened at 4 — which ENDS that
# watch (MARKET_STRUCTURE_SPEC "A new cycle ends an open watch"). This candle closes back at .6040, below CTS_0 .6042.
_C8 = _R(0.60540, 0.60560, 0.60380, 0.60400)


def _no_cycle_at_8(rows: list[dict]) -> list[dict]:
    rows = list(rows)
    rows[8] = _C8
    return rows


# P3 — sd=+1 (the F3 fixture, persisted 2026-09-28; candle 8 = `_C8`). 0-2 cycle 0 established at 2 (CTS .6042,
# BOS_0 = l0 .5998).
#   4   bear maru closing .5982: step 3's pullback winner applies here, and 4 close-breaks BOS_0 -> watch 4, lock
#       .5998, last candle 9. 4 is NOT a step anchor. Its `one_maru_opposite` 4-5 waits for its confirmation: a
#       bearish normal/maru closing <= min(l4, l5) = .5978.
#   5-8 no confirmation (5-7 bullish; 8 closes .6040).
#   9   bear maru closing .5962: confirms ON the watch's last candle -> REVERSAL @9 on .5998 (before F3b: the expiry
#       ran first -> false break, BOS := l4 .5980, rewind to 5, then REVERSAL @10 on the re-run's .5978).
def _p3_rows() -> list[dict]:
    return _no_cycle_at_8(_make_double_rewind_data()[:9]) + [
        _R(0.60640, 0.60660, 0.59600, 0.59620),   # 9
        _R(0.59700, 0.59720, 0.58800, 0.58820),   # 10
        _R(0.58820, 0.58840, 0.58300, 0.58320),   # 11
        _R(0.58320, 0.58400, 0.58250, 0.58380),   # 12
        _R(0.58380, 0.58420, 0.58300, 0.58350),   # 13
    ]


# P1 — sd=+1 (random tails seed 11 trial 11254: `_make_double_rewind_data()[:10]` + 8). Cycle 1 established at 8 (BOS_1
# .5978; it ends watch 4). 9 (normal, closes .5970) close-breaks BOS_1 -> watch A=9, E=14, and 9 IS its step's anchor:
# the step's winner is its own `continuous` 9-11 (confirmation: a bearish normal/maru closing <= min(l9..l11) = .5918).
# 12 closes .59194 (short of it), 13 is bullish, 14 closes .58208 -> confirms ON E. Applied before and now: REVERSAL @14.
def _p1_rows() -> list[dict]:
    return list(_make_double_rewind_data()[:10]) + [
        _R(0.59677, 0.60097, 0.59519, 0.59559),   # 10
        _R(0.59533, 0.59575, 0.59187, 0.59268),   # 11
        _R(0.59271, 0.59317, 0.59148, 0.59194),   # 12
        _R(0.59212, 0.59289, 0.59170, 0.59264),   # 13
        _R(0.59276, 0.59293, 0.58183, 0.58208),   # 14
        _R(0.58222, 0.58264, 0.58090, 0.58152),   # 15
        _R(0.58142, 0.58571, 0.58008, 0.58048),   # 16
        _R(0.58050, 0.58242, 0.57778, 0.57836),   # 17
    ]


# P2 — sd=+1 (seed 21 trial 231, `_make_double_rewind_data()[:6]` + 4; the boundary pin of the retired
# `test_ms_expiry_stop.py`): watch A=4 (frozen .5998), E=9, pending 9; anchor 8's reversal against the frozen barrier
# applies exactly at 9 = E -> a winner (the scheduler's and the cap's `<= E`), applied by the winner path before the
# apply candle's own step -> REVERSAL @9. Unchanged by F3b.
def _p2_rows() -> list[dict]:
    return list(_make_double_rewind_data()[:6]) + [
        _R(0.59898, 0.60328, 0.59771, 0.60185),   # 6
        _R(0.60186, 0.60258, 0.60137, 0.60212),   # 7
        _R(0.60187, 0.60248, 0.59711, 0.59817),   # 8
        _R(0.59844, 0.59852, 0.58946, 0.58962),   # 9
    ]


# P3, native sd=-1 (the invariant-4 review fixture, pinned in `test_ms_invariant_watch_identity` until F3b). Cycle 1
# established at 8 (BOS .60207); 9 (bull maru closing .60259) close-breaks it -> watch A=9, E=14, frozen .60207. 9 IS
# its step's anchor, but that step's winner is a pullback (`one_maru_continuous` 9-10, applying at 10 — earlier), so
# the reversal against .60207 lives only as the pending; it confirms ON 14. Before: expiry at 14 -> false break, BOS := h9 .60278, rewind to 10 -> 10
# opened a SECOND watch on .60278 whose reversal applied at 14 (back-to-back watches). Now: one watch, REVERSAL @14 on
# .60207. Candle 8 closes .59395, UNDER candle 7's close .59399: down by candle and by volume direction. Until PLAN_Y
# stage 2 S7 it closed .59411 - a bearish body closing above the previous close, which the direction rule reads as a
# split candle (in no direction), so the `one_maru_continuous` 7-8 that establishes cycle 1 was not a pattern.
def _p3_review_rows() -> list[dict]:
    return [
        _R(0.59775, 0.60095, 0.59755, 0.60075), _R(0.60066, 0.60076, 0.59846, 0.59866),   # 0, 1
        _R(0.59786, 0.59796, 0.59566, 0.59586), _R(0.59589, 0.59859, 0.59579, 0.59839),   # 2, 3
        _R(0.59774, 0.60124, 0.59764, 0.60104), _R(0.60167, 0.60207, 0.60027, 0.60087),   # 4, 5
        _R(0.60048, 0.60068, 0.59728, 0.59748), _R(0.59739, 0.59759, 0.59379, 0.59399),   # 6, 7
        _R(0.59511, 0.59531, 0.59391, 0.59395), _R(0.59345, 0.60278, 0.59327, 0.60259),   # 8, 9
        _R(0.60254, 0.60618, 0.60190, 0.60556), _R(0.60528, 0.60645, 0.60476, 0.60601),   # 10, 11
        _R(0.60573, 0.60990, 0.60464, 0.60535), _R(0.60545, 0.60687, 0.60072, 0.60614),   # 12, 13
        _R(0.60615, 0.60999, 0.60438, 0.60900), _R(0.60926, 0.61057, 0.60866, 0.61013),   # 14, 15
        _R(0.60994, 0.61163, 0.60477, 0.60591), _R(0.60584, 0.60586, 0.60053, 0.60078),   # 16, 17
        _R(0.60051, 0.60139, 0.59587, 0.59642), _R(0.59619, 0.59695, 0.59510, 0.59575),   # 18, 19
        _R(0.59591, 0.59787, 0.59210, 0.59257), _R(0.59259, 0.59386, 0.58801, 0.59356),   # 20, 21
        _R(0.59330, 0.59339, 0.58666, 0.58677), _R(0.58679, 0.59119, 0.58498, 0.59025),   # 22, 23
        _R(0.59026, 0.59034, 0.58558, 0.58564),                                           # 24
    ]


def _rows(fn, sd: int, native_sd: int = 1) -> list[dict]:
    return fn() if sd == native_sd else _noreg._mirror(fn())


def _price(p: float, sd: int, native_sd: int = 1) -> float:
    return p if sd == native_sd else round(_noreg._MIRROR - p, 5)


@pytest.fixture
def trace(monkeypatch):
    """Class-level taps: step anchors, step winners and EVERY reversal apply — (the deciding candle, the winning
    watch's first candle, the open watches as (first candle, lock)). One apply per reversal; a reversal is never a
    step winner (PLAN_Y stage 2 S8 — until then it was applied on two paths, a step's winner or the pending)."""
    log = {"anchors": [], "winners": [], "applied": []}
    o_step, o_best = MarketStructure._step_anchor, MarketStructure._best_bopb_pattern_at_anchor
    o_apply = MarketStructure._apply_pattern_at_apply_idx

    def step(self, i):
        log["anchors"].append(int(i))
        return o_step(self, i)

    def best(self, *, i, breakout_th, pullback_th, D):
        w = o_best(self, i=i, breakout_th=breakout_th, pullback_th=pullback_th, D=D)
        if w is not None:
            log["winners"].append((int(i), w[2], int(w[1])))
        return w

    def apply(self, ev, apply_idx, kind):
        if kind == "reversal":
            log["applied"].append((int(apply_idx), int(ev.start_idx),
                                   [(int(s), round(float(lock), 5)) for s, lock in self.state.watch_set]))
        return o_apply(self, ev, apply_idx, kind)

    monkeypatch.setattr(MarketStructure, "_step_anchor", step)
    monkeypatch.setattr(MarketStructure, "_best_bopb_pattern_at_anchor", best)
    monkeypatch.setattr(MarketStructure, "_apply_pattern_at_apply_idx", apply)
    return log


def _run(rows, sd: int, end_idx=None):
    with redirect_stdout(io.StringIO()):
        return compute_bounded_structure(_prepare_df(rows), 0, sd, end_idx=end_idx, cross_fib_limit=NO_P)


def _reversals(res):
    return [(int(e.idx), e.meta["pat"], round(float(e.meta["bos_frozen"]), 5))
            for e in res.events if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]


def _watches(res):
    return [(int(e.idx), int(e.meta["expires_idx"])) for e in res.events if e.type == "REVERSAL_WATCH_START"]


def _watch_ends(res):
    """(the deciding candle, the watch's first candle, outcome) per `REVERSAL_WATCH_END`, in emission order."""
    return [(int(e.idx), int(e.meta["pattern_anchor_idx"]), e.meta["outcome"])
            for e in res.events if e.type == "REVERSAL_WATCH_END"]


def _candidates(res):
    return [(int(e.idx), int(e.meta["apply_idx"]), e.meta["pattern"]) for e in res.events if e.type == "REVERSAL_CANDIDATE"]


def _no_winner_is_a_reversal(trace):
    assert not [w for w in trace["winners"] if w[1] == "reversal"]


@pytest.mark.parametrize("sd", [1, -1])
def test_p3_a_reversal_confirming_on_the_watchs_last_candle_applies(sd, trace):
    res = _run(_rows(_p3_rows, sd), sd)
    assert 4 not in trace["anchors"]                      # the close-break candle ran inside step 3
    assert _watches(res) == [(4, 9)]
    assert trace["applied"] == [(9, 4, [(4, _price(0.5998, sd))])]     # ON the watch's last candle, 4 + 5
    assert _reversals(res) == [(9, "one_maru_opposite", _price(0.5998, sd))]
    assert _candidates(res) == [(4, 9, "one_maru_opposite")] and _watch_ends(res) == [(9, 4, "reversed")]
    _no_winner_is_a_reversal(trace)


@pytest.mark.parametrize("sd", [1, -1])
def test_a_watch_not_confirmed_by_its_last_candle_fails_there(sd):
    """The other side of "E inclusive": `_p3_rows` with the confirming close one candle LATE (10 instead of 9).
    Watch 4 fails on 9 = 4 + 5 and drops its lock: the edge moves to the tracker (l5 .5978). Candle 10 then closes
    beyond THAT edge - a new set, which reverses at 11 on .5978, not on watch 4's .5998."""
    rows = _p3_rows()
    rows[9] = _R(0.60400, 0.60420, 0.60300, 0.60380)
    rows[10] = _R(0.60380, 0.60400, 0.59600, 0.59620)
    res = _run(rows if sd == 1 else _noreg._mirror(rows), sd)
    assert _watches(res) == [(4, 9), (10, 15)]
    assert _watch_ends(res) == [(9, 4, "failed"), (11, 10, "reversed")]
    moved = [(int(e.idx), round(float(e.meta["prev"]), 5), round(float(e.price), 5), e.meta["reason"],
              e.meta["set_start_idx"]) for e in res.events if e.type == "BOS_THRESHOLD_UPDATED"]
    assert moved == [(9, _price(0.5998, sd), _price(0.5978, sd), "watch_set_failed", 4)]
    assert list(res.df["reversal_watch_active"].iloc[4:11].astype(int)) == [1, 1, 1, 1, 1, 0, 1]
    assert [round(float(x), 5) for x in res.df["bos_threshold"].iloc[[8, 9]]] == [_price(0.5998, sd), _price(0.5978, sd)]
    assert _reversals(res) == [(11, "one_maru_continuous", _price(0.5978, sd))]


@pytest.mark.parametrize("sd", [1, -1])
def test_p3_review_two_watches_in_one_set_and_the_first_one_reverses(sd, trace):
    """Candle 9 opens a watch (lock = BOS_1 .60207) and its step's winner is a pullback applying at 10; candle 10
    closes beyond the tracker (h9 .60278) and opens a watch of its own, locked on it. Watch 9's pattern succeeds on
    14 = 9 + 5: the reversal, on the knowable edge .60207 (the earliest open lock); watch 10 is closed with it.
    (Before S8: one watch and a pending reversal; before F3b: back-to-back watches, the reversal on .60278.)"""
    res = _run(_rows(_p3_review_rows, sd, native_sd=-1), sd)
    assert (9, "pullback", 10) in trace["winners"]
    lock9, lock10 = _price(0.60207, sd, native_sd=-1), _price(0.60278, sd, native_sd=-1)
    assert _watches(res)[-2:] == [(9, 14), (10, 15)]
    assert trace["applied"] == [(14, 9, [(9, lock9), (10, lock10)])]
    assert _reversals(res) == [(14, "one_maru_continuous", lock9)]
    assert _watch_ends(res)[-2:] == [(14, 9, "reversed"), (14, 10, "closed")]
    rev, = [e for e in res.events if e.type == "STATE_CHANGED" and e.meta["to"] == "reversal"]
    assert round(float(rev.meta["winning_lock"]), 5) == lock9
    # the edge is held on watch 9's lock through the set; the tracker runs ahead of it
    assert {round(float(x), 5) for x in res.df["bos_threshold"].iloc[9:15]} == {lock9}
    assert int(res.df["watch_tracker_idx"].iloc[13]) == 12
    _no_winner_is_a_reversal(trace)


@pytest.mark.parametrize("sd", [1, -1])
def test_p1_a_pullback_and_the_reversal_from_one_first_candle_on_one_candle_is_the_reversal(sd, trace):
    """One candle, two outcomes (PLAN_Y 10.8.5 case b): step 9's winner is the PULLBACK `continuous` 9-11 applying at
    14, and watch 9's own `continuous` succeeds on 14 too (= 9 + 5) - the reversal applies, the pullback does not
    (before S8 the reversal was the step's winner by priority)."""
    res = _run(_rows(_p1_rows, sd), sd)
    assert (9, "pullback", 14) in trace["winners"]
    assert _watches(res)[-1] == (9, 14)
    assert trace["applied"] == [(14, 9, [(9, _price(0.5978, sd))])]
    assert _reversals(res) == [(14, "continuous", _price(0.5978, sd))]
    assert not [e for e in res.events if e.type == "CTS_CONFIRMED" and int(e.idx) == 14]      # no pullback apply
    _no_winner_is_a_reversal(trace)


@pytest.mark.parametrize("sd", [1, -1])
def test_a_reversal_on_the_expiry_at_the_data_edge_is_prefix_stable(sd):
    """Bounded at 9 = the watch's last candle the reversal applies there, and every later bound keeps it. Bounded
    BEFORE it the watch is still open at the run's last candle and has NO outcome: the edge is held, nothing is
    written about how it ends (until S8 a bound inside the window failed the watch at once - `rv_anchor_failed` -
    which the longer run then contradicted)."""
    for B in (9, 10, 11, 13):
        res = _run(_rows(_p3_rows, sd), sd, end_idx=B)
        assert [r[0] for r in _reversals(res)] == [9], f"B={B}"
    full = _run(_rows(_p3_rows, sd), sd)
    for B in (4, 5, 8):
        res = _run(_rows(_p3_rows, sd), sd, end_idx=B)
        assert _watches(res) == [(4, 9)] and _watch_ends(res) == [] and _candidates(res) == [], f"B={B}"
        assert not [e for e in res.events if e.type == "BOS_THRESHOLD_UPDATED"], f"B={B}"
        assert int(res.df["reversal_watch_active"].iloc[B]) == 1
        assert round(float(res.df["bos_threshold"].iloc[B]), 5) == _price(0.5998, sd)
        # the cut run's events are a prefix of the full run's (same types, candles, prices, meta)
        sig = lambda evs: [(e.type, int(e.idx), e.price, sorted((e.meta or {}).items(), key=str)) for e in evs]   # noqa: E731
        assert sig(full.events)[: len(res.events)] == sig(res.events), f"B={B}"


@pytest.mark.parametrize("sd", [1, -1])
def test_p2_the_first_watchs_own_pattern_reverses_on_its_last_candle(sd, trace):
    """Candle 8 closes .59817 - beyond the lock .5998 but NOT beyond the tracker (.59771, l6): it opens no watch.
    The reversal at 9 is watch 4's `one_maru_opposite` 4-5, confirmed on 9 = 4 + 5 (before S8: anchor 8's
    `one_maru_continuous` against the frozen barrier, as a step winner - the same candle, the same barrier)."""
    res = _run(_rows(_p2_rows, sd), sd)
    assert _watches(res) == [(4, 9)]
    assert trace["applied"] == [(9, 4, [(4, _price(0.5998, sd))])]
    assert _reversals(res) == [(9, "one_maru_opposite", _price(0.5998, sd))]
    _no_winner_is_a_reversal(trace)


# A later candle with a reversal pattern against the FIRST lock, which does not close beyond the tracker - sd=+1
# (random tails seed 93 trial 3055, RTS_BASES=iw7,iw8,dr6: `_make_double_rewind_data()[:6]` + 9): watch 4 (4 closes
# .5982 < BOS_0 .5998), the tracker l5 .5978. Candle 7 closes .59792: beyond the lock, short of the tracker - no watch
# of its own. Before S8 it was read as a reversal anchor against the frozen .5998 and its `one_maru_opposite` 7-8
# applied at 8, as a step winner, before the watch's pending (apply 9). Now only a watch reverses: REVERSAL @9, watch
# 4's own pattern. 2 of 42k random tails had this shape; 0 in the replay windows (PLAN_Y 10.8.5 step 0: all 13
# reversals of five windows unchanged).
def _later_winner_rows() -> list[dict]:
    return list(_make_double_rewind_data()[:6]) + [
        _R(0.59899, 0.60318, 0.59876, 0.60312),   # 6
        _R(0.60286, 0.60287, 0.59767, 0.59792),   # 7
        _R(0.59813, 0.59955, 0.59316, 0.59893),   # 8
        _R(0.59901, 0.59921, 0.58977, 0.58994),   # 9
        _R(0.59001, 0.59551, 0.58902, 0.58933),   # 10
        _R(0.58959, 0.58968, 0.58449, 0.58452),   # 11
        _R(0.58457, 0.58623, 0.58393, 0.58555),   # 12
        _R(0.58543, 0.58807, 0.58418, 0.58718),   # 13
        _R(0.58704, 0.59279, 0.58577, 0.58654),   # 14
    ]



@pytest.mark.parametrize("sd", [1, -1])
def test_a_later_candle_short_of_the_tracker_opens_no_watch_and_cannot_reverse(sd, trace):
    res = _run(_rows(_later_winner_rows, sd), sd)
    assert _watches(res) == [(4, 9)]                                   # 7 opened none
    assert round(float(res.df["watch_tracker"].iloc[6]), 5) == _price(0.5978, sd)
    assert trace["applied"] == [(9, 4, [(4, _price(0.5998, sd))])]
    assert _reversals(res) == [(9, "one_maru_opposite", _price(0.5998, sd))]      # before S8: @8, from anchor 7
    assert _candidates(res) == [(4, 9, "one_maru_opposite")]
    _no_winner_is_a_reversal(trace)
    assert "pending_reversal_apply_idx" not in res.df.columns          # the scheduled-reversal columns are gone


# --- unit level --------------------------------------------------------------------------------------------------

def _ms(sd: int = 1):
    with redirect_stdout(io.StringIO()):
        ms = _make_market_structure(_prepare_df(_p3_rows()), struct_direction=sd, start_idx=0, cycle0_proximity_blocked=True, cross_fib_limit=NO_P)
    ms._init_output_arrays(len(ms.df))
    return ms


def test_a_reversal_is_never_a_step_winner(monkeypatch):
    """`_best_bopb_pattern_at_anchor` reads breakouts and pullbacks only: with a watch open and a pattern against its
    lock on offer, it returns nothing (before S8: a `reversal` candidate, capped at the watch's expiry, that could win
    the step and freeze the candles up to its apply)."""
    ms = _ms()
    st = ms.state
    st.state, st.bos_threshold = MarketState.RANGE, 0.5998
    st.watch_set, st.watch_set_start_idx, st.watch_tracker, st.watch_tracker_idx = [(4, 0.5998)], 4, 0.5978, 5
    ms._sync_watch_state()
    asked = []
    monkeypatch.setattr(ms._bp, "detect_best_for_anchor", lambda i, d, thr: asked.append((i, d, thr)))
    assert ms._best_bopb_pattern_at_anchor(i=8, breakout_th=None, pullback_th=None, D=13) is None
    assert not [a for a in asked if a[2] == 0.5998]                    # never asked against the lock


def test_a_watch_still_open_at_its_last_candle_raises():
    """The per-watch guard: every pattern of a watch is decided by its first candle + `range_max_k` (the evaluator's
    reach), so a watch still open after that candle's step means the set was not read - it would hold the edge for
    good. Before that candle the step runs normally. (Candle 9 closes beyond the tracker and, nothing deciding,
    opens a watch of its own: the message lists both.)"""
    ms = _ms()
    st = ms.state
    st.state, st.bos_threshold = MarketState.PULLBACK, 0.5998
    st.watch_set, st.watch_set_start_idx, st.watch_tracker, st.watch_tracker_idx = [(4, 0.5998)], 4, 0.5978, 5
    ms._sync_watch_state()
    ms._watch_statuses = lambda start, lock, k: {"continuous": PENDING}     # a watch that never decides
    with redirect_stdout(io.StringIO()):
        ms._replay_step_no_patterns(8)
        with pytest.raises(AssertionError, match=r"a watch of \[\(4, 0.5998\).* is still open at its expiry \(candle 9\)"):
            ms._replay_step_no_patterns(9)
