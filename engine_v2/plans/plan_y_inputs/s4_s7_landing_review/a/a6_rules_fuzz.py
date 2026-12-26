"""Reviewer A, checks 1, 2, 5: an INDEPENDENT re-statement of the user's rules (written from PLAN_Y §10.6b-e and
§10.8.10, not from the code) against the code, on random frames with a volume direction drawn apart from the candle
direction, plus the §10.8.10 item 3 table row by row.
"""
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.cross_limit_watch import find_cross_limit_break
from engine_v2.patterns.structure_patterns import (FAIL, PATTERN_CANDLES, PATTERN_ORDER, PENDING, SUCCESS, WAIT,
                                                   BreakoutPatterns)
from engine_v2.tests.test_plan_y_s4_first_success import _frame, _k, _random_frame

OKS, WAITS = PatternStatus.SUCCESS, PatternStatus.FAIL_NEEDS_CONFIRM


def agreed(r):
    d, v = int(r["direction"]), int(r["vol_dir"])
    if d == 0:
        return v
    return d if v in (0, d) else None            # None = split


def ind(r, d):                                    # the user's direction rule with the "take the other" 0 cases
    return agreed(r) == d


def brk(r, T, d):
    return True if T is None else (r["c"] > T if d == 1 else r["c"] < T)


def body_frac(r, T, d, pct=0.3):
    if T is None:
        return True
    lo, hi = min(r["o"], r["c"]), max(r["o"], r["c"])
    if hi - lo <= 0:
        return False
    part = max(0.0, hi - max(T, lo)) if d == 1 else max(0.0, min(T, hi) - lo)
    return part / (hi - lo) >= pct


def ext(rows, d):
    return max(r["h"] for r in rows) if d == 1 else min(r["l"] for r in rows)


def beyond(a, b, d):                              # a strictly beyond b in d
    return a > b if d == 1 else a < b


def rule(df, name, i, d, T):
    """-> None (fail / a must-have broken), ('success', thr) or ('wait', thr): the pattern on its own candles."""
    R = [df.iloc[j].to_dict() for j in range(i, min(i + 3, len(df)))]
    n = PATTERN_CANDLES[name]
    if len(R) < n:
        return None
    c0, c1 = R[0], R[1]
    if name == "continuous":
        c2 = R[2]
        if not (ind(c0, d) and ind(c1, d) and ind(c2, d)) or not brk(c0, T, d):
            return None
        t0, t1 = c0["candle_type"], c1["candle_type"]
        if t0 == "pinbar":
            shape = 2
        elif t0 in ("normal", "maru") and t1 == "pinbar":
            shape = 1
        elif t0 in ("normal", "maru") and t1 in ("normal", "maru"):
            shape = 3
        else:
            return None
        if c2["candle_type"] != "maru":
            return None
        big0 = c0["is_big_normal_as0"] == 1
        third = c2["is_big_normal_as2"] == 1 and beyond(c2["c"], ext([c0, c1], d), d)
        if shape == 1:
            conds = [big0, True, third]
        elif shape == 2:
            near = abs(c1["c"] - (c0["h"] if d == 1 else c0["l"])) <= 0.00015
            conds = [big0, near, third]
        else:
            conds = [big0, c1["is_big_normal_as1"] == 1, third]
        thr = ext([c0, c1, c2], d)
        return ("success", thr) if sum(conds) == 3 else ("wait", thr) if sum(conds) == 2 else None
    thr = ext([c0, c1], d)
    if c0["candle_type"] != "maru" or not ind(c0, d) or not brk(c0, T, d):
        return None
    closes_on = beyond(c1["c"], c0["c"], d)
    if name == "double_maru":
        if c1["candle_type"] not in ("maru", "normal") or not ind(c1, d):
            return None
        if c1["candle_type"] == "maru":
            a, b = c0["is_big_normal_as0"] == 1, closes_on and c1["candle_len"] >= 0.7 * c0["candle_len"]
            return ("success", thr) if a and b else ("wait", thr) if a != b else None
        a = c0["is_big_maru_as0"] == 1
        b = closes_on and c1["candle_len"] >= c0["candle_len"] and c1["is_big_maru_as1"] == 1
        return ("success", thr) if a and b else ("wait", thr) if (not a and b) else None
    big = c0["is_big_maru_as0"] == 1
    a = big and body_frac(c0, T, d)
    c1_far = c1["l"] if d == 1 else c1["h"]         # the second candle's wick toward the first
    tail = False if T is None else beyond(c1_far, T, d)
    if name == "one_maru_continuous":
        if not ind(c1, d):
            return None
        b = beyond(c1_far, c0["mid_price"], d)
        alt = (tail and beyond(c1["c"], c0["h"] if d == 1 else c0["l"], d) and c1["candle_type"] in ("normal", "maru")
               and c1["is_big_normal_as1"] == 1)
        return ("success", thr) if (a and b) or (big and alt) else ("wait", thr) if a != b else None
    # one_maru_opposite: the second candle is ANY candle not in the breakout direction
    if ind(c1, d):
        return None
    if c1["candle_type"] == "maru" and (c1["is_big_maru_as1"] == 1 or c1["candle_len"] >= c0["candle_len"]):
        return None
    b = beyond(c1_far, c0["l"] + 0.5 * c0["candle_len"], d) and c1["candle_len"] < 0.35 * c0["candle_len"]
    alt = tail and c1["candle_type"] == "pinbar"
    return ("success", thr) if (a and b) or (a and alt) else ("wait", thr) if a != b else None


def success_candle(df, name, i, d, T, last):
    """The candle the pattern succeeds on reading nothing after `last`, by the rule; None."""
    r = rule(df, name, i, d, T)
    end = i + PATTERN_CANDLES[name] - 1
    if r is None or end > last:
        return None
    if r[0] == "success":
        return end
    for k in range(end + 1, min(last, i + 5) + 1):
        c = df.iloc[k]
        if ind(c, d) and c["candle_type"] in ("normal", "maru") and (c["c"] >= r[1] if d == 1 else c["c"] <= r[1]):
            return k
    return None


def winner(df, i, d, T, last):
    best = None
    for rank, name in enumerate(PATTERN_ORDER):
        k = success_candle(df, name, i, d, T, last)
        if k is not None and (best is None or (k, rank) < best[0]):
            best = ((k, rank), name)
    return None if best is None else (best[1], best[0][0])


def ap(ev):
    return None if ev is None else (ev.name, int(ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx))


n = diff_win = diff_cut = diff_status = diff_xl = n_xl = 0
with_pattern = 0
for seed in range(300):
    df = _random_frame(seed)
    rng = np.random.default_rng(50_000 + seed)
    m = rng.random(len(df)) < 0.25
    df.loc[m, "vol_dir"] = rng.choice([-1, 0, 1], size=int(m.sum()))
    z = rng.random(len(df)) < 0.05                           # some dojis: body flat, direction 0
    df.loc[z, "c"] = df.loc[z, "o"]
    df.loc[z, "direction"] = 0
    df.loc[z, "candle_type"] = "pinbar"
    bp = BreakoutPatterns(df)
    last = len(df) - 1
    for i in range(len(df) - 1):
        for d in (1, -1):
            c = float(df.at[i, "c"])
            for T in (None, c - d * 0.0005, c + d * 0.0005):
                n += 1
                want = winner(df, i, d, T, last)
                got = ap(bp.detect_best_for_anchor(i, d, T))
                with_pattern += got is not None
                if want != got:
                    diff_win += 1
                    if diff_win <= 5:
                        print("   WINNER differs", seed, i, d, T, "rule", want, "code", got)
                # the cut frame: the answer at t = the answer when it wins by t, else none
                for t in range(i, min(i + 6, last) + 1):
                    cut = ap(BreakoutPatterns(df, end_idx=t).detect_best_for_anchor(i, d, T))
                    if cut != (want if want is not None and want[1] <= t else None):
                        diff_cut += 1
                # the status, candle by candle
                for name in PATTERN_ORDER:
                    r = rule(df, name, i, d, T)
                    for k in range(i, min(i + 5, last) + 1):
                        s = bp.status_at(name, i, d, T, k)
                        end = i + PATTERN_CANDLES[name] - 1
                        if k < end:
                            continue                         # the pending rule is checked by hand in the report
                        sk = success_candle(df, name, i, d, T, k)
                        exp = SUCCESS if sk is not None else (WAIT if r is not None and r[0] == "wait" and k < i + 5 else FAIL)
                        if s != exp:
                            diff_status += 1
                            if diff_status <= 5:
                                print("   STATUS differs", seed, name, i, d, T, k, "rule", exp, "code", s)
    # the cross-limit watch: the whole frame read as of t = the frame cut at t
    for d in (1, -1):
        thr = float(df["c"].median())
        for t in range(5, len(df), 7):
            n_xl += 1
            if find_cross_limit_break(df, thr, d, 0, known_at=t) != find_cross_limit_break(df.iloc[: t + 1], thr, d, 0):
                diff_xl += 1
print(f"{n} watches on 300 random frames ({with_pattern} with a winner): the winner differs from the rule {diff_win}; "
      f"a cut frame's answer differs {diff_cut}; a status (complete patterns) differs {diff_status}")
print(f"cross-limit watch: {n_xl} asks, whole frame as of t != the frame cut at t: {diff_xl}")

print("\none_maru_opposite's second candle, PLAN_Y §10.8.10 item 3 (breakout up; first candle a big maru up):")
BIG0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")
table = [(-1, -1, True), (-1, 0, True), (0, -1, True), (0, 0, True), (-1, 1, True), (1, -1, True), (1, 0, False),
         (0, 1, False), (1, 1, False)]
for cd, vd, want in table:
    o, c = (1.150, 1.148) if cd == -1 else (1.148, 1.150) if cd == 1 else (1.149, 1.149)
    c1 = _k(o, 1.156, 1.140, c, "pinbar")
    c1["vol_dir"] = vd
    bp = BreakoutPatterns(_frame(REST, BIG0, c1, REST))
    omo = bp.one_maru_opposite(1, 1, None, do_confirm=False)
    omc = bp.one_maru_continuous(1, 1, None, do_confirm=False)
    print(f"  candle {cd:+d} volume {vd:+d}: the table says {'yes' if want else 'no ':3} | one_maru_opposite "
          f"{'yes' if omo is not None else 'no '} | one_maru_continuous {'yes' if omc is not None else 'no '}"
          f"{'' if (omo is not None) == want and (omc is not None) != want else '   <-- DIFFERS'}")
