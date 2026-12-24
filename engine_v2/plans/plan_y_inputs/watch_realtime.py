"""PLAN_Y stage 2, design point 4 (sec. 10.6): the user's real-time watch rule (2026-12-24), replayed on a window.

The rule: a candle that closes beyond the BOS edge opens a reversal watch if it can be the first candle (c0) of at
least one breakout pattern; each pattern is then PENDING (not all its candles exist; the must-have conditions hold on
the ones that do), WAIT (complete, needs a confirming candle), SUCCESS or FAIL, re-read at every close with the candles
known then. The watch ends at the first SUCCESS (ties: continuous, one_maru_opposite, one_maru_continuous,
double_maru - `detect_best_for_anchor`'s order) or when every pattern has failed; the edge is held until then.

A  every reversal watch of the run (REVERSAL_WATCH_START), candle by candle under the rule, next to today's outcome;
   + whether a later candle INSIDE a failed watch could itself open a watch (the catch-up question).
B  every pattern the engine detected (`detect_best_for_anchor`, breakouts / pullbacks / reversals): today's pick (by
   priority, read with the later candles) vs the rule's (the first SUCCESS in real time).
C  `continuous`: the detections where the variant picked by the code's order needs a confirmation while another
   variant has all three conditions.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/watch_realtime.py START END
Fetched like run_replay; nothing is written to artifacts/.
"""
import dataclasses
import io
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone

import pandas as pd

import engine_v2.run_replay as rr
from engine_v2.patterns.structure_patterns import BreakoutPatterns
from engine_v2.patterns.types import PatternStatus as PS

ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")
SHORT = {"continuous": "cont", "one_maru_opposite": "omo", "one_maru_continuous": "omc", "double_maru": "dm"}


def status(bp, p, i, d, T, k):
    """Pattern p anchored at i, read with the candles up to k only."""
    keep, bp.n_visible = bp.n_visible, k + 1
    try:
        c0 = bp._row(i)
        if k - i + 1 < (3 if p == "continuous" else 2):
            if not bp.check_break(c0, T, d) or int(c0.direction) != d:
                return "fail"
            if p != "continuous":
                return "pending" if c0.candle_type == "maru" else "fail"
            if k == i:
                return "pending"
            c1 = bp._row(i + 1)
            if int(c1.direction) != d:
                return "fail"
            return "pending" if c0.candle_type == "pinbar" or c1.candle_type in ("pinbar", "normal") else "fail"
        ev = getattr(bp, p)(i, d, T, do_confirm=True)
        if ev is None:
            return "fail"
        if ev.status in (PS.SUCCESS, PS.CONFIRMED):
            return "SUCCESS"
        return "wait" if k < i + 5 else "fail"
    finally:
        bp.n_visible = keep


def watch(bp, i, d, T):
    """-> (rows, (outcome, candle, pattern)) under the rule; candles past the detector's bound do not exist."""
    rows = []
    for k in range(i, min(i + 5, bp.n_visible - 1) + 1):
        st = {p: status(bp, p, i, d, T, k) for p in ORDER}
        rows.append((k, st))
        won = [p for p in ORDER if st[p] == "SUCCESS"]
        if won:
            return rows, ("success", k, won[0])
        if all(v == "fail" for v in st.values()):
            return rows, ("fail", k, None)
    return rows, ("open", rows[-1][0], None)


def continuous_variants(bp, i, d):
    """The three variants' condition counts, as `continuous` computes them (None if its gates fail)."""
    if i + 2 >= bp.n_visible:
        return None
    c0, c1, c2 = bp._row(i), bp._row(i + 1), bp._row(i + 2)
    if not all(int(c.direction) == d for c in (c0, c1, c2)):
        return None
    shape = (1 if c0.candle_type in ("normal", "maru") and c1.candle_type == "pinbar" and c2.candle_type == "maru" else
             2 if c0.candle_type == "pinbar" and c2.candle_type == "maru" else
             3 if c0.candle_type in ("normal", "maru") and c1.candle_type == "normal" and c2.candle_type == "maru" else None)
    if shape is None:
        return None
    beyond = float(c2.c) > max(float(c0.h), float(c1.h)) if d == 1 else float(c2.c) < min(float(c0.l), float(c1.l))
    c2ok = c2.candle_type == "maru" and int(c2.is_big_normal_as2) == 1 and beyond
    near = abs(float(c1.c) - float(c0.h if d == 1 else c0.l)) <= 0.00015
    sums = (int(c0.candle_type in ("normal", "maru") and int(c0.is_big_normal_as0) == 1) + int(c1.candle_type == "pinbar") + int(c2ok),
            int(c0.candle_type == "pinbar" and int(c0.is_big_normal_as0) == 1) + int(near) + int(c2ok),
            int(c0.candle_type == "normal" and int(c0.is_big_normal_as0) == 1) + int(c1.candle_type == "normal" and int(c1.is_big_normal_as1) == 1) + int(c2ok))
    return shape, sums


start, end = sys.argv[1], sys.argv[2]
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
calls, orig = {}, BreakoutPatterns.detect_best_for_anchor


def spy(self, idx, direction, break_threshold=None):
    ev = orig(self, idx, direction, break_threshold)
    key = (len(self.df), str(self.df["time"].iloc[int(idx)]), int(direction), None if break_threshold is None else round(float(break_threshold), 6), self.n_visible)
    if key not in calls:
        calls[key] = (self, int(idx), int(direction), break_threshold, ev)
    return ev


BreakoutPatterns.detect_best_for_anchor = spy
with redirect_stdout(io.StringIO()):
    df, eff, _ = rr.fetch_history_with_auto_extend(
        pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
        end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    df.attrs["pair"] = rr.CONFIG.pair
    seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
    res = rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
BreakoutPatterns.detect_best_for_anchor = orig
sys.stdout.reconfigure(encoding="utf-8")
lens = dict(res.meta.get("sub_lens_dfs") or {})
print(f"window {start} -> {end}: {len(df)} H1 candles")

# ---- A: the reversal watches
print("\nA  the reversal watches, candle by candle under the rule")
seen, tally = set(), Counter()
for name, frame, evs in [("H1", res.df, res.df.attrs.get("structure_events", []))] + [("M15", f, f.attrs.get("events", [])) for f in lens.values()]:
    frame = frame.reset_index(drop=True)
    bp = BreakoutPatterns(frame)
    for e in evs:
        m = e.meta or {}
        key = (name, m.get("sub_id", m.get("structure_id")), int(e.idx))
        if e.type != "REVERSAL_WATCH_START" or key in seen:
            continue
        seen.add(key)
        i, d, T = int(e.idx), -int(m["struct_direction"]), float(m.get("bos_frozen", e.price))
        best = orig(bp, i, d, T)
        today = "no pattern, the edge moved on this candle" if best is None else f"{best.name}, applied at {best.confirmation_idx if best.status == PS.CONFIRMED else best.end_idx}"
        rows, out = watch(bp, i, d, T)
        c0 = frame.iloc[i]
        who = "H1 structure" if name == "H1" else "M15 sub"
        print(f"\n  {who} {key[1]}  close-break candle {i} (opens {pd.Timestamp(c0['time']):%Y-%m-%d %H:%M})  reversal direction {d:+d}  edge {T:.5f}  close {c0['c']:.5f}")
        print(f"    today: {today}")
        for k, st in rows:
            c = frame.iloc[k]
            print(f"    {k} {c['candle_type']:<6} {int(c['direction']):+d}  o {c['o']:.5f} h {c['h']:.5f} l {c['l']:.5f} c {c['c']:.5f} | " + "  ".join(f"{SHORT[p]} {st[p]:<7}" for p in ORDER))
        n = out[1] - i + 1
        opened = any(v != "fail" for v in rows[0][1].values())
        print(f"    the rule: " + ("NO watch (the candle cannot start any pattern), the edge moves on this candle" if not opened else
                                 f"watch over {n} candle(s) {i}..{out[1]}, {out[0]}" + (f" by {out[2]}" if out[2] else "")))
        tally["close-breaks"] += 1
        tally["watch opens under the rule"] += opened
        tally[f"rule outcome: {out[0] if opened else 'no watch'}"] += 1
        tally["today: a pattern (marked today)"] += best is not None
        if best is not None and (out[0] != "success" or out[2] != best.name or out[1] != (best.confirmation_idx if best.status == PS.CONFIRMED else best.end_idx)):
            tally["today's reversal is NOT the rule's"] += 1
            print("    ** differs from today's reversal")
        if opened and out[0] == "fail":                       # the catch-up question: could a later candle of the failed watch open one?
            edge = float(c0["h"] if d == 1 else c0["l"])
            for j in range(i + 1, out[1] + 1):
                cj = frame.iloc[j]
                beyond_frozen = cj["c"] > T if d == 1 else cj["c"] < T
                beyond_moved = cj["c"] > edge if d == 1 else cj["c"] < edge
                if beyond_frozen and int(cj["direction"]) == d:
                    tally["a later candle of a failed watch closes beyond the held edge"] += 1
                    tally["  ... and beyond the first candle's wick too"] += beyond_moved
                    print(f"    ** candle {j} of this failed watch closes beyond the held edge" + (" and beyond the first candle's wick" if beyond_moved else ""))
                edge = max(edge, float(cj["h"])) if d == 1 else min(edge, float(cj["l"]))
for k, v in tally.items():
    print(f"  {k}: {v}")

# ---- B: every detected pattern, today's pick vs the first SUCCESS in real time
print("\nB  every pattern detected (breakouts, pullbacks, reversals): today's pick vs the first SUCCESS in real time")
b, shown = Counter(), 0
for (n_df, t, d, T, vis), (bp, i, d, T0, ev) in sorted(calls.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    if ev is None:
        continue
    b["detections with a pattern"] += 1
    apply_today = ev.confirmation_idx if ev.status == PS.CONFIRMED else ev.end_idx
    rows, out = watch(bp, i, d, T0)
    if out[0] == "success" and out[2] == ev.name and out[1] == apply_today:
        b["same pattern, same candle"] += 1
        continue
    kind = ("no success under the rule" if out[0] != "success" else
            "another pattern, EARLIER candle" if out[1] < apply_today else "another pattern, same candle" if out[1] == apply_today else "later candle")
    b[kind] += 1
    b[f"  {kind}: today {ev.name} {ev.status.name} -> rule {out[2]}"] += 1
    if shown < 12:
        shown += 1
        print(f"    frame of {n_df} candles, anchor {i} ({t[:16]}), direction {d:+d}, threshold {T}: today {ev.name} {ev.status.name} applied at {apply_today}; "
              f"the rule: {out[0]} {out[2] or ''} at {out[1]}")
for k, v in b.items():
    print(f"  {k}: {v}")

# ---- C: continuous, the variant order
print("\nC  continuous: the variant the code picks needs a confirmation while another variant has all three conditions")
c = Counter()
for (n_df, t, d, T, vis), (bp, i, d, T0, ev) in sorted(calls.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    v = continuous_variants(bp, i, d) if bp.check_break(bp._row(i), T0, d) else None
    if v is None:
        continue
    shape, sums = v
    c["anchors passing continuous's gates"] += 1
    first = next((n for n, s in enumerate(sums, 1) if s >= 2), None)
    if first is not None and sums[first - 1] == 2 and 3 in sums:
        c["picked variant has 2 of 3, a later variant has 3 of 3"] += 1
        print(f"    frame of {n_df} candles, anchor {i} ({t[:16]}), direction {d:+d}: shape {shape}, condition counts {sums}; the engine's result here: "
              f"{'none' if ev is None else ev.name + ' ' + ev.status.name}")
    if first is not None and first != shape:
        c["picked variant is not the candle shape's own variant"] += 1
for k, v in c.items():
    print(f"  {k}: {v}")
