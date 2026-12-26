"""PLAN_Y stage 2, S9 step 0 (sec. 10.8.6): the TREND-side edge while a breakout forms. Nothing in the engine changes.

The trend-side edge = the active range's breakout bound (`range_hi` of a BUY structure, `range_lo` of a SELL one). Once
the cycle's CTS is confirmed the CTS zone's outer follows it (`CTS_THRESHOLD_UPDATED`, reason `range_sync`): a zone
edge the viewer draws; before that the bound is the range's only (`RANGE_UPDATED`, no zone). Today, at candle i:
  * a breakout pattern that starts on i and WILL succeed (found by looking ahead, takes effect at a): the candles
    i .. a-1 are stepped with the range FROZEN - the edge is held, the breakout applies at a;
  * no such pattern: candle i is stepped with the range live - the edge moves to i's wick ON candle i.
Which of the two happens on i is decided with candles after i. A run cut at i .. a-1 finds no pattern yet and moves
the edge (the hourly check's cuts 651, 747 and 1038 on the reference window).

The user's rule (sec. 10.6, built for the reversal side as the watch sets, S8): while a pattern from a close beyond
the edge is still forming the edge is HELD; the outcome is stamped on the candle that decides it; a later candle that
closes beyond the tracker opens its own watch; the first success wins.

This instrument reads, in every MarketStructure run of a window, each candle the scan reads as a first candle with an
active range, and plays the SAME watch-set rule on the trend side from it (candles up to k only, `status_at`):
  - what opens a watch (a close beyond the edge with a pattern still possible), the tracker, the watches of the set;
  - where the set is decided (the first success, or the candle its last pattern fails);
  - what today's run did on those candles (its breakout winners; where it moved the edge) and on how many candles its
    edge differs from the rule's;
  - on the pullback side (the range's other bound, no zone edge): how long a pullback pattern is undecided.
Identical findings from repeated runs on the same candles (the probes) are counted once.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s9_step0.py START END [--list]
"""
import dataclasses
import io
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone

import pandas as pd

import engine_v2.run_replay as rr
from engine_v2.patterns.structure_patterns import FAIL, PATTERN_ORDER, SUCCESS
from engine_v2.structure.market_structure import MarketState, MarketStructure

start, end = sys.argv[1], sys.argv[2]
LIST = "--list" in sys.argv
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
RUNS = {}          # id(ms) -> the calls of that run
SETS, PULL, WICK_ONLY, ONE_CANDLE = {}, {}, set(), set()
orig_best, orig_run = MarketStructure._best_bopb_pattern_at_anchor, MarketStructure.run


def spy(self, *, i, breakout_th, pullback_th, D):
    won = orig_best(self, i=i, breakout_th=breakout_th, pullback_th=pullback_th, D=D)
    st = self.state
    cyc0 = bool(self.enforce_cts0_new_extreme and st.cts is None)
    RUNS.setdefault(id(self), []).append(dict(
        i=int(i), bth=None if breakout_th is None else float(breakout_th),
        pth=None if pullback_th is None else float(pullback_th), cyc0=cyc0, state=st.state.value,
        zone=st.cts_threshold is not None,
        pull_ok=st.state not in (MarketState.NONE, MarketState.PULLBACK, MarketState.PULLBACK_RANGE),
        won=None if won is None else (won[2], int(won[1]), won[0].name)))
    return won


def statuses(ms, first, direction, lock, k):
    return {p: ms._bp.status_at(p, int(first), int(direction), float(lock), int(k)) for p in PATTERN_ORDER}


def play_set(ms, i, lock, d):
    """The watch-set rule on the trend side from candle i (a close beyond `lock`, a pattern still possible)."""
    end_idx = int(ms._effective_end)
    beyond = (lambda a, b: a > b) if d == 1 else (lambda a, b: a < b)
    wick = (lambda k: float(ms._h[k])) if d == 1 else (lambda k: float(ms._l[k]))
    watches, tracker, opened, edge, moves = [(i, lock)], wick(i), [(i, lock)], lock, []
    for k in range(i + 1, end_idx + 1):
        for s, lk in watches:
            won = next((p for p, v in statuses(ms, s, d, lk, k).items() if v == SUCCESS), None)
            if won is not None:
                return dict(outcome="success", at=k, first=s, pattern=won, lock=lk, opened=opened, moves=moves, tracker=tracker)
        if beyond(float(ms._c[k]), tracker) and any(v != FAIL for v in statuses(ms, k, d, tracker, k).values()):
            watches.append((k, tracker)); opened.append((k, tracker))
        if beyond(wick(k), tracker):
            tracker = wick(k)
        watches = [(s, lk) for s, lk in watches if any(v != FAIL for v in statuses(ms, s, d, lk, k).values())]
        new_edge = watches[0][1] if watches else tracker
        if new_edge != edge:
            moves.append((k, new_edge)); edge = new_edge
        if not watches:
            return dict(outcome="fail", at=k, opened=opened, moves=moves, tracker=tracker)
    return dict(outcome="open at the run's last candle", at=end_idx, opened=opened, moves=moves, tracker=tracker)


def run_spy(self, *a, **kw):
    out = orig_run(self, *a, **kw)
    calls = RUNS.pop(id(self), [])
    if not calls:
        return out
    d = int(self.struct_direction)
    t = self.df["time"]
    tf = "H1" if (pd.Timestamp(t.iloc[1]) - pd.Timestamp(t.iloc[0])) >= pd.Timedelta(minutes=60) else "M15"
    ts = lambda k: str(pd.Timestamp(t.iloc[int(k)]))[:16]
    beyond = (lambda x, y: x > y) if d == 1 else (lambda x, y: x < y)
    wick = (lambda k: float(self._h[k])) if d == 1 else (lambda k: float(self._l[k]))
    wins = {c["i"]: c["won"] for c in calls if c["won"] is not None}
    edge_events = sorted((int(e.idx), float(e.meta["hi" if d == 1 else "lo"])) for e in self.events
                         if e.type == "RANGE_UPDATED" and e.meta.get("hi") is not None)
    zone_events = sorted((int(e.idx), float(e.price)) for e in self.events if e.type == "CTS_THRESHOLD_UPDATED")
    covered = -1
    for c in calls:
        i = c["i"]
        if c["cyc0"]:
            continue
        # ---- the pullback side (the range's other bound): how long a pullback pattern is undecided
        if c["pth"] is not None and c["pull_ok"] and beyond(c["pth"], float(self._c[i])):
            st_i = statuses(self, i, -d, c["pth"], i)
            if any(v != FAIL for v in st_i.values()):
                dec = None
                for k in range(i + 1, int(self._effective_end) + 1):
                    sk = statuses(self, i, -d, c["pth"], k)
                    won = next((p for p, v in sk.items() if v == SUCCESS), None)
                    if won is not None:
                        dec = ("success", k, won); break
                    if all(v == FAIL for v in sk.values()):
                        dec = ("fail", k, None); break
                dec = dec or ("open at the run's last candle", int(self._effective_end), None)
                PULL.setdefault((tf, d, ts(i), round(c["pth"], 5)), (dec[0], dec[1] - i, dec[2], c["won"] and (c["won"][0], c["won"][1] - i, c["won"][2]), c["state"]))
        # ---- the trend side
        if c["bth"] is None or i <= covered:
            continue
        lock = c["bth"]
        if not beyond(float(self._c[i]), lock):
            if beyond(wick(i), lock):
                WICK_ONLY.add((tf, d, ts(i), round(lock, 5)))
            continue
        if all(v == FAIL for v in statuses(self, i, d, lock, i).values()):
            ONE_CANDLE.add((tf, d, ts(i), round(lock, 5)))
            continue
        r = play_set(self, i, lock, d)
        e = r["at"]
        covered = e
        # today's run on the set's candles: its breakout winners, where it moved the edge
        today_wins = sorted((w[1], j, w[2]) for j, w in wins.items() if i <= j <= e and w[0] == "breakout")
        other_wins = sorted((w[1], j, w[0], w[2]) for j, w in wins.items() if i <= j <= e and w[0] != "breakout")
        today_moves, prev = [], lock
        for k, p in edge_events:
            if i <= k <= e and round(p, 5) != round(prev, 5):
                today_moves.append((k, p)); prev = p
        zone_moves = [(k, p) for k, p in zone_events if i <= k <= e]
        # the edge after each candle: today's vs the rule's (success: both end with the breakout - compared before it)
        last = e if r["outcome"] != "success" else e - 1
        held = 0
        te = re_ = lock
        tm, rm = dict(today_moves), dict(r["moves"])
        for k in range(i, last + 1):
            te, re_ = tm.get(k, te), rm.get(k, re_)
            held += (round(te, 5) != round(re_, 5))
        end_same = round(te, 5) == round(re_, 5)
        if r["outcome"] == "success":
            same = bool(today_wins) and today_wins[0] == (e, r["first"], r["pattern"])
        elif r["outcome"] == "fail":
            same = not today_wins
        else:
            same = None
        key = (tf, d, ts(i), round(lock, 5))
        if key not in SETS:
            SETS[key] = dict(
                outcome=r["outcome"], candles=e - i, watches=len(r["opened"]), same=same, held=held, end_same=end_same,
                zone=c["zone"], zone_moves=len(zone_moves), other=bool(other_wins),
                line=(f"{tf} {d:+d} | first candle {ts(i)} lock {lock:.5f} ({'a CTS zone edge' if c['zone'] else 'the range bound only'}) | watches {[(ts(s), round(lk, 5)) for s, lk in r['opened']]} | "
                      f"the rule: {r['outcome']} on {ts(e)}" + (f" ({r['pattern']} from {ts(r['first'])})" if r["outcome"] == "success" else f", tracker {r['tracker']:.5f}")
                      + f"; edge moves {[(ts(k), round(p, 5)) for k, p in r['moves']]} | today: breakouts {[(ts(j), n, 'on ' + ts(a)) for a, j, n in today_wins]}"
                      + (f", other {[(ts(j), kind, n, 'on ' + ts(a)) for a, j, kind, n in other_wins]}" if other_wins else "")
                      + f"; edge moves {[(ts(k), round(p, 5)) for k, p in today_moves]} | edge differs on {held} candle(s)"
                      + (f" | the CTS zone's edge moved on {[ts(k) for k, _ in zone_moves]}" if zone_moves else "")))
    return out


MarketStructure._best_bopb_pattern_at_anchor = spy
MarketStructure.run = run_spy
try:
    with redirect_stdout(io.StringIO()):
        df, eff, _ = rr.fetch_history_with_auto_extend(
            pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
            end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
        df.attrs["pair"] = rr.CONFIG.pair
        seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
        rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
finally:
    MarketStructure._best_bopb_pattern_at_anchor, MarketStructure.run = orig_best, orig_run

sys.stdout.reconfigure(encoding="utf-8")
print(f"window {start} -> {end}")
t = Counter()
for (tf, *_), s in SETS.items():
    t[(tf, "1 trend-side watch sets (a close beyond the edge, a pattern still possible)")] += 1
    t[(tf, f"2   decided by the rule: {s['outcome']}")] += 1
    t[(tf, "3   with 2 or more watches")] += s["watches"] > 1
    if s["same"] is not None:
        t[(tf, f"4   today's run {'agrees' if s['same'] else 'DIFFERS'} on the outcome ({s['outcome']})")] += 1
    t[(tf, "5   sets where today's edge differs from the rule's on at least one candle")] += s["held"] > 0
    t[(tf, "6   candles on which today's edge differs from the rule's (all sets)")] += s["held"]
    t[(tf, "7   failed sets that end on another edge than today's")] += (not s["end_same"]) and s["outcome"] == "fail"
    t[(tf, "71  sets on a CTS zone edge (the cycle's CTS confirmed: the viewer draws it)")] += s["zone"]
    t[(tf, "72    of them: today's edge differs from the rule's on at least one candle")] += s["zone"] and s["held"] > 0
    t[(tf, "73    of them: candles on which it differs")] += s["held"] if s["zone"] else 0
    t[(tf, "74  sets with a pullback taking effect inside them today")] += s["other"]
    t[(tf, f"8   decided {min(s['candles'], 6)} candle(s) after the first ({s['outcome']})")] += 1
for tf, *_ in WICK_ONLY:
    t[(tf, "9 wick beyond the edge, no close: the edge moves on that candle (decided on its own candle)")] += 1
for tf, *_ in ONE_CANDLE:
    t[(tf, "A close beyond the edge, no pattern possible from that candle: the edge moves on it")] += 1
for (tf, *_), (out, n, name, won, state) in PULL.items():
    t[(tf, "B pullback side: a close beyond the range's other bound with a pattern still possible")] += 1
    t[(tf, f"C   decided: {out}")] += 1
    t[(tf, f"D   decided {min(n, 6)} candle(s) after the first ({out})")] += 1
    t[(tf, "E   today's run applies that pullback on the same candle")] += bool(out == "success" and won and won[0] == "pullback" and won[1] == n)
    t[(tf, "F   a success today's run does NOT apply as that pullback")] += bool(out == "success" and not (won and won[0] == "pullback" and won[1] == n))
for k, v in sorted(t.items()):
    print(f"  {k[0]}  {k[1][3:] if k[1][1].isdigit() else k[1][2:]}: {v}")
show = [s["line"] for k, s in sorted(SETS.items()) if LIST or s["same"] is False or s["watches"] > 1 or s["other"] or (s["outcome"] == "fail" and not s["end_same"])]
print(f"\nsets listed ({'all' if LIST else 'where today differs on the outcome or the final edge, with 2+ watches, or with a pullback inside'}): {len(show)}")
for line in show:
    print("  " + line)
odd = [(k, v) for k, v in sorted(PULL.items()) if v[0] == "success" and not (v[3] and v[3][0] == "pullback" and v[3][1] == v[1])]
print(f"\npullback-side successes today's run does not apply as that pullback: {len(odd)}")
for (tf, d, ti, th), (out, n, name, won, state) in odd:
    print(f"  {tf} {d:+d} | first candle {ti} bound {th} state {state} | the rule: {name} after {n} candle(s) | today's winner from that candle: {won}")
