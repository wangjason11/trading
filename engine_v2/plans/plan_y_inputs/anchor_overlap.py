"""PLAN_Y stage 2 (sec. 10.8): patterns hidden behind an earlier candle's pattern. Nothing in the engine changes.

Today the market structure reads patterns one ANCHOR at a time: at candle i it looks ahead for a pattern that starts
at i (a breakout, a pullback or a reversal); if one takes effect at candle a, the candles i+1 .. a-1 are stepped
without any pattern read and the scan goes on at a+1. A pattern that STARTS on one of those candles is never read,
even if it would have succeeded before candle a. The user's rule (sec. 10.6c / 10.6d): the first pattern to succeed
in real time wins, in every use of the patterns.

This counts, in one run, every such hidden pattern: for each winner (first candle i, takes effect at a) and each
candle j in i+1 .. a-1, the pattern today's functions find from j against the same thresholds the winner was read
with (a breakout in the structure's direction; a pullback against it where a pullback may be read), kept when it
takes effect BEFORE a (or ON a: listed apart). Every MarketStructure run is read (the H1 run, the M15 subs, the
probes' bounded runs); identical findings from repeated runs on the same candles are counted once.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/anchor_overlap.py START END
"""
import dataclasses
import io
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timezone

import pandas as pd

import engine_v2.run_replay as rr
from engine_v2.structure.market_structure import MarketState, MarketStructure

start, end = sys.argv[1], sys.argv[2]
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
winners, hidden, rows = set(), {}, {}
orig = MarketStructure._best_bopb_pattern_at_anchor


def spy(self, *, i, breakout_th, pullback_th, D):
    won = orig(self, i=i, breakout_th=breakout_th, pullback_th=pullback_th, D=D)
    if won is None:
        return won
    ev, a, kind = won
    st, d = self.state, int(self.struct_direction)
    t = self.df["time"]
    tf = "H1" if (pd.Timestamp(t.iloc[1]) - pd.Timestamp(t.iloc[0])) >= pd.Timedelta(minutes=60) else "M15"
    ts = lambda k: str(pd.Timestamp(t.iloc[int(k)]))[:16]
    cyc0 = bool(self.enforce_cts0_new_extreme and st.cts is None)
    w = (tf, d, ts(i), ts(a), kind, ev.name, cyc0)
    winners.add(w)
    if cyc0 or a <= i + 1:
        return won
    pull_ok = st.state not in (MarketState.NONE, MarketState.PULLBACK, MarketState.PULLBACK_RANGE)
    for j in range(i + 1, a):
        for kj, dj, th, ok in (("breakout", d, breakout_th, True), ("pullback", -d, pullback_th, pull_ok)):
            if not ok:
                continue
            h = self._bp.detect_best_for_anchor(j, dj, th)
            if h is None:
                continue
            aj = self._apply_idx(h)
            if aj is None or aj > a:
                continue
            key = w + (ts(j), ts(aj), kj, h.name, "before" if aj < a else "same candle")
            if key not in hidden:
                hidden[key] = (st.state.value, None if th is None else round(float(th), 5))
    return won


MarketStructure._best_bopb_pattern_at_anchor = spy
try:
    with redirect_stdout(io.StringIO()):
        df, eff, _ = rr.fetch_history_with_auto_extend(
            pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
            end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
        df.attrs["pair"] = rr.CONFIG.pair
        seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
        rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
finally:
    MarketStructure._best_bopb_pattern_at_anchor = orig

sys.stdout.reconfigure(encoding="utf-8")
print(f"window {start} -> {end}")
t = Counter()
for tf, d, ti, ta, kind, name, cyc0 in winners:
    t[(tf, "patterns that took effect (distinct)")] += 1
    t[(tf, f"  as a {kind}")] += 1
    t[(tf, "  the first breakout of a structure (its own routine; not read here)")] += cyc0
    t[(tf, "  taking effect 2 or more candles after their first candle (candles in between are not read)")] += (pd.Timestamp(ta) - pd.Timestamp(ti)) > (pd.Timedelta(hours=1) if tf == "H1" else pd.Timedelta(minutes=15))
seen_w = Counter()
for key in hidden:
    tf, kind, kj, when = key[0], key[4], key[9], key[11]
    t[(tf, f"HIDDEN: a {kj} from a later candle, in effect {when} the {kind} that hid it")] += 1
    seen_w[key[:7]] += 1
for w in seen_w:
    t[(w[0], "winners that hide at least one pattern")] += 1
for k, v in sorted(t.items()):
    print(f"  {k[0]}  {k[1]}: {v}")
print("\nevery hidden pattern (TF, structure direction | winner: first candle -> takes effect, kind, pattern | hidden: first candle -> would take effect, kind, pattern, when | state, threshold):")
for key in sorted(hidden, key=lambda k: (k[0], k[2], k[7])):
    tf, d, ti, ta, kind, name, _, tj, taj, kj, nj, when = key
    print(f"  {tf} {d:+d} | {ti} -> {ta} {kind} {name} | {tj} -> {taj} {kj} {nj} ({when}) | {hidden[key][0]}, {hidden[key][1]}")
