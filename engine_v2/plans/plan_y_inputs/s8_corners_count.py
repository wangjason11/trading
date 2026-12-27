"""PLAN_Y stage 2: how often the three corners of the S8 landing review happen in real runs (answered by the user
2026-12-26, the cases `stage2-s8-review-*`). Nothing in the engine changes. Every MarketStructure run of a window
(repeated probe runs on the same candles counted once):
  A  a reversal is decided on a candle on which ANOTHER open watch of the set fails (all its patterns FAIL with the
     candles up to that candle)                                   -> "fail first" changes that watch's outcome / the barrier
  B  a close beyond the BOS edge from which no pattern can start  -> "no watch": B1 a set's first candle (today a
     watch that fails on its own candle), B2 a later candle of an open set (today nothing)
  C  a pullback pattern and a reversal from the SAME first candle take effect on the same candle (today the reversal
     only)                                                        -> "always both"
  D  for reference: a pullback confirmation and a reversal on one candle from DIFFERENT first candles (today both)

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s8_corners_count.py START END

A RECORD, not re-runnable as it is: it was run on the engine BEFORE the three answers were built (source `62fa623`;
output `s8_corners_count.txt`) and spies `MarketStructure._watch_from_succeeds_on`, which the "always both" change
removed. To run it again, check out `62fa623`.
"""
import dataclasses
import io
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone

import engine_v2.run_replay as rr
from engine_v2.patterns.structure_patterns import FAIL
from engine_v2.structure.market_structure import MarketState, MarketStructure

sys.stdout.reconfigure(encoding="utf-8")
start, end = sys.argv[1], sys.argv[2]
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
FOUND = {k: set() for k in "A B1 B2 C D".split()}
RUNS = [0]
orig_run, orig_same, orig_step = MarketStructure.run, MarketStructure._watch_from_succeeds_on, MarketStructure._bos_barrier_step


def key(ms, idx, extra=()):
    return (ms.timeframe, int(ms.struct_direction), str(ms.df["time"].iloc[int(idx)])[:16]) + tuple(extra)


def same_spy(self, first, k):
    out = orig_same(self, first, k)
    if out:
        FOUND["C"].add(key(self, k, (int(first),)))
    return out


def step_spy(self, i):
    st = self.state
    if st.bos_threshold is not None and st.state != MarketState.REVERSAL and st.watch_set:
        tracker, close = float(st.watch_tracker), float(self._c[i])
        if (self._beyond_bos(close, tracker) and st.state != MarketState.NONE
                and all(v == FAIL for v in self._watch_statuses(i, tracker, i).values())):
            FOUND["B2"].add(key(self, i))
    return orig_step(self, i)


def run_spy(self, *a, **kw):
    out = orig_run(self, *a, **kw)
    RUNS[0] += 1
    evs = self.events
    for e in evs:
        if e.type == "REVERSAL_WATCH_END" and e.meta["outcome"] == "failed" and int(e.idx) == int(e.meta["pattern_anchor_idx"]):
            FOUND["B1"].add(key(self, e.idx))
        if e.type == "REVERSAL_WATCH_END" and e.meta["outcome"] == "closed":
            if all(v == FAIL for v in self._watch_statuses(int(e.meta["pattern_anchor_idx"]), float(e.meta["bos_frozen"]), int(e.idx)).values()):
                FOUND["A"].add(key(self, e.idx, (int(e.meta["pattern_anchor_idx"]),)))
    rev = [e for e in evs if e.type == "REVERSAL_CANDIDATE"]
    for r in rev:
        a_idx = int(r.meta["apply_idx"])
        for e in evs:
            if e.type == "CTS_CONFIRMED" and int(e.idx) == a_idx and e.meta.get("pattern_anchor_idx") is not None:
                FOUND["D"].add(key(self, a_idx, (int(e.meta["pattern_anchor_idx"]), int(r.meta["pattern_anchor_idx"]))))
    return out


MarketStructure.run, MarketStructure._watch_from_succeeds_on, MarketStructure._bos_barrier_step = run_spy, same_spy, step_spy
with redirect_stdout(io.StringIO()):
    df, eff, _ = rr.fetch_history_with_auto_extend(
        pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
        end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    df.attrs["pair"] = rr.CONFIG.pair
    seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
    rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
print(f"window {start} -> {end}: {RUNS[0]} MarketStructure runs")
for k, label in (("A", "a watch fails on the candle another watch reverses"), ("B1", "a set's first candle from which no pattern can start (a watch that fails on its own candle)"),
                 ("B2", "a later candle of an open set that closes beyond the tracker, no pattern can start"),
                 ("C", "a pullback and a reversal from the SAME first candle on one candle (today: the reversal only)"),
                 ("D", "a pullback confirmation and a reversal on one candle, different first candles (today: both)")):
    print(f"  {k}  {label}: {len(FOUND[k])}")
    for f in sorted(FOUND[k]):
        print(f"       {f}")
