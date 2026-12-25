"""PLAN_Y stage 2, design point 5 (sec. 10.7): the window's FIRST structure.

`structure_engine` picks structure 0 with Scenario 1: `identify_start_scenario_1(df, input_idx=df.index.max())` -
from the frame's LAST candle, look back 183 days, take the highest high and the lowest low; the structure starts at
the one further back (the low first = a BUY structure from the low, the high first = a SELL structure from the
high). A replay frame is shorter than 183 days and starts at the window's first day, so the pick reads the whole
window, its end included. Nothing in the engine changes here.

1  the pick of a run that ENDS at each H1 candle of the frame (frame-only history, like a re-run on cut data)
2  the same pick with the half-year of candles before the frame (the rule as written: 183 days back from the candle)
3  the engine switched on ONCE, at the frame's first candle, with N days of candles behind it (H1 only): the
   structures it carries into the window, against today's run

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/first_structure_pick.py START END [DAYS ...]
Fetched like run_replay; nothing is written to artifacts/. Part 3 runs once per DAYS given (e.g. 183 120 90 60 30):
the days of candles behind the switch-on candle that the pick reads (one H1-only engine run each, + today's).
"""
import dataclasses
import io
import sys
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone

import pandas as pd

import engine_v2.run_replay as rr
import engine_v2.structure.structure_engine as se
from engine_v2.structure.identify_start import identify_start_scenario_1

start, end = sys.argv[1], sys.argv[2]
rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
sys.stdout.reconfigure(encoding="utf-8")
with redirect_stdout(io.StringIO()):
    df, eff, d0 = rr.fetch_history_with_auto_extend(
        pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
        end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    first = pd.Timestamp(df["time"].iloc[0])
    pre = rr._get_history_retrying(pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe,          # its own request: OANDA caps one at 5,000 candles
                                   start=rr._floor_to_day_start((first - timedelta(days=184)).to_pydatetime()), end=first.to_pydatetime())
    long = pd.concat([pre[pd.to_datetime(pre["time"], utc=True) < first], df], ignore_index=True)
off = int((pd.to_datetime(long["time"], utc=True) == first).to_numpy().nonzero()[0][0])   # the frame's first candle, in the long frame
assert len(long) - off == len(df) and (long["h"].to_numpy()[off:] == df["h"].to_numpy()).all()
tm = lambda fr, i: f"{pd.Timestamp(fr['time'].iloc[i]):%Y-%m-%d %H:%M}"
side = {1: "BUY", -1: "SELL"}
print(f"window {start} -> {end}: the frame = {len(df)} H1 candles, {tm(df, 0)} .. {tm(df, len(df) - 1)}; the long frame starts {tm(long, 0)} ({off} candles earlier)")
m = d0.meta
print(f"today's pick (read at the frame's last candle): {side[d0.struct_direction]} from H1 {d0.start_idx} ({tm(df, d0.start_idx)}); "
      f"the frame's high {m['hi_price']:.5f} at H1 {m['hi_idx']} ({tm(df, m['hi_idx'])}), its low {m['lo_price']:.5f} at H1 {m['lo_idx']} ({tm(df, m['lo_idx'])})")


def picks(fr, lo, hi, shift, label):
    print(f"\n{label}")
    prev, rows = None, []
    for t in range(lo, hi + 1):
        d = identify_start_scenario_1(fr.iloc[: t + 1], input_idx=t, lookback_days=183, min_history=0)
        cur = (d.start_idx, d.struct_direction)
        if cur != prev:
            rows.append((t, d))
            prev = cur
    for n, (t, d) in enumerate(rows):
        until = rows[n + 1][0] - 1 if n + 1 < len(rows) else hi
        s = d.start_idx - shift
        where = f"H1 {s}" if s >= 0 else f"{-s} candles before the frame"
        print(f"   a run ending at H1 {t - shift:>4} .. {until - shift:>4} ({tm(fr, t)} .. {tm(fr, until)}), {until - t + 1:>4} candle(s): "
              f"{side[d.struct_direction]:<4} from {where} ({tm(fr, d.start_idx)}, {'low' if d.struct_direction == 1 else 'high'} "
              f"{float(fr['l' if d.struct_direction == 1 else 'h'].iloc[d.start_idx]):.5f})")
    print(f"   -> {len(rows)} different pick(s); the last one holds from H1 {rows[-1][0] - shift} ({tm(fr, rows[-1][0])})")
    return rows


picks(df, 1, len(df) - 1, 0, "1  the pick of a run that ends at each H1 candle - the frame's candles only")
r2 = picks(long, off, len(long) - 1, off, "2  the same, with the half-year before the frame (183 days back from each candle)")

if len(sys.argv) > 3:
    def h1_run(fr, input_idx, lookback):
        orig = se.identify_start_scenario_1

        def forced(d, *, input_idx=None, _i=input_idx, **kw):
            if _i is None:
                return orig(d, input_idx=int(d.index.max()), **kw)                      # today's: read at the frame's last candle
            return orig(d, input_idx=_i, lookback_days=lookback, min_history=50)        # read once, at the frame's first candle

        se.identify_start_scenario_1 = forced
        try:
            with redirect_stdout(io.StringIO()):
                fr = fr.copy()
                fr.attrs["pair"] = rr.CONFIG.pair
                seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, fr["time"].iloc[0], ())
                res = rr.run_pipeline(fr, lower_timeframes=(), floor_seeds=seeds)
        finally:
            se.identify_start_scenario_1 = orig
        return res.df.reset_index(drop=True), list(res.df.attrs.get("structure_events", []))

    def structures(fr, evs, shift):
        out = {}
        w = lambda i: (f"H1 {i - shift}" if i >= shift else f"{shift - i} before the frame") + f" ({tm(fr, i)})"
        for e in evs:
            sid = (e.meta or {}).get("structure_id")
            o = out.setdefault(sid, {"dir": (e.meta or {}).get("struct_direction"), "first": int(e.idx), "last": int(e.idx), "n": 0, "in": 0, "rev": None, "marks": []})
            o["last"], o["n"], o["in"] = max(o["last"], int(e.idx)), o["n"] + 1, o["in"] + (int(e.idx) >= shift)
            if e.type == "STATE_CHANGED" and (e.meta or {}).get("reason") == "reversal_pattern":
                o["rev"] = int(e.idx)
            if e.type in ("BOS_CONFIRMED", "CTS_CONFIRMED") and int(e.idx) >= shift - 400:
                o["marks"].append(f"{e.type} {float(e.price):.5f} at {w(int(e.idx))}")
        for sid, o in sorted(out.items()):
            print(f"   structure {sid}: {side.get(o['dir'], o['dir'])}, first event {w(o['first'])}, last event {w(o['last'])}, {o['n']} events ({o['in']} inside the frame)"
                  + (f", reversed at {w(o['rev'])}" if o["rev"] is not None else ", open at the frame's end"))
            if o["last"] >= shift:
                for mk in o["marks"]:
                    print(f"        {mk}")
        return out

    key = lambda e, shift: (int(e.idx) - shift, e.type, None if e.price is None else round(float(e.price), 6), (e.meta or {}).get("struct_direction"))
    print("\n3  the engine switched on ONCE at the frame's first candle, with N days of candles before it (H1 only)")
    f_now, e_now = h1_run(df, None, None)
    print("  today's run (the frame only, the pick read at its last candle):")
    structures(f_now, e_now, 0)
    sa = set(key(e, 0) for e in e_now)
    for L in map(int, sys.argv[3:]):
        d_on = identify_start_scenario_1(long, input_idx=off, lookback_days=L, min_history=50)
        print(f"\n  switched on at {tm(long, off)} with {L} days behind it: the pick = {side[d_on.struct_direction]} from {off - d_on.start_idx} candles before the frame "
              f"({tm(long, d_on.start_idx)})" + (" [moved to candle 50: too close to the long frame's start]" if d_on.meta.get("too_early") else ""))
        f_on, e_on = h1_run(long, off, L)
        structures(f_on, e_on, off)
        sb = set(k for k in (key(e, off) for e in e_on) if k[0] >= 0)
        only = sorted(sa ^ sb)
        print(f"   events inside the frame: today {len(sa)}, this run {len(sb)}; the same in both {len(sa & sb)}; only in one {len(only)}"
              + (f"; the last such one at H1 {only[-1][0]} ({tm(df, only[-1][0])})" if only else ""))
        print(f"   candle types inside the frame that differ from today's run: {int((f_now['candle_type'].to_numpy() != f_on['candle_type'].to_numpy()[off:]).sum())}")
