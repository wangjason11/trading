"""PLAN_Y stage 2, design point 4 (sec. 10.6c): the user's WATCH SETS (2026-12-24), replayed on a window.

The design: while a reversal watch holds the BOS edge, a temp tracker follows the edge "as if no lock was in place"
(it starts on the watch candle's wick and moves to every further wick). A later candle that closes beyond the tracker
(and can start a pattern) opens its OWN watch, locked on the tracker's value before that candle. Overlapping watches
form a watch set. The knowable edge = the lock of the earliest-started watch still active; a watch that fails only
drops its lock; the set fails when its last watch fails (the edge := the tracker, then); the first SUCCESS in real
time ends the set with a reversal.

Two readings of the 3-candle pattern on its 2nd candle are replayed:
  early   it can already FAIL there when the 2nd candle breaks one of its must-haves (direction, shape)
  strict  it stays PENDING until its 3rd candle exists

Each set starts on one of today's REVERSAL_WATCH_START candles (the first one not inside the previous set) with
today's frozen edge, and is compared with today's run: the reversal (anchor, pattern, candle), the watch starts, the
edge once the set has failed.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/watch_sets.py START END [CACHE.pkl]
Fetched like run_replay; nothing is written to artifacts/. CACHE.pkl (optional): the run's frames + events are read
from it if it exists, else written there.
"""
import dataclasses
import io
import pickle
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from engine_v2.patterns.structure_patterns import BreakoutPatterns
from engine_v2.patterns.types import PatternStatus as PS

ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")
SHORT = {"continuous": "cont", "one_maru_opposite": "omo", "one_maru_continuous": "omc", "double_maru": "dm"}
CAP = 5                                                    # a watch = its first candle + 5 more (the user's 6)


def load(start, end, cache):
    if cache is not None and cache.exists():
        return pickle.loads(cache.read_bytes())
    import engine_v2.run_replay as rr
    rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                    end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
    with redirect_stdout(io.StringIO()):
        df, eff, _ = rr.fetch_history_with_auto_extend(
            pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
            end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
        df.attrs["pair"] = rr.CONFIG.pair
        seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
        res = rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
    frames = [("H1", res.df, res.df.attrs.get("structure_events", []))]
    frames += [("M15", f, f.attrs.get("events", [])) for f in dict(res.meta.get("sub_lens_dfs") or {}).values()]
    run = []
    for name, f, evs in frames:
        f = f.reset_index(drop=True)
        cols = [c for c in f.columns if f[c].dtype != object or c in ("candle_type", "time")]
        run.append((name, f[cols].copy(), [(int(e.idx), e.type, None if e.price is None else float(e.price), dict(e.meta or {})) for e in evs]))
    if cache is not None:
        cache.write_bytes(pickle.dumps(run))
    return run


def status(bp, p, i, d, T, k, strict):
    """Pattern p anchored at i against the edge T, read with the candles up to k only."""
    keep, bp.n_visible = bp.n_visible, k + 1
    try:
        c0 = bp._row(i)
        if k - i + 1 < (3 if p == "continuous" else 2):               # not all its candles exist: pending or fail
            if not bp.check_break(c0, T, d) or int(c0.direction) != d:
                return "fail"
            if p != "continuous":
                return "pending" if c0.candle_type == "maru" else "fail"
            if k == i or strict:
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
        return "wait" if k < i + CAP else "fail"
    finally:
        bp.n_visible = keep


def run_set(bp, f, i0, T0, d, last, strict):
    """-> (rows, outcome). rows: (k, tracker, [(start, lock, statuses)], knowable edge after k, opened, failed).
    outcome: ("success", k, anchor, pattern, tied) | ("fail", k, tracker) | ("open", k)."""
    beyond = (lambda a, b: a > b) if d == 1 else (lambda a, b: a < b)
    wick = (lambda k: float(f.at[k, "h"])) if d == 1 else (lambda k: float(f.at[k, "l"]))
    further = max if d == 1 else min
    tracker, active, rows = None, [], []
    for k in range(i0, last + 1):
        opened = None
        read = lambda s, T: (s, T, {p: status(bp, p, s, d, T, k, strict) for p in ORDER})
        states = [read(s, T) for s, T in active]              # 1) the watches already open are read first
        won = [(s, next(p for p in ORDER if st[p] == "SUCCESS")) for s, T, st in states if "SUCCESS" in st.values()]
        if won:                                               #    a success ends the set: no watch opens on this candle
            rows.append((k, further(tracker, wick(k)), states, active[0][1], None, []))
            return rows, ("success", k, won[0][0], won[0][1], len(won) > 1)
        if k == i0:                                           # 2) may this candle open a watch (against the tracker BEFORE it)?
            active.append((i0, T0))
            tracker, opened = wick(i0), i0
        else:
            if beyond(float(f.at[k, "c"]), tracker) and any(status(bp, p, k, d, tracker, k, strict) != "fail" for p in ORDER):
                active.append((k, tracker))
                opened = k
            tracker = further(tracker, wick(k))               # 3) the tracker moves to this candle's wick
        if opened is not None:
            states.append(read(*active[-1]))
        failed = [s for s, T, st in states if all(v == "fail" for v in st.values())]
        active = [(s, T) for s, T in active if s not in failed]   # 4) a failed watch drops its lock
        rows.append((k, tracker, states, active[0][1] if active else tracker, opened, failed))
        if not active:
            return rows, ("fail", k, tracker)
    return rows, ("open", last)


def main():
    start, end = sys.argv[1], sys.argv[2]
    run = load(start, end, Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"window {start} -> {end}")
    tally = {False: Counter(), True: Counter()}
    done = set()
    for name, f, evs in run:
        bp = BreakoutPatterns(f)
        by = defaultdict(list)
        for idx, typ, price, m in evs:
            by[m.get("sub_id", m.get("structure_id"))].append((idx, typ, price, m))
        for sid, sevs in by.items():
            if (name, sid) in done:
                continue
            starts = sorted({(i, float(m.get("bos_frozen", p)), -int(m["struct_direction"])) for i, t, p, m in sevs if t == "REVERSAL_WATCH_START"})
            if not starts:
                continue
            done.add((name, sid))
            today_starts = {i for i, _, _ in starts}
            rev = next(((i, m["pattern_anchor_idx"], m["pat"]) for i, t, p, m in sevs if t == "STATE_CHANGED" and m.get("reason") == "reversal_pattern"), None)
            edges = sorted((i, p) for i, t, p, m in sevs if t in ("BOS_THRESHOLD_UPDATED", "BOS_CONFIRMED"))
            other = sorted((i, t) for i, t, p, m in sevs if t in ("BOS_CONFIRMED", "CTS_CONFIRMED", "CTS_ESTABLISHED", "CTS_RECONFIRMED"))
            last = max(i for i, *_ in sevs)                        # the structure's last event: no candle after it is read
            who = f"{'H1 structure' if name == 'H1' else 'M15 sub'} {sid}"
            for strict in (False, True):
                t, covered = tally[strict], -1
                for i0, T0, d in starts:
                    if i0 <= covered:
                        continue
                    rows, out = run_set(bp, f, i0, T0, d, last, strict)
                    covered = out[1]
                    watches = [r[4] for r in rows if r[4] is not None]
                    t["watch sets"] += 1
                    t["watches"] += len(watches)
                    t[f"sets with {len(watches)} watch(es)"] += 1
                    t[f"set outcome: {out[0]}"] += 1
                    t[f"set length {out[1] - i0 + 1} candle(s)"] += 1
                    t["most watches active at once"] = max(t["most watches active at once"], max(len(r[2]) for r in rows))
                    notes = []
                    extra, missing = [w for w in watches if w not in today_starts], [i for i in today_starts if i0 <= i <= out[1] and i not in watches]
                    if extra:
                        t["watch starts that are not a close-break today"] += len(extra)
                        notes.append(f"opens a watch at {extra} where today has no close-break")
                    if missing:
                        t["today's close-breaks inside the set that open no watch"] += len(missing)
                        notes.append(f"today's close-break(s) {missing} open no watch here")
                    if out[0] == "success":
                        same = rev is not None and rev == (out[1], out[2], out[3])
                        t["reversal = today's (same first candle, pattern, candle)" if same else "reversal DIFFERS from today's"] += 1
                        t["two watches succeed on the same candle"] += out[4]
                        if not same:
                            notes.append(f"reversal at {out[1]} from the watch opened at {out[2]} by {out[3]}; today: {rev}")
                    elif out[0] == "fail":
                        today_edge = next((p for i, p in reversed(edges) if i <= out[1]), None)
                        same = today_edge is not None and abs(today_edge - out[2]) < 1e-9
                        t["failed set: the edge it ends on = today's edge at that candle" if same else "failed set: the edge it ends on DIFFERS from today's"] += 1
                        if not same:
                            notes.append(f"ends on {out[2]:.5f}; today's edge at {out[1]} is {today_edge}")
                        if rev is not None and i0 <= rev[1] <= out[1]:
                            t["failed set that holds today's reversal"] += 1
                            notes.append(f"today's reversal {rev} starts inside this failed set")
                    inside = [(i, ty) for i, ty in other if i0 < i <= out[1]]
                    if inside:
                        t["sets with another structure event of the same structure inside"] += 1
                        notes.append(f"other events inside: {inside}")
                    t["candles where the knowable edge is held (not today's)"] += out[1] - i0
                    if strict and len(watches) == 1 and not notes:
                        continue                                  # the strict pass prints only what is worth reading
                    print(f"\n[{'strict' if strict else 'early'}] {who}: set {i0}..{out[1]} (first candle opens {pd.Timestamp(f.at[i0, 'time']):%Y-%m-%d %H:%M}), "
                          f"reversal direction {d:+d}, {len(watches)} watch(es), {out[0]}" + (f" by {out[3]} of the watch opened at {out[2]}" if out[0] == "success" else ""))
                    for k, tr, states, know, opened, failed in rows:
                        c = f.iloc[k]
                        ws = " | ".join(f"w{s} lock {T:.5f}: " + " ".join(f"{SHORT[p]} {st[p]}" for p in ORDER) for s, T, st in states)
                        print(f"   {k} {c['candle_type']:<6} {int(c['direction']):+d} h {c['h']:.5f} l {c['l']:.5f} c {c['c']:.5f}  tracker {tr:.5f}  knowable {know:.5f}"
                              + (f"  OPENS w{opened}" if opened is not None else "") + (f"  FAILS {['w%d' % s for s in failed]}" if failed else "") + f"\n        {ws}")
                    for n in notes:
                        print(f"   ** {n}")
    for strict in (False, True):
        print(f"\n== tally, the 3-candle pattern on its 2nd candle: {'STRICT (always pending)' if strict else 'EARLY (may fail there)'}")
        for k, v in sorted(tally[strict].items()):
            print(f"  {k}: {v}")


main()
