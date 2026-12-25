"""PLAN_Y stage 2, design point 4 (sec. 10.6d): the user's FINAL real-time pattern rules (2026-12-24), replayed on a
window. Nothing in the engine changes; this reads a finished run and answers "what would these rules have said".

The rules (the user, sec. 10.6d): at every close each pattern still possible is read with the candles known then.
  pending  the pattern's candles do not all exist; the ones that do break no must-have (re-checked from the first)
  wait     complete, 2 of its conditions hold: a confirming candle is awaited
  SUCCESS / fail
`continuous` is no longer scored by the code's variant order: its shape is fixed by its first two candles (a pinbar
first candle = shape 2; else a pinbar second candle = shape 1; else shape 3) and only that shape's three conditions
are read. Shape 3 accepts a MARU second candle (the user's change to `valid_pattern3`). The first SUCCESS in real
time wins; on the same candle the earliest-started watch wins; from the same first candle: continuous,
one_maru_opposite, one_maru_continuous, double_maru.

The rule sets are replayed side by side, each adding one thing:
  today     today's pattern functions, read in real time (the code's variant order; shape 3 = normal second candle)
  own       + `continuous` scored on its own shape
  final     + shape 3 accepts a maru second candle as a must-have (its 2nd condition still wants a big normal)
  final_m   + a big maru also counts in shape 3's 1st / 2nd condition (the user, 2026-12-25, sec. 10.6e)
  final_v   + THE DIRECTION RULE (the user, 2026-12-25, sec. 10.6e): a candle is "in direction d" only when its candle
            direction AND its volume direction (close against the previous close) agree on d. Read as the engine's
            existing AGREED DIRECTION (`candles_v2.agreed_direction`, the user's rule of the institutional pattern:
            "When one of them is 0, we can simply take the direction of the other"): candle d with volume d or 0, or
            a doji with volume d. Applied to every "== the direction" read of the breakout patterns (the pattern's
            candles and the confirming candle). `one_maru_opposite`'s second candle keeps today's test (its candle
            direction is not d) and must not be in direction d under the rule.
Two other readings of the direction rule, each against final_v:
  final_vs  STRICT: both must equal d; a 0 on either side never agrees (no doji, no close on the previous close)
  final_vo  final_v, and `one_maru_opposite`'s second candle must be OPPOSITE under the rule (agreed direction -d)
  final_va  THE USER'S READING (2026-12-25, sec. 10.8.10): `one_maru_opposite`'s second candle is tested on the rule's
            direction ALONE - "not in the breakout direction" = its agreed direction is not d. Beyond final_v this
            takes a second candle whose BODY is in the direction and whose volume direction is against it (a split
            candle: its direction is undefined, so it is not the breakout direction)

A  the watch sets (sec. 10.6c) under each rule set, against today's run
B  every pattern detection of the run (`detect_best_for_anchor`: breakouts, pullbacks, reversals): today's pick vs
   each rule set's first SUCCESS in real time
C  `continuous` alone at those anchors: today's result vs each rule set's

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/watch_final_rules.py START END [CACHE.pkl]
Fetched like run_replay; nothing is written to artifacts/. CACHE.pkl (optional): the run's frames, events and
detections are read from it if it exists, else written there.
"""
import dataclasses
import hashlib
import io
import pickle
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from engine_v2.patterns.structure_patterns import _ROW_FIELDS, BreakoutPatterns
from engine_v2.patterns.types import PatternStatus as PS

ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")
SHORT = {"continuous": "cont", "one_maru_opposite": "omo", "one_maru_continuous": "omc", "double_maru": "dm"}
RULES = ("today", "own", "final", "final_m", "final_v", "final_vs", "final_vo", "final_va")
MODE = {"final_v": "agreed", "final_vs": "strict", "final_vo": "agreed", "final_va": "agreed"}      # which direction column a rule set reads
M_COND = ("final_m", "final_v", "final_vs", "final_vo", "final_va")                       # a big maru counts in shape 3's conditions
PAIRS = (("today", "own"), ("own", "final"), ("final", "final_m"), ("own", "final_m"), ("final_m", "final_v"), ("final_v", "final_vs"), ("final_v", "final_vo"), ("final_v", "final_va"))
CAP = 5                                                    # a watch = its first candle + 5 more (the user's 6)


def load(start, end, cache):
    if cache is not None and cache.exists():
        return pickle.loads(cache.read_bytes())
    import engine_v2.run_replay as rr
    rr.CONFIG = dataclasses.replace(rr.CONFIG, start=datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc),
                                    end=datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc))
    calls, frames, fid_of, keep, orig = {}, {}, {}, [], BreakoutPatterns.detect_best_for_anchor

    def spy(self, idx, direction, break_threshold=None):
        ev = orig(self, idx, direction, break_threshold)
        key = (len(self.df), str(self.df["time"].iloc[int(idx)]), int(direction), None if break_threshold is None else round(float(break_threshold), 6), self.n_visible)
        if key in calls:
            return ev
        if id(self.df) not in fid_of:
            keep.append(self.df)                                   # held, so the id is never reused
            light = pd.DataFrame({n: self._cols[n] for n, _ in _ROW_FIELDS})
            light["time"] = self.df["time"].to_numpy()
            light["vol_dir"] = self.df["vol_dir"].to_numpy()
            h = hashlib.md5(pd.util.hash_pandas_object(light, index=False).to_numpy().tobytes()).hexdigest()
            frames.setdefault(h, light)
            fid_of[id(self.df)] = h
        calls[key] = (fid_of[id(self.df)], int(idx), int(direction), break_threshold, int(self.n_visible),
                      None if ev is None else (ev.name, ev.status.name, int(ev.end_idx), None if ev.confirmation_idx is None else int(ev.confirmation_idx)))
        return ev

    BreakoutPatterns.detect_best_for_anchor = spy
    try:
        with redirect_stdout(io.StringIO()):
            df, eff, _ = rr.fetch_history_with_auto_extend(
                pair=rr.CONFIG.pair, timeframe=rr.CONFIG.timeframe, start=rr._floor_to_day_start(rr.CONFIG.start),
                end=rr.CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
            df.attrs["pair"] = rr.CONFIG.pair
            seeds = rr.fetch_floor_seeds(rr.CONFIG.pair, rr.CONFIG.timeframe, df["time"].iloc[0], rr.CONFIG.lower_timeframes)
            res = rr.run_pipeline(df, lower_timeframes=rr.CONFIG.lower_timeframes, floor_seeds=seeds)
    finally:
        BreakoutPatterns.detect_best_for_anchor = orig
    lenses = [("H1", res.df, res.df.attrs.get("structure_events", []))]
    lenses += [("M15", f, f.attrs.get("events", [])) for f in dict(res.meta.get("sub_lens_dfs") or {}).values()]
    run = []
    for name, f, evs in lenses:
        f = f.reset_index(drop=True)
        cols = [c for c in f.columns if f[c].dtype != object or c in ("candle_type", "time")]
        run.append((name, f[cols].copy(), [(int(e.idx), e.type, None if e.price is None else float(e.price), dict(e.meta or {})) for e in evs]))
    data = {"run": run, "frames": frames, "calls": [calls[k] for k in sorted(calls, key=lambda k: (k[0], k[1], k[2], str(k[3]), k[4]))]}
    if cache is not None:
        cache.write_bytes(pickle.dumps(data))
    return data


def bundle(frame):
    """The pattern reader on the frame as it is, and on the frame with `direction` replaced by the direction the
    candle direction and the volume direction AGREE on (strict: both equal, else 0; agreed: `agreed_direction`)."""
    from engine_v2.features.candles_v2 import agreed_direction
    d, v = frame["direction"].to_numpy().astype(int), frame["vol_dir"].to_numpy().astype(int)
    out = {None: BreakoutPatterns(frame)}
    for mode, col in (("strict", np.where(d == v, d, 0)), ("agreed", agreed_direction(d, v))):
        g = frame.copy()
        g["direction"] = col
        out[mode] = BreakoutPatterns(g)
    out["dir"], out["vol"] = d, v
    return out


def shape_of(c0, c1, rule):
    """The one `continuous` shape the first two candles leave possible (None = no shape)."""
    if c0.candle_type == "pinbar":
        return 2
    if c0.candle_type not in ("normal", "maru"):
        return None
    if c1.candle_type == "pinbar":
        return 1
    return 3 if c1.candle_type == "normal" or (c1.candle_type == "maru" and rule.startswith("final")) else None


def cont_status(bps, i, d, T, k, rule):
    """`continuous` anchored at i against the edge T, read with the candles up to k only -> (status, shape, conditions)."""
    bp = bps[MODE.get(rule)]
    c0 = bp._row(i)
    if int(c0.direction) != d or not bp.check_break(c0, T, d):
        return "fail", None, None
    if k == i:
        return "pending", None, None
    c1 = bp._row(i + 1)
    if int(c1.direction) != d:                                     # c0 and c1 re-checked together on the 2nd candle
        return "fail", None, None
    shape = shape_of(c0, c1, rule)
    if shape is None:
        return "fail", None, None
    if k == i + 1:
        return "pending", shape, None
    if rule == "today":                                            # the code as it is (its variant order)
        keep, bp.n_visible = bp.n_visible, k + 1
        try:
            ev = bp.continuous(i, d, T, do_confirm=True)
        finally:
            bp.n_visible = keep
        if ev is None:
            return "fail", shape, None
        if ev.status in (PS.SUCCESS, PS.CONFIRMED):
            return "SUCCESS", shape, None
        return ("wait" if k < i + CAP else "fail"), shape, None
    c2 = bp._row(i + 2)
    if int(c2.direction) != d or c2.candle_type != "maru":
        return "fail", shape, None
    beyond = float(c2.c) > max(float(c0.h), float(c1.h)) if d == 1 else float(c2.c) < min(float(c0.l), float(c1.l))
    c2ok = int(c2.is_big_normal_as2) == 1 and beyond
    big0 = int(c0.is_big_normal_as0) == 1
    if shape == 1:
        conds = (big0, True, c2ok)
    elif shape == 2:
        conds = (big0, abs(float(c1.c) - float(c0.h if d == 1 else c0.l)) <= 0.00015, c2ok)
    else:
        ok = ("normal", "maru") if rule in M_COND else ("normal",)
        conds = (c0.candle_type in ok and big0, c1.candle_type in ok and int(c1.is_big_normal_as1) == 1, c2ok)
    n = sum(map(bool, conds))
    if n == 3:
        return "SUCCESS", shape, conds
    if n < 2:
        return "fail", shape, conds
    extreme = max(float(c0.h), float(c1.h), float(c2.h)) if d == 1 else min(float(c0.l), float(c1.l), float(c2.l))
    for j in range(i + 3, min(k, i + CAP) + 1):                    # the confirming candle: up to 3 after the pattern
        fwd = bp._row(j)
        if int(fwd.direction) == d and fwd.candle_type in ("normal", "maru") and (float(fwd.c) >= extreme if d == 1 else float(fwd.c) <= extreme):
            return "SUCCESS", shape, conds
    return ("wait" if k < i + CAP else "fail"), shape, conds


def status(bps, p, i, d, T, k, rule):
    """Pattern p anchored at i against the edge T, read with the candles up to k only."""
    if p == "continuous":
        return cont_status(bps, i, d, T, k, rule)[0]
    bp = bps[MODE.get(rule)]
    if p == "one_maru_opposite" and k > i and rule in MODE:        # its 2nd candle: "not in the direction"
        d1, v1 = int(bps["dir"][i + 1]), int(bps["vol"][i + 1])
        if (d1 == d and rule != "final_va") or (rule == "final_vo" and int(bp._row(i + 1).direction) != -d):
            return "fail"
    keep, bp.n_visible = bp.n_visible, k + 1
    try:
        c0 = bp._row(i)
        if k == i:                                                 # its 2nd candle does not exist: pending or fail
            return "pending" if (c0.candle_type == "maru" and int(c0.direction) == d and bp.check_break(c0, T, d)) else "fail"
        ev = getattr(bp, p)(i, d, T, do_confirm=True)
        if ev is None:
            return "fail"
        if ev.status in (PS.SUCCESS, PS.CONFIRMED):
            return "SUCCESS"
        return "wait" if k < i + CAP else "fail"
    finally:
        bp.n_visible = keep


def first_success(bp, i, d, T, rule, n_visible):
    """One watch alone -> (candle, pattern, number of patterns succeeding on that candle) or None."""
    for k in range(i, min(i + CAP, n_visible - 1) + 1):
        st = {p: status(bp, p, i, d, T, k, rule) for p in ORDER}
        won = [p for p in ORDER if st[p] == "SUCCESS"]
        if won:
            return k, won[0], len(won)
        if all(v == "fail" for v in st.values()):
            return None
    return None


def run_set(bp, f, i0, T0, d, last, rule):
    """-> (rows, outcome). rows: (k, tracker, [(start, lock, statuses)], knowable edge after k, opened, failed).
    outcome: ("success", k, anchor, pattern, tied) | ("fail", k, tracker) | ("open", k)."""
    beyond = (lambda a, b: a > b) if d == 1 else (lambda a, b: a < b)
    wick = (lambda k: float(f.at[k, "h"])) if d == 1 else (lambda k: float(f.at[k, "l"]))
    further = max if d == 1 else min
    tracker, active, rows = None, [], []
    for k in range(i0, last + 1):
        opened = None
        read = lambda s, T: (s, T, {p: status(bp, p, s, d, T, k, rule) for p in ORDER})
        states = [read(s, T) for s, T in active]              # 1) the watches already open are read first
        won = [(s, [p for p in ORDER if st[p] == "SUCCESS"]) for s, T, st in states if "SUCCESS" in st.values()]
        if won:                                               #    a success ends the set: no watch opens on this candle
            rows.append((k, further(tracker, wick(k)), states, active[0][1], None, []))
            return rows, ("success", k, won[0][0], won[0][1][0], len(won) > 1 or len(won[0][1]) > 1)   # earliest watch, then ORDER
        if k == i0:                                           # 2) may this candle open a watch (against the tracker BEFORE it)?
            active.append((i0, T0))
            tracker, opened = wick(i0), i0
        else:
            if beyond(float(f.at[k, "c"]), tracker) and any(status(bp, p, k, d, tracker, k, rule) != "fail" for p in ORDER):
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


def part_a(run):
    print("\nA  the watch sets under each rule set, against today's run")
    tally, done = {r: Counter() for r in RULES}, set()
    for name, f, evs in run:
        bp = bundle(f)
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
            rev = next(((i, m["pattern_anchor_idx"], m["pat"]) for i, t, p, m in sevs if t == "STATE_CHANGED" and m.get("reason") == "reversal_pattern"), None)
            edges = sorted((i, p) for i, t, p, m in sevs if t in ("BOS_THRESHOLD_UPDATED", "BOS_CONFIRMED"))
            last = max(i for i, *_ in sevs)                        # the structure's last event: no candle after it is read
            who = f"{'H1 structure' if name == 'H1' else 'M15 sub'} {sid}"
            base = {}
            for rule in RULES:
                t, covered = tally[rule], -1
                for i0, T0, d in starts:
                    if i0 <= covered:
                        continue
                    rows, out = run_set(bp, f, i0, T0, d, last, rule)
                    covered = out[1]
                    watches = [r[4] for r in rows if r[4] is not None]
                    t["watch sets"] += 1
                    t["watches"] += len(watches)
                    t["sets with more than one watch"] += len(watches) > 1
                    t["most watches open at once"] = max(t["most watches open at once"], max(len(r[2]) for r in rows))
                    t["longest set (candles)"] = max(t["longest set (candles)"], out[1] - i0 + 1)
                    t["candles on which the edge is held"] += out[1] - i0
                    t[f"sets ending: {out[0]}"] += 1
                    notes = []
                    if out[0] == "success":
                        same = rev is not None and rev == (out[1], out[2], out[3])
                        t["  reversal = today's (same first candle, pattern, candle)" if same else "  reversal DIFFERS from today's run"] += 1
                        t["  a tie on the winning candle (two watches or two patterns)"] += out[4]
                        if not same:
                            notes.append(f"reversal at {out[1]} from the watch opened at {out[2]} by {out[3]}; today's run: {rev}")
                    elif out[0] == "fail":
                        today_edge = next((p for i, p in reversed(edges) if i <= out[1]), None)
                        same = today_edge is not None and abs(today_edge - out[2]) < 1e-9
                        t["  failed set ends on today's edge at that candle" if same else "  failed set ends on ANOTHER edge than today's"] += 1
                        if not same:
                            notes.append(f"ends on {out[2]:.5f}; today's edge at {out[1]} is {today_edge}")
                        if rev is not None and i0 <= rev[1] <= out[1]:
                            t["  failed set that holds today's reversal"] += 1
                            notes.append(f"today's reversal {rev} starts inside this failed set")
                    key = (i0, out, tuple(watches), tuple((r[0], round(r[3], 6)) for r in rows))   # + the knowable edge, candle by candle
                    if rule == "today":
                        base[i0] = key
                        continue
                    if i0 in base and base[i0][:3] == key[:3]:
                        t["candles of a set where the knowable edge is not the one under today's patterns"] += sum(a != b for a, b in zip(base[i0][3], key[3]))
                    if base.get(i0) == key and not notes:
                        continue                                   # the same set as under today's patterns: not printed
                    if any(base.get((r, i0)) == key for r in RULES):
                        continue                                   # already printed under an earlier rule set
                    base[(rule, i0)] = key
                    print(f"\n  [{rule}] {who}: set {i0}..{out[1]} (first candle opens {pd.Timestamp(f.at[i0, 'time']):%Y-%m-%d %H:%M}), "
                          f"reversal direction {d:+d}, {len(watches)} watch(es), {out[0]}" + (f" by {out[3]} of the watch opened at {out[2]}" if out[0] == "success" else "")
                          + f"   [under today's patterns: {base.get(i0, ('-', '-'))[1]}]")
                    for k, tr, states, know, opened, failed in rows:
                        c = f.iloc[k]
                        ws = " | ".join(f"w{s} lock {T:.5f}: " + " ".join(f"{SHORT[p]} {st[p]}" for p in ORDER) for s, T, st in states)
                        print(f"     {k} {c['candle_type']:<6} {int(c['direction']):+d} vol {int(c['vol_dir']):+d} h {c['h']:.5f} l {c['l']:.5f} c {c['c']:.5f}  tracker {tr:.5f}  knowable {know:.5f}"
                              + (f"  OPENS w{opened}" if opened is not None else "") + (f"  FAILS {['w%d' % s for s in failed]}" if failed else "") + f"\n          {ws}")
                    for n in notes:
                        print(f"     ** {n}")
    for rule in RULES:
        print(f"\n  == tally [{rule}]")
        for k, v in tally[rule].items():
            print(f"    {k}: {v}")


def part_b(data):
    print("\nB  every pattern detection of the run: today's pick vs the first SUCCESS in real time, per rule set")
    bps = {h: bundle(fr) for h, fr in data["frames"].items()}
    tally, shown = {r: Counter() for r in RULES}, Counter()
    step, seen = {pr: Counter() for pr in PAIRS}, Counter()
    for fid, i, d, T, nvis, today in data["calls"]:
        bp = bps[fid]
        t_key = None if today is None else (today[3] if today[1] == "CONFIRMED" else today[2], today[0])
        got = {}
        for rule in RULES:
            t = tally[rule]
            fs = first_success(bp, i, d, T, rule, nvis)
            r_key = got[rule] = None if fs is None else (fs[0], fs[1])
            t[(0, "detections")] += 1
            for a, b in PAIRS:
                if b == rule and got[a] != r_key:
                    x, y = got[a], r_key
                    kind = (f"none -> {y[1]}" if x is None else f"{x[1]} -> none" if y is None else
                            f"{x[1]} -> {y[1]}, {'the same candle' if x[0] == y[0] else 'EARLIER' if y[0] < x[0] else 'LATER'}")
                    step[(a, b)][kind] += 1
                    if a in ("final_m", "final_v") and seen[(a, b, kind)] < 3:
                        seen[(a, b, kind)] += 1
                        fr = data["frames"][fid]
                        print(f"    [{a} -> {b}] {kind}: frame of {len(fr)} candles, first candle {i} ({pd.Timestamp(fr.at[i, 'time']):%Y-%m-%d %H:%M}), direction {d:+d}, "
                              f"threshold {T}: {x} -> {y}; candle / volume directions from the first candle: "
                              + " ".join(f"{int(fr.at[j, 'direction']):+d}/{int(fr.at[j, 'vol_dir']):+d}" for j in range(i, min(i + 6, len(fr)))))
            t[(1, "today: a pattern")] += t_key is not None
            t[(2, "the rule: a pattern")] += r_key is not None
            t[(3, "two patterns succeed on the rule's winning candle (the priority order decides)")] += fs is not None and fs[2] > 1
            t[(4, "same result (same pattern, same candle - or none in both)")] += t_key == r_key
            if t_key == r_key:
                continue
            kind = ("today NONE -> the rule finds a pattern" if t_key is None else "today a pattern -> the rule NONE" if r_key is None else
                    "another candle, EARLIER" if r_key[0] < t_key[0] else "another candle, LATER" if r_key[0] > t_key[0] else "same candle, another pattern")
            t[(5, kind, "")] += 1
            t[(5, kind, f"today {None if today is None else today[0] + ' ' + today[1]} -> {None if fs is None else fs[1]}")] += 1
            if rule != "today" and shown[(rule, kind)] < 4:
                shown[(rule, kind)] += 1
                fr = data["frames"][fid]
                print(f"    [{rule}] {kind}: frame of {len(fr)} candles, first candle {i} ({pd.Timestamp(fr.at[i, 'time']):%Y-%m-%d %H:%M}), direction {d:+d}, threshold {T}: "
                      f"today {today}; the rule {fs}")
    for rule in RULES:
        print(f"\n  == tally [{rule}]")
        for k, v in sorted(tally[rule].items()):
            print(f"    {k[1]}: {v}" if len(k) == 2 else f"    DIFFERS, {k[1]}: {v}" if not k[2] else f"        {k[2]}: {v}")
    print("\n  == one rule set against the one before it (what each step alone changes)")
    for a, b in PAIRS:
        print(f"    {a} -> {b}: {sum(step[(a, b)].values())} detections differ")
        for k, v in sorted(step[(a, b)].items()):
            print(f"        {k}: {v}")


def part_c(data):
    print("\nC  `continuous` alone at the detection anchors: today's result vs each rule set's")
    bps = {h: bundle(fr) for h, fr in data["frames"].items()}
    tally, shown = {r: Counter() for r in RULES[1:]}, Counter()
    for fid, i, d, T, nvis, today in data["calls"]:
        bp = bps[fid][None]
        if i + 2 >= nvis:
            continue
        c0, c1, c2 = bp._row(i), bp._row(i + 1), bp._row(i + 2)
        if not all(int(c.direction) == d for c in (c0, c1, c2)) or not bp.check_break(c0, T, d):
            continue
        keep, bp.n_visible = bp.n_visible, nvis
        try:
            ev = bp.continuous(i, d, T, do_confirm=True)
        finally:
            bp.n_visible = keep
        was = "none" if ev is None else "SUCCESS on the 3rd candle" if ev.status == PS.SUCCESS else "confirmed later" if ev.status == PS.CONFIRMED else "waited, never confirmed"
        for rule in RULES[1:]:
            now, shape, conds = "none", None, None
            for k in range(i + 2, min(i + CAP, nvis - 1) + 1):
                st, shape, conds = cont_status(bps[fid], i, d, T, k, rule)
                if st == "SUCCESS":
                    now = "SUCCESS on the 3rd candle" if k == i + 2 else "confirmed later"
                    break
                if st == "fail":
                    now = "none" if (conds is None or sum(map(bool, conds)) < 2) else "waited, never confirmed"
                    break
            else:
                now = "waited, never confirmed"
            t = tally[rule]
            t[(0, "anchors: three candles in the direction, the first closes beyond")] += 1
            t[(1, f"candles of {'no shape' if shape is None else 'shape %d' % shape}")] += 1
            if shape == 3 and c1.candle_type == "maru":
                t[(2, "shape 3 with a maru 2nd candle", "")] += 1
                t[(2, "shape 3 with a maru 2nd candle", now)] += 1
            t[(3, "same result as today")] += was == now
            if was == now:
                continue
            t[(4, f"CHANGES: {was} -> {now}")] += 1
            if shown[(rule, was, now)] < 2:
                shown[(rule, was, now)] += 1
                fr = data["frames"][fid]
                print(f"    [{rule}] {was} -> {now}: frame of {len(fr)} candles, first candle {i} ({pd.Timestamp(fr.at[i, 'time']):%Y-%m-%d %H:%M}), direction {d:+d}, "
                      f"candles {c0.candle_type} / {c1.candle_type} / {c2.candle_type}, shape {shape}, conditions {None if conds is None else tuple(map(bool, conds))}")
    for rule in RULES[1:]:
        print(f"\n  == tally [{rule}]")
        for k, v in sorted(tally[rule].items()):
            print(f"    {k[1]}: {v}" if len(k) == 2 or not k[2] else f"        -> {k[2]}: {v}")


def main():
    start, end = sys.argv[1], sys.argv[2]
    data = load(start, end, Path(sys.argv[3]) if len(sys.argv) > 3 else None)
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"window {start} -> {end}: {len(data['calls'])} detections on {len(data['frames'])} frame(s)")
    part_a(data["run"])
    part_b(data)
    part_c(data)


main()
