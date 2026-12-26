"""PLAN_Y stage 2 S8, step 0: the reversal WATCH SETS (PLAN_Y sec. 10.6c / 10.8.5) measured INSIDE the run, before the
switch. Each window is run twice on the same data - `market_structure.WATCH_SETS` False (today: a reversal is
scheduled by a look-ahead and is a step winner) and True (the set, stepped candle by candle) - and compared:

  (i)   every set of the new run: its watches and locks, how it ends, and what today's run did on the same candles
        (the same reversal? the same edge once it has failed?);
  (ii)  every other structure event that takes effect inside a set of more than one candle;
  (iii) every table the pipeline returns, today against the sets (the expected `/compare` delta), the events row by
        row (the new meta keys `set_start_idx` / `winning_lock` left out of the comparison);
  (iv)  the candles on which the BOS edge is HELD by a lock where today's has already moved, and the H1 state columns
        that differ.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s8_step0.py WORK... [--rows N]
WORK = `replay_viewer.check_tape` work dirs (`data.pkl`). Writes nothing but stdout (and `pick.json` in WORK).
"""
import contextlib
import io
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.structure.market_structure as msm

sys.stdout.reconfigure(encoding="utf-8")
HEX = re.compile(r" at 0x[0-9A-Fa-f]+")
NEW_KEYS = ("set_start_idx", "winning_lock")
SKIP_ATTRS = ("timing", "notes", "sub_lens_dfs", "lower_tf_results")
STATE_COLS = ("market_state", "bos_threshold", "cts_threshold", "reversal_watch_active", "reversal_bos_th_frozen",
              "pending_reversal_pattern_anchor_idx", "pending_reversal_apply_idx", "range_active", "range_hi", "range_lo",
              "range_start_idx", "range_confirm_idx", "cts_idx", "cts_price", "bos_idx", "bos_price", "cts_cycle_id",
              "structure_id", "cts_event", "bos_event", "cycle_stage", "breakout_th", "pullback_th")


def run(work: Path, sets: bool):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        o = m15.copy()
        o.attrs["pair"] = pair
        return o

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    msm.WATCH_SETS = bool(sets)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        msm.WATCH_SETS = False


def ev_row(e):
    m = {k: v for k, v in (e.meta or {}).items() if k not in NEW_KEYS}
    head = " ".join(f"{k}={m[k]}" for k in ("sub_id", "structure_id", "cycle_id", "via", "pattern", "pat", "pattern_anchor_idx",
                                           "apply_idx", "cts_anchor_idx", "to", "reason", "prev", "bos_frozen") if k in m)
    return f"{e.type} @{int(e.idx)} price={e.price} {head} || {sorted(m.items(), key=lambda kv: kv[0])!r}"


def tables(res):
    out = {}
    frames = [("H1", res.df.attrs), ("H1(meta)", res.meta)] + [(l, d.attrs) for l, d in (res.meta.get("sub_lens_dfs") or {}).items()]
    for name, attrs in frames:
        for k, v in attrs.items():
            if k in SKIP_ATTRS:
                continue
            if k in ("structure_events", "events"):
                out[f"{name} events"] = [ev_row(e) for e in v or []]
            elif isinstance(v, dict):
                out[f"{name} {k}"] = [HEX.sub("", repr(i)) for i in sorted(v.items(), key=repr)]
            elif isinstance(v, (list, tuple)):
                out[f"{name} {k}"] = [HEX.sub("", repr(i)) for i in v]
    return out


def structures(res):
    """{(frame, direction, first event candle): [events]} - H1 structures and the unique M15 subs (a sub mirrored on
    both lenses is taken once)."""
    out = {}
    by = defaultdict(list)
    for e in res.df.attrs.get("structure_events", []):
        by[("H1", int(e.meta.get("structure_id", 0)))].append(e)
    seen = set()
    for lens, df in (res.meta.get("sub_lens_dfs") or {}).items():
        sub = defaultdict(list)
        for e in df.attrs.get("events", []) or []:
            sub[e.meta.get("sub_id")].append(e)
        for sid, evs in sub.items():
            sig = (min(int(e.idx) for e in evs), len(evs), evs[0].type)
            if (sid, sig) not in seen:
                seen.add((sid, sig))
                by[("M15", sid)] = evs
    for (frame, sid), evs in by.items():
        d = next((int(e.meta["struct_direction"]) for e in evs if "struct_direction" in (e.meta or {})), 0)
        out[(frame, d, min(int(e.idx) for e in evs))] = (sid, evs)
    return out


def edge_after(evs, k):
    """Today's / the run's BOS edge once candle k has closed: the last BOS write at or before k."""
    best = None
    for e in evs:
        if e.type in ("BOS_THRESHOLD_UPDATED", "BOS_CONFIRMED") and e.price is not None:
            moment = int(e.meta.get("confirmed_at", e.idx)) if e.type == "BOS_CONFIRMED" else int(e.idx)
            if moment <= k and (best is None or moment >= best[0]):
                best = (moment, float(e.price))
    return None if best is None else best[1]


def sets_of(evs):
    """The sets of one structure in the new run: [(start, [(candle, lock)], outcome, end candle, detail, releases)]."""
    out = []
    starts = defaultdict(list)
    for e in evs:
        if e.type == "REVERSAL_WATCH_START":
            starts[int(e.meta["set_start_idx"])].append((int(e.idx), float(e.meta["bos_frozen"])))
    last = max(int(e.idx) for e in evs)
    for s, watches in sorted(starts.items()):
        cand = next((e for e in evs if e.type == "REVERSAL_CANDIDATE" and e.meta.get("set_start_idx") == s), None)
        fail = next((e for e in evs if e.type == "BOS_THRESHOLD_UPDATED" and (
            (e.meta.get("reason") == "rv_anchor_failed" and int(e.idx) == s) or
            (e.meta.get("reason") == "watch_set_failed" and e.meta.get("set_start_idx") == s))), None)
        sup = next((e for e in evs if e.type == "BOS_CONFIRMED" and e.meta.get("ended_watch_pattern_anchor_idx") in [w for w, _ in watches]), None)
        rel = [(int(e.idx), float(e.meta["prev"]), float(e.price)) for e in evs
               if e.type == "BOS_THRESHOLD_UPDATED" and e.meta.get("reason") == "watch_lock_released" and e.meta.get("set_start_idx") == s]
        if cand is not None:
            out.append((s, watches, "reversal", int(cand.meta["apply_idx"]),
                        (int(cand.meta["pattern_anchor_idx"]), cand.meta["pattern"], float(cand.meta["bos_frozen"]), float(cand.meta["winning_lock"])), rel))
        elif fail is not None:
            out.append((s, watches, "failed", int(fail.idx), float(fail.price), rel))
        elif sup is not None:
            out.append((s, watches, "superseded by a new cycle", int(sup.meta.get("confirmed_at", sup.idx)), None, rel))
        else:
            out.append((s, watches, "open at the run's last candle", last, None, rel))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_rows = int(sys.argv[sys.argv.index("--rows") + 1]) if "--rows" in sys.argv else 40
    if "--rows" in sys.argv:
        args.remove(str(n_rows))
    tot = Counter()
    for w in args:
        work = Path(w)
        today, new = run(work, False), run(work, True)
        print(f"\n================ {work.name}")
        s_today, s_new = structures(today), structures(new)
        t = Counter()
        # ---- (i) + (ii): the sets
        for key in sorted(s_new, key=lambda k: (k[0], k[2])):
            frame, d, first = key
            sid, evs = s_new[key]
            tevs = s_today.get(key, (None, []))[1]
            if key not in s_today:
                print(f"  ** {frame} structure starting {first} (direction {d:+d}) exists only in the new run")
            for s, watches, outcome, end, detail, rel in sets_of(evs):
                t["sets"] += 1
                t["watches"] += len(watches)
                t[f"sets ending: {outcome}"] += 1
                one = (end == s)
                t["sets of one candle" if one else "sets of more than one candle"] += 1
                if not one:
                    t["candles a lock holds the edge after the set's first candle"] += end - s
                today_rev = next(((int(e.idx), int(e.meta["pattern_anchor_idx"]), e.meta["pat"], e.meta["bos_frozen"])
                                  for e in tevs if e.type == "STATE_CHANGED" and e.meta.get("reason") == "reversal_pattern"), None)
                notes = []
                if outcome == "reversal":
                    mine = (end, detail[0], detail[1], detail[2])
                    same = today_rev == mine
                    t["reversals: the same as today's (candle, first candle, pattern, barrier)" if same else "reversals: NOT today's"] += 1
                    if not same:
                        notes.append(f"reversal {mine} (winning lock {detail[3]}); today: {today_rev}")
                elif outcome == "failed":
                    te = edge_after(tevs, end)
                    same = te is not None and abs(te - detail) < 1e-9
                    t["failed sets: the edge they end on = today's edge on that candle" if same else "failed sets: the edge they end on is NOT today's"] += 1
                    if not same:
                        notes.append(f"ends on {detail}; today's edge after {end}: {te}")
                    if today_rev is not None and s <= today_rev[1] <= end:
                        t["failed sets that hold today's reversal"] += 1
                        notes.append(f"today's reversal {today_rev} starts inside this failed set")
                elif today_rev is not None and s <= today_rev[1] <= end:
                    notes.append(f"today's reversal {today_rev} starts inside this set")
                if one and not notes:
                    continue
                inside_new = [f"{e.type}@{int(e.idx)}" + (f"({e.meta.get('reason') or e.meta.get('via')})" if (e.meta.get('reason') or e.meta.get('via')) else "")
                              for e in evs if s < int(e.idx) <= end and e.type not in ("REVERSAL_WATCH_START", "REVERSAL_CANDIDATE")]
                inside_old = [f"{e.type}@{int(e.idx)}" + (f"({e.meta.get('reason') or e.meta.get('via')})" if (e.meta.get('reason') or e.meta.get('via')) else "")
                              for e in tevs if s <= int(e.idx) <= end]
                if any(x.split("@")[0] in ("CTS_CONFIRMED", "CTS_ESTABLISHED", "BOS_CONFIRMED", "CTS_UPDATED", "CTS_RECONFIRMED") for x in inside_new):
                    t["sets of more than one candle with a CTS / BOS event inside"] += 1
                print(f"  {frame} {'structure' if frame == 'H1' else 'sub'} {sid} (starts {first}, direction {d:+d}): set {s}..{end}, "
                      f"{len(watches)} watch(es) {[(w, round(l, 5)) for w, l in watches]}, {outcome}"
                      + (f" by {detail[1]} from {detail[0]}, barrier {detail[2]}" if outcome == "reversal" else "")
                      + (f", the edge -> {detail}" if outcome == "failed" else "")
                      + (f"; locks released: {[(k, round(a, 5), round(b, 5)) for k, a, b in rel]}" if rel else ""))
                print(f"      new   inside: {inside_new}")
                print(f"      today inside: {inside_old}")
                for n in notes:
                    print(f"      ** {n}")
        for key in sorted(set(s_today) - set(s_new)):
            print(f"  ** {key[0]} structure starting {key[2]} (direction {key[1]:+d}) exists only in today's run")
        print("  -- tally")
        for k, v in sorted(t.items()):
            print(f"     {k}: {v}")
        tot.update(t)
        # ---- (iii): every table
        a, b = tables(today), tables(new)
        changed = [k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
        print(f"  -- tables: {len(set(a) | set(b))} compared, {len(changed)} differ")
        tot["tables that differ"] += len(changed)
        for k in changed:
            ca, cb = Counter(a.get(k, [])), Counter(b.get(k, []))
            gone, came = list((ca - cb).elements()), list((cb - ca).elements())
            print(f"     {k}: {len(a.get(k, []))} -> {len(b.get(k, []))} rows; {len(gone)} only today, {len(came)} only with sets")
            if k.endswith(" events"):
                kinds = Counter(("-", r.split(" @")[0]) for r in gone) + Counter(("+", r.split(" @")[0]) for r in came)
                print("        " + ", ".join(f"{m}{n} {ty}" for (m, ty), n in sorted(kinds.items(), key=lambda kv: (kv[0][1], kv[0][0]))))
                for mark, rows in (("-", gone), ("+", came)):
                    for r in sorted(rows, key=lambda r: int(r.split(" @")[1].split(" ")[0]))[:n_rows]:
                        print(f"        {mark} {r.split(' || ')[0]}")
        # ---- (iv): the H1 state columns
        diff = {}
        for c in STATE_COLS:
            if c in today.df.columns and c in new.df.columns:
                x, y = today.df[c].tolist(), new.df[c].tolist()
                rows = [i for i, (p, q) in enumerate(zip(x, y)) if p != q and not (p != p and q != q)]
                if rows:
                    diff[c] = rows
        print(f"  -- H1 state columns that differ: {len(diff)}")
        for c, rows in diff.items():
            print(f"     {c}: {len(rows)} candle(s) {rows[:30]}{' ...' if len(rows) > 30 else ''}")
            tot[f"H1 rows differing: {c}"] += len(rows)
    print("\n================ all windows")
    for k, v in sorted(tot.items()):
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
