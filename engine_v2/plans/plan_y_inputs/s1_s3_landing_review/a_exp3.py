"""Review A, experiment 3 (read-only): is `FibTracker.record_history()` in time order?  Per derivation with the pick
history: adjacent log entries whose moment steps BACK (overall, and inside one cycle's list of changes as `_pick_asks`
builds it), and each cycle's asks: are their t's increasing?   usage: python exp3.py WORK..."""
import contextlib, io, pickle, sys
from collections import defaultdict
from pathlib import Path
import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.zones.poi_zones as pz
from engine_v2.structure import event_fields as ef

sys.stdout.reconfigure(encoding="utf-8")


def run(work):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy(); out.attrs["pair"] = pair; return out
    db.fetch_lower_tf_data = cached
    c = defaultdict(int)
    notes = []
    real = pz._pick_asks

    def wrapped(df, tracker, config, est, life):
        out = real(df, tracker, config, est, life)
        hist = tracker.record_history()
        c["derivations"] += 1
        c["log entries"] += len(hist)
        for (m0, _a), (m1, _b) in zip(hist, hist[1:]):
            if m1 < m0:
                c["log: the moment steps back (any cycle)"] += 1
        handled = tracker._handled
        for e0, e1 in zip(handled, handled[1:]):
            if ef.event_moment(e1) < ef.event_moment(e0):
                c["fed events: the moment steps back"] += 1
        changes, prev = defaultdict(list), {}
        for moment, records in hist:
            by = defaultdict(list)
            for fs in records.values():
                by[(int(fs.structure_id), int(fs.cycle_id))].append(fs)
            for key, lst in by.items():
                now, was = tuple(lst), prev.get(key)
                if was is None or len(was) != len(now) or any(a is not b for a, b in zip(was, now)):
                    changes[key].append((int(moment), now)); prev[key] = now
        for key, lst in changes.items():
            e = est.get(key)
            for (m0, r0), (m1, r1) in zip(lst, lst[1:]):
                if m1 < m0:
                    c["one cycle's changes: the moment steps back"] += 1
                    end = life[key][1] if key in life else None
                    inlife = e is not None and m1 >= e and (end is None or m1 < end)
                    c["... inside the cycle's asked stretch"] += inlife
                    if len(notes) < 12:
                        notes.append(f"   {df.attrs.get('timeframe')} n={len(df)} cycle {key}: change at moment {m0} then "
                                     f"at moment {m1} (est {e}, end {end}); cts anchors {[fs.cts_idx for fs in r0]} -> "
                                     f"{[fs.cts_idx for fs in r1]}; asks of the cycle {[(a[0], a[1]) for a in out.get(key, [])][:14]}")
        for key, asks in out.items():
            ts = [a[0] for a in asks]
            if any(b <= a for a, b in zip(ts, ts[1:])):
                c["cycles whose asks are not in increasing t"] += 1
        return out
    pz._pick_asks = wrapped
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        pz._pick_asks = real
    print(f"== {work.name}")
    for k in sorted(c):
        print(f"   {k}: {c[k]}")
    for n in notes:
        print(n[:900])


for w in sys.argv[1:]:
    run(Path(w))
