"""PLAN_Y stage 2 S3, the landing on cached windows (no fetch): the run's [poi_picks] lines, the time the as-of asks
take, every earlier pick as recorded, how often a fib record stood before its cycle's CTS-established moment with no change AT it, how often the ask
on the candle after a moment answers otherwise than the moment's, and how often the selection on the WHOLE frame (what
the market structure's own read `poi_inner_for_fib` runs on, with the same IC reference as of the moment) picks another
candle than the selection on the candles up to the moment.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s3_landing_runs.py WORK...

WORK = a `check_tape` work folder holding `data.pkl` (artifacts/replay/check/<window>_<tag>).
"""
import contextlib
import io
import pickle
import sys
import time
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")


def run(work: Path):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy()
        out.attrs["pair"] = pair
        return out

    db.fetch_lower_tf_data = cached
    assert ct.hand_over_pick(work, "base", h1)
    spent = dict(seconds=0.0, calls=0, asks=0, ahead=0, pairs=0, next_differs=0, whole=0, whole_differs=0)
    real = pz._pick_asks
    real_select = pz.select_ic
    asking = []

    def select_both(frame, fs, config, **kw):
        sel = real_select(frame, fs, config, **kw)
        if asking and len(frame) < len(asking[-1]):
            whole = real_select(asking[-1], fs, config, **kw)
            a = None if sel.pick is None else int(sel.pick.ic_idx)
            b = None if whole.pick is None else int(whole.pick.ic_idx)
            spent["whole"] += 1
            if a != b:
                spent["whole_differs"] += 1
                print(f"WHOLE-FRAME DIFFERS sid={fs.structure_id} cycle={fs.cycle_id} fib {fs.bos_idx}..{fs.cts_idx} "
                      f"as of {len(frame) - 1}: cut {a} | whole {b}")
        return sel

    def timed(df, tracker, config, est, life):
        t0 = time.perf_counter()
        out = real(df, tracker, config, est, life)
        spent["seconds"] += time.perf_counter() - t0
        asking.append(df)                                # the same asks again, each also on the whole frame
        pz.select_ic = select_both
        try:
            real(df, tracker, config, est, life)
        finally:
            pz.select_ic = real_select
            asking.pop()
        spent["calls"] += 1
        spent["asks"] += sum(len(v) for v in out.values())
        changed = {}                                     # {cycle: the moments one of its records changed}
        was = {}
        for m, recs in tracker.record_history():
            by = {}
            for fs in recs.values():
                by.setdefault((int(fs.structure_id), int(fs.cycle_id)), []).append(id(fs))
            for k, ids in by.items():
                if was.get(k) != ids:
                    changed.setdefault(k, set()).add(int(m))
                    was[k] = ids
        for k, rows in out.items():                      # the ask on the candle after a moment against the moment's
            for a, b in zip(rows, rows[1:]):
                if b[0] == a[0] + 1 and b[0] not in changed.get(k, ()):
                    spent["pairs"] += 1
                    spent["next_differs"] += a[1] != b[1]
        moments, seen = {}, set()
        for m, recs in tracker.record_history():
            for fs in recs.values():
                if id(fs) not in seen:
                    seen.add(id(fs))
                    moments.setdefault((int(fs.structure_id), int(fs.cycle_id)), []).append(int(m))
        for k, ms in moments.items():
            e = est.get(k)
            if e is not None and any(m < e for m in ms) and e not in ms:
                spent["ahead"] += 1
        return out

    pz._pick_asks = timed
    buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    finally:
        pz._pick_asks = real
    lines = buf.getvalue().splitlines()
    own = [x for x in lines if "poi_picks" in x and "prox_view" not in x.lower()]
    print(f"== {work.name}: run {time.time() - t0:.1f} s; the as-of asks {spent['seconds']:.1f} s in {spent['calls']} "
          f"derivations, {spent['asks']} asks; records standing before their cycle's CTS-established moment with no "
          f"change at it: {spent['ahead']}; asks on the candle after a moment (same record): {spent['pairs']}, "
          f"with another answer than the moment's: {spent['next_differs']}; selections on the whole frame against "
          f"the candles up to the ask: {spent['whole']}, another pick: {spent['whole_differs']}")
    for x in lines:
        if x.startswith("WHOLE-FRAME DIFFERS"):
            print("   " + x)
    for x in own:
        print("   " + x[:600])
    print(f"   [poi_picks] WARNING lines (all derivations): {sum('poi_picks' in x and 'WARNING' in x for x in lines)}")
    # every pick that is not its cycle's current one, as recorded (entity-absolute indices): compare its stretch
    # with step 0's as-of census (`s3_poi_picks.txt`)
    seen = set()
    tables = [("H1", res.meta.get("poi_zones") or [])] + [
        (lens, df.attrs.get("poi_zones") or []) for lens, df in (res.meta.get("sub_lens_dfs") or {}).items()]
    for name, zones in tables:
        for z in zones:
            m = z.meta
            if pz.is_current_pick(z):
                continue
            key = (name == "H1", m.get("sub_id"), m["structure_id"], m["cycle_id"], int(z.ic_idx), m["picked_idx"])
            if key in seen:
                continue
            seen.add(key)
            owner = f"H1 sid {m['structure_id']}" if name == "H1" else f"sub {m.get('sub_id')}"
            print(f"   recorded: {owner} cycle {m['cycle_id']} IC {int(z.ic_idx)} band {m.get('ic_zone_band')} picked "
                  f"{m['picked_idx']} not picked from {m['not_picked_idx']} end {m['end_idx']} ({m['end_reason']}) "
                  f"history {[(a['idx'], 'on' if a['active'] else 'off', a['reason']) for a in m['activation_history']]}")
    return res


if __name__ == "__main__":
    for w in sys.argv[1:]:
        run(Path(w))
