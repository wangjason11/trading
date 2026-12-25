"""PLAN_Y stage 2, S3 step 0 - a POI pick that ends with NO new pick (the two cases the five windows hold).

For the H1 main of a window and a list of candles k: the downstream derivation on the candles up to k (as
`s3_poi_picks.py capture` does it) - the cycle's fib, its POI, and the IC selection's own account (the candidate rows).

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python engine_v2/plans/plan_y_inputs/s3_dropped_pick.py WORK CYCLE K [K ...]
"""
import contextlib, copy, io, pickle, sys
from pathlib import Path
import pandas as pd

work, cyc, ks = Path(sys.argv[1]), int(sys.argv[2]), [int(a) for a in sys.argv[3:]]
import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
from engine_v2.multitf.pooled_structure_build import clip_events_to_window

d = pickle.load(open(work / "data.pkl", "rb"))
h1, m15 = d["h1"], d["m15"]
h1.attrs["pair"] = d["pair"]
db.fetch_lower_tf_data = lambda pair, tf, s, e, chunk_days=14: m15.copy()
real = orch._run_downstream_pipeline
done = [False]


def spy(df, events, sd, **kw):
    out = real(df, events, sd, **kw)
    if done[0] or kw.get("log_prefix"):
        return out
    done[0] = True
    attrs = dict(df.attrs)
    imbs = list(attrs.get("imbalances", []))
    bare = df.copy(deep=False)
    bare.attrs = {}
    kw_k = {**kw, "lifecycle_cap": None, "cap_reason": "lifecycle_end", "wvmi": "off", "log_prefix": "ASOF"}
    t = lambda i: f"H1 {int(i)} ({str(df['time'].iloc[int(i)])[5:16]})"
    print(f"window {work.name}, H1 main, sid 0 cycle {cyc}", file=sys.__stdout__)
    for k in ks:
        frame = bare.iloc[:k + 1]
        frame.attrs = {**attrs, "imbalances": copy.deepcopy([i for i in imbs if int(i.formed_at) <= k])}
        with contextlib.redirect_stdout(io.StringIO()):
            o = real(frame, clip_events_to_window(events, k), sd, **kw_k)
        row = df.iloc[k]
        print(f"\n== as of {t(k)}: o {row.o:.5f} h {row.h:.5f} l {row.l:.5f} c {row.c:.5f}", file=sys.__stdout__)
        for f in o["fib_states"]:
            if int(f.cycle_id) == cyc:
                print(f"   fib: BOS anchor {t(f.bos_idx)} {f.bos_price:.5f} -> CTS anchor {t(f.cts_idx)} {f.cts_price:.5f}; active {f.active}; "
                      f"locked {getattr(f, 'locked', None)}; ic_ref {f.meta.get('ic_ref_price')} ({f.meta.get('ic_ref_source')})", file=sys.__stdout__)
        for z in o["poi_zones"]:
            if int(z.meta["cycle_id"]) == cyc:
                print(f"   POI: IC {t(z.ic_idx)} {z.bottom:.5f}-{z.top:.5f} {z.side}; activations {z.meta.get('activation_history')}; "
                      f"outcome {z.meta.get('ip_outcome')} / band {z.meta.get('ic_zone_band')} / pattern {z.meta.get('ip_rank')} / ranking {z.meta.get('ranking_rule')}", file=sys.__stdout__)
        if not any(int(z.meta["cycle_id"]) == cyc for z in o["poi_zones"]):
            print("   POI: none", file=sys.__stdout__)
        cand = [c for c in o["ic_candidates"] if int(c.cycle_id) == cyc]
        keys = ("ic_idx", "candle_type", "agreed_dir", "touches_zone", "ic_ref_reason", "immediate_imbalance_first_c2_idx", "is_ic_candidate", "ic_zone_band", "ip_outcome", "reason", "picked")
        for c in cand:
            print("   check: " + ", ".join(f"{kk}={getattr(c, kk, None)}" for kk in keys), file=sys.__stdout__)
    return out


orch._run_downstream_pipeline = spy
assert ct.hand_over_pick(work, "base", h1)
with contextlib.redirect_stdout(io.StringIO()):
    orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
