"""What if a same-direction sub's zones INSIDE the parent POI could be the sd proximity reference? (the user 2026-12-24, on
the counter trigger at H1 1035: "I'm wondering if we could have the triggers earlier and build the new sub earlier if say
we changed ref zone to M15 sub7 c0 POI".) Runs the pipeline in memory with one rule patched; no engine file and no
artifact is written. One variant per process, side by side:

  base          today's rules (must equal save S_X1's triggers and subs)
  inner         a same-direction sub zone qualifies wherever it lies (PLAN_R sec. 1 "Qualifying" dropped); gate 40 kept
  gate34        the qualifying rule kept; the H1 gate 40 -> 34
  inner_gate34  both (sub 7 c0's POI is 35 pips from the opp_sd reference)
  inner_gate25  both, the gate at M15's 25

Run (repo root):  python engine_v2/plans/qa_opp_sd_zones_inputs/build/inner_sub_zone_whatif.py > <this file>.txt
"""
import concurrent.futures as cf
import contextlib
import io
import subprocess
import sys
from types import SimpleNamespace

VARIANTS = {"base": (False, 40), "inner": (True, 40), "gate34": (False, 34), "inner_gate34": (True, 34), "inner_gate25": (True, 25)}


def one(name):
    inner, gate = VARIANTS[name]
    import engine_v2.run_replay as rr
    from engine_v2.config import CONFIG
    import engine_v2.pipeline.orchestrator as orch
    from engine_v2.multitf import proximity_overlay as po
    from engine_v2.zones import zone_proximity as zp
    zp.DEFAULT_MIN_PROXIMITY_REFERENCE_GAP_PIPS["H1"] = gate
    if inner:       # the bound moved past every zone; still none without a parent POI ("No POI: the parent BOS alone")
        real = po.ProximityOverlay._parent_poi
        po.ProximityOverlay._parent_poi = lambda self, scan: (
            None if real(self, scan) is None else SimpleNamespace(inner=scan.sd * float("inf")))
    with contextlib.redirect_stdout(io.StringIO()):
        df, _, _ = rr.fetch_history_with_auto_extend(pair=CONFIG.pair, timeframe=CONFIG.timeframe, start=rr._floor_to_day_start(CONFIG.start),
                                                     end=CONFIG.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
        df.attrs["pair"] = CONFIG.pair
        seeds = rr.fetch_floor_seeds(CONFIG.pair, CONFIG.timeframe, df["time"].iloc[0], CONFIG.lower_timeframes)
        res = orch.run_pipeline(df, lower_timeframes=CONFIG.lower_timeframes, floor_seeds=seeds)
    ov, pool, h1 = res.meta["proximity_overlay"], res.meta["sub_pool"], res.df

    def lab(r):
        if r is None:
            return "none"
        who = "parent" if r.source == "parent" else f"sub{pool.get_by_pool_idx(r.sub_pool_idx).sub_id} c{r.sub_cycle_id}"
        return f"{who} {r.zone_kind} {r.inner:.5f}"

    out = []
    for key in sorted(ov.scans):
        trig, prev = {t.idx: t for t in ov.scans[key].triggers}, None
        for k, h, sd, opp, gap, _narrow, _gate in ov.ref_log:
            if k != key:
                continue
            now = (lab(sd), lab(opp), gap)
            if now != prev and key != (0, 0):
                out.append(f"REF {key} {h}: sd {now[0]} | opp {now[1]} | gap {gap}")
            prev = now
            if h in trig:
                t = trig[h]
                out.append(f"TRIG {key} {h} {str(h1.loc[h, 'time'])[:16]} {t.direction} on {lab(sd if t.direction == 'sd' else opp)}")
    for s in sorted(pool.all(), key=lambda s: (s.start_idx, s.pool_idx)):
        out.append(f"SUB dir {s.direction:+d} first candle {s.starting_idx} live from {s.start_idx} to {s.end_idx} ({s.end_reason})")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        one(sys.argv[1])
    else:
        run = lambda n: (n, subprocess.run([sys.executable, __file__, n], capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, "PYTHONPATH": "."}))
        with cf.ThreadPoolExecutor(5) as ex:
            got = list(ex.map(run, VARIANTS))
        base = got[0][1].stdout.splitlines()
        for name, r in got:
            lines = r.stdout.splitlines()
            print(f"=== {name}" + (f"  FAILED\n{r.stderr[-1500:]}" if r.returncode else ""))
            if name == "base":
                print("\n".join(lines))
            else:
                print("\n".join([f"  - {x}" for x in base if x not in lines] + [f"  + {x}" for x in lines if x not in base]) or "  identical to base")
            print()
