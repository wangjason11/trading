"""Thesis open questions (STRATEGY_THESIS Appendix B): dump the H1 facts the CSV exports do not carry — every H1 zone
proximity trigger (the final, post-sweep lists) — plus the H1 KL / POI zones with their timing, from ONE full pipeline
run with the replay's own fetch + floor seeds (the run that produced S_X1).

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/dump_h1_zones_triggers.py <out.json>
"""
import json
import sys
import time

out_path = sys.argv[1]
sys.argv = [sys.argv[0]]

import engine_v2.run_replay as rr
from engine_v2.config import CONFIG
from engine_v2.pipeline.orchestrator import run_pipeline


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "item"):
        return v.item()
    return str(v)


df, eff, _ = rr.fetch_history_with_auto_extend(pair=CONFIG.pair, timeframe=CONFIG.timeframe,
    start=rr._floor_to_day_start(CONFIG.start), end=CONFIG.end, lookback_days=183, min_history=50,
    extend_days=4, max_extend_iters=8)
df.attrs["pair"] = CONFIG.pair
seeds = rr.fetch_floor_seeds(CONFIG.pair, CONFIG.timeframe, df["time"].iloc[0], CONFIG.lower_timeframes)
t0 = time.perf_counter()
res = run_pipeline(df, lower_timeframes=CONFIG.lower_timeframes, floor_seeds=seeds)
print(f"[dump] pipeline {time.perf_counter() - t0:.1f}s")

h1 = res.df
trig = []
for (sid, cyc), lst in sorted(res.meta["zone_proximity_triggers"].items()):
    for t in lst:
        trig.append({"sid": sid, "cycle": cyc, "idx": t.idx, "time": str(h1["time"].iloc[t.idx]),
                     "direction": t.direction, "zone_kind": t.zone_kind, "trigger_inner": t.trigger_inner,
                     "proximity_pips": t.proximity_pips, "meta": _jsonable(t.meta)})
kl = [{"kind": z.source_kind, "side": z.side, "top": z.top, "bottom": z.bottom, "source_time": str(z.source_time),
       "meta": _jsonable(z.meta)} for z in h1.attrs["kl_zones"]]
poi = [{"ic_idx": z.ic_idx, "side": z.side, "top": z.top, "bottom": z.bottom, "meta": _jsonable(z.meta)}
       for z in h1.attrs["poi_zones"]]
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"effective_start": str(eff), "n_h1": len(h1), "triggers": trig, "kl_zones": kl, "poi_zones": poi}, f,
              indent=1)
print(f"[dump] {len(trig)} triggers, {len(kl)} KL zones, {len(poi)} POIs -> {out_path}")
