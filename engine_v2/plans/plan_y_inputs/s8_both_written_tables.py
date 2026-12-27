"""Every table of one pipeline run on a window's cached data (`WORK/data.pkl`, written by `check_tape --window`),
written to OUT: the momentum (WVMI), fib lifecycle and IC tables besides the zones and the events. Run once per engine
(PYTHONPATH picks it) and compare the two folders file by file.

Used 2026-12-26 for the one real "pullback confirmation and reversal on one candle" case (window 2025-08-01 ->
2025-09-20; PLAN_Y 10.8.5 "The three corners, answered"): the engine at `62fa623` (a scratch copy with that commit's
`market_structure.py` / `structure_lifecycle.py`) against the engine with the user's three answers built. Result:
`s8_both_written_tables.txt`.

    PYTHONIOENCODING=utf-8 PYTHONPATH=<engine root> python -W ignore s8_both_written_tables.py WORK OUT
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
from engine_v2.debug.export_events import export_structure_events
from engine_v2.debug.export_fib_lifecycle import export_fib_lifecycle
from engine_v2.debug.export_wvmi import export_wvmi, export_wvmi_lps
from engine_v2.debug.export_zones import export_ic_candidates, export_kl_zones, export_poi_zones

work, out = Path(sys.argv[1]), Path(sys.argv[2])
d = pickle.load(open(work / "data.pkl", "rb"))
h1, m15 = d["h1"], d["m15"]
h1.attrs["pair"] = d["pair"]


def cached_m15(pair, lower_tf, start, end, chunk_days=14):
    got = m15.copy()
    got.attrs["pair"] = pair
    return got


db.fetch_lower_tf_data = cached_m15
out.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
print("engine:", orch.__file__)
m = res.meta
export_kl_zones(m.get("kl_zones", []), out / "H1_kl_zones.csv")
export_poi_zones(m.get("poi_zones", []) or [], out / "H1_poi_zones.csv")
export_ic_candidates(m.get("ic_candidates", []) or [], out / "H1_ic_candidates.csv")
export_wvmi(m.get("wvmi", []) or [], out / "H1_wvmi.csv")
export_wvmi_lps(m.get("wvmi", []) or [], out / "H1_wvmi_lps.csv")
export_fib_lifecycle(m.get("fib_states", []) or [], out / "H1_fib_lifecycle.csv", structure_path_id="H1.main")
export_structure_events(res.df.attrs.get("structure_events", []), out / "H1_structure_events.csv")
res.df.to_csv(out / "H1_final.csv")
for lens, df in dict(m.get("sub_lens_dfs") or {}).items():
    a = df.attrs
    export_kl_zones(a.get("kl_zones", []) or [], out / f"{lens}_kl_zones.csv")
    export_poi_zones(a.get("poi_zones", []) or [], out / f"{lens}_poi_zones.csv")
    export_ic_candidates(a.get("ic_candidates", []) or [], out / f"{lens}_ic_candidates.csv")
    export_wvmi(a.get("wvmi", []) or [], out / f"{lens}_wvmi.csv")
    export_wvmi_lps(a.get("wvmi", []) or [], out / f"{lens}_wvmi_lps.csv", sid_records=a.get("sids", []) or [])
    export_fib_lifecycle(a.get("fib_states", []) or [], out / f"{lens}_fib_lifecycle.csv", structure_path_id=f"M15.{lens}")
    export_structure_events(a.get("events", []) or [], out / f"{lens}_structure_events.csv")
print(sorted(p.name for p in out.glob("*.csv")))
