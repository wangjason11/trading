"""Time the M15 confluence chart export back to back: with every POI pick (A) and with the cycles' current picks
alone (B = what the chart drew before S3), alternating, inside one replay run."""
import sys
import time

import engine_v2.charting.export_m15_chart as xm
import engine_v2.run_replay as rr
from engine_v2.zones.poi_zones import is_current_pick

sys.stdout.reconfigure(encoding="utf-8")
real = xm.export_m15_chart_plotly
rows = []


def timed(**kw):
    reg, path = kw["registry"], kw["path_id"]
    if not path.endswith("confluence"):
        return real(**kw)
    dfs = [reg.get(path).df, reg.get("H1.main").df]
    full = [list(d.attrs.get("poi_zones") or []) for d in dfs]
    out = None
    for variant in ("B", "A", "B", "A", "B", "A"):
        for d, zones in zip(dfs, full):
            d.attrs["poi_zones"] = zones if variant == "A" else [z for z in zones if is_current_pick(z)]
        t0 = time.perf_counter()
        out = real(**kw)
        rows.append((variant, sum(len(d.attrs["poi_zones"]) for d in dfs), time.perf_counter() - t0))
    return out


xm.export_m15_chart_plotly = timed
rr.main()
print("=== CHART A/B (M15 confluence export, seconds)")
for v, n, s in rows:
    print(f"  {v}  POI records {n:>2}  {s:6.1f} s")
