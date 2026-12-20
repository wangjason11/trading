"""Thesis Appendix B, "When an entry window closes" — the worked example on S_X1: every order of the OQ-2 census (the
baseline rules: lock + place at the window opening — OQ-1; every zone, WITH + AGAINST — OQ-2; the window = an M15
wick within 8 p (H1 zone) / 5 p (M15 zone) — OQ-3; the window closes for good only when the zone breaks (an M15
close strictly beyond the outer — OQ-4) or the zone's lifecycle ends), measured between its window opening and its
fill: how long it waited, how far price moved AWAY from the entry meanwhile (in pips, and as a % of the distance from
the entry to the locked TP), and whether price reached the locked TP before the order filled (the move played out
without the order).

NOTE: the OQ-2 census closes a window only at the zone's end; the OQ-4 break (an M15 close beyond the outer) would
also close it — on S_X1 no zone broke before its window opened and none between a window and its fill (oq4 example),
so the census's orders are the baseline's orders.

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/oq5_window_close_example.py <save> <h1 dump json> <m15 csv>
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import pandas as pd

SCRIPT = str(Path(__file__).with_name("oq2_entry_zones_example.py"))
sys.argv = [SCRIPT, *sys.argv[1:4]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(SCRIPT, run_name="__main__")
zones, df, m15, LO, HI, N, PIP = g["zones"], g["df"], g["m15"], g["LO"], g["HI"], g["N"], g["PIP"]
idx_of = {m15["time"].iloc[k].strftime("%m-%d %H:%M"): k for k in range(N)}
zmap = {z["name"]: z for z in zones}

rows = []
for r in df.itertuples():
    if r.fill == "-" and not str(r.outcome).startswith("not filled"):
        continue
    if r.tp == "-":
        continue
    z = zmap[r.zone]
    buy = z["side"] == "buy"
    entry = z["inner"] + PIP if buy else z["inner"] - PIP
    tp = float(r.tp.split()[-1])
    w = idx_of[r.window]
    f = idx_of.get(r.fill)
    last = (f - 1) if f is not None else (z["end"] if z["end"] is not None else N - 1)
    seg = range(w + 1, last + 1)
    away = max(((HI[k] - entry) if buy else (entry - LO[k])) for k in seg) / PIP if len(seg) else 0.0
    tp_dist = abs(tp - entry) / PIP
    tp_first = next((k for k in seg if (HI[k] >= tp if buy else LO[k] <= tp)), None)
    hours = ((m15["time"].iloc[f] if f is not None else m15["time"].iloc[last]) - m15["time"].iloc[w]).total_seconds() / 3600
    rows.append(dict(zone=r.zone, trend=r.trend, window=r.window, fill=r.fill if f is not None else "unfilled",
                     hours=round(hours, 1), away_pips=round(max(away, 0.0), 1), tp_pips=round(tp_dist, 1),
                     away_pct_of_tp=round(100 * max(away, 0.0) / tp_dist), tp_reached_first=tp_first is not None,
                     outcome=r.outcome, R=r.R))

out = pd.DataFrame(rows).sort_values("hours")
pd.set_option("display.width", 250)
print("S_X1 — each baseline order between its window opening and its fill: the wait, how far price moved away from "
      "the entry, and whether the locked TP was reached first\n")
print(out.to_string(index=False))
filled = out[out["fill"] != "unfilled"]
print(f"\nFilled orders: {len(filled)}; filled on the next M15 candle or within 1 h: {(filled['hours'] <= 1).sum()}; "
      f"waited > 4 h: {(filled['hours'] > 4).sum()}; price moved away >= 50% of the TP distance first: "
      f"{(filled['away_pct_of_tp'] >= 50).sum()}; the TP reached before the fill: {filled['tp_reached_first'].sum()}")
