"""Thesis Appendix B, "Active, broken and fresh" — the worked example on S_X1: for every BOS / POI zone the OQ-2 census
uses (the baseline rules: lock + place at the window opening — OQ-1; every zone, WITH + AGAINST — OQ-2; the window =
an M15 wick within 8 p (H1 zone) / 5 p (M15 zone) — OQ-3), when price first went beyond the zone's OUTER edge while
the zone was usable, under three candidate "broken" tests:
  * M15 close  — an M15 candle closes beyond the outer (buy: c < outer; sell: c > outer);
  * M15 wick   — an M15 candle's low (buy) / high (sell) goes beyond the outer;
  * H1 close   — an H1 candle closes beyond the outer (H1 zones only; known at the hour's close);
placed against the zone's window opening, its fill and its stop (stop = 1 pip beyond the outer, so a wick past the
stop is always a wick past the outer). "Beyond the outer" = strictly beyond, the engine's "passed proximity zone" rule
(`zone_proximity.py`: an H1 close strictly beyond the outer edge).

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/oq4_zone_break_example.py <save> <h1 dump json> <m15 csv>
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
zones, df, m15, h1 = g["zones"], g["df"].set_index("zone"), g["m15"], g["h1"]
LO, HI, CL, N, t, h1_to_m15 = g["LO"], g["HI"], g["CL"], g["N"], g["t"], g["h1_to_m15"]
H1C = h1["c"].to_numpy()
idx_of = {m15["time"].iloc[k].strftime("%m-%d %H:%M"): k for k in range(N)}


def first(pred, a, b):
    return next((k for k in range(a + 1, min(b, N - 1) + 1) if pred(k)), None)


rows = []
for z in zones:
    if z["kind"] not in ("BOS", "POI") or not z["stretches"] or z["name"] not in df.index:
        continue
    r = df.loc[z["name"]]
    buy = z["side"] == "buy"
    a, b = z["conf"], (z["end"] if z["end"] is not None else N - 1)
    o = z["outer"]
    close_k = first(lambda k: CL[k] < o if buy else CL[k] > o, a, b)
    wick_k = first(lambda k: LO[k] < o if buy else HI[k] > o, a, b)
    h1_k = None
    if z["src"] == "H1":
        for i in range(len(h1)):
            k = h1_to_m15(i)
            if a < k <= b and (H1C[i] < o if buy else H1C[i] > o):
                h1_k = k
                break
    win = idx_of.get(r["window"])
    fill = idx_of.get(r["fill"])
    ex = idx_of.get(r["exit"])

    def where(k):
        if k is None:
            return "never"
        if win is None:
            return f"{t(k)} (no window)"
        if k < win:
            return f"{t(k)} BEFORE window"
        if k == win:
            return f"{t(k)} ON window candle"
        if fill is None:
            return f"{t(k)} after window, unfilled"
        if k < fill:
            return f"{t(k)} window..fill"
        if r["outcome"] == "STOP" and k <= ex:
            return f"{t(k)} by the stop candle" if k == ex else f"{t(k)} fill..stop"
        return f"{t(k)} after the exit" if ex is not None else f"{t(k)} while open"

    rows.append(dict(zone=z["name"], trend=r["trend"], outcome=r["outcome"], window=r["window"], fill=r["fill"],
                     exit=r["exit"], m15_close=where(close_k), m15_wick=where(wick_k),
                     h1_close=where(h1_k) if z["src"] == "H1" else "-"))

out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 34)
print("S_X1 — when each BOS / POI zone first went beyond its OUTER while usable, under three 'broken' tests\n")
print(out.to_string(index=False))
print("\nCounts (zones with a window):")
w = out[out["window"] != "-"]
for col in ("m15_close", "m15_wick", "h1_close"):
    cat = w[col].str.replace(r"^\d\d-\d\d \d\d:\d\d ", "", regex=True)
    print(f"  {col:9s}", cat.value_counts().to_dict())
st = w[w["outcome"] == "STOP"]
print(f"\nStopped trades: {len(st)}; zone broken by an M15 CLOSE by the stop candle: "
      f"{st['m15_close'].str.contains('stop').sum()}; broken by a close only AFTER the exit: "
      f"{st['m15_close'].str.contains('after the exit').sum()}; never closed beyond while usable: "
      f"{(st['m15_close'] == 'never').sum()}")
