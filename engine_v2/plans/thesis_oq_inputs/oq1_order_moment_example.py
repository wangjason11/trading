"""Thesis Appendix B, "When a set-and-forget order is created vs when it can fill" — the worked example: H1 structure 0
cycle 1 (buy) on S_X1. For each candidate creation moment it lists what is known then (the opposite-direction zones a
TP can use) and what the order would be; then where price went.

ILLUSTRATIVE defaults, NOT decided rules (each is its own open question): entry = 1 pip outside the zone's inner;
stop = 1 pip outside its outer; window opens when an H1 candle comes within 8 pips of the inner (the H1 proximity
distance); a "TP candidate" = an opposite-side (sell) zone whose inner is above the entry and that exists at the moment
(H1 KL / POI: confirmed_idx .. end_idx; an M15 sub zone: its confirmed_idx .. end_idx put on the clock with the M15
frame, then the H1 candle holding that M15 candle — known at that H1 candle's close); prices are mid (no spread).

CORRECTED 2026-12-06: the first version (commit 63fd258) placed an M15 zone by its CSV `start_time` .. `end_time` —
`start_time` is the base / IC candle (a historical, pattern-definition field), NOT the moment the zone became known: a
look-ahead. An M15 POI never confirmed (confirmed_idx None) is not a candidate.

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/oq1_order_moment_example.py <save> <h1 dump json> <m15 csv>
  (<m15 csv> = fetch_m15_frame.py's output, m15_candles_S_X1.csv)
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

SAVE, DUMP, M15 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
P = RAW + "_sd-1_eps0p0001_rk2-5"
PIP = 1e-4
h1 = pd.read_csv(SAVE / f"{RAW}_raw.csv")
h1["time"] = pd.to_datetime(h1["time"], utc=True)
dump = json.load(open(DUMP, encoding="utf-8"))
m15 = pd.read_csv(M15)
m15["time"] = pd.to_datetime(m15["time"], utc=True)
SID, CYC = 0, 1


def t(i):
    return h1["time"].iloc[i].strftime("%m-%d %H:%M")


# ---- opposite-side (sell) zones, with the H1 candle each exists from / until
opp = []
for z in dump["kl_zones"]:
    m = z["meta"]
    if z["side"] == "sell":
        opp.append(dict(name=f"H1 s{m['structure_id']} c{m['cycle_id']} {z['kind']}", inner=m["inner"],
                        frm=m["confirmed_idx"], to=m.get("end_idx")))
for z in dump["poi_zones"]:
    m = z["meta"]
    if z["side"] == "sell":
        opp.append(dict(name=f"H1 s{m['structure_id']} c{m['cycle_id']} POI", inner=z["bottom"],
                        frm=m["confirmed_idx"], to=m.get("end_idx")))


def h1_idx_of(ts):
    """The H1 candle containing an M15 timestamp (a zone known at an M15 candle is usable from that hour's candle)."""
    if pd.isna(ts):
        return None
    ts = pd.Timestamp(ts).floor("h")
    hit = h1.index[h1["time"] == ts]
    return int(hit[0]) if len(hit) else None


seen = set()
for lens in ("confluence", "counter"):
    for kind_file in ("kl_zones", "poi_zones"):
        d = pd.read_csv(SAVE / f"{P}_M15_{lens}_{kind_file}.csv")
        for r in d.itertuples():
            if r.side != "sell":
                continue
            m = ast.literal_eval(r.meta)
            kind = r.source_kind if kind_file == "kl_zones" else "POI"
            inner = m["inner"] if kind_file == "kl_zones" else r.bottom
            key = (m["sub_id"], m["cycle_id"], kind, inner)
            if key in seen:
                continue
            seen.add(key)
            conf, end = m.get("confirmed_idx"), m.get("end_idx")
            if conf is None:
                continue  # never confirmed: not a zone a TP can use
            opp.append(dict(name=f"M15 sub {m['sub_id']} c{m['cycle_id']} {kind}", inner=inner,
                            frm=h1_idx_of(m15["time"].iloc[int(conf)]),
                            to=None if end is None else h1_idx_of(m15["time"].iloc[int(end)])))


def tp_candidates(at, entry):
    out = []
    for z in opp:
        if z["frm"] is None or z["frm"] > at or (z["to"] is not None and z["to"] <= at):
            continue
        if z["inner"] > entry:
            out.append(z)
    return sorted(out, key=lambda z: z["inner"])


def first_touch(start, level, below=True):
    for i in range(start, len(h1)):
        if (h1["l"].iloc[i] <= level) if below else (h1["h"].iloc[i] >= level):
            return i
    return None


kl = {z["kind"]: z for z in dump["kl_zones"] if z["meta"]["structure_id"] == SID and z["meta"]["cycle_id"] == CYC}
poi = [z for z in dump["poi_zones"] if z["meta"]["structure_id"] == SID and z["meta"]["cycle_id"] == CYC][0]
zones = {"POI (IC 607)": dict(inner=poi["top"], outer=poi["bottom"], active=poi["meta"]["confirmed_idx"]),
         "BOS zone": dict(inner=kl["BOS"]["meta"]["inner"], outer=kl["BOS"]["meta"]["outer"],
                          active=kl["BOS"]["meta"]["confirmed_idx"])}
first_sd = min(x["idx"] for x in dump["triggers"]
               if x["sid"] == SID and x["cycle"] == CYC and x["direction"] == "sd")

print(f"H1 structure {SID} cycle {CYC} (buy). Reversal (the structure ends) at 902 {t(902)}.")
print(f"Cycle's first sd proximity trigger: {first_sd} {t(first_sd)}\n")
for name, z in zones.items():
    entry, stop = z["inner"] + PIP, z["outer"] - PIP
    risk = (entry - stop) / PIP
    win = first_touch(z["active"], z["inner"] + 8 * PIP)
    print(f"=== {name}: inner {z['inner']:.5f} outer {z['outer']:.5f} | entry {entry:.5f} stop {stop:.5f} "
          f"risk {risk:.1f} p")
    moments = [("A  zone becomes active", z["active"]), ("B  cycle's first sd trigger", first_sd),
               ("C  its window opens (<= 8 p)", win)]
    for label, at in moments:
        c = tp_candidates(at, entry)
        print(f"  {label:30s} {at} {t(at)}  TP candidates known: {len(c)}")
        for k in c[:4]:
            rr = (k["inner"] - entry) / (entry - stop)
            print(f"      {k['name']:24s} inner {k['inner']:.5f}  +{(k['inner'] - entry) / PIP:5.1f} p  RR {rr:4.1f}")
    fill = first_touch(win, entry)
    print(f"  fill (low <= entry, from the window): {fill} {t(fill) if fill is not None else '-'}")
    if fill is not None:
        stop_hit = first_touch(fill, stop)
        print(f"  stop hit (low <= stop): {stop_hit} {t(stop_hit) if stop_hit is not None else '-'}")
        for label, at in moments:
            c = [k for k in tp_candidates(at, entry) if (k["inner"] - entry) / (entry - stop) >= 3]
            if not c:
                print(f"    {label[:2]}: no TP candidate with RR >= 3 -> SKIP")
                continue
            k = c[0]
            hit = first_touch(fill, k["inner"], below=False)
            res = ("TP first" if hit is not None and (stop_hit is None or hit < stop_hit)
                   else "STOP first" if stop_hit is not None else "open")
            print(f"    {label[:2]}: nearest RR>=3 TP = {k['name']} ({k['inner']:.5f}, RR "
                  f"{(k['inner'] - entry) / (entry - stop):.1f}) -> TP touched {hit} -> {res}")
    print()
