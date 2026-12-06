"""Thesis Appendix B, "Which zones take entries" — the worked example on S_X1: every BOS / POI zone of the window (H1
main + every M15 sub, both lenses, de-duplicated), each run once through the set-and-forget rule as settled so far,
split by the trade's relation to the H1 trend at the moment the order locks (WITH = the zone's side = the H1
structure's direction; AGAINST = a counter-trend trade).

The rule (OQ-1 CLOSED 2026-12-06: lock + place at the zone's entry window opening). Everything else ILLUSTRATIVE, each
its own open question:
  * zone usable (OQ-4) = KL: confirmed_idx .. end_idx, only if `activation_history` has an active entry (an empty one
    = never active); POI: its `activation_history` active stretches, confirmed_idx not None; the engine ends a zone at
    next_cycle / reversal / same_dir_replacement — it has no "broken" end, so a zone price ran through stays usable;
  * window opens (OQ-3) = the first M15 candle after the zone is known whose low (buy) / high (sell) comes within 8
    pips (an H1 zone) / 5 pips (an M15 zone) of the inner — the engine's H1 / M15 proximity distances; the window
    closes (OQ-5) only when the zone stops being usable;
  * entry = 1 pip outside the inner, stop = 1 pip outside the outer (zone size at entry / stop: Part 2d);
  * TP = the nearest opposite-side zone (KL BOS / CTS or POI, H1 or M15) known at the lock moment whose inner lies
    beyond the entry with RR >= 3, else SKIP (no order); RR to that zone's inner (OQ-6 / OQ-7);
  * one order per zone (its first window only); overlapping orders allowed (OQ-15's baseline);
  * fills / exits on M15 mid candles (no spread): fill when price trades through the entry after the lock candle; a
    candle touching both the stop and the TP counts as the stop (conservative); an order still open at the data end
    is marked to the last close in R; an unfilled order is cancelled when its zone stops being usable.
Timing: every decision is taken at an M15 candle's close; an H1 index is known at the close of its hour's last M15
candle; a zone is known from its `confirmed_idx` (never `start_time` — GOTCHAS "A Zone's `start_time` Is Its Base /
IC Candle").

Usage (repo root): python engine_v2/plans/thesis_oq_inputs/oq2_entry_zones_example.py <save> <h1 dump json> <m15 csv>
  [<h1-zone pips> <m15-zone pips> <wick|close>]  (default 8 5 wick; the entry-proximity-trigger variants of
  oq3_entry_trigger_variants.py; with "close" the window opens on an M15 CLOSE within the distance)
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd

SAVE, DUMP, M15 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
H1_PIPS, M15_PIPS, MODE = (float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]) if len(sys.argv) > 4 else (8, 5, "wick")
RAW = "NZD_USD_H1_2025-11-15_2026-01-20"
P = RAW + "_sd-1_eps0p0001_rk2-5"
PIP = 1e-4
H1_REVERSAL_IDX = 902  # H1 sid 0 (buy) -> sid 1 (sell): the reversal moment on S_X1 (structure_events)

h1 = pd.read_csv(SAVE / f"{RAW}_raw.csv")
h1["time"] = pd.to_datetime(h1["time"], utc=True)
m15 = pd.read_csv(M15)
m15["time"] = pd.to_datetime(m15["time"], utc=True)
dump = json.load(open(DUMP, encoding="utf-8"))
LO, HI, CL = m15["l"].to_numpy(), m15["h"].to_numpy(), m15["c"].to_numpy()
N = len(m15)


def h1_to_m15(i):
    """The M15 candle at whose close H1 candle i is closed (its hour's last M15 candle)."""
    if i is None:
        return None
    end = h1["time"].iloc[int(i)] + pd.Timedelta(hours=1)
    return int(m15.index[m15["time"] < end][-1])


def h1_trend_at(k):
    """The H1 structure direction known at M15 candle k's close."""
    return 1 if k < h1_to_m15(H1_REVERSAL_IDX) else -1


def t(k):
    return m15["time"].iloc[k].strftime("%m-%d %H:%M")


def active_stretches(hist, conf, end):
    """[(from, to)] M15 stretches where the zone is usable: active entries of activation_history, cut to conf..end."""
    out, cur = [], None
    for a in sorted(hist, key=lambda a: a["idx"]):
        if a["active"] and cur is None:
            cur = max(a["idx"], conf)
        elif not a["active"] and cur is not None:
            out.append((cur, a["idx"]))
            cur = None
    if cur is not None:
        out.append((cur, end if end is not None else N - 1))
    return [(a, b) for a, b in out if b > a]


zones = []  # every zone: entry candidates (BOS / POI) and TP candidates (all)


def add(name, src, kind, side, inner, outer, conf, end, hist, lens):
    zones.append(dict(name=name, src=src, kind=kind, side=side, inner=inner, outer=outer, conf=conf, end=end,
                      stretches=active_stretches(hist, conf, end) if conf is not None else [], lens=lens))


for z in dump["kl_zones"]:
    m = z["meta"]
    add(f"H1 s{m['structure_id']} c{m['cycle_id']} {z['kind']}", "H1", z["kind"], z["side"], m["inner"], m["outer"],
        h1_to_m15(m["confirmed_idx"]), h1_to_m15(m.get("end_idx")),
        [dict(a, idx=h1_to_m15(a["idx"])) for a in m["activation_history"]], "main")
for z in dump["poi_zones"]:
    m = z["meta"]
    buy = z["side"] == "buy"
    conf = m.get("confirmed_idx")
    add(f"H1 s{m['structure_id']} c{m['cycle_id']} POI", "H1", "POI", z["side"], z["top"] if buy else z["bottom"],
        z["bottom"] if buy else z["top"], h1_to_m15(conf), h1_to_m15(m.get("end_idx")),
        [dict(a, idx=h1_to_m15(a["idx"])) for a in m.get("activation_history", [])], "main")

seen = {}
for lens in ("confluence", "counter"):
    for f in ("kl_zones", "poi_zones"):
        d = pd.read_csv(SAVE / f"{P}_M15_{lens}_{f}.csv")
        for r in d.itertuples():
            m = ast.literal_eval(r.meta)
            kind = r.source_kind if f == "kl_zones" else "POI"
            buy = r.side == "buy"
            inner = m["inner"] if f == "kl_zones" else (r.top if buy else r.bottom)
            outer = m["outer"] if f == "kl_zones" else (r.bottom if buy else r.top)
            key = (m["sub_id"], m["cycle_id"], kind, r.side, round(inner, 5), round(outer, 5))
            facts = (m.get("confirmed_idx"), m.get("end_idx"), str(m.get("activation_history")))
            if key in seen:
                if seen[key][1] != facts:
                    print(f"[warn] {key} differs between lenses: {seen[key][1]} vs {facts}")
                zones[seen[key][0]]["lens"] += "+" + lens
                continue
            seen[key] = (len(zones), facts)
            add(f"M15 sub {m['sub_id']} c{m['cycle_id']} {kind}", "M15", kind, r.side, inner, outer,
                m.get("confirmed_idx"), m.get("end_idx"), m.get("activation_history", []), lens)


def tp_for(z, k, entry, stop):
    """The nearest opposite zone known at k beyond the entry with RR >= 3 (None = SKIP)."""
    buy = z["side"] == "buy"
    best = None
    for o in zones:
        if o["side"] == z["side"] or o["conf"] is None or o["conf"] > k or (o["end"] is not None and o["end"] <= k):
            continue
        dist = (o["inner"] - entry) if buy else (entry - o["inner"])
        rr = dist / abs(entry - stop)
        if rr >= 3 and (best is None or dist < best[1]):
            best = (o, dist, rr)
    return best


rows = []
for z in zones:
    if z["kind"] not in ("BOS", "POI") or not z["stretches"]:
        continue
    buy = z["side"] == "buy"
    d = (H1_PIPS if z["src"] == "H1" else M15_PIPS) * PIP
    entry = z["inner"] + PIP if buy else z["inner"] - PIP
    stop = z["outer"] - PIP if buy else z["outer"] + PIP
    risk = abs(entry - stop) / PIP
    win = None
    for a, b in z["stretches"]:
        for k in range(a + 1, min(b, N - 1) + 1):
            near_lo, near_hi = (CL[k], CL[k]) if MODE == "close" else (LO[k], HI[k])
            if (near_lo <= z["inner"] + d) if buy else (near_hi >= z["inner"] - d):
                win, until = k, b
                break
        if win is not None:
            break
    r = dict(zone=z["name"], in_lens_csv=z["lens"], side=z["side"], src=z["src"], kind=z["kind"], risk=round(risk, 1),
             known=t(z["conf"]), window="-", trend="-", tp="-", rr=None, fill="-", exit="-", outcome="no window",
             R=0.0)
    if win is None:
        rows.append(r)
        continue
    r["window"] = t(win)
    r["trend"] = "WITH" if (1 if buy else -1) == h1_trend_at(win) else "AGAINST"
    tp = tp_for(z, win, entry, stop)
    if tp is None:
        r["outcome"] = "SKIP (no RR>=3 TP)"
        rows.append(r)
        continue
    o, _, rr = tp
    r["tp"], r["rr"] = f"{o['name']} {o['inner']:.5f}", round(rr, 1)
    fill = next((k for k in range(win + 1, min(until, N - 1) + 1)
                 if ((LO[k] <= entry) if buy else (HI[k] >= entry))), None)
    if fill is None:
        r["outcome"] = "not filled (zone ended)" if until < N - 1 else "not filled (data end)"
        rows.append(r)
        continue
    r["fill"] = t(fill)
    for k in range(fill, N):
        hit_stop = (LO[k] <= stop) if buy else (HI[k] >= stop)
        hit_tp = k > fill and ((HI[k] >= o["inner"]) if buy else (LO[k] <= o["inner"]))
        if hit_stop or hit_tp:
            r["exit"], r["outcome"], r["R"] = t(k), "STOP" if hit_stop else "TP", -1.0 if hit_stop else round(rr, 2)
            break
    else:
        r["exit"], r["outcome"] = "open", "open at data end"
        r["R"] = round(((CL[-1] - entry) if buy else (entry - CL[-1])) / abs(entry - stop), 2)
    rows.append(r)

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 40)
print(f"S_X1 entry-zone census: {len(df)} BOS / POI zones that were ever usable "
      f"(H1 trend: buy until the reversal at H1 {H1_REVERSAL_IDX} = {h1['time'].iloc[H1_REVERSAL_IDX]:%m-%d %H:%M}, "
      f"then sell)\n")
print(df.sort_values(["trend", "src", "known"]).to_string(index=False))
print("\nSummary (traded = filled):")
traded = df[df["outcome"].isin(["TP", "STOP", "open at data end"])]
g = df.groupby(["trend", "src"]).agg(zones=("zone", "size"),
                                      windows=("window", lambda s: (s != "-").sum()),
                                      skipped=("outcome", lambda s: s.str.startswith("SKIP").sum()))
g2 = traded.groupby(["trend", "src"]).agg(filled=("zone", "size"), tp=("outcome", lambda s: (s == "TP").sum()),
                                          stop=("outcome", lambda s: (s == "STOP").sum()), sum_R=("R", "sum"))
print(g.join(g2).fillna(0).to_string())
