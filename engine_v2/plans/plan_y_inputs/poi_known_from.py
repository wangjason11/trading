"""PLAN_Y §8.3 — the user's finding (2026-12-24, playing the draft): H1 s1 c2's POI appears at the 2026-01-13 16:45 step
although it was active from candle 902 (2026-01-09 12:00). For a POI `meta["confirmed_idx"]` = its LAST activation
(POI_ZONES_SPEC "Meta"; GOTCHAS "POI `confirmed_idx` Is a Lossy Scalar"); the viewer's tape read it as the first moment
the POI is known. Lists every S_X1 POI with more than one activation: when the viewer shows it vs when it first became
active, what it hid, and the flips.

Run (repo root): PYTHONPATH=. python engine_v2/plans/plan_y_inputs/poi_known_from.py > engine_v2/plans/plan_y_inputs/poi_known_from.txt
"""
import ast
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
S = Path("artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223")
P = S / "NZD_USD_H1_2025-11-15_2026-01-20_sd-1_eps0p0001_rk2-5"
h1 = pd.read_csv(S / "NZD_USD_H1_2025-11-15_2026-01-20_raw.csv")["time"].str[:16]
m15 = pd.read_csv("engine_v2/plans/thesis_oq_inputs/m15_candles_S_X1.csv")["time"].str[:16]
seen, total, hit = set(), 0, 0
for lens, f, t in (("H1", f"{P}_poi_zones.csv", h1), ("M15", f"{P}_M15_confluence_poi_zones.csv", m15),
                   ("M15", f"{P}_M15_counter_poi_zones.csv", m15)):
    for r in pd.read_csv(f).itertuples():
        m = ast.literal_eval(r.meta)
        own = f"H1 s{m['structure_id']}" if lens == "H1" else f"M15 sub {m['sub_id']}"
        key = (own, m["cycle_id"])
        if key in seen:
            continue
        seen.add(key)
        hist = m["activation_history"]
        on = [e["idx"] for e in hist if e["active"]]
        total += 1
        if len(on) < 2:
            continue
        hit += 1
        assert m["confirmed_idx"] == on[-1], key
        print(f"{own} c{m['cycle_id']} POI: first active {on[0]} ({t[on[0]]}), shown by the viewer from {on[-1]} "
              f"({t[on[-1]]}) = {on[-1] - on[0]} {lens} candles late; ends {m['end_idx']} ({m['end_reason']})")
        for e in hist:
            print(f"      {e['idx']:>5} {t[e['idx']]}  {'ACTIVE  ' if e['active'] else 'inactive'} {e['reason']}")
print(f"\n{hit} of {total} POIs (never-confirmed ones included) have more than one activation -> shown late by the viewer")

# ---- which imbalance ended and which one began at every flip (condition 3: an unfilled imbalance in the POI's own
# direction, formed after its IC candle — any one of them counts, wherever its gap is)
print("\nThe imbalances behind the flips (after the IC, the POI's direction; formed = c2 + 1; prices; pips from the POI):")
seen = set()
for lens, f, g, t, raw in (("H1", f"{P}_poi_zones.csv", f"{P}_imbalance_instances.csv", h1, None),
                           ("M15", f"{P}_M15_confluence_poi_zones.csv", f"{P}_M15_confluence_imbalance_instances.csv", m15, None),
                           ("M15", f"{P}_M15_counter_poi_zones.csv", f"{P}_M15_counter_imbalance_instances.csv", m15, None)):
    if not Path(g).exists():
        print(f"  ({lens}: no {Path(g).name} in the save)")
        continue
    inst = pd.read_csv(g)
    inst["fill"] = [ast.literal_eval(m).get("confirmed_fill_idx") for m in inst["meta"]]
    for r in pd.read_csv(f).itertuples():
        m = ast.literal_eval(r.meta)
        own = f"H1 s{m['structure_id']}" if lens == "H1" else f"M15 sub {m['sub_id']}"
        if (own, m["cycle_id"]) in seen or sum(e["active"] for e in m["activation_history"]) < 2:
            continue
        seen.add((own, m["cycle_id"]))
        sd = m["struct_direction"]
        d = inst[(inst.direction == sd) & (inst.end_idx > r.ic_idx)]
        print(f"  {own} c{m['cycle_id']} POI {r.bottom:.5f}-{r.top:.5f} ({r.side}), IC {r.ic_idx} ({t[r.ic_idx]})")
        for e in m["activation_history"][1:]:
            x = d[d.fill == e["idx"]] if not e["active"] else d[d.start_idx + 1 == e["idx"]]
            for q in x.itertuples():
                gap = (r.bottom - q.gap_top if sd == -1 else q.gap_bottom - r.top) * 1e4
                print(f"      {e['idx']} {'inactive: the last open one filled' if not e['active'] else 'ACTIVE: a new one formed         '}"
                      f"  c2 {q.start_idx} ({t[q.start_idx]})  {q.gap_bottom:.5f}-{q.gap_top:.5f}  {gap:.1f} pips past the POI")
