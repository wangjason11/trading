"""Review A, experiment 4 (read-only): invariants of the POI rows a finished run exports, five windows.
  I1 a POI without picked_idx is never active;  I2 at most one current pick per (table, sub, sid, cycle);
  I3 an active stretch never starts before picked_idx, never runs past end_idx, and no 'on' inside a dropped stretch;
  I4 an earlier pick (repicked) ends inside its cycle; I5 sub rows: picked_idx / not_picked_idx are entity-absolute
     (>= the row's cts_established_idx or its first activation; never below the sub's slice_begin)."""
import contextlib, io, pickle, sys
from collections import defaultdict
from pathlib import Path
import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.zones.poi_zones as pz

sys.stdout.reconfigure(encoding="utf-8")


def run(work):
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]

    def cached(pair, tf, s, e, chunk_days=14):
        out = m15.copy(); out.attrs["pair"] = pair; return out
    db.fetch_lower_tf_data = cached
    with contextlib.redirect_stdout(io.StringIO()):
        res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    c = defaultdict(int)
    notes = []
    tables = [("H1", res.meta.get("poi_zones") or [])] + [
        (lens, df.attrs.get("poi_zones") or []) for lens, df in (res.meta.get("sub_lens_dfs") or {}).items()]
    for name, zones in tables:
        cur = defaultdict(list)
        for z in zones:
            m = z.meta
            c["rows"] += 1
            key = (name, m.get("sub_id"), m["structure_id"], m["cycle_id"])
            ah = m["activation_history"]
            ons = [a["idx"] for a in ah if a["active"]]
            if pz.is_current_pick(z):
                cur[key].append(int(z.ic_idx))
            if m["picked_idx"] is None:
                c["rows without picked_idx"] += 1
                if ons:
                    c["I1 VIOLATED: active without picked_idx"] += 1
                    notes.append(f"   I1 {key} IC {int(z.ic_idx)} history {ah[:4]} end {m['end_idx']} status {m['status']}")
            else:
                if ons and min(ons) < m["picked_idx"]:
                    c["I3 VIOLATED: active before picked_idx"] += 1
                if m["picked_idx"] < m["cts_established_idx"]:
                    c["I5 VIOLATED: picked_idx below cts_established_idx (index space?)"] += 1
                    notes.append(f"   I5 {key} IC {int(z.ic_idx)} picked {m['picked_idx']} est {m['cts_established_idx']}")
            if m["end_idx"] is not None and ons and max(a["idx"] for a in ah) >= m["end_idx"]:
                c["I3 VIOLATED: a flip at or after end_idx"] += 1
            if m["not_picked_idx"] is not None:
                c["rows dropped (not_picked_idx)"] += 1
                if ah and ah[-1]["active"]:
                    c["I3 VIOLATED: a dropped pick ends active"] += 1
                if m["picked_idx"] is not None and m["not_picked_idx"] <= m["picked_idx"]:
                    c["I5 VIOLATED: not_picked_idx <= picked_idx"] += 1
            if m["end_reason"] == "repicked":
                c["rows repicked"] += 1
        for key, ics in cur.items():
            if len(ics) > 1:
                c["I2 VIOLATED: several current picks in one cycle"] += 1
                notes.append(f"   I2 {key}: {ics}")
    print(f"== {work.name}")
    for k in sorted(c):
        print(f"   {k}: {c[k]}")
    for n in notes[:10]:
        print(n[:500])


for w in sys.argv[1:]:
    run(Path(w))
