"""A viewer tape source for ANOTHER window than the reference one (PLAN_Y stage 2): the pipeline on a `check_tape`
work folder's cached data (`data.pkl`), its outputs written as the CSVs `export_tape.build_tape` reads — the folder a
scenario names as `tape.save`, with `m15.csv` as `tape.m15`. (The file names carry the reference window's dates: they
are only file names, `check_tape.one` does the same.)

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/make_window_tape.py WORK OUT
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
from engine_v2.debug.export_events import export_structure_events
from engine_v2.debug.export_sub_tables import export_sub_tables
from engine_v2.debug.export_zones import export_kl_zones, export_poi_zones
from engine_v2.replay_viewer.export_tape import PRE, RAW, build_tape

sys.stdout.reconfigure(encoding="utf-8")
work, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = pickle.load(open(work / "data.pkl", "rb"))
h1, m15 = d["h1"], d["m15"]
h1.attrs["pair"] = d["pair"]


def cached(pair, tf, s, e, chunk_days=14):
    o = m15.copy()
    o.attrs["pair"] = pair
    return o


db.fetch_lower_tf_data = cached
assert ct.hand_over_pick(work, "base", h1)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
(out / "run.log").write_text(log.getvalue(), encoding="utf-8")     # the run's own lines, kept beside its tables
h1[["time", "o", "h", "l", "c", "volume"]].to_csv(out / f"{RAW}_raw.csv", index=False)
m15[["time", "o", "h", "l", "c", "volume"]].to_csv(out / "m15.csv", index_label="idx")
export_kl_zones(res.meta.get("kl_zones", []), out / f"{PRE}_kl_zones.csv")
export_poi_zones(res.meta.get("poi_zones", []) or [], out / f"{PRE}_poi_zones.csv")
export_structure_events(res.df.attrs.get("structure_events", []), out / f"{PRE}_structure_events.csv")
lens_dfs = dict(res.meta.get("sub_lens_dfs") or {})
export_sub_tables(lens_dfs, PRE, out)
for lens in ("confluence", "counter"):
    attrs = lens_dfs[lens].attrs if lens in lens_dfs else {}
    export_kl_zones(attrs.get("kl_zones", []) or [], out / f"{PRE}_M15_{lens}_kl_zones.csv")
    export_poi_zones(attrs.get("poi_zones", []) or [], out / f"{PRE}_M15_{lens}_poi_zones.csv")
    export_structure_events(attrs.get("events", []) or [], out / f"{PRE}_M15_{lens}_structure_events.csv")
    if lens not in lens_dfs:
        (out / f"{PRE}_M15_{lens}_subs.csv").write_text("sub_id,direction,starting_idx,start_idx,end_idx\n")
for p in out.glob("*.csv"):
    if p.stat().st_size < 5:
        p.write_text(ct.KL_HEADER if p.name.endswith("kl_zones.csv") else ct.EV_HEADER)
tape = build_tape(out, out / "m15.csv", None)
print(f"{out}: {len(tape['h1'])} H1 / {len(tape['m15'])} M15 candles, {len(tape['elements'])} elements, "
      f"{len(tape['ms'])} structure lines; skipped {len(tape['meta']['skipped'])}")
for line in tape["ms"]:
    print("  ", line["layer"], line["owner"], "sd", line["sd"], "known_k", line["known_k"], "end_k", line["end_k"])
