"""A viewer tape source from CONSTRUCTED candles (PLAN_Y stage 2, the S8 landing review): the candles of an engine
dump (`fuzz` frames of the review: the lines `  <i> o=.. h=.. l=.. c=..`) are classified like a test frame (no floor
seed), ONE market-structure run is made from candle 0 in the dump's direction (`compute_bounded_structure`, no
cross-fib limit - what the tests and the review's search run; NOT the first-structure routine of a whole replay, whose
extra first-breakout rule would not establish these structures), the zones come from the downstream step, and the
outputs are written as the CSVs `export_tape.build_tape` reads, as the H1 structure. Each H1 candle is split into four M15 candles (open ->
its first extreme -> half way -> its second extreme -> close) so the replay has a clock; view such a case on Chart TF H1.

These are NOT market candles: a case built from them says so. The frame's first candle is 2024-01-01 00:00 UTC.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/make_constructed_tape.py DUMP.txt OUT [LAST]
  DUMP.txt  the engine dump (its header line holds `'sd': <direction>`)
  OUT       the tape folder (a scenario's `tape.save`; `OUT/m15.csv` its `tape.m15`)
  LAST      keep candles 0..LAST only (default: all)
Prints sid 0's events next to the dump's `EV` lines: they must be the same, or the tape is not the dump's run.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import pandas as pd

import engine_v2.replay_viewer.check_tape as ct
from engine_v2.zones.cross_cycle_fib import CrossFibLimit
from engine_v2.debug.export_events import export_structure_events
from engine_v2.debug.export_zones import export_kl_zones, export_poi_zones
from engine_v2.replay_viewer.export_tape import PRE, RAW, build_tape
from engine_v2.pipeline.orchestrator import _run_downstream_pipeline
from engine_v2.structure.structure_engine import compute_bounded_structure
from engine_v2.tests.test_unified_probe import _prepare_df          # the frame the tests and the review's search build

sys.stdout.reconfigure(encoding="utf-8")
dump, out = Path(sys.argv[1]), Path(sys.argv[2])
text = dump.read_text(encoding="utf-8")
sd = int(re.search(r"'sd': (-?1)", text).group(1))
rows = [tuple(float(x) for x in m.groups()) for m in
        re.finditer(r"^\s+\d+ o=([\d.]+) h=([\d.]+) l=([\d.]+) c=([\d.]+)", text, re.M)]
if len(sys.argv) > 3:
    rows = rows[:int(sys.argv[3]) + 1]
t0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")
h1 = pd.DataFrame([dict(time=t0 + pd.Timedelta(hours=i), o=o, h=h, l=l, c=c, volume=100)
                   for i, (o, h, l, c) in enumerate(rows)])
h1.attrs["pair"] = "NZD_USD"
m15 = []
for i, (o, h, l, c) in enumerate(rows):
    first, second = (l, h) if c >= o else (h, l)
    path = [o, first, round((first + second) / 2, 5), second, c]
    for q in range(4):
        a, b = path[q], path[q + 1]
        m15.append(dict(time=t0 + pd.Timedelta(hours=i, minutes=15 * q), o=a, h=max(a, b), l=min(a, b), c=b, volume=25))
m15 = pd.DataFrame(m15)

df = _prepare_df([dict(o=o, h=h, l=l, c=c) for o, h, l, c in rows])
assert list(df["time"]) == list(h1["time"])
with contextlib.redirect_stdout(io.StringIO()):
    no_limit = CrossFibLimit(None, "none")
    res = compute_bounded_structure(df, 0, sd, cross_fib_limit=no_limit)
    down = _run_downstream_pipeline(res.df, res.events, sd, wvmi="off", cross_fib_limits={0: no_limit})
events = list(res.events)
out.mkdir(parents=True, exist_ok=True)
h1[["time", "o", "h", "l", "c", "volume"]].to_csv(out / f"{RAW}_raw.csv", index=False)
m15[["time", "o", "h", "l", "c", "volume"]].to_csv(out / "m15.csv", index_label="idx")
export_kl_zones(down.get("kl_zones", []), out / f"{PRE}_kl_zones.csv")
export_poi_zones(down.get("poi_zones", []) or [], out / f"{PRE}_poi_zones.csv")
export_structure_events(events, out / f"{PRE}_structure_events.csv")
for lens in ("confluence", "counter"):                # no lower timeframe: the lens tables are empty
    for kind in ("kl_zones", "poi_zones", "structure_events"):
        (out / f"{PRE}_M15_{lens}_{kind}.csv").write_text(ct.KL_HEADER if kind == "kl_zones" else ct.EV_HEADER)
    (out / f"{PRE}_M15_{lens}_subs.csv").write_text("sub_id,direction,starting_idx,start_idx,end_idx\n")
    (out / f"{PRE}_M15_{lens}_triggers.csv").write_text("")
(out / f"{PRE}_M15_unresolved_triggers.csv").write_text("")
for p in out.glob("*.csv"):
    if p.stat().st_size < 5:
        p.write_text(ct.KL_HEADER if p.name.endswith("kl_zones.csv") else ct.EV_HEADER)
tape = build_tape(out, out / "m15.csv", None)
print(f"{out}: {len(tape['h1'])} H1 / {len(tape['m15'])} M15 candles, {len(tape['elements'])} elements, "
      f"{len(tape['ms'])} structure lines; skipped {len(tape['meta']['skipped'])}")

mine = [(e.type, int(e.idx), None if e.price is None else round(float(e.price), 5)) for e in events
        if int(e.meta.get("structure_id", -1)) == 0]
theirs = [(m.group(1), int(m.group(2)), None if m.group(3) == "None" else round(float(m.group(3)), 5))
          for m in re.finditer(r"^\s+EV (\w+)\s+@\s*(\d+) price=(\S+)", text, re.M)]
if len(sys.argv) > 3:
    theirs = [t for t in theirs if t[1] <= int(sys.argv[3])]
same = mine == theirs
print(f"sid 0's events: {len(mine)}; the dump's: {len(theirs)}; the same: {same}")
if not same:
    for a, b in zip(mine + [None] * len(theirs), theirs + [None] * len(mine)):
        if a != b:
            print("   first difference:", a, "|", b)
            break
for e in events:
    if e.type.startswith("REVERSAL") or e.type == "BOS_THRESHOLD_UPDATED" or (e.type == "STATE_CHANGED" and e.meta.get("to") == "reversal") \
            or e.type in ("CTS_CONFIRMED", "BOS_CONFIRMED", "CTS_ESTABLISHED"):
        m = {k: v for k, v in e.meta.items() if k in ("pattern_anchor_idx", "bos_frozen", "winning_lock", "outcome", "reason", "apply_idx", "pattern", "via", "prev", "cycle_id")}
        print(f"  sid {e.meta.get('structure_id')} {e.type:22s} @{int(e.idx):3d} price={e.price} {m}")
sys.exit(0 if same else 1)
