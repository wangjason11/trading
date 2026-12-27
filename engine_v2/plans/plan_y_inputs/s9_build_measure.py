"""PLAN_Y stage 2, S9 (the trend-side watch sets, behind a switch): the build measured on five windows.

    python engine_v2/plans/plan_y_inputs/s9_build_measure.py all OUTROOT      # the 10 runs (5 windows x switch off / on), then the comparison
    python engine_v2/plans/plan_y_inputs/s9_build_measure.py run WORK OUT     # one pipeline run on a window's cached data (WORK/data.pkl,
                                                                              # written by the hourly check); the switch as the environment sets it
    python engine_v2/plans/plan_y_inputs/s9_build_measure.py compare OUTROOT  # switch off vs on, per window

`run` writes every table of the run to OUT. The embedded fib tracker's order guard RECORDS instead of raising
(OUT/order_trips.txt), so a run that would stop is still measured. `compare` prints, per window: the tables that
differ; per structure-events table the watch rows and their outcomes, the edge-move rows (RANGE_UPDATED,
CTS_THRESHOLD_UPDATED) only one side has, and every OTHER row only one side has (a decision that changed); the
watches with no END row; and the first rows that differ in each other table. Output: s9_build_measure.txt.
"""
import ast
import contextlib
import hashlib
import io
import os
import pickle
import subprocess
import sys
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parents[3]
WINDOWS = ("2025-06-01_2025-07-20_s0b", "2025-08-01_2025-09-20_s0b", "2025-10-01_2025-11-15_s0b",
           "2025-11-15_2026-01-20_s8", "2026-02-01_2026-03-20_s0b")      # artifacts/replay/check/<window>/data.pkl
SWITCH = "ENGINE_V2_TREND_WATCH_SETS"


def run(work: Path, out: Path):
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    import engine_v2.structure.market_structure as msmod
    import engine_v2.zones.fib_tracker as ft
    from engine_v2.debug.export_events import export_structure_events
    from engine_v2.debug.export_fib_lifecycle import export_fib_lifecycle
    from engine_v2.debug.export_sub_tables import export_sub_tables
    from engine_v2.debug.export_wvmi import export_wvmi, export_wvmi_lps
    from engine_v2.debug.export_zones import export_ic_candidates, export_kl_zones, export_poi_zones
    from engine_v2.structure import event_fields as ef

    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    h1.attrs["pair"] = d["pair"]
    trips = []


    def recording_check(self):
        handled = self._handled
        expected = sorted(handled, key=ef.processing_order_key)
        bad = [(k, g, w) for k, (g, w) in enumerate(zip(handled, expected)) if g is not w]
        if bad:
            k, g, w = bad[0]
            trips.append(f"n_handled={len(handled)} first#{k}: fed {g.type} cyc {g.meta.get('cycle_id')} idx {int(g.idx)} "
                         f"key {ef.processing_order_key(g)} | want {w.type} cyc {w.meta.get('cycle_id')} idx {int(w.idx)} "
                         f"key {ef.processing_order_key(w)} | reason {g.meta.get('reason')} | out of place: {len(bad)}")


    ft.FibTracker.check_processing_order = recording_check


    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        got = m15.copy()
        got.attrs["pair"] = pair
        return got


    db.fetch_lower_tf_data = cached_m15
    out.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
    except Exception:
        (out / "run.log").write_text(log.getvalue(), encoding="utf-8")
        (out / "order_trips.txt").write_text("\n".join(trips), encoding="utf-8")
        print("CRASH", out.name, "switch", msmod.TREND_WATCH_SETS)
        print(traceback.format_exc()[-1500:])
        return 1
    (out / "run.log").write_text(log.getvalue(), encoding="utf-8")
    (out / "order_trips.txt").write_text("\n".join(trips), encoding="utf-8")
    m = res.meta
    export_kl_zones(m.get("kl_zones", []), out / "H1_kl_zones.csv")
    export_poi_zones(m.get("poi_zones", []) or [], out / "H1_poi_zones.csv")
    export_ic_candidates(m.get("ic_candidates", []) or [], out / "H1_ic_candidates.csv")
    export_wvmi(m.get("wvmi", []) or [], out / "H1_wvmi.csv")
    export_wvmi_lps(m.get("wvmi", []) or [], out / "H1_wvmi_lps.csv")
    export_fib_lifecycle(m.get("fib_states", []) or [], out / "H1_fib_lifecycle.csv", structure_path_id="H1.main")
    export_structure_events(res.df.attrs.get("structure_events", []), out / "H1_structure_events.csv")
    res.df.to_csv(out / "H1_final.csv")
    lens_dfs = dict(m.get("sub_lens_dfs") or {})
    export_sub_tables(lens_dfs, "W", out)
    for lens, df in lens_dfs.items():
        a = df.attrs
        export_kl_zones(a.get("kl_zones", []) or [], out / f"{lens}_kl_zones.csv")
        export_poi_zones(a.get("poi_zones", []) or [], out / f"{lens}_poi_zones.csv")
        export_ic_candidates(a.get("ic_candidates", []) or [], out / f"{lens}_ic_candidates.csv")
        export_wvmi(a.get("wvmi", []) or [], out / f"{lens}_wvmi.csv")
        export_wvmi_lps(a.get("wvmi", []) or [], out / f"{lens}_wvmi_lps.csv", sid_records=a.get("sids", []) or [])
        export_fib_lifecycle(a.get("fib_states", []) or [], out / f"{lens}_fib_lifecycle.csv", structure_path_id=f"M15.{lens}")
        export_structure_events(a.get("events", []) or [], out / f"{lens}_structure_events.csv")
    print("OK", out.name, "switch", msmod.TREND_WATCH_SETS, "order trips", len(trips), "tables", len(list(out.glob("*.csv"))))
    return 0


EDGE = ("RANGE_UPDATED", "CTS_THRESHOLD_UPDATED")
WATCH = ("BREAKOUT_WATCH_START", "BREAKOUT_WATCH_END")
DROP = ("prev", "set_start_idx", "structure_path_id", "use_case", "parent_sid", "parent_cycle_id", "timeframe", "parent_tf", "sub_direction")


def rows(p):
    if p.stat().st_size < 5:
        return []
    e = pd.read_csv(p)
    out = []
    for r in e.itertuples():
        m = ast.literal_eval(r.meta) if isinstance(r.meta, str) else {}
        m = {k: v for k, v in m.items() if k not in DROP}
        out.append((int(r.idx), r.type, None if r.price != r.price else round(float(r.price), 5), repr(sorted(m.items(), key=str))))
    return out


def compare(root: Path):
    for off in sorted(root.glob("*_sw0")):
        on = Path(str(off)[:-1] + "1")
        print(f"\n===== {off.name[:-4]}")
        names = sorted(p.name for p in off.glob("*.csv"))
        diff = [n for n in names if hashlib.md5((off / n).read_bytes()).hexdigest() != hashlib.md5((on / n).read_bytes()).hexdigest()]
        print(f"tables {len(names)}; differ {len(diff)}: {diff}")
        trips = (on / "order_trips.txt").read_text(encoding="utf-8").strip()
        if trips:
            print("order guard:", trips[:300])
        for n in names:
            if not n.endswith("structure_events.csv"):
                continue
            a, b = rows(off / n), rows(on / n)
            nw = Counter(t for _, t, _, m in b if t in WATCH)
            outc = Counter(ast.literal_eval(m)[[k for k, _ in ast.literal_eval(m)].index("outcome")][1] for _, t, _, m in b if t == "BREAKOUT_WATCH_END")
            ca, cb = Counter(r for r in a if r[1] not in EDGE + WATCH), Counter(r for r in b if r[1] not in EDGE + WATCH)
            gone, new = list((ca - cb).elements()), list((cb - ca).elements())
            ea, eb = Counter(r for r in a if r[1] in EDGE), Counter(r for r in b if r[1] in EDGE)
            print(f"-- {n}: events {len(a)} -> {len(b)}; watches {dict(nw)} outcomes {dict(outc)}; "
                  f"edge-move rows only off {sum((ea - eb).values())} / only on {sum((eb - ea).values())}; "
                  f"OTHER rows only off {len(gone)} / only on {len(new)}")
            metas = [(i, t, dict(ast.literal_eval(m))) for i, t, _, m in b]
            ended = {(m["pattern_anchor_idx"], m.get("sub_id")) for _, t, m in metas if t == "BREAKOUT_WATCH_END"}
            last = {}
            for i, _, m in metas:
                last[m.get("sub_id")] = max(last.get(m.get("sub_id"), -1), i)
            for i, t, m in metas:
                if t == "BREAKOUT_WATCH_START" and (i, m.get("sub_id")) not in ended:
                    print(f"     no END row: the watch from {i} (sub {m.get('sub_id')}; its last candle {m['expires_idx']}); "
                          f"that structure's last event is on {last[m.get('sub_id')]}")
            for r in sorted(gone)[:40]:
                print("     off:", r[0], r[1], r[2], r[3][:230])
            for r in sorted(new)[:40]:
                print("     on :", r[0], r[1], r[2], r[3][:230])

        for n in diff:
            if n.endswith("structure_events.csv") or n == "H1_final.csv":
                continue
            a, b = (off / n).read_text(encoding="utf-8").splitlines(), (on / n).read_text(encoding="utf-8").splitlines()
            ch = [(x, y) for x, y in zip(a, b) if x != y]
            print(f"-- {n}: rows {len(a) - 1} -> {len(b) - 1}; rows that differ in place {len(ch)}")
            for x, y in ch[:6]:
                k = next(i for i, (c, d) in enumerate(zip(x, y)) if c != d)
                print("     off:", x[:60], "...", x[max(0, k - 90):k + 110])
                print("     on :", y[:60], "...", y[max(0, k - 90):k + 110])


def run_all(root: Path):
    def one(job):
        w, sw = job
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8", **{SWITCH: sw})
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, "run", str(REPO / "artifacts/replay/check" / w),
                            str(root / f"{w[:21]}_sw{sw}")], env=env, cwd=REPO, capture_output=True, text=True, encoding="utf-8")
        return (p.stdout.strip().splitlines() or [p.stderr.strip()[-600:]])[-1]
    with ThreadPoolExecutor(10) as ex:
        for line in sorted(ex.map(one, [(w, sw) for w in WINDOWS for sw in "01"])):
            print(line)
    compare(root)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "run":
        sys.exit(run(Path(sys.argv[2]), Path(sys.argv[3])))
    {"all": run_all, "compare": compare}[mode](Path(sys.argv[2]))
