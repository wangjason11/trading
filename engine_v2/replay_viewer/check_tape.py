"""The no-look-ahead check (PLAN_Y stage 2, sec. 10.8.2): does the tape show, at each moment, exactly what the engine
had at that moment?

A CUT at H1 candle T = the world at the close of that hour: H1 candles 0..T, the M15 candles up to that hour's last one
(clock step k), the same history before the frame. The engine runs on the cut data in memory, its output goes through
the replay's own tape builder, and the result is compared with the BASE run's tape (the uncut window) as of step k:
every zone (bounds, active stretches, end, hover), event mark and market-structure line the page can show at k.
  "only on the tape"   the replay shows it at k, the cut run does not have it      -> a look-ahead candidate
  "only in the cut"    the cut run has it, the replay shows it later or never
  "differs"            both have it, a value differs
Subs are matched by (direction, first candle), never by `sub_id` (the numbering is the finished run's).

The first structure is HANDED OVER (the user, 2026-12-25, PLAN_Y sec. 10.7): a cut run starts from the base run's pick
(start candle and direction) instead of choosing again; a cut that ends before the pick's start candle has no
structure. Patched in this process only; no engine file changes.

    python -m engine_v2.replay_viewer.check_tape [--window START END] [--cuts hourly|sample|N,N,...] [--jobs 16]
                                                 [--work DIR] [--allow FILE] [--out REPORT.txt]
  --window   the run's window (YYYY-MM-DD YYYY-MM-DD); default = config.py's
  --cuts     hourly = every H1 candle from 60 on; sample = every 24th + the hours around every stamp on the base tape
             (default); or a list of H1 candle numbers
  --allow    a file of H1 cuts that may differ (one number per line, `#` comments): the approved exceptions
  --work     where the runs are cached (default artifacts/replay/check/<window>_<commit>)
Exit code 0 only when no cut differs outside the allowed ones. From `plan_y_inputs/cut_rerun.py` (sec. 10.1's record).
"""
import argparse
import concurrent.futures as cf
import dataclasses
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

KL_HEADER = "start_time,end_time,side,top,bottom,source_kind,source_time,source_price,strength,meta\n"
EV_HEADER = "idx,category,type,price,meta\n"
FIRST_CUT = 60                     # the first H1 candle a cut is made at
SAMPLE_EVERY = 24


def code_digest(root: Path = Path(__file__).resolve().parents[1]) -> str:
    """The engine code a run is made on: a digest of every `engine_v2/**/*.py` outside `tests/` and `plans/`. Written
    on every run's tape, so a work folder never mixes runs of two code states (a re-run after an edit used to reuse
    the tapes already there; the landing review, 2026-12-25) - the commit alone does not say it: a working tree can
    be ahead of it."""
    h = hashlib.sha1()
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(("tests/", "plans/")) or "__pycache__" in rel:
            continue
        h.update(rel.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def fetch(work: Path, window) -> None:
    """The run's data, fetched once the way `run_replay.main` fetches it."""
    import engine_v2.run_replay as rr
    from engine_v2.multitf.data_bridge import fetch_lower_tf_data
    cfg = rr.CONFIG
    if window is not None:
        day = lambda s: datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        cfg = rr.CONFIG = dataclasses.replace(rr.CONFIG, start=day(window[0]), end=day(window[1]))
    h1, _, _ = rr.fetch_history_with_auto_extend(pair=cfg.pair, timeframe=cfg.timeframe, start=rr._floor_to_day_start(cfg.start),
                                                 end=cfg.end, lookback_days=183, min_history=50, extend_days=4, max_extend_iters=8)
    seeds = rr.fetch_floor_seeds(cfg.pair, cfg.timeframe, h1["time"].iloc[0], cfg.lower_timeframes)
    m15 = fetch_lower_tf_data(cfg.pair, "M15", pd.to_datetime(h1["time"].iloc[0], utc=True), pd.to_datetime(h1["time"].iloc[-1], utc=True))
    pickle.dump(dict(h1=h1, seeds=seeds, m15=m15, pair=cfg.pair, lower=cfg.lower_timeframes), open(work / "data.pkl", "wb"))


def hand_over_pick(work: Path, name: str, h1: pd.DataFrame):
    """The base run records its first-structure pick; a cut run is given it. -> False when the cut ends before the
    pick's start candle (no structure can exist: the run is skipped)."""
    import engine_v2.structure.structure_engine as se
    from engine_v2.structure.identify_start import StartDecision
    orig, first, n = se.identify_start_scenario_1, pd.to_datetime(h1["time"].iloc[0], utc=True), len(h1)
    is_main = lambda df: len(df) == n and pd.to_datetime(df["time"].iloc[0], utc=True) == first
    if name == "base":
        def pick(df, **kw):
            d = orig(df, **kw)
            if is_main(df):
                json.dump(dict(start_idx=int(d.start_idx), struct_direction=int(d.struct_direction), reason=str(d.reason),
                               time=str(pd.to_datetime(df.loc[int(d.start_idx), "time"], utc=True))), open(work / "pick.json", "w"))
            return d
    else:
        handed = json.load(open(work / "pick.json"))
        if int(name) < int(handed["start_idx"]):
            return False

        def pick(df, **kw):
            if not is_main(df):
                return orig(df, **kw)
            return StartDecision(start_idx=int(handed["start_idx"]), struct_direction=int(handed["struct_direction"]),
                                 reason="handed over by the base run", meta={"handed_over": True})
    se.identify_start_scenario_1 = pick
    return True


def one(work: Path, name: str) -> None:
    """One run: the pipeline on the data cut at H1 `name` (`base` = no cut) -> the tape's CSVs -> the tape."""
    import contextlib
    import io
    import engine_v2.multitf.data_bridge as db
    import engine_v2.pipeline.orchestrator as orch
    from engine_v2.debug.export_events import export_structure_events
    from engine_v2.debug.export_sub_tables import export_sub_tables
    from engine_v2.debug.export_zones import export_kl_zones, export_poi_zones
    from engine_v2.replay_viewer.export_tape import PRE, RAW, build_tape
    d = pickle.load(open(work / "data.pkl", "rb"))
    h1, m15 = d["h1"], d["m15"]
    if name != "base":
        h1 = h1.iloc[:int(name) + 1].copy().reset_index(drop=True)
        hour_end = pd.to_datetime(h1["time"].iloc[-1], utc=True) + pd.Timedelta(hours=1)
        m15 = m15[pd.to_datetime(m15["time"], utc=True) < hour_end].copy().reset_index(drop=True)
    h1.attrs["pair"] = d["pair"]

    def cached_m15(pair, lower_tf, start, end, chunk_days=14):
        assert lower_tf == "M15" and pd.Timestamp(start) == pd.to_datetime(h1["time"].iloc[0], utc=True), (lower_tf, start)
        out = m15.copy()
        out.attrs["pair"] = pair
        return out
    db.fetch_lower_tf_data = cached_m15        # the orchestrator imports it at call time
    out = work / f"cut_{name}"
    out.mkdir(exist_ok=True)
    result = dict(name=name, n_h1=len(h1), n_m15=len(m15), error=None, code=code_digest())
    try:
        if not hand_over_pick(work, name, h1):
            result.update(elements=[], ms=[], records=[], subs={}, skipped=[], before_pick=True)
        else:
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
            (out / "run.log").write_text(log.getvalue(), encoding="utf-8")
            # the tape builder's own file names (they name the reference window; here they are only file names)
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
            for p in out.glob("*.csv"):                     # an empty list is written without its header
                if p.stat().st_size < 5:
                    p.write_text(KL_HEADER if p.name.endswith("kl_zones.csv") else EV_HEADER)
            tape = build_tape(out, out / "m15.csv", None)
            result.update(elements=tape["elements"], ms=tape["ms"], records=tape["records"], subs=sub_names(out),
                          skipped=tape["meta"]["skipped"])
            if name == "base":
                result.update(hour_of=tape["hour_of"], h1_t=[r[0] for r in tape["h1"]], m15_t=[r[0] for r in tape["m15"]])
    except Exception:                                    # a run / tape that cannot be built at this cut is a finding
        result["error"] = traceback.format_exc()
    json.dump(result, open(out / "tape.json", "w"))
    for p in out.glob("*.csv"):                          # the tape is what is compared; the CSVs are rebuilt by a re-run
        p.unlink()


def sub_names(folder: Path) -> dict:
    from engine_v2.replay_viewer.export_tape import PRE
    names = {}
    for lens in ("confluence", "counter"):
        for r in pd.read_csv(folder / f"{PRE}_M15_{lens}_subs.csv").itertuples():
            names[str(int(r.sub_id))] = f"[{int(r.direction):+d} from M15 {int(r.starting_idx)}]"
    return names


def state_at(tape: dict, k: int) -> dict:
    """Everything the page can show at clock step k, flat: {(what, owner, part, field): value}. Nothing stamped after k.

    Deliberately NOT compared: a run's own numbering (the tape's `id`, a sub's number, a record's `seq`), what is
    built from compared values (`sid_key`, `label`, a line's `role`, a record's `zero_length` = its start and end)
    and what only places an element on the page (`layer`)."""
    def stable(owner):
        return re.sub(r"M15 sub (\d+)", lambda m: "M15 sub" + tape["subs"][m.group(1)], owner)
    st = {}
    groups = defaultdict(list)
    for z in tape["elements"]:
        if z["type"] == "zone" and z["known_k"] <= k:
            groups[(stable(z["owner"]), z["kind"])].append(z)
    for (owner, kind), g in groups.items():
        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))):
            key = ("zone", owner, kind if len(g) == 1 else f"{kind} #{n}")
            steps = [s for s in z["steps"] if s[0] <= k]
            ended = z["end_k"] is not None and z["end_k"] <= k
            stretches = [[a, b if b is not None and b <= k else None] for a, b in z["active"] if a <= k]
            st[key + ("exists",)] = True
            st[key + ("known from step",)] = z["known_k"]
            st[key + ("base / IC candle",)] = z["left_time"]
            st[key + ("side",)] = z["side"]
            st[key + ("picked at",)] = z.get("picked_time")          # a POI: the candle it became its cycle's pick
            st[key + ("top, bottom now",)] = [steps[-1][2], steps[-1][3]]
            st[key + ("bound steps so far",)] = [[s[0], s[2], s[3], s[4]] for s in steps]
            st[key + ("active stretches so far",)] = stretches
            st[key + ("ended",)] = [z["end_k"], z["end_reason"]] if ended else None
            st[key + ("collapsed",)] = z["collapsed"]
            for h, v in z["hover"].items():
                st[key + (f"hover {h}",)] = v
    for e in tape["elements"]:
        if e["type"] == "event" and e["known_k"] <= k:
            key = ("event", stable(e["owner"]), f"c{e['cycle']} {e['ev']} at step {e['moment_k']}")
            st[key + ("exists",)] = True
            st[key + ("known from step",)] = e["known_k"]
            st[key + ("price",)] = e["price"]
            st[key + ("hover",)] = e["hover"]
            if e.get("end_k") is not None and e["end_k"] <= k:      # a watch (reversal S8, trend-side S9): decided, and how
                st[key + ("decided",)] = [e["end_k"], e["outcome"], e.get("outcome_pattern")]
    for line in tape["ms"]:
        if line["known_k"] > k:
            continue
        owner = stable(line["owner"])
        st[("line", owner, "structure", "exists")] = True
        st[("line", owner, "structure", "known from step")] = line["known_k"]
        st[("line", owner, "structure", "direction")] = line.get("sd")
        st[("line", owner, "structure", "ended at step")] = line["end_k"] if line["end_k"] is not None and line["end_k"] <= k else None
        for c in line["cycles"]:
            for part in ("bos", "conf"):
                p = c[part]
                st[("line", owner, f"c{c['c']}", part)] = p if p and p[0] <= k else None
            for part in ("cts", "cand"):
                st[("line", owner, f"c{c['c']}", part)] = [p for p in c[part] if p[0] <= k]
    for r in tape.get("records", []):                   # the sub trigger records: known from their lifecycle start
        if r["known_k"] > k:
            continue
        key = ("record", f"{r['lens']} lens, parent {r['parent']} c{r['parent_cycle']}", f"{r['trigger_type']} {r['dir']:+d} at step {r['trigger_k']}")
        st[key + ("exists",)] = True
        st[key + ("known from step",)] = r["known_k"]
        st[key + ("its sub",)] = stable(r["sub"])
        st[key + ("created at step",)] = r.get("created_k")
        st[key + ("ended",)] = [r["end_k"], r["end_reason"]] if r["end_k"] is not None and r["end_k"] <= k else None
    return {key: v for key, v in st.items() if v not in (None, [])}


def compare(played: dict, cut: dict, k: int, clock) -> list:
    """-> [(kind, key, text)]: every difference between the base tape and the cut run's tape as of step k."""
    a, b = state_at(played, k), state_at(cut, k)
    lines = []
    for side, st, other in (("only on the tape", a, b), ("only in the cut", b, a)):      # a whole structure: one line
        for owner in sorted({key[1] for key in st if key == ("line", key[1], "structure", "exists") and key not in other}):
            mine = lambda key: key[1] == owner or key[1].startswith(owner + " c")
            n = defaultdict(int)
            for key in st:
                if mine(key) and key[3] == "exists":
                    n[key[0]] += 1
            lines.append((side, ("structure", owner, "all of it", ""),
                          f"known from step {st[('line', owner, 'structure', 'known from step')]}; {n['zone']} zones, {n['event']} event marks, its line"))
            for key in [key for key in list(a) + list(b) if mine(key)]:
                a.pop(key, None), b.pop(key, None)
    gone = {key[:3] for key in a if key[3] == "exists" and key not in b}
    new = {key[:3] for key in b if key[3] == "exists" and key not in a}
    for key in sorted(gone):
        lines.append(("only on the tape", key + ("",), describe(a, key, clock)))
    for key in sorted(new):
        lines.append(("only in the cut", key + ("",), describe(b, key, clock)))
    for key in sorted(set(a) | set(b)):
        if key[:3] in gone or key[:3] in new or a.get(key) == b.get(key):
            continue
        va, vb = a.get(key), b.get(key)
        if isinstance(va, list) and isinstance(vb, list) and va and vb and all(isinstance(x, list) for x in va + vb):
            text = (f"{sum(x in vb for x in va)} entries the same; tape only {json.dumps([x for x in va if x not in vb])}"
                    f"  |  cut only {json.dumps([x for x in vb if x not in va])}")
        else:
            text = f"tape {show(va, clock)}  |  cut {show(vb, clock)}"
        lines.append(("differs", key, text))
    return lines


def show(v, clock):
    return json.dumps(v) if not isinstance(v, int) or isinstance(v, bool) or v < 100000 else clock(v)


def describe(st, key, clock):
    parts = []
    for name in ("known from step", "base / IC candle", "top, bottom now", "price", "its sub", "ended"):
        v = st.get(key + (name,))
        if v is not None:
            parts.append(f"{name} {clock(v) if name == 'base / IC candle' else json.dumps(v)}")
    return "; ".join(parts)


def sample_cuts(base: dict) -> list:
    """Every 24th hour + the hour of, before and after every stamp on the base tape (a zone known / changed / ended,
    an event mark, the candle that decided a reversal watch, a line's corner, a trigger record's trigger / start /
    end)."""
    hour_of, n = base["hour_of"], len(base["h1_t"])
    ks = set()
    for e in base["elements"]:
        ks.add(e["known_k"])
        if e["type"] == "zone":
            ks.update(s[0] for s in e["steps"])
            ks.update(x for stretch in e["active"] for x in stretch if x is not None)
            if e["end_k"] is not None:
                ks.add(e["end_k"])
        elif e.get("end_k") is not None:          # a watch (reversal or trend-side): the step that decided it
            ks.add(e["end_k"])
    for line in base["ms"]:
        ks.update(x for x in (line["known_k"], line["end_k"]) if x is not None)
        for c in line["cycles"]:
            ks.update(p[0] for p in [c["bos"], c["conf"]] + c["cts"] + c["cand"] if p)
    for r in base.get("records", []):
        ks.update(x for x in (r["trigger_k"], r["known_k"], r["end_k"]) if x is not None)
    hours = set(range(FIRST_CUT, n, SAMPLE_EVERY))
    for k in ks:
        if 0 <= k < len(hour_of):
            hours.update((hour_of[k] - 1, hour_of[k], hour_of[k] + 1))
    return sorted(h for h in hours if FIRST_CUT <= h < n)


def spans(cuts, order) -> str:
    """Consecutive cuts (in the order run) as "a–b"."""
    out, start, prev = [], None, None
    for c in order:
        if c in cuts:
            start = c if start is None else start
            prev = c
        elif start is not None:
            out.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = None
    if start is not None:
        out.append(f"{start}" if start == prev else f"{start}–{prev}")
    return ", ".join(out)


def run_cuts(work: Path, names: list, jobs: int) -> None:
    code = code_digest()

    def done(n):
        path = work / f"cut_{n}" / "tape.json"
        return path.exists() and json.load(open(path)).get("code") == code      # a tape of another code state: again
    todo = [n for n in names if not done(n)]
    env = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"}
    cmd = lambda n: [sys.executable, "-m", "engine_v2.replay_viewer.check_tape", "--work", str(work), "--one", str(n)]
    with cf.ThreadPoolExecutor(jobs) as ex:
        for n, r in zip(todo, ex.map(lambda n: subprocess.run(cmd(n), capture_output=True, text=True, env=env), todo)):
            if r.returncode:
                print(f"RUN {n} FAILED\n{r.stderr[-2000:]}")


def report(work: Path, names: list, allowed: set, out) -> int:
    """Prints the report; -> the number of cuts that differ and are not allowed."""
    p = lambda *a: print(*a, file=out)
    base = json.load(open(work / "cut_base" / "tape.json"))
    if base["error"]:
        p("=== the base run FAILED\n" + base["error"])
        return 1
    pick = json.load(open(work / "pick.json"))
    hour_of = base["hour_of"]
    clock = lambda v: pd.Timestamp(v, unit="s").strftime("%Y-%m-%d %H:%M")
    m15_times = [pd.Timestamp(t, unit="s").strftime("%m-%d %H:%M") for t in base["m15_t"]]
    p(f"the base run: {len(base['m15_t'])} M15 / {len(base['h1_t'])} H1 candles ({clock(base['h1_t'][0])} .. {clock(base['h1_t'][-1])}), "
      f"{len(base['elements'])} elements, {len(base['ms'])} lines, {len(base['records'])} trigger records; "
      f"engine code {base.get('code')}")
    p(f"the first structure, handed to every cut run: {'BUY' if pick['struct_direction'] == 1 else 'SELL'} from H1 {pick['start_idx']} "
      f"({pick['time'][:16]}); {sum(1 for n in names if n < pick['start_idx'])} cuts end before it\n")
    detail = len(names) <= 40             # many cuts: only the grouped report
    summary, seen, n_lines = [], defaultdict(list), defaultdict(int)
    for n in names:
        cut = json.load(open(work / f"cut_{n}" / "tape.json"))
        k = max(i for i, h in enumerate(hour_of) if h <= n)
        assert cut["n_m15"] == k + 1, (n, cut["n_m15"], k)
        assert cut.get("code") == base.get("code"), (
            f"cut {n} was run on engine code {cut.get('code')}, the base run on {base.get('code')}: run the check again")
        head = f"=== cut at H1 {n} = {clock(base['h1_t'][n])} (clock step {k}, M15 {m15_times[k]})"
        if cut["error"] and re.search(r"min\(\) .*empty", cut["error"]) and not state_at(base, k):
            cut = dict(elements=[], ms=[], records=[], subs={}, error=None)          # nothing on either tape yet
        if cut["error"]:
            why = cut["error"].strip().splitlines()[-1]
            if detail:
                p(head + "  THE RUN / ITS TAPE FAILED:\n  " + why + "\n")
            summary.append((n, "FAILED " + why[:160]))
            seen[("FAILED", ("run", why[:160], "", ""))].append((n, ""))
            continue
        lines = compare(base, cut, k, clock)
        counts = defaultdict(int)
        for kind, key, text in lines:
            counts[(kind, key[0], key[3] if kind == "differs" else "")] += 1
            n_lines[kind] += 1
            seen[(kind, key if kind == "differs" else key[:3] + ("",))].append((n, text))
        if detail:
            p(head + f": {len(lines)} differences" + ("" if lines else " — the tape at this step = the cut run"))
            for kind, key, text in lines:
                p(f"  {kind:<17} {key[0]} | {key[1]} | {key[2]}" + (f" | {key[3]}" if kind == "differs" else "") + f": {text}")
            p()
        summary.append((n, f"{len(lines)} differences  " + "; ".join(f"{c} x {kind} {what} {field}".strip() for (kind, what, field), c in sorted(counts.items()))))
    order = [c for c, _ in summary]
    differ = {c for c, t in summary if not t.startswith("0 ")}
    bad = differ - allowed
    p(f"=== every difference, with the cuts (H1 candles) it shows at — {len(summary)} cuts, {len(differ)} with a difference"
      + (f", {len(differ & allowed)} of them allowed" if allowed else ""))
    for (kind, key), hits in sorted(seen.items(), key=lambda kv: (kv[1][0][0], kv[0])):
        p(f"  {kind:<17} {key[0]} | {key[1]} | {key[2]}" + (f" | {key[3]}" if key[3] else ""))
        p(f"      at cuts {spans({c for c, _ in hits}, order)} ({len(hits)} cuts)")
        p(f"      first: {hits[0][1][:600]}")
        if hits[-1][1] != hits[0][1]:
            p(f"      last:  {hits[-1][1][:600]}")
    p("\n=== per cut")
    texts = defaultdict(set)
    for c, t in summary:
        texts[t].add(c)
    for t, cuts in sorted(texts.items(), key=lambda kv: min(kv[1])):
        p(f"  H1 {spans(cuts, order)}: {t}")
    # the cuts counted once each cannot show a NEW difference inside a cut that already differs: the lines can
    p(f"\n=== difference lines over all cuts: {sum(n_lines.values())} ("
      + ", ".join(f"{n_lines[kind]} {kind}" for kind in ("only on the tape", "only in the cut", "differs")) + ")")
    p(f"=== RESULT: {'PASS' if not bad else 'FAIL'} — {len(summary)} cuts, {len(differ)} differ"
      + (f" ({len(differ & allowed)} allowed)" if allowed else "") + (f"; not allowed: H1 {spans(bad, order)}" if bad else ""))
    return len(bad)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--window", nargs=2, metavar=("START", "END"))
    ap.add_argument("--cuts", default="sample")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--work")
    ap.add_argument("--allow")
    ap.add_argument("--out")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.one is not None:
        one(Path(a.work), a.one)
        return 0
    if a.work is None:
        from engine_v2.config import CONFIG
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "nogit"
        win = a.window or (f"{CONFIG.start:%Y-%m-%d}", f"{CONFIG.end:%Y-%m-%d}")
        a.work = f"artifacts/replay/check/{win[0]}_{win[1]}_{commit}"
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "data.pkl").exists():
        fetch(work, a.window)
    run_cuts(work, ["base"], 1)
    base = json.load(open(work / "cut_base" / "tape.json"))
    if base["error"]:
        print("=== the base run FAILED\n" + base["error"])
        return 1
    n = len(base["h1_t"])
    names = (list(range(FIRST_CUT, n)) if a.cuts == "hourly" else sample_cuts(base) if a.cuts == "sample"
             else sorted({int(x) for x in a.cuts.split(",")}))
    run_cuts(work, names, a.jobs)
    allowed = set()
    if a.allow:
        allowed = {int(line.split("#")[0]) for line in Path(a.allow).read_text(encoding="utf-8").splitlines() if line.split("#")[0].strip()}
    out = open(a.out, "w", encoding="utf-8") if a.out else sys.stdout
    if out is sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8")
    bad = report(work, names, allowed, out)
    if a.out:
        out.close()
        print(Path(a.out).read_text(encoding="utf-8").rstrip().splitlines()[-1])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
