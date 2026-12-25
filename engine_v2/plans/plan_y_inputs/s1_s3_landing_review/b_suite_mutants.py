"""SCRATCH COPY only: baseline per-file results, then the same per hand mutant; prints the files whose result changes."""
import concurrent.futures as cf, os, subprocess, sys
from pathlib import Path
copy = Path(sys.argv[1])
P = "engine_v2/zones/poi_zones.py"
MUTS = [
 ("every logged moment is a change of every cycle", P, "            if was is None or len(was) != len(now) or any(a is not b for a, b in zip(was, now)):", "            if True:"),
 ("ask: the first gated record's answer, pick or not", P, "            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)\n        return (t, None, None, None)", "            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)\n            break\n        return (t, None, None, None)"),
 ("history: lifecycle cap ignored", P, "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, lifecycle_cap, cap_reason)", "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, None, cap_reason)"),
 ("history: lifecycle floor ignored", P, "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, lifecycle_cap, cap_reason)", "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, None, lifecycle_cap, cap_reason)"),
 ("derive_poi_zones hands no floor/cap to the history", P, "        ic_records = select_ic_records(df, structure_events, fib_tracker, config, lifecycle_floor=lifecycle_floor,\n                                       lifecycle_cap=lifecycle_cap, cap_reason=cap_reason)", "        ic_records = select_ic_records(df, structure_events, fib_tracker, config, lifecycle_cap=lifecycle_cap)"),
]
env = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
files = sorted(p.name for p in (copy / "engine_v2/tests").glob("test_*.py") if p.name not in ("test_ms_bounded_equals_truncated.py", "test_oanda_history_smoke.py"))
def run(f):
    r = subprocess.run([sys.executable, "-m", "pytest", f"engine_v2/tests/{f}", "-q", "-p", "no:cacheprovider"], cwd=copy, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return f, (r.stdout.strip().splitlines() or ["?"])[-1].split(" in ")[0]
def suite():
    with cf.ThreadPoolExecutor(14) as ex:
        return dict(ex.map(run, files))
base = suite()
print("baseline:", len(files), "files;", sum("failed" in v or "error" in v for v in base.values()), "with failures/errors in the copy", flush=True)
for name, rel, old, new in MUTS:
    p = copy / rel; src = p.read_text(encoding="utf-8")
    if src.count(old) != 1:
        print("SKIP", name, src.count(old)); continue
    p.write_text(src.replace(old, new), encoding="utf-8")
    try:
        got = suite()
    finally:
        p.write_text(src, encoding="utf-8")
    moved = {f: (base[f], got[f]) for f in files if base[f] != got[f]}
    print(("KILLED   " if moved else "SURVIVED ") + name, flush=True)
    for f, (a, b) in moved.items():
        print(f"      {f}: {a}  ->  {b}", flush=True)
