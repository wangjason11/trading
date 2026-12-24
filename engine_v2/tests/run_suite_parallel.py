"""The full pytest suite in parallel processes: ~30 s; the parts add up to ~2 min one after another (2026-12-24). Same tests, nothing skipped.

Run (repo root): python engine_v2/tests/run_suite_parallel.py [--jobs N]
One process per test file, the slowest file in 4 parts. Compares the number of tests run with what `pytest --collect-only`
finds, so a part that silently ran nothing fails the run. Exit 1 on a failure or a count mismatch.
"""
import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SLOW = "test_ms_bounded_equals_truncated.py"
PYTEST = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def pytest(*args):
    r = subprocess.run([*PYTEST, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=min(20, max(2, (os.cpu_count() or 4) - 4)))
    jobs, t = ap.parse_args().jobs, time.time()
    ids = [x.strip() for x in pytest("--collect-only", "engine_v2/tests")[1].splitlines() if "::" in x]
    files = sorted({i.split("::")[0] for i in ids}, key=lambda f: -Path(f).stat().st_size)
    slow = [i for i in ids if i.split("::")[0].endswith(SLOW)]
    parts = [slow[n::4] for n in range(4) if slow[n::4]] + [[f] for f in files if not f.endswith(SLOW)]
    with cf.ThreadPoolExecutor(jobs) as pool:
        out = list(pool.map(lambda p: pytest(*p), parts))
    count = lambda word: sum(int(n) for _, o in out for n in re.findall(rf"(\d+) {word}", o.strip().splitlines()[-1]))
    ran = {w: count(w) for w in ("passed", "failed", "error", "skipped", "xfailed", "xpassed")}
    for _, o in out:
        print("\n".join(x for x in o.splitlines() if x.startswith(("FAILED", "ERROR"))), end="")
    ok = all(rc == 0 for rc, _ in out) and sum(ran.values()) == len(ids)
    print(f"\n{'OK' if ok else 'NOT OK'}: {len(ids)} collected, " + ", ".join(f"{v} {k}" for k, v in ran.items() if v) + f" in {time.time() - t:.0f} s ({len(parts)} parts, {jobs} at a time)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
