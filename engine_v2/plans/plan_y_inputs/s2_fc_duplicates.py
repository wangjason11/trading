"""PLAN_Y stage 2, S2 step 0 — the first_confluence triggers of the five finished runs: how many are duplicates of a known
probe (a probe-cache hit), how many are pending at the window's end, how many fail a check that sits BEFORE the cache
lookup today (S2 moves the lookup first: such a trigger with a cache entry would change the finished run).

Reads the base runs' logs the hourly check left (`python -m engine_v2.replay_viewer.check_tape --window ... --cuts hourly
--work artifacts/replay/check/<window>_s0b`). Run (repo root): python engine_v2/plans/plan_y_inputs/s2_fc_duplicates.py
"""
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
WINDOWS = ["2025-11-15_2026-01-20", "2025-06-01_2025-07-20", "2025-08-01_2025-09-20", "2025-10-01_2025-11-15", "2026-02-01_2026-03-20"]
tot = dict(detected=0, pending=0, hit=0, miss=0, failed=0, collapsed=0)
for w in WINDOWS:
    log = (Path("artifacts/replay/check") / f"{w}_s0b" / "cut_base" / "run.log").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[first_confluence_trigger\] detected=(\d+) pending=(\d+)", log)
    hits = re.findall(r"\[probe_cache\] (?:APPROX )?hit first_confluence (sid=\d+ cycle=\d+) key=\((-?\d+),(\d+)\).*?finalize=(\d+)", log)
    miss = re.findall(r"\[probe_cache\] miss first_confluence (sid=\d+ cycle=\d+)", log)
    failed = re.findall(r"\[entity_compute\] (?:WARNING|PENDING)[^\n]*first_confluence[^\n]*", log)
    collapsed = re.findall(r"UNRESOLVED \(skipping\) reason=collapsed_parent_cycle[^\n]*type=first_confluence", log)
    print(f"{w}: detected {m[1]}, pending at the window's end {m[2]}, a duplicate of a known probe {len(hits)}, "
          f"its own probe {len(miss)}, in a collapsed parent cycle {len(collapsed)}, failed before / in the probe {len(failed)}")
    for who, d, key, fin in hits:
        print(f"    duplicate: {who}, direction {d}, the known probe from M15 {key}, final at M15 {fin}")
    for k, v in zip(tot, (int(m[1]), int(m[2]), len(hits), len(miss), len(failed), len(collapsed))):
        tot[k] += v
print(f"\nfive windows: {tot}")
print("S2's prediction for the FINISHED runs: no change (no pending trigger, no trigger failing a check before the lookup).")
