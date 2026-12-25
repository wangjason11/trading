"""Hand mutants on the SCRATCH COPY only: apply one replacement, run the given test files, restore."""
import subprocess, sys, os
from pathlib import Path
copy = Path(sys.argv[1]); which = sys.argv[2]
CT = "engine_v2/replay_viewer/check_tape.py"; P = "engine_v2/zones/poi_zones.py"; F = "engine_v2/zones/fib_tracker.py"; T = "engine_v2/replay_viewer/export_tape.py"
SETS = {
 "check": (["engine_v2/tests/test_replay_viewer_check_tape.py"], [
  ("zone side not compared", CT, '            st[key + ("side",)] = z["side"]\n', ''),
  ("zone collapsed not compared", CT, '            st[key + ("collapsed",)] = z["collapsed"]\n', ''),
  ("zone base/IC candle not compared", CT, '            st[key + ("base / IC candle",)] = z["left_time"]\n', ''),
  ("zone known-from not compared", CT, '            st[key + ("known from step",)] = z["known_k"]\n            st[key + ("base', '            st[key + ("base'),
  ("zone end reason not compared", CT, '[z["end_k"], z["end_reason"]] if ended else None', '[z["end_k"]] if ended else None'),
  ("zone current bounds not compared", CT, '            st[key + ("top, bottom now",)] = [steps[-1][2], steps[-1][3]]\n', ''),
  ("event price not compared", CT, '            st[key + ("price",)] = e["price"]\n', ''),
  ("event hover not compared", CT, '            st[key + ("hover",)] = e["hover"]\n', ''),
  ("line bos+conf not compared", CT, '            for part in ("bos", "conf"):', '            for part in ():'),
  ("line candidates not compared", CT, '            for part in ("cts", "cand"):', '            for part in ("cts",):'),
  ("line end not compared", CT, 'st[("line", owner, "structure", "ended at step")] = line["end_k"] if line["end_k"] is not None and line["end_k"] <= k else None', 'pass'),
  ("record sub not compared", CT, '        st[key + ("its sub",)] = stable(r["sub"])\n', ''),
  ("record end reason not compared", CT, '[r["end_k"], r["end_reason"]] if r["end_k"] is not None', '[r["end_k"]] if r["end_k"] is not None'),
  ("all zone hovers but lenses skipped", CT, '            for h, v in z["hover"].items():\n', '            for h, v in z["hover"].items():\n                if h != "lenses":\n                    continue\n'),
  ("a zone ended later than k shown as ended (as-of filter off)", CT, 'ended = z["end_k"] is not None and z["end_k"] <= k', 'ended = z["end_k"] is not None'),
  ("only-in-the-cut zones dropped", CT, '    for key in sorted(new):\n        lines.append(("only in the cut", key + ("",), describe(b, key, clock)))\n', ''),
  ("report: a FAILED cut counts as clean", CT, '            summary.append((n, "FAILED " + why[:160]))', '            summary.append((n, "0 differences (failed)"))'),
  ("report: every differing cut allowed", CT, '    bad = differ - allowed', '    bad = set()'),
  ("cut run sees the whole M15 frame", CT, '        m15 = m15[pd.to_datetime(m15["time"], utc=True) < hour_end].copy().reset_index(drop=True)', '        m15 = m15.copy().reset_index(drop=True)'),
  ("multi-zone groups: only the first of a group compared", CT, '        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))):', '        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))[:1]):'),
 ]),
 "s3": (["engine_v2/tests/test_plan_y_s3_poi_picks.py"], [
  ("every logged moment is a change of every cycle", P, "            if was is None or len(was) != len(now) or any(a is not b for a, b in zip(was, now)):", "            if True:"),
  ("a change of record identity alone is no change", P, "            if was is None or len(was) != len(now) or any(a is not b for a, b in zip(was, now)):", "            if was is None or len(was) != len(now):"),
  ("ask: the first gated record's answer, pick or not", P, "            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)\n        return (t, None, None, None)", "            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)\n            break\n        return (t, None, None, None)"),
  ("ask past the frame's last candle", P, "                if t > last_idx or (end is not None", "                if (end is not None"),
  ("the cycle's end not read (asks run on)", P, "        end = life[1] if life is not None else None\n        asks = []", "        end = None\n        asks = []"),
  ("earlier record keeps its FIRST ask's selection", P, "                open_rec[\"gaps\"][-1][1] = at\n            open_rec[\"fs\"], open_rec[\"sel\"] = fs, sel", "                open_rec[\"gaps\"][-1][1] = at"),
  ("no-pick stretch opened from the ask, not the lifecycle start", P, "                open_rec[\"gaps\"].append([at, None])", "                open_rec[\"gaps\"].append([int(t), None])"),
  ("the history uses the lifecycle cap of the frame end (cap ignored)", P, "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, lifecycle_cap, cap_reason)", "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, None, cap_reason)"),
  ("the history ignores the lifecycle floor", P, "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, lifecycle_floor, lifecycle_cap, cap_reason)", "    cycle_life = compute_cycle_lifecycle(structure_events, reversal_idx_by_sid, None, lifecycle_cap, cap_reason)"),
  ("mask: the walk's state read one candle late", P, "            if int(ev[\"idx\"]) > k:\n                break\n            state", "            if int(ev[\"idx\"]) >= k:\n                break\n            state"),
  ("mask: picked from the candle AFTER picked_idx", P, "        return k >= int(picked_idx) and not any(", "        return k > int(picked_idx) and not any("),
  ("mask shortcut: any history starting before picked_idx returned whole", P, "(not not_picked and (not history or int(history[0][\"idx\"]) >= int(picked_idx)))", "(not not_picked)"),
  ("log: an event that changes a record in place of another with equal len is missed", F, "            if len(last) == len(snap) and all(last.get(k) is v for k, v in snap.items()):", "            if len(last) == len(snap):"),
  ("is_pick_on_a_candle: a stretch starting after the pick still hides it", P, "        if a > at:\n            break\n        if b is None:", "        if b is None:"),
 ]),
}
tests, muts = SETS[which]
env = {**os.environ, "PYTHONPATH": ".", "PYTHONIOENCODING": "utf-8"}
for name, rel, old, new in muts:
    p = copy / rel
    src = p.read_text(encoding="utf-8")
    if src.count(old) != 1:
        print(f"SKIP  {name}: anchor found {src.count(old)} times"); continue
    p.write_text(src.replace(old, new), encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", *tests, "-q", "-x", "-p", "no:cacheprovider"], cwd=copy, env=env, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["?"])[-1]
        print(f"{'KILLED  ' if r.returncode else 'SURVIVED'} {name}   [{last[:90]}]")
    finally:
        p.write_text(src, encoding="utf-8")
