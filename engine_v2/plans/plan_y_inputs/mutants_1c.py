"""PLAN_Y stage 1c — each rule of the tape and of the drawing broken on purpose: some check must notice.

Tape mutants: a scratch copy of `engine_v2/` + the reference save's CSVs, the two viewer test files run in it.
Page mutants: `e2e_ms_lines_check.mjs` with one page function rewritten in the browser (its MUTANT hook).
The working tree is never modified. Run (repo root): python engine_v2/plans/plan_y_inputs/mutants_1c.py > ….txt
"""
import concurrent.futures as cf
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path.cwd()
SAVE = "artifacts/commits/week9-entries-decisions/20261028_195331_ebbf223"
X = "engine_v2/replay_viewer/export_tape.py"
TAPE = [
    ("poi_known_from_last_activation", X, 'first_active = min((', 'first_active = max(('),
    ("collapsed_not_flagged", X, 'collapsed = not m["activation_history"]', 'collapsed = False'),
    ("poi_of_a_collapsed_cycle_kept", X, 'if z["kind"] == "POI" and z["owner"] in gone:', 'if False:'),
    ("collapsed_by_the_cts_zone", X, 'if z["kind"] == "BOS" and z["collapsed"]}', 'if z["collapsed"]}'),
    ("candidate_tie_takes_the_last", X, 'prices[i] < best if sd == 1 else prices[i] > best', 'prices[i] <= best if sd == 1 else prices[i] >= best'),
    ("candidate_from_the_cts_anchor", X, 'for i in range(moment, nxt', 'for i in range(moment - 1, nxt'),
    ("candidate_after_the_confirmation", X, 'for i in range(moment, nxt', 'for i in range(moment + 1, nxt'),
    ("candidate_runs_past_the_next_bos", X, 'nxt["bos_moment"] if nxt else len(frame)', 'len(frame)'),
    ("candidate_runs_past_the_end", X, 'if end_k is not None and to_k(i) > end_k:', 'if False:'),
    ("h1_tie_takes_the_first", X, 'j = map_candle_to_lower_tf(clock.h1["time"].iloc[i], 1 if high else -1, clock.m15.iloc[max(last - 3, 0):last + 1])',
     'w = clock.m15.iloc[max(last - 3, 0):last + 1]; j = w["h"].idxmax() if high else w["l"].idxmin()'),
    ("h1_anchor_side_swapped", X, '1 if high else -1, clock.m15', '-1 if high else 1, clock.m15'),
    ("known_at_the_anchor", X, 'point(to_k(moment), ef.cts_anchor_idx(e), sd == 1, e.price, how), moment', 'point(to_k(ef.cts_anchor_idx(e)), ef.cts_anchor_idx(e), sd == 1, e.price, how), moment'),
    ("h1_end_dropped", X, 'clock.h1_to_k(rev[0]) if rev else None))', 'None))'),
    ("poi_border_its_own_colour", X, 'line = kl.get("confirm_line_rgb", kl["rgb"])', 'line = s.get("confirm_line_rgb", s["rgb"])'),
    ("ended_as_strong_as_live", X, "VIEW_STYLE['fill_ended'][kind]", "VIEW_STYLE['fill'][kind]"),
    ("a_box_on_by_default", "engine_v2/replay_viewer/viewer_template.html", 'id="tMarks">', 'id="tMarks" checked>'),
    ("sub_cts_zones_on_by_default", "engine_v2/replay_viewer/viewer_template.html", 'id="tCtsS">', 'id="tCtsS" checked>'),
    ("a_speed_missing", "engine_v2/replay_viewer/scenario.py", "32, 64, 128)", "32, 64)"),
    ("a_sub_without_events_breaks_the_lines", X, 'if not own:', 'if False:'),
    ("a_skipped_line_listed_once_per_lens", X, 'if note not in skipped:', 'if True:'),
]
# Left out because they cannot change anything (run 1 kept both alive; checked):
#   msPath without the freeze at an ended structure's end - the tape holds no point after any structure's end
#   fillBars taking a stretch's end beyond the clock - idxOf floors to the last bar on screen, the clock's own
CONTROLS = {"ended_box_shows_collapsed", "a_zone_box_ignores_the_role", "cts_box_ignored", "ended_cts_by_its_ended_box_alone",
            "ended_box_ignored", "ended_parent_hidden", "ended_sub_shown", "skip_ignores_the_view"}   # the others: the drawing part
PAGE = [   # (id, the page function, text in it, its replacement)
    ("segment_from_a_bos_light", "segFull", 'a.kind === "BOS" || ', ''),
    ("unlocked_corner_full", "segFull", 'a.lock && b.lock', 'a.lock'),
    ("cts_locked_too_early", "msPath", 'c.conf !== null && c.conf[0] <= K', 'c.conf !== null'),
    ("closing_line_on_the_corners_bar", "msPath", '!ended && v[v.length - 1].t !== nowT', '!ended'),
    ("closing_line_after_the_end", "msPath", '!ended && v[v.length - 1].t !== nowT', 'v[v.length - 1].t !== nowT'),
    ("pullback_kept_after_the_next_bos", "msPath", 'lock && !(n && n.bos[0] <= K)', 'lock'),
    ("hover_shows_the_lock_early", "dotHtml", 'q.lock ? `locked', 'true ? `locked'),
    ("fill_before_known", "fillBars", 'idxOf(M[a][0])', 'idxOf(z.left_time)'),
    ("fill_through_an_inactive_candle", "fillBars", ': b - 1', ': b'),
    ("fill_paints_a_bar_twice", "fillBars", 'p && from <= p[1]', 'false'),
    ("active_from_the_future", "activeFrom", '.filter(s => s[0] <= k)', ''),
    ("ended_box_shows_collapsed", "shown", 'e.collapsed && ', 'e.collapsed && !zoneBox("ended", e) && '),
    ("a_zone_box_ignores_the_role", "zoneBox", 'roleOf(z.layer)', '"parent"'),
    ("cts_box_ignored", "shown", '!zoneBox("CTS", e)', 'false'),
    ("ended_cts_by_its_ended_box_alone", "shown", '!zoneBox("CTS", e)', '!zoneBox("CTS", e) && !(e.end_k !== null && e.end_k <= k && zoneBox("ended", e))'),
    ("ended_box_ignored", "onChart", 'zoneBox("ended", z)', 'true'),
    ("ended_parent_hidden", "msShown", 's.role === "parent" || ', ''),
    ("ended_sub_shown", "msShown", '$("tEndSub").checked', 'true'),
    ("skip_ignores_the_view", "skip", 'chartStep(kk, dir, true)', 'chartStep(kk, dir, false)'),
    ("snapshot_ignores_the_clock", "zoneState", 'z.steps.filter(s => s[0] <= kk)', 'z.steps'),
]


def tape_mutant(m):
    mid, rel, old, new = m
    with tempfile.TemporaryDirectory(prefix="m1c_") as d:
        d = Path(d)
        shutil.copytree(REPO / "engine_v2", d / "engine_v2", ignore=shutil.ignore_patterns("__pycache__", "plans", "artifacts"))
        for f in ("plans/plan_y_inputs/ms_lines_expected.py", "plans/thesis_oq_inputs/m15_candles_S_X1.csv"):
            (d / "engine_v2" / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / "engine_v2" / f, d / "engine_v2" / f)
        (d / SAVE).mkdir(parents=True)
        for f in (REPO / SAVE).glob("*.csv"):
            shutil.copy(f, d / SAVE / f.name)
        p = d / rel
        s = p.read_text(encoding="utf-8")
        if mid != "none" and s.count(old) != 1:
            return mid, "BAD", f"the text occurs {s.count(old)} times"
        p.write_text(s.replace(old, new) if mid != "none" else s, encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "engine_v2/tests/test_replay_viewer_tape.py",
                            "engine_v2/tests/test_replay_viewer_casebook.py"], cwd=d, env={**os.environ, "PYTHONPATH": str(d)}, capture_output=True, text=True, encoding="utf-8", errors="replace")
        failed = re.findall(r"^(?:FAILED|ERROR) \S+?::(\S+)", r.stdout, re.M)
        return mid, "KILLED" if r.returncode else "SURVIVED", ", ".join(failed[:3])


def page_mutant(m):
    mid, *rest = m
    part = [] if mid == "none" else ["controls" if mid in CONTROLS else "drawing"]
    env = {**os.environ, **({"MUTANT": "|||".join(rest)} if mid != "none" else {})}
    r = subprocess.run(["node", "engine_v2/plans/plan_y_inputs/e2e_ms_lines_check.mjs", *part], cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    bad = re.findall(r"^FAIL  (.{0,90})", r.stdout, re.M)
    return mid, "BAD" if "BAD mutant" in r.stdout else "KILLED" if r.returncode else "SURVIVED", " | ".join(bad[:2])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    only = set(sys.argv[1:])
    pick = lambda ms: [m for m in ms if not only or m[0] in only]
    with cf.ThreadPoolExecutor(8) as a, cf.ThreadPoolExecutor(6) as b:      # a page mutant = 1 server + 1 browser
        t, p = a.map(tape_mutant, [("none", X, "", "")] + pick(TAPE)), b.map(page_mutant, [("none",)] + pick(PAGE))
        rows = [*t], [*p]
    for name, rs in zip(("the tape (pytest)", "the page (headless Chrome)"), rows):
        print(f"== {name}")
        for mid, verdict, why in rs:
            print(f"{'unchanged code' if mid == 'none' else verdict:9} {mid if mid != 'none' else ('passes' if verdict == 'SURVIVED' else 'FAILS: ' + why)}  {why if mid != 'none' else ''}")
    left = [r[0] for rs in rows for r in rs if r[0] != "none" and r[1] != "KILLED"]
    print(f"\nnot killed: {left or 'none'}")
