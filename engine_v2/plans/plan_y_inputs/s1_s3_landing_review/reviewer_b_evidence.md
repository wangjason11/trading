# Landing review B — can the evidence be trusted? (PLAN_Y stage 2, S0–S3, HEAD `ad2b667`)

Read-only. Nothing in the repo was edited. Every experiment ran in
the session scratchpad's `review_b` folder — its scripts are filed beside this report as `b_*` (a copy of `engine_v2` under `copy\`,
re-run cut tapes under `work\`, scripts and outputs beside this file).

Overall: the numbers the docs state for S3 are supported by the committed evidence, with one wrong breakdown and a few
figures that have no evidence file. The stored hourly check does reflect the committed code (re-run, sampled). The
weak point is the check tool's own tests: almost nothing the tool compares is pinned, so a later edit can lower the
"cuts differ" yardstick without any test failing.

---

## Findings, most severe first

### 1. The check tool's comparison is almost unpinned — 18 of 20 hand mutants survive — CONFIRMED
- **Area:** tests / check tool. `engine_v2/replay_viewer/check_tape.py:165-219` (`state_at`), `:319-380` (`report`),
  `:91-153` (`one`), `:63-88` (`hand_over_pick`); `engine_v2/tests/test_replay_viewer_check_tape.py` (15 tests).
- **Mechanism.** The 15 tests exercise `compare`, `spans` and `sample_cuts` on hand-made tapes and assert on presence /
  absence plus four fields (bound steps, end step, active stretches, hover `lenses`) and the record's known / end step.
  No test calls `report`, `one`, `main` or `hand_over_pick`. No other test file exercises the tool
  (`test_exception_scopes.py` only names it). No mutant list covers `check_tape.py` (`mutants_s3.py` touches
  `export_tape.py` only; there is no S0 list).
- **What I ran.** `hand_mutants.py check` on the scratch copy, bytecode caching off
  (`hand_mutants_check.txt`). SURVIVED, each with all 15 tests passing:
  zone `side` not compared; zone `collapsed` not compared; zone base / IC candle not compared; zone known-from step not
  compared; zone end reason not compared; zone current top / bottom not compared; event price not compared; event
  hover not compared; line `bos` + `conf` not compared; line candidates not compared; line end not compared; record's
  sub not compared; record end reason not compared; every zone hover except `lenses` skipped; **only the first zone of a
  multi-zone group compared** (the `POI #n` path S3 created); **a FAILED cut counted as clean**; **every differing cut
  treated as allowed** (`bad = set()`); the cut run given the whole M15 frame.
  KILLED: the as-of filter on a zone's end; "only in the cut" zones dropped.
  (The whole-M15-frame mutant would still be stopped at run time by `report`'s `assert cut["n_m15"] == k + 1`, line
  339 — that assertion is a real guard, it is just not under test.)
- **Scenario.** S12 ("the hovers are S12's") and S13 (the allow list) will edit exactly these lines. A slip that stops
  comparing a field, or mis-counts allowed / failed cuts, makes "N of 998 cuts differ" go DOWN — the yardstick every
  landing "is held to" (§10.8.2) — and the suite stays green. A regression in the measuring tool would read as
  progress.

### 2. `s3_compare.py` prints `AS PREDICTED` whatever rows are ADDED; and it cannot be used after the next save — CONFIRMED
- **Area:** compare scripts / docs. `engine_v2/plans/plan_y_inputs/s3_compare.py:76-91`;
  `.claude/skills/compare/SKILL.md:994-997`; PLAN_Y §10.8.3 "The landing replay against S_Y2 = the prediction".
- **Mechanism.** `bad` counts only missing files, a non-POI CSV that differs, and a BASE row not found unchanged.
  Added rows are printed, never judged: the prediction (+3 records, their IC / picked / end indices) is not in the
  script.
- **What I ran.** A scratch copy of the current CSVs with 5 bogus extra rows appended to `*_poi_zones.csv` (one with
  `top = 9.99999`): output `poi_zones.csv: 2 -> 8 rows; … added 6` then `AS PREDICTED`, exit 0.
  Second run, base = the current (post-S3) CSVs, cur = the same with one trailing newline: every identical row is
  reported `BASE ROW NOT FOUND UNCHANGED`, `NOT AS PREDICTED: 3`, exit 1 — the row match requires the base meta to
  LACK the two new keys (line 67-68), so the script only works against a pre-S3 save.
- **Scenario.** An S3 defect that adds a POI record (e.g. a pick that never lived getting a row — finding 3) still
  prints `AS PREDICTED`; only reading the `+` lines against `s3_compare.txt` catches it. SKILL.md says "use the keyed
  `s3_compare.py` (prints `AS PREDICTED`…)" and §10.8.3 says "from the next save on … compare the POI tables keyed
  (`s3_compare.py`)": after the next save that instruction fails on every row (loudly, so the risk is a wasted
  compare, not a missed regression).
- For the S3 landing itself the output is right: I re-ran it against `20261225_054500_b3ac5ec` and the current
  `artifacts/debug` — identical to the committed `s3_compare.txt`.

### 3. S3 unit tests never run a real re-pick; the lifecycle floor's wiring into the pick history is unpinned — CONFIRMED (survival), PLAUSIBLE (effect)
- **Area:** tests. `engine_v2/tests/test_plan_y_s3_poi_picks.py:208-258` (fixture: "three cycles, each picks one candle
  and keeps it"), `:551-560` (`_selected_with` monkeypatches `_pick_asks`, `compute_cycle_lifecycle`,
  `_poi_record_gate`); `engine_v2/zones/poi_zones.py:1232` and `:1040-1047`, `:1029`.
- **Mechanism.** Replaced and dropped picks reach `_cycle_pick_records` / `derive_poi_zones` only as scripted asks or
  handed records. The real chain (tracker log → `_pick_asks` → real `select_ic` → another IC) runs with a change of
  pick only in the replay. The `_pick_asks` tests themselves are good: they pin the frame's last candle, the
  imbalances formed by t and the reference's `evaluated_at` for every ask, so the off-by-one look-ahead mutants
  (`iloc[: t + 2]`, `formed_at <= t + 1`, `evaluated_at=t + 1`) would fail.
- **What I ran.** 14 hand mutants missing from `mutants_s3.py` against the S3 test file (`hand_mutants_s3.txt`), the
  survivors then against 103 of the 105 test files in the copy (`suite_mutants.txt`; excluded the slow MS file — it
  has no POI reference — and the OANDA smoke test; 3 files that read `artifacts/` fail at baseline in the copy and
  could not judge). Survive the suite:
  - `compute_cycle_lifecycle(…, lifecycle_floor → None, …)` in `select_ic_records` (line 1232): the history ignores
    the derivation's lifecycle floor. `mutants_s3.py` has `the_lifecycle_start_ignored`, but its killing test injects
    the lifecycle by monkeypatch — it pins that `live_from` is read, not that the floor reaches it.
  - `ask()` stops at the first gated record even when it has no pick (line 1045-1047: no fall-through to a second
    gated record).
  - every logged moment treated as a change of every cycle (line 1029) — output-equivalent on the fixture; it only
    moves the ask count (the 604 the docs state).
  - `derive_poi_zones`' own fallback call passing no floor / cap (line 1361) — the pipeline hands the records in, so
    low weight.
  Killed by the suite: the cap ignored (`test_plan_k_landing_a.py`), record identity not counted as a change, asks past
  the frame / past the cycle's end, the earlier record keeping its first ask's selection, the mask's three bounds, the
  log's identity test.
- **Scenario.** With the floor lost, a sub's pick counts from its cycle's CTS-established moment even when that is
  before the sub's lifecycle start — a POI "picked" before the sub exists, and a never-lived pick (the test names
  reference sub 3 cycle 0 as such) gets a record. No unit test fails; the replay shows an extra row, which
  `s3_compare.py` labels `AS PREDICTED` (finding 2).

### 4. Docs' numbers against the evidence files
- **Wrong breakdown — CONFIRMED.** PLAN_Y §10.8.3 step 0 (i): "its CTS_ESTABLISHED (4: the first pick), a
  CTS_UPDATED (8), the next cycle's start (2)". `s3_poi_picks.txt` totals: 3 on `BOS_CONFIRMED+CTS_ESTABLISHED`,
  9 on a CTS_UPDATED (6 + 1 + 2), 2 on the next cycle's start (`RANGE_RESET+STATE_CHANGED`, `other cycle: …`).
  The fourth "first pick" (10–11 2025, H1 c0, H1 101) is on a CTS_UPDATED: the cycle has no pick at its
  CTS_ESTABLISHED (H1 97–100). Total 14 is right; "the first pick comes at CTS_ESTABLISHED" is not always true.
- **Two docs differ — CONFIRMED.** `.claude/skills/compare/SKILL.md:1002` "Replay cost: + ~7 s in `multi_tf_dual`";
  PLAN_Y §10.8.3 and POI_ZONES_SPEC "Cost" say `multi_tf_dual` 13.7 → 15.8 s (+2.1 s; `run.log` shows 15.77 s) and
  "+ 7 s" for the whole pipeline in a slow spell.
- **Stated as fact, no evidence file.**
  - "29 of 53 final picks' fields move after their first pick" (PLAN_Y §10.8.3 deviation 1, POI_ZONES_SPEC "The current
    record is byte-stable", the register) — the number that justifies departing from the plan's "fields as of the
    candle it became the pick"; no script or output in `plan_y_inputs/` produces it.
  - The timings 30.3 / 30.0 s vs 22.9 / 23.1 s, "55–68 s (14 s at S_Y2)", "94 of 99 s".
  - "the fib reactivates at H1 172 with no IC" (PLAN_Y §10.8.3, the case's `case.md`, and the question text shown to
    the user: "comes back on 11-26 02:00") — `s3_dropped_pick.txt` jumps from H1 118 to H1 440. I re-derived it
    (`fib_c0.py`): the record is active again at moment 172 (2025-11-26 02:00) and every ask from 117 on has no pick —
    the statement is true, it just has no committed evidence.
- **Plan text not built, not noted as such.** §10.8.2 says the stable-key tests are "unique on each of the five
  windows' tapes; equal between the base run and an uncut re-run" and that `created_idx` "is added to [the tape's
  records] in S1". The suite has one uniqueness test on one tape; the tape's records carry no `created_idx`
  (`export_tape.py:325-344` reads `start_idx`), so the check cannot see a wrong `created_idx`.

### 5. Attributes on the tape that the check never reads — CONFIRMED (mechanism), low effect today
- **Area:** check tool. `check_tape.py:171-218`.
- **What I ran** (`blind.py`, the stored base tape against a modified copy of itself at the last step): every POI's
  `picked_time` + `sid_key` changed → 0 differences; every record's `zero_length` / `seq` / `sid_key` → 0; every line's
  direction / role → 0.
- **Scenario.** S3's own as-of stamp (the candle a POI became the pick) can be wrong in the finished run and no cut
  differs, as long as the first activation step is right. The page does not draw it (`viewer_template.html` has no
  reference to `picked_time` or `sid_key`), so nothing visible is wrong today; scenario pins by `sid_key` would be.

### 6. Nothing records which code a check work folder was run on — PLAUSIBLE hazard; the S3 report itself is sound
- **Area:** check tool. `check_tape.py:310` (any existing `cut_N/tape.json` is reused), `:396-400` (the default
  folder is keyed by HEAD's short hash only).
- **Mechanism.** A run on an uncommitted tree is filed under the parent commit; a hand-named `--work` has no key.
  The S3 report was produced 06:59–07:26 in the hand-named `…_s3` folder; `poi_zones.py`, `fib_tracker.py`,
  `export_tape.py` carry mtime 08:04 and the commit is 08:13.
- **What I ran.** Base + cuts 116, 617, 750, 1045 again on HEAD in a scratch work folder: all five `tape.json` equal
  the stored ones, and `pick.json` is equal. So the committed report does describe the committed code (sampled).
- **Scenario.** A re-run after an edit, into the same folder, silently mixes old and new tapes.

### 7. What the headline "N cuts differ" can and cannot move — CONFIRMED by reading, nothing hidden this time
- **Area:** check tool / docs. `check_tape.py:362`.
- A cut counts once. New differences inside the 323 cuts that already differ (H1 255–484, 706–751, 872–901,
  1035–1049: a third of the window) cannot move the count. 55 of the 675 clean cuts (H1 60–114) compare two empty
  tapes; 36 of those are not run at all (before the handed-over pick).
- I diffed the kinds of difference between the S2 and S3 reports: the only changed lines are the five POI ones the
  docs describe. §10.8.3 says "nothing new outside those cuts"; nothing new inside them either.

---

## Checked, found sound
- The stored hourly check reproduces on HEAD: 5 of 5 re-run tapes equal (finding 6).
- The check's base tape = the tape built from the current replay outputs (`base_vs_debug.py`: 160 elements, 11 lines,
  14 records equal; 185 stable keys, all unique).
- A cut run sees only its candles: one process per cut, H1 `iloc[: T + 1]`, M15 `< hour end`, the M15 fetch patched
  at its single call site (`orchestrator.py:1068`), and `report` asserts the cut's M15 count.
- The hand-over reaches one call (`structure_engine.py:151`) and gives start candle + direction only; downstream reads
  those two values.
- `323 of 998`, the "not allowed" ranges, 230 + 11 + 82, 329 → 323, 13 "zone only in the cut" → 0: all follow from
  the two report files.
- 27 of 30 CSVs byte-equal, the 3 added records and every index, rows 2 → 3 / 17 → 19 / 7 → 9: `s3_compare.py`
  re-run, identical output.
- Chart counts 81 / 235, 198 / 163, 430 / 381, 0 removed: `s3_fig_multiset.py` re-run, identical output. It compares
  full trace / shape JSON as multisets, so a changed trace cannot count as unchanged.
- Five windows + 8 (3 / 1 / 2 / 2 / 0), 0 WARNING, 604 asks in 10 derivations (also re-derived), 0 of 508
  (205 + 87 + 75 + 75 + 66), the 8 recorded stretches against the census, 31 structures, 53 POIs.
- 1 of 1,350 reads (454 + 235 + 259 + 199 + 203); the script patches the read's single wiring point.
- Replay 83.7 s, `multi_tf_dual` 15.8 s, `downstream` 0.6 s; 2 `[poi_picks]` lines: the root `run.log`.
- A sub's two lens copies of a zone are equal on the current outputs (13 KL, 8 POI, 491 events) — the tape keeps the
  first copy with no assertion (only lines have one).
- Both viewer cases: every clock is the close of the candle described; every price matches the tape named
  (0.55914–0.56064, lows 0.56042 / 0.56014, CTS 0.56126 → 0.56154, BOS 0.55808; 0.58568, 0.58499, 0.58404, 0.58440;
  sub 3 live at 20:30). `feedback.jsonl` not opened.

## Known limit, stated in the docs
- Moments inside an hour (§10.8.2 "Not done in S0"). An M15 item that reads 1–3 candles ahead inside one hour is
  invisible to an hourly cut. The market-structure read found while landing S3 is that class (M15 12:00 reading the
  12:15 candle, same hour): it was found by a separate census, not by the check.

## Could not check
- The 76 / 76 mutant result and the suite count 2,361 (the mutant runner and the full suite in the repo were out of
  scope; my hand mutants ran on a copy where 3 files that read `artifacts/` cannot run).
- "Skip grep 33", the Gate PASS, the two end-to-end viewer checks (26 + 114).
- The four windows other than the reference in the hourly check (S0 reports only; no S3 run exists for them).
- Whether the 02–03 2026 hourly report's cuts reproduce on HEAD.
