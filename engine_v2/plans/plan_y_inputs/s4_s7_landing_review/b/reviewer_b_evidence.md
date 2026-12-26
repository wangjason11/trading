# Reviewer B — the evidence behind S4–S7 (PLAN_Y stage 2)

Scope: commits `f225011` (S4, + docs `4d9b912`), `03213a1` (S5), `874bb62` (S6), `5cb8579` (S7 = HEAD), branch
`week9-entries-decisions`. Read-only on the repo: `git status --short` is empty after every run; nothing in the repo
was edited, no `.pyc` written (`PYTHONDONTWRITEBYTECODE=1`), `mutant_runner.py` / `run_replay` / `check_tape` / the
parallel suite / any server were not run, `oanda.cfg` and `engine_v2/casebook/` not touched.

All scripts and outputs: `<review-scratch>\b\`
(called `B\` below). Mutants were applied IN MEMORY (an import hook in a child process, `B\child.py` + `B\mrun.py`),
never to a file of the repo. Older code states are `git archive` exports under `B\tree_<commit>\`.

Two test sets are used below:
- "the pattern files" = `test_plan_y_s4_first_success.py`, `_s5_own_shape.py`, `_s6_shape3_maru.py`,
  `_s7_direction_rule.py`, `test_true_first_breakout.py` (343 tests);
- "the wide set" = every `engine_v2/tests/test_*.py` except `test_smoke`, `test_replay_viewer_*` (3 files),
  `test_data_bridge_fetch`, `test_h1_fetch_retry` = **2,601 of the suite's 2,770 tests**. The 169 left out are the
  viewer / network / smoke tests (not run: server and network); a mutant called "surviving" below survived the
  2,601, not the 169.

"Random-frame answers" = my differential run (`B\diff_run.py`): original against mutant on the tests' own frames
(`_random_frame` seeds 0–19, `_two_direction_frame` seeds 0–19) plus 36 frames of mine on a 1-pip grid with
`vol_dir` computed from the closes: 44,672 pattern keys (each pattern function + each status + the winner),
32,712 first-breakout calls, 8,186 cross-limit-watch calls.

---

## Findings

### 1 — MUST — S4's rewrite of the K tests removed the only pin of the cross-limit watch's tie rule

- Rule: `engine_v2/patterns/cross_limit_watch.py:16` "two watches confirming → the EARLIEST CONFIRMATION wins, ties →
  the earlier anchor (RX1-K1)"; code `cross_limit_watch.py:76` `if best is None or (apply_idx, a) < (best[1], best[0])`.
- Mutant B104 (`B\extra2_mutants.py`): that line → `if best is None or apply_idx <= best[1]:` (a tie goes to the LATER
  anchor).
- Before S4 (tree `38d51d0`, its own `test_plan_k_landing_a.py`): **KILLED** by
  `test_the_watch_detects_by_ms_convention_and_the_anchor_flip_does_not_flip` (`B\extra2_pre_s4.json`:
  "1 failed, 9 passed").
- At HEAD: **SURVIVES the wide set** (2,601 passed; `B\extra2_wide.json`) and changes **419 of 8,186** cross-limit
  answers on random frames (`B\extra2_diff.json`).
- Why: S4 rewrote that test (`engine_v2/tests/test_plan_k_landing_a.py:215–232`) and the `_flip_watch_frame` test
  (`:432–451`). The old assertions `== [(a, a + 3)] * 3  # the tie at a+3 goes to the earlier anchor (K-Q1)` and
  `== (12, 15)  # the tie at 15 -> the earlier anchor` were replaced by `(a + 1, a + 2)` / `(13, 14)`: with first
  success wins these fixtures no longer hold a tie. The random test
  `test_the_cross_limit_watch_on_the_whole_frame_as_of_a_candle_is_the_watch_on_the_frame_cut_there` compares the code
  with itself (whole frame vs cut frame), so it cannot see the tie direction.
- What would kill it: a hand frame in `test_plan_k_landing_a.py` where anchor `a`'s waiting two-candle pattern is
  CONFIRMED on `a + 2` by the candle that is also the second candle of anchor `a + 1`'s two-candle SUCCESS, asserting
  `(a, a + 2)`; or the random test against a brute-force minimum of `(confirmation, anchor)` over every anchor.

### 2 — MUST (a false doc number, trivial) — "each moved by a few tenths of a pip"

- `engine_v2/plans/PLAN_Y_replay_viewer.md:2800`: the two market-structure fixtures were "each moved by a few tenths
  of a pip".
- `git diff 874bb62..5cb8579 -- engine_v2/tests`: `test_ms_bounded_equals_truncated.py:169` candle 6
  `_R(1.00940, 1.01000, 1.00880, 1.00950)` → `_R(1.01003, 1.01015, 1.00895, 1.01013)`: open **+6.3 pips**, close
  **+6.3 pips**, high and low **+1.5 pips**. `test_ms_reversal_on_expiry.py:115` candle 8 close 0.59411 → 0.59395:
  **1.6 pips**.
- The fixtures themselves are sound (see "Checked and found sound", item F1); only the sentence is wrong.

### 3 — SHOULD (MUST if the confirmation threshold counts as S4's "ONE confirming-candle test") — the threshold a waiting `continuous` must be confirmed beyond is not pinned for its second candle

- Spec (`engine_v2/structure/MARKET_STRUCTURE_SPEC.md`, "Patterns in real time", the confirming candle): "its close AT
  or beyond the pattern's confirmation threshold (the extreme of the pattern's own candles)". Code
  `engine_v2/patterns/structure_patterns.py:324` `extreme = max(c0.h, c1.h, c2.h)` (min of the lows going down).
- Mutant B29: the extreme without the second candle (`max(c0.h, c2.h)` / `min(c0.l, c2.l)`). **Survives the wide set**
  (`B\mine_wide.txt`); changes **99 pattern answers (54 winners), 36 first-breakout calls**; 22 + 12 of the 99 are on
  the S4 / S5 / S7 tests' OWN random frames.
- Hand case (`B\kill_cases.py`): normal (high 1.112) / pinbar (high 1.118) / maru closing 1.116 / a normal candle
  closing 1.117 → code: no pattern; B29: `continuous` CONFIRMED on the fourth candle (threshold 1.1165). Both
  directions.
- Why it survives: S5's cases hold the extreme on the first or the third candle (B28 "without the first" and B30
  "without the third" are KILLED by `test_continuous_reads_only_its_own_shapes_conditions`); S5's random test compares
  `(status, shape)` of `do_confirm=False` only; S4's random tests compare the code with itself. No committed mutation
  list touches this line (`grep extreme mutants_s*.py`: only `c2_at_the_extreme_counts`).
- Not a pin the landings lost: B29 also survives the pre-S4 tree's versions of the six test files S4 / S7 edited
  (`B\pre_s4_survivors.txt`); the line pre-dates S4 (`git blame`: `2d222d47`).
- Kill: add the hand case above to `test_continuous_waits_and_succeeds_on_its_confirming_candle` (S4 file), or make
  S5's table oracle also state the threshold.

### 4 — SHOULD — shape 2's "within 1.5 pips" is pinned only to the interval [1.0, 2.5) pips

- Spec table row 2: "closes within 1.5 pips (0.00015)"; code `structure_patterns.py:345, :347` (lines S5 wrote,
  `git blame` `03213a1e`).
- B33 (`<= 0.0002` going up) and B34 (`<= 0.0001` going down) **survive the wide set**. B33 changes 21 pattern
  answers + 45 first-breakout calls on my frames; B34 changes none there only because a 1-pip grid has no 1.1–1.5 pip
  distance (real 5-decimal prices do). Hand case for 2.0 pips in `B\kill_cases.py` (code WAITS, a 2.1-pip rule
  SUCCEEDS).
- `mutants_s5.py:87–91` tried 3 pips and half a pip only; S5's fixtures have 0, 1.0 and 2.5 pips
  (`test_plan_y_s5_own_shape.py:40–48`); the random frames' prices are whole pips and S5's table oracle copies the
  literal `0.00015`.
- Kill: two cases in S5's `CASES` — a second candle 1.4 pips away (near) and 1.6 pips away (far), both directions.

### 5 — SHOULD — two strict comparisons are pinned on the UP side only

| id | file:line | replacement | random-frame answers changed | killed on the other side by |
|---|---|---|---|---|
| B82 | `structure_patterns.py:193` | `candle.c < threshold` → `<=` (a first candle closing AT the edge breaks it, going down) | 1,397 pattern answers (258 winners), 631 first-breakout calls — all on my grid frames (the tests' `_thresholds` are the close ± 5 pips, never AT it) | B83 (up) by `test_a_two_candle_pattern_fails_on_its_first_candle[first2-1.148-…]` |
| B91 | `true_first_breakout.py:108` | `<` → `<=` (a tie with the prior low is a new extreme, going down) | 98 first-breakout calls | B90 (up) by `test_strict_new_extreme_rejects_a_tie` |

Both survive the wide set; both lines pre-date S4. B91 touches the rule the user confirmed for S4 ("a pattern that
makes no new extreme wins nothing"): `test_strict_new_extreme_downtrend_min` accepts a lower low but no test rejects
a tie going down. Kill: mirror the two up-side tests. Hand case for B82 in `B\kill_cases.py`.

### 6 — SHOULD — S5's five-window impact list is narrower than what changed (the tool compares 11 tables, not all)

- `pattern_reads_between.py` takes `outputs` from `s4_first_success.py:84–92`: H1 events / KL / POI and per lens
  events / KL / POI / `sids`. Not compared: fib states, WVMI, wave candles, IC candidates, every trigger table,
  imbalances. PLAN_Y says so once, under S6; the S4 and S6 sections still state "No KL / POI / sub / trigger table on
  any window", and S5 states "Output tables that change: 1 + 6 + 0 + 0 + 3 = 10".
- Measured with the tool's own `run` and a wider `outputs` (`B\wide_tables.py`, outputs `B\wide_tables_s4…s7.txt`,
  detail `B\wide_detail_s5.txt`; 214–228 tables / frame columns per window):
  - **S4, S6: nothing outside the event tables changes on any window** — the "no trigger table" sentences are TRUE
    (they were not measured by the tool; they are now).
  - **S7: nothing but the `pat*` columns on the four other windows**; reference window + the fib row the `/compare`
    already reports. "No other window's tables change" is TRUE on every table.
  - **S5, 06–07 2025 — also changed, not in the doc:** fib states 11 → 10 and 8 → 7 rows; WVMI 10 → 9 and 7 → 6
    (cycle 0's record: `lb_idx` 2090 → 2172, sell momentum 1.06 → 1.24, buy 0.72 → 0.24); wave candles 22 → 20 and
    16 → 14; IC candidates 1233 → 1229 and 993 → 989; the H1 `zone_proximity_triggers` record (`prox_ref_cycle`
    5 → 4, same `prox_ref_usable_idx` 785). All follow from the sub losing a cycle (inference); none is a
    contradiction of a stated number, but a trigger record and WVMI momenta did change.
  - **S5, 02–03 2026 — also:** one fib row (`reactivated_at` and `ic_ref_break_confirmed_idx` 2933 → 2932, one more
    CTS-history entry) and one WVMI row (`as_of_idx` / `lp_status_idx` 2933 → 2932).
- Fix: either widen `outputs`, or say in "S5 as built" which tables the 10 are counted over and add the lines above.

### 7 — SHOULD — eleven two-candle pattern rules can change with no test failing (pre-existing; not lines of S4–S7)

S4's commit says "The four pattern functions keep their rules". That is evidenced by the md5 check (item T3 below),
not by tests: these mutants survive the wide set, and also survived the pre-S4 tree's versions of the edited test
files, so no landing lost them. They matter here because every one changes WINNERS of the watch (the thing S4
decides). See the table (B41 … B73). Fourteen sibling mutants of the same rules are killed only by older tests outside the
pattern files, mostly market-structure fixtures that happen to hold the case (`B\mine_wide.txt`: e.g. B61 by
`test_real_emitter_stamps_the_moment`, B70 by `TestBoundedStructureParity::test_first_segment_events_match`).

### 8 — NOTE — the random-frame oracles: what each can and cannot see

- **S4** (`test_plan_y_s4_first_success.py`: cut at k, `end_idx=k`, winner vs `status_at`, cross-limit whole vs cut):
  all compare the code with itself. They detect a read past the asked candle, an unstable status, a winner that is
  not the earliest success (B24, B76, B93, B94, B97 are killed by them). They cannot detect a wrong rule that is
  the same on both sides: B29, B41, B45, B48, B52, B53, B57, B58, B62, B66 change 11–76 answers each on these very
  frames (`T1` column of `B\diff_mine.txt`) and every random test passes. Frames carry `vol_dir` = the candle
  direction, thresholds are the close ± 5 pips.
- **S5** (`_expected`, `test_plan_y_s5_own_shape.py`): an independent table for `continuous` — but only
  `(status, shape)` with `do_confirm=False`; it reads the candle direction alone (fine on these frames), copies
  `0.00015`, and never the confirmation threshold or the confirming candle.
- **S6**: no random test of its own (S5's table, extended).
- **S7** (twin frame): same code on a frame whose two columns are both the agreed direction. Run alone it kills
  **25 of the 28** committed S7 mutants (`B\s7_list_vs_twin_only.json`); the three it misses
  (`a_missing_volume_direction_defaults_to_flat`, `opposite_second_must_be_against_the_direction`,
  `opposite_second_any_candle`) are killed by hand tests. It shares `candles_v2.agreed_direction` with the code, so
  an error INSIDE that function is invisible to it (B98, B99) — those are killed by the nine-pair hand table
  `test_a_candle_is_in_a_direction_when_candle_and_volume_agree_on_it`. Sound as a pair.

### 9 — NOTE — the compare scripts assert the CSVs exactly, the pattern-marker traces not at all

- `s4_compare.py:134`, `s5_compare.py:142`, `s6_compare.py` (last block), `s7_compare.py:177`: a chart passes when the
  changed traces are a subset of `struct:SUCCESS:±1` / `struct:CONFIRMED:±1`; how many markers went or came is
  printed, not asserted. The doc figures match the printed ones (S4 H1 1 / 1, M15 11 gone 13 new; S5 H1 2 gone 4 new,
  M15 5 / 17; S6 12 / 12), but any other marker change would also print AS PREDICTED.
- For H1 the markers are bound by the asserted `_final.csv` pattern columns; for the two M15 charts nothing binds
  them (no M15 `_final.csv`). My wide run gives the M15 figure the compare lacks: S7 reference window, `pat` column 16
  cells per lens (`B\wide_tables_s7.txt`).
- `s7_compare.py:84–85` asserts 15 cells on rows {51, 337, 810} in the pattern columns but not their VALUES
  (S4's and S5's scripts assert the values).

### 10 — NOTE — eleven older tests rest on a stated `vol_dir` that their own closes contradict

- `B\voldir_recomputed.py` re-runs the four S4–S7 pattern files with `vol_dir` recomputed from each hand frame's
  closes wherever the helper default was left (126 of 407 hand frames have such a row, 165 rows, 17 become split
  candles): **10 of 325 tests change outcome, 62 tests with a changed frame still pass**
  (`B\voldir_recomputed.json`). `B\voldir_recomputed_k.py`, `test_plan_k_landing_a.py`: 1 of 64
  (`test_the_break_threshold_reaches_the_detector`).
- The ten: `test_a_two_candle_pattern_waits_and_succeeds_on_its_confirming_candle`,
  `test_continuous_waits_and_succeeds_on_its_confirming_candle`,
  `test_the_users_second_overlap_example_two_confirmations_on_one_candle`,
  `test_two_confirmations_on_one_candle_follow_the_order`,
  `test_every_pattern_is_confirmed_by_its_first_candle_plus_the_reach_at_the_latest` (2 cases),
  `test_continuous_reads_only_its_own_shapes_conditions[shape 1, the third candle closes beyond the second only]`
  (±1), `test_shape_3_takes_a_maru_first_or_second_candle[a maru second candle, the third candle closes inside]` (±1).
- In each the changed row is a confirming candle placed after a filler that closed higher (`_CONFIRMS` closes 1.160
  after `_UP_PIN` 1.201), or a second / third candle that closes under the previous close. With real features that
  candle is split and the test's scenario does not happen on those prices.
- No rule is hidden by it: the helper's docstring says the frames "do not follow one another in price", GOTCHAS rule
  3 says the same, and every S7 case states both columns. It is a statement about the fixtures: they are not
  realisable candle sequences under S7. The five flat helper frames (closes constant, `direction` 0) carry
  `vol_dir` 0 = the computed value.

### 11 — NOTE — what the tool's counts count

- "N pattern reads" = distinct `(timeframe, the frame's first time, frame length, first candle, direction, edge to
  6 dp, visible end)` keys of `detect_best_for_anchor` calls in the BEFORE run. One market read asked on several
  frames counts once per frame: S7's 68 are 57 distinct (window, timeframe, time, direction) reads; 8 are counted on
  2–4 frames (e.g. M15 2025-12-24 02:15 = first candle 2609 and 294). Measured by an inline parse of
  `s7_direction_rule.txt` (no script kept).
- "86 first breakouts" = 86 distinct calls of the routine, likewise per frame (S5's "2 of 86" is one market moment on
  two frames, as the doc says).
- "applied by the market structure before" tracks only patterns the OLD run applied; a pattern newly applied shows
  only in the tables (S7: 0 applied, yet one new `continuous` reaches a structure — the doc says both).
- Reads made on the new run's diverged path are not counted. The answer compared is (name, effect candle, how), not
  the thresholds.

### 12 — NOTE — the tool writes into its work dir

`check_tape.hand_over_pick(work, "base", h1)` writes `pick.json` next to `data.pkl` (the repo's
`artifacts/replay/check/*/pick.json`, dated Dec 26 03:10–03:12, are from its last run). I therefore ran it on copies
(`B\work\`, `B\work2\`), unchanged otherwise.

### 13 — NOTE — S5–S7's "before" run had no recorded check; it holds

PLAN_Y records the md5 check ("its tables md5-equal to the commit before S4") for S4 only, with no output file. Run
for all four (`B\verify_tools.sh`): the tool's emulated "before" tables against a real run of the base commit's tree
(`--hash` vs `--hash --as-is`), five windows each — **S4 5/5, S5 5/5, S6 5/5, S7 5/5 equal**
(`B\v_s4…s7_hash_emulated.txt` / `_asis.txt`). So the swap does not silently fail and loses no module-level helper
(the old functions keep the old module's globals; `true_first_breakout._PATTERN_RANK` stays the live one, harmless:
S5–S7 change `structure_patterns.py` only).

---

## Surviving mutants (wide set, 2,601 tests)

`B\my_mutants.py` (96), `B\extra_mutants.py` (4), `B\extra2_mutants.py` (1): 101 hand mutants, none in the four
committed lists. Pattern files: 61 killed, 40 survive (`B\mine_pattern_tests.txt`, `B\extra_pattern_tests.json`).
Wide set on the survivors: 16 more killed (`B\mine_wide.txt`, `B\extra_wide.txt`). **24 survive: 16 change random-frame answers, 1 (B34)
can only differ off my 1-pip grid, 7 change none.**

| id | replacement | random-frame answers changed (pattern keys of 44,672 / first-breakout calls of 32,712 / cross-limit calls of 8,186) | the test that should kill it |
|---|---|---|---|
| B104 | cross-limit tie → the later anchor (`apply_idx <= best[1]`) | 0 / 0 / **419** | finding 1 (was killed before S4) |
| B29 | `continuous` threshold without the second candle | 99 / 36 / 0 | finding 3 |
| B33 | shape 2 near = 2 pips (up) | 21 / 45 / 1 | finding 4 |
| B34 | shape 2 near = 1 pip (down) | 0 on a 1-pip grid (real prices can) | finding 4 |
| B82 | a close AT the edge breaks it (down) | 1,397 / 631 / 0 | finding 5 |
| B91 | a tie is a new extreme (down) | 0 / 98 / 0 | finding 5 |
| B41 | `double_maru` second ≥ 0.6 × the first (0.7) | 81 / 66 / 17 | a `double_maru` case with the second candle 0.65 × the first |
| B42 | `double_maru` second need not close beyond the first | 37 / 26 / 0 | a second maru closing inside the first |
| B45 | `double_maru` normal second waits on either condition | 357 / 129 / 0 | a normal second, only the first condition met → no pattern |
| B48 | `double_maru` normal second may be shorter than the first | 236 / 162 / 82 | a big-maru-flagged normal second, shorter than the first |
| B52 | `one_maru_continuous` second low AT the first's mid counts (up) | 86 / 206 / 51 | second candle's low exactly at the mid |
| B53 | the same, high AT the mid (down) | 68 / 252 / 13 | the mirror |
| B57 | `one_maru_continuous` alt branch: any second type | 137 / 271 / 102 | a pinbar second that meets the alt branch's other tests |
| B58 | alt branch needs no close beyond the first's high | 39 / 120 / 94 | a big second closing inside the first's high |
| B62 | `one_maru_opposite`: a strong opposing maru only by the flag (not by length) | 185 / 234 / 75 | an opposing maru longer than the first, no big-maru flag → no pattern |
| B66 | `one_maru_opposite` second need not stay above the mid | 107 / 291 / 54 | a small second dipping under the level |
| B73 | `one_maru_opposite` second low AT the level counts (up) | 2 / 0 / 0 | second candle's low exactly at the level |

Survive and change no answer (equivalent on 85,570 keys): B11 (`_success_idx` without its threshold test), B15 (a
first candle of an unknown type — `candles_v2` only produces maru / pinbar / normal), B40 and B64 (`>=` vs `>` on a
float product), B75 (the winner's reach one candle long — the confirmation search already stops), B95, B96
(cross-limit: the detector repeats the test / the stop is one anchor early by construction). The documented
equivalent mutant (`mutants_s4_equivalent.py`) also changes 0 of 85,570 (`B\diff_s4_equivalent.json`).

---

## Checked and found sound

**Tests and mutation lists**
- T1. Test counts: 35 / 67 / 34 / 189 collected, suite 2,770 (`--collect-only`); the pattern files 343 passed.
- T2. The four committed lists through my harness, pattern files only: `mutants_s4.py` 47 / 47, `mutants_s5.py`
  51 / 51, `mutants_s6.py` 10 / 10, `mutants_s7.py` 28 / 28 KILLED; `mutants_s4_equivalent.py` survives, as
  documented (`B\committed_*.txt`).
- T3. The order and the reach are pinned by BEHAVIOUR, not only by the constants test: with
  `test_the_order_and_the_reach_are_the_users` deselected, all 11 order / reach / candle-count mutants are still
  killed (`B\order_no_constant_pin.json`).
- T4. "No new extreme closes nothing" IS pinned: B85 (the first success closes the anchor) KILLED by
  `test_strict_new_extreme_accepts_strictly_greater`; B86–B88, B90 killed.
- T5. 61 of my 101 mutants are killed by the pattern files, among them every one-sided variant of the confirming
  candle (B03–B10), the status timing (B12–B14, B16–B23), the direction rule read on one column or strictly (B08,
  B09, B18–B21, B37, B38), `one_maru_opposite`'s second candle (B71, B72), `agreed_direction` (B98, B99), the missing
  column (B01), the visible end (B02, B24). The two-candle confirmation threshold: B100, B103 killed by the pattern
  files, B101, B102 by the wide set.
- T6. S4's edits to older tests (`test_ms_bounded_equals_truncated`, `test_plan_i_s5_ms_reads_the_fib`,
  `test_plan_k_landing_a` / `_b`, `test_true_first_breakout`) re-pin what S4 changed on purpose; apart from finding 1
  none of today's survivors was killed by their pre-S4 versions (`B\pre_s4_survivors.txt`: 19 survive, 4 anchors did
  not exist yet).

**Fixtures moved by S7** (`B\fixture_check.py`, outputs `B\fixture_check_s6.txt` / `_head.txt`)
- F1. Both are the SAME pattern and path as before S7. L3: old fixture under S6's rules = new fixture under HEAD,
  identical pattern table (`continuous` SUCCESS on 7, `one_maru_continuous` SUCCESS on 6, winner the latter) and
  identical market-structure events at bounds 6, 7 and 9; the old fixture under HEAD reads `one_maru_opposite`
  (candle 6: up body, close 1.0095 under 1.0100 = split). P3: old under S6 = new under HEAD, identical events,
  watches `[(4, 9), (9, 14)]`, reversal `(14, one_maru_continuous, 0.60207)`; the old fixture under HEAD loses the
  CTS_ESTABLISHED on 8. The new candles keep type, big flags and the docstring's properties (1-pip body, h6 < h5).
  Not bent: under S6's rules the old and the new fixture give the same output.
- F2. The moved L3 fixture still discriminates: S4's `best_first_in_the_order_wins`,
  `best_rank_before_the_success_candle`, `best_latest_success_wins` are each KILLED by
  `test_l3_the_first_success_wins_at_every_bound` alone (`B\l3_discriminates.json`).
- F3. The GOTCHAS entry's facts (candle 6 closes 1.0095 under 1.0100; candle 8 closes 0.59411 above 0.59399) match.

**The measurement tools**
- M1. Re-run, unchanged, on copies of the five windows: `s4_first_success.txt` (103 lines), `s5_own_shape.txt` (493),
  `s6_shape3_maru.txt` (153), `s7_direction_rule.txt` (165) each reproduced **byte for byte** (`B\v_s4_rerun.txt`,
  `B\v_s5_rerun.txt`, `B\v_s6_rerun.txt`, `B\s7_rerun.txt`; S4–S6 from the exported trees of their own commits).
- M2. The "before" run = the base commit's real run, 5 / 5 windows, all four landings (finding 13).
- M3. S5, S6, S7 change `structure_patterns.py` only (non-test code), so "only the pattern module is taken from BASE"
  covers them; S4 has its own tool.

**Numbers in PLAN_Y "S4 … S7 as built" and the spec's "Patterns in real time"** — every one checked equals its file:
- S4: 84,879 = 22156 + 12884 + 18795 + 14817 + 16227; 74 (14 / 12 / 15 / 17 / 16), one kind; 1 applied; 19 of 86
  first breakouts renamed; 2 "not the watch's"; 5 event tables (1 + 2 + 2 + 0 + 0); plan 84,382 / 74.
- S5: 84,871; 122 = 54 (26 / 13 / 15) + 55 + 13; 19 / 23 / 20 / 20 / 40; 2 applied; 2 of 86 (637 → 626 local = 2089 →
  2078, 11 candles); 2932 / 2933; 10 tables.
- S6: 84,958; 91 = 67 (54 + 13) + 24 (23 + 1); 13 / 17 / 12 / 30 / 19; 5 applied; 6 of 86; 8 event tables
  (0 / 2 / 2 / 2 / 2), 503 → 502 and 146 → 145.
- S7: 84,954; 68; 19 / 9 / 21 / 12 / 7; the kind table row by row; **67 + 8 − 7 = 68** (the 7 `one_maru_continuous` →
  `one_maru_opposite` are in both of the plan's counts); spec "36 gone, 16 new (15 + 1), 9 (5 earlier by 1–4), 7 (3
  later by 1, 3, 4)"; "43 lost" = 12 + 23 + 3 + 5; "60 more" = 38 + 22. Cause check on all 68 listed reads: every
  "gone" has a split candle listed, every new non-opposite a doji taking its volume direction.
- The M15 2609–2612 table: OHLC equal to `data.pkl` to the last digit; types and directions equal to the tool's line.
- `/compare` figures recomputed from the saved replays `artifacts/replay/s3b_ref … s7_ref` (`B\csv_pairs.py`):
  28 / 30 (10 cells rows 232 / 233; 4 meta cells), 27 / 30 (64 cells; 2 + 2 meta cells), 30 / 30, 26 / 30 (15 cells
  rows 51 / 337 / 810; fib 1 cell; KL 2 cells; events 1386 → 1387).
- The hourly check: `check_tape_s3b … s7` reports are 150 lines each and differ pairwise in the header's code hash
  only; 998 cuts, 323 with a difference, 877 difference lines.
- Mutant counts 47 / 51 / 10 / 28 and their history (49 → 47, 53 → 51) are consistent.

**Not verified:** the gate PASS / "skip grep 33" lines (need `run_replay`); the chart counts 81 / 235, 198 / 163,
430 / 381 beyond what the committed `*_compare.txt` print; the 169 viewer / network / smoke tests against my
survivors.
