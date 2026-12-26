# Reviewer A — the rules against the code (S4 `f225011`, S5 `03213a1`, S6 `874bb62`, S7 `5cb8579`)

HEAD `5cb8579`, branch `week9-entries-decisions`. Read-only: the repo is unchanged (`git status` clean at the end).
Every script and its output is in `<review-scratch>\a\`
(named below as `a\<file>`). Scripts run from the repo root with `PYTHONPATH=. PYTHONIOENCODING=utf-8 python <script>`.

## Result in one paragraph

**No MUST.** The four pattern functions, the status table, the winner rule, the tie order, the first-breakout
routine and `one_maru_opposite`'s second candle do what the user's rules say: an independent re-statement of the
rules (written from PLAN_Y §10.6b–e and §10.8.10, not from the code) gives the same answer as the code on 124,200
watches, and the first-breakout routine equals a brute-force statement of its rule on 5,280 calls. Two SHOULD — a
silent default of the volume direction that the docs say cannot exist, and an undecided point in the first-breakout
"new extreme" test — then notes. One note is outside the four landings: a market-structure assertion the spec calls
unreached fires on 2 of 20,000 synthetic trials, identically before S4.

## Findings

### A1 — SHOULD — the volume direction CAN default silently (a frame without `volume`; a frame without `direction`)

- **Where:** `engine_v2/features/candles_v2.py:319-325` (no `volume` column → `vol_dir = 0` on every row; the real
  computation at 331-335 reads only closes); `engine_v2/patterns/structure_patterns.py:26-30` and `131-145`.
- **The doc's wording:** MARKET_STRUCTURE_SPEC "Patterns in real time" (line 670): "`vol_dir` is a REQUIRED column of
  a frame that has a `direction` column: `BreakoutPatterns` raises without it (no silent default — that would switch
  the rule off)"; the same in PLAN_Y §10.8.4 "S7 as built" and the code comment at `structure_patterns.py:26-28`.
- **What the code does (measured, `a\a3_vol_dir_frames.py` → `a\a3_vol_dir_frames.txt`):**
  - The same candles through `compute_candle_features` with and without a `volume` column. With: candle 7 is a split
    candle (direction +1, vol_dir −1, agreed 2), the watch from 6 gives `one_maru_opposite`. Without: `vol_dir
    unique = [0]`, no error, the same candle is "in direction up", the watch gives `one_maru_continuous`. The rule is
    off and nothing says so. `volume` is not in `REQUIRED_CANDLE_COLS` (`common/types.py:18`).
  - A frame with `vol_dir` and no `direction`: no error; `direction` defaults to 0, so every candle is read on its
    volume direction alone (a candle whose body is down is taken as a continuation candle up).
- **Production today:** not affected — read, not measured across runs: `data/provider_oanda.py:160` always writes
  `volume`; the saved H1 reference frame carries vol_dir −1 / 0 / +1 (`a\a10_real_h1.txt`). Sub and probe frames are
  slices of the prepared M15 frame and keep its column (`multitf/entity_df_mutation.py:1300-1322`; measured in
  `a3` (ii): the slice's first row keeps vol_dir −1).
- **Why SHOULD:** the guarantee the docs state is narrower than written. A later data source without a volume field
  would run every pattern on the candle direction alone.

### A2 — SHOULD (undecided point, older than S4) — a candle the confirmation SKIPPED counts as "the pattern's new extreme"

- **Where:** `engine_v2/patterns/structure_patterns.py:63-95` (`pattern_extreme`: the span `[start_idx ..
  max(end_idx, confirmation_idx)]`, unchanged since `38d51d0`); used by
  `engine_v2/structure/true_first_breakout.py:202-209`. The module's own docstring (lines 20-23) says "across ALL
  pattern candles incl. the confirm candle".
- **The rule:** PLAN_Y §10.8.10 item 8: "in the first-breakout search a pattern without a new extreme is not a
  breakout at all, so it wins nothing and closes nothing"; the user's example names "a pinbar's spike … neither in a
  pattern" as NOT a breakout.
- **What the code does (`a\a5_first_breakout.py` part A → `a\a5_first_breakout.txt`):** prior high 1.300 (candle 1).
  A `one_maru_continuous` on candles 2–3 waits; candle 4 is a pinbar with a wick to 1.310 (it cannot confirm);
  candle 5 confirms (high 1.180). Output: `routine: one_maru_continuous CONFIRMED first candle 2 takes effect 5;
  pattern_extreme_idx 4 price 1.31`; "the pattern's own candles 2, 3 + its confirming candle 5: highest high 1.18 …
  a new extreme by its own candles: False". The pattern is the first breakout on a wick of a candle that is neither
  one of its candles nor its confirming candle.
- **Why SHOULD:** the rule is silent on the candles between a pattern's last candle and its confirming candle; the
  code decides they count. ARCHITECTURE.md:174 documents this for the CTS anchor, nothing documents it for the
  new-extreme test.

### A3 — NOTE — the re-read at `market_structure.py:1364-1365` compares the WATCH'S WINNER, not "the same pattern"

- **The doc:** MARKET_STRUCTURE_SPEC line 157: "the pattern is re-detected at its anchor against `cts_threshold`;
  unless the same pattern (name, apply) qualifies, the breakout is VOID".
- **Evaluator level (`a\a1_void_reread.py` → `.txt`):** big maru, big normal whose low is under the maru's mid and
  above T, big maru. Against no threshold the pick is `continuous` SUCCESS apply 3; `continuous` against T = 1.110 is
  still SUCCESS apply 3 ("the same pattern qualifies: True"); line 1364 returns `one_maru_continuous` SUCCESS apply 2
  (a branch that exists only with a threshold) → line 1365 → VOID. At `38d51d0` the same frame is VOID too (the pick
  was `one_maru_continuous` CONFIRMED apply 3, against T it succeeds on 2).
- **Market-structure level — not reached:** `a\a2_void_corpus.py` on the WAVES stream of
  `plans/plan_e_inputs/review_scripts/random_tail_search.py`, seeds 302 / 410 / 7 / 99, 5,000 trials each: 25
  re-reads, **25 of 25 VOID because the picked pattern's own function no longer qualifies against
  `cts_threshold`**; 0 where the picked pattern still qualified with the same (name, apply) and another pattern won,
  0 where it qualified on an earlier candle (`a\a2_void_corpus_<seed>.txt`). So on this corpus the name / apply
  comparison was never the deciding test, and the re-read never handed back a pattern that is not the first success.
  Whether a real frame can reach the evaluator-level case is UNVERIFIED (not reproduced, not ruled out).

### A4 — NOTE (older than S4; S5 made it decisive for every pinbar-first triple) — "within 1.5 pips" at exactly 1.5 pips is decided by float noise

- **Where:** `structure_patterns.py:344-348` (`abs(c1.c - c0.h) <= 0.00015`). **The rule:** shape 2's second
  condition, "closes within 1.5 pips of the 1st candle's extreme" (PLAN_Y §10.6c table; spec line 626).
- **Measured (`a\a4_pip_boundary.py` → `.txt`):** every 5-decimal price 0.55000–0.61999 as the extreme, a close
  exactly 15 ticks away: within = 11,917, NOT within = 2,083 (e.g. high 0.55, close 0.54985: abs diff
  0.0001500000000000945). On the reference window's H1 frame: 23 shape-2 triples, 0 at exactly 1.5 pips
  (`a\a10_real_h1.txt`) — M15 not measured. The constant is also price units for a 4-decimal pair only (no pip size,
  no timeframe).

### A5 — NOTE — the frame's first row has volume direction 0, so it is read on its candle direction alone

`candles_v2.py:331` (`c.shift(1)`); the floor seed's history is not used for it (`compute_candle_features`
docstring: "volume features stay this frame's"). Measured: H1 reference frame row 0 = direction +1, vol_dir 0
(`a\a10_real_h1.txt`); a split candle placed on row 0 of a re-computed frame reads "in direction up"
(`a\a3_vol_dir_frames.txt` (ii)). A pattern's first candle can sit there (`pattern_engine.py:53`, and a structure
starting on row 0). One candle per frame; the cut re-runs of `check_tape` share the same row 0.

### A6 — NOTE (register §D.3, not S4–S7's scope) — the one raw candle-direction read left in the market structure

`market_structure.py:1089-1091`, the range-candle test `(pinbar and direction == sd) or (direction != sd)`. It is not
a gate on a pattern ask (it runs after no pattern won), but a range it starts sets the thresholds of later asks.
Measured on the H1 reference frame (`a\a10_real_h1.txt`): the raw and the agreed reading differ on 1 of 1,058
candles (sd +1; 0 for sd −1), 0 of them carrying the range label. No other raw read: `grep` of `direction` column
reads in `structure/*.py`, `patterns/*.py`, `multitf/*.py` gives only this line; `structure_patterns.py`,
`true_first_breakout.py`, `cross_limit_watch.py` and `unified_probe.py` have none (the gates in front of the asks
are closes: `_close_breaks_bos`, `cross_limit_watch.py:65`).

### A7 — NOTE — `status_at` has no production caller, and the pending phase is a second copy of the must-haves

`status_at` is called only by tests; every engine caller uses `detect_best_for_anchor` or the four functions.
`_first_candles_hold` (`structure_patterns.py:238-252`) re-states the first-candle / second-candle gates that the
four functions hold. Today the two copies agree: 603,000 pending-phase statuses equal an independent must-have list
(`a\a7b_pending_musthaves.txt`), and FAIL-while-pending always means the function returns None (`a\a7_pending.txt`:
0 of 32,458). PLAN_Y §10.8.4's opening sentence ("The four pattern functions … are rewritten ON it") is the reverse
of what was built (the evaluator is built on the four functions); S8 is the first caller.

### A8 — NOTE — doc statements that are stale or loose

- `engine_v2/ARCHITECTURE.md:174` cites `_price_confirmation` / `_price_confirmation_1step`, removed in S4 (the one
  test is `_confirming_idx`).
- `BreakoutPatterns`' class docstring (`structure_patterns.py:106-111`) lists the expected columns without `vol_dir`
  (required since S7), `is_big_normal_as1`, `is_big_maru_as1`, `mid_price`.
- PLAN_Y §10.8.4 "Callers": lines 793 / 996 / 1008 / 1029 / 1357 are now 800 / 1003 / 1015 / 1036 / 1364.
- MARKET_STRUCTURE_SPEC line 668: "every second candle belongs to exactly one of `one_maru_continuous` … and
  `one_maru_opposite`" holds for the direction gate only — a strong opposite maru (`structure_patterns.py:620`) is
  in neither pattern.
- MARKET_STRUCTURE_SPEC line 705 "Still to come (§10.8.5–§10.8.6): the reversal watch sets (S8)" leaves out S9 / S10.
- `true_first_breakout.py:20-23` — see A2.

### A9 — NOTE — the reach is two values, pinned equal only on the default

`WATCH_REACH = 5` (`structure_patterns.py:58`) and `MarketStructure(range_max_k=5)` (`market_structure.py:279`,
used at 755, 871, 1556). The test pins the default of the parameter; a run built with another `range_max_k` keeps a
5-candle pattern reach. No production caller passes another value (grep: none).

### A10 — NOTE — gaps that belong to the landings not built yet

- **S8:** inside an open watch a later candle is asked as a reversal first candle against the FIRST frozen edge
  (`market_structure.py:1028-1036`); the pullback ask and the reversal ask are two watches from one first candle in
  one direction with two thresholds, ranked caller-side (`1055-1056`: reversal, breakout, pullback).
- **S9 / S10:** the market structure asks one first candle at a time; after a winner the candles up to its apply
  are never first candles (`_step_anchor`, `903-940`).
- **Chart only:** `pattern_engine.py:53-76` marks one pattern per apply candle and does not close a later candle's
  pattern when an earlier one has succeeded (nothing in the engine reads the `pat` columns: grep).

### A11 — NOTE, OUTSIDE the four landings — an assertion the spec calls unreached fires on synthetic candles

`market_structure.py:2132` (`_select_bos_on_breakout`): "the new CTS anchor … precedes the BOS window start … (the
F17 (i) shape, unreached since PLAN_J J2)". 2 of 20,000 WAVES trials raise it: seed 302 trial 3868, seed 99 trial
2332 (`a\a2_void_corpus_302_errors.txt`, `a\a2_void_corpus_99_errors.txt`). **Not caused by S4–S7:** the same two
trials raise the same message on `38d51d0`, `f225011`, `03213a1`, `874bb62`, HEAD and on `6764bde` (2026-10-28)
(`a\a11_bisect.txt`; trees from `git archive`, deleted after). The state at the raise (`a\a12_assert_state.txt`,
seed 99 / 2332): cycle 1's CTS is confirmed by proximity at 22 (`cts_threshold` 0.57744), then `range_sync` writes
`cts_threshold` back to the range bound 0.58313 = the breakout's detection threshold, so the J2 re-read
(`1363`) is skipped and cycle 2 is established on cycle 1's own CTS candle 21. Reported so it is not lost; not a
finding against these landings.

## Checked and found correct

| What | How | Result |
|---|---|---|
| The four patterns' conditions, wait / fail, the confirming candle, the reach, the winner and the tie order (checks 1, 2, 5) | `a\a6_rules_fuzz.py`: the rules re-written from PLAN_Y, on 300 random frames with a volume direction drawn apart from the candle direction and dojis added | 124,200 watches, 11,088 with a winner: winner differs 0; a cut frame's answer differs 0; a status of a complete pattern differs 0 (`a\a6_rules_fuzz.txt`) |
| `one_maru_opposite`'s second candle, §10.8.10 item 3, all nine candle / volume pairs | same script | every row as the table; `one_maru_continuous` takes exactly the other three |
| Pending / fail while a pattern's candles do not all exist | `a\a7b_pending_musthaves.py` | 603,000 statuses, 0 differ |
| The first-breakout routine = the minimum of (effect candle, first candle, `PATTERN_ORDER`) over the patterns with a strict new extreme; and "no new extreme closes nothing — no more" (check 3) | `a\a5_first_breakout.py` part B | 5,280 calls, 3,846 with a first breakout: 0 differ from the brute force; 359 answers are not their first candle's watch winner, and in all 359 the watch winner made no strict new extreme (0 unexplained) |
| The cross-limit watch: the whole frame as of t = the frame cut at t | `a\a6_rules_fuzz.py` | 6,000 asks, 0 differ |
| S4's "the one behavioural difference" | reading the old selection (`a\pre_s4_structure_patterns.py`, `38d51d0`) against the new | the only changed case is a two-candle success on the second candle against a `continuous` success on the third; confirmation windows and the confirming test are the old ones |
| A direct call to one pattern function outside the evaluator (check 2) | grep | only `true_first_breakout.py:128-131` |
| A raw candle-direction read in the breakout-pattern logic or in a gate before an ask (check 4) | grep + reading | none; the one raw read in the market structure is A6 |
| Sub, probe and M15 frames carry the full frame's `vol_dir` (check 6) | reading `entity_df_mutation.py:1300-1322`, `data_bridge.py:99-127`, `orchestrator.py:534-548`; features are computed once per timeframe | no re-computation on a slice; the gaps are A1 and A5 |
| Docs elsewhere on the first-breakout order | LANDMINES L3, GOTCHAS line 1724, PART4 §4.4, memory `project_true_first_breakout_cycle0.md` | all state the S4 order |
| The landings' own tests | `pytest` on the four `test_plan_y_s4…s7` files + `test_true_first_breakout.py` | 343 passed |

Not checked: the five-window counts quoted in "S4–S7 as built" (they need the replays, which this review may not
run); the M15 frames of the reference window (no saved feature frame); mutation scores.
