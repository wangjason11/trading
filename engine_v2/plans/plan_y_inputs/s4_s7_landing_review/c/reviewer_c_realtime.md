# Reviewer C — real-time semantics of S4–S7 (HEAD `5cb8579`)

Lens: try to refute the no-look-ahead claims of `f225011` (S4), `03213a1` (S5), `874bb62` (S6), `5cb8579` (S7).
Read-only: nothing in the repo was edited, `git status --short` is empty after the work. All scripts and outputs are in
`<review-scratch>\c\`.

## Verdict

**No MUST.** I could not build a frame on which the evaluator, the watch winner, the cross-limit watch or the
first-breakout routine reads a candle after the one it is asked at, and no market-structure run in which a
pattern-applied event is stamped before its apply candle. One SHOULD (a guard S7 claims and does not have), five NOTEs.

| # | Severity | One line |
|---|---|---|
| 1 | SHOULD | A frame without a `volume` column gets `vol_dir = 0` on every row from the classifier itself; `BreakoutPatterns` does not raise, and the direction rule is off — the "no silent default" claim does not hold one layer up. No frame the pipeline builds today is affected. |
| 2 | NOTE | The first row of each timeframe's frame has `vol_dir = 0` (no previous close, although the floor seed holds that candle), and the first rows have big flags from fewer than five prior marus. The same market candle reads differently as a frame's start. Sub slices are NOT affected (features are computed before slicing). |
| 3 | NOTE | `continuous` reads `pending` on its second candle in cases where its fail on the third is already certain; the spec's `fail` row ("it cannot succeed any more") is wider than the code. It is the user's definition of pending; it matters for how long an S8 watch holds a lock. |
| 4 | NOTE (S10) | The market structure still asks one first candle at a time: a later first candle whose pattern succeeds earlier is hidden. Planned (S10). The cross-limit watch and the first-breakout routine do honour it. |
| 5 | NOTE | The re-ask at a breakout's apply (`market_structure.py:1364`) can only answer `None` in the one branch that reaches it; its (name, apply candle) comparison never decides anything. Separately: `T=None` is not the loosest threshold — the same candles can succeed EARLIER against a number. |
| 6 | NOTE | Two event kinds are stamped before a live reader has them: `REVERSAL_CANDIDATE` (S8, planned) and `RANGE_UPDATED` inside a range label's look-ahead (documented, older than S4–S7). Every pattern-applied event has lag 0. |

---

## Finding 1 — SHOULD — the direction rule is silently off on a frame without `volume`

**Where:** `engine_v2/features/candles_v2.py:318-325` (`compute_volume_features`: no `volume` column → `out["vol_dir"] = 0`,
return) against `engine_v2/patterns/structure_patterns.py:26-30, 136-144` and `engine_v2/common/types.py:18`
(`REQUIRED_CANDLE_COLS = (time, o, h, l, c)` — `volume` is not required by `apply_candle_classification`).

**Claim attacked** — `MARKET_STRUCTURE_SPEC.md:670-672`: "`vol_dir` is a REQUIRED column of a frame that has a `direction`
column: `BreakoutPatterns` raises without it (no silent default — that would switch the rule off)"; the same in the
comment at `structure_patterns.py:26-28`.

**Counterexample** (script `c3_handbuilt.py` part A, output `c3_handbuilt.out`). Six candles through
`apply_candle_classification`, once with and once without a `volume` column. Candle 3 opens with a gap under candle 2
and closes 0.6068, under candle 2's close 0.6070: body up, volume direction down — a split candle.

| row | o | h | l | c | type | candle dir | `vol_dir` with volume | `vol_dir` without volume |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.6040 | 0.6071 | 0.6039 | 0.6070 | maru (big) | +1 | +1 | 0 |
| 3 | 0.6062 | 0.6069 | 0.6061 | 0.6068 | maru | +1 | −1 (split) | 0 |

`BreakoutPatterns(df).detect_best_for_anchor(2, +1, None)`:
- with volume: `one_maru_opposite` SUCCESS on 3 (the split second candle is "not in the direction"; `one_maru_continuous` is None);
- without volume: **no exception**; `one_maru_continuous` SUCCESS on 3 (`one_maru_opposite` is None). `vol_dir` values on the frame: `[0]`.

`vol_dir` needs closes only, not volume; the placeholder branch writes a constant that the S7 guard cannot tell from a
real column.

**Reach today (measured):** none. `provider_oanda.py` requires `volume`; with a counting plugin (`c7_plugin.py`) on eight
test files, 0 of 126 `compute_volume_features` calls were on a frame without `volume`. It is a gap in a guard, not a
wrong result in any run I saw.

---

## Finding 2 — NOTE — a frame's first rows (claim 6)

**Where each frame's features are computed** (traced; `grep` of `compute_candle_features` / `apply_candle_classification` /
`prepare_lower_tf_data` / `BreakoutPatterns(`):

| Frame handed to a pattern reader | Built | `vol_dir` computed | Can a pattern start on row 0? |
|---|---|---|---|
| H1 main frame — `orchestrator.py:534` → `detect_patterns` (`pattern_engine.py:49`), `compute_structure`, `unified_probe(df2.copy(), …)` for main reversals (`structure_engine.py:289`) | whole replay frame | before any slice; row 0 = 0 | the `pat*` pass asks row 0 (charts only); the structure only if it starts on the frame's first candle (reference window: first structure from H1 96) |
| M15 frame — `data_bridge.py:116` (`prepare_lower_tf_data`, once per replay), `unified_probe(m15_df, …)` (`entity_df_mutation.py:717`) | whole M15 frame | before any slice; row 0 = 0 | only a probe whose input candle is M15 row 0 |
| Sub slice — `entity_df_mutation.py:1303` `m15_df.iloc[slice_begin:run_cap+1].copy().reset_index` → `compute_bounded_structure`; `unified_probe(bounded.df, …)` (`:1188`) | slice of the prepared M15 frame | **before** slicing (only `compute_imbalance` and the range labels are re-derived on the slice) | the slice's row 0 keeps its true `vol_dir`; MS starts at `start − slice_begin` (50 unless the sub starts in the first 50 M15 candles) |
| `find_cross_limit_break(df, …)` (`fib_tracker.py:515`) | MS's resolver frame / the projection slice | as above | as above |
| Hourly cut re-runs (`check_tape.py:120`) | prefix of the H1 / M15 frame, features recomputed | on the prefix — identical rows (measured, below) | same row 0 as the full run |

No site computes features after slicing. So the "slice's first candle has no previous close" inconsistency does not exist
for subs. It does exist for row 0 of the two whole frames: `compute_volume_features` compares against `c.shift(1)`, NaN
on row 0 → `vol_dir = 0` → the candle is read on its candle direction alone (a doji: in no direction). The candle before
the frame is in the floor seed, which `compute_candle_features` uses for the floor windows only ("the prior-maru pool,
big flags and volume features stay this frame's").

**Counterexample** (`c3_handbuilt.py` part B). The candle before the window closes 0.6070; the window's first candle is a
maru o 0.6040 c 0.6065 (body up, closes under the previous close → split). First candle = that candle, +1, `T=None`:
- inside the longer frame: statuses `[fail, fail, fail, fail]`, no pattern;
- as row 0 of its own frame: `[pending ×4]`, then `one_maru_continuous` CONFIRMED on row 2.

**Measured on the reference window's candles** (`c6_frame_start.py`, candle types held equal as the seed does): for 17 H1
and 42 M15 frame starts, row 0's `vol_dir` differs on 17 / 41; rows whose read columns differ reach row 18 (H1) / row 39
(M15) — big flags until five marus precede; watch answers (first candle in rows 0..39, both directions) differ 19 of
1,360 (H1) and 32 of 3,360 (M15). Actual row 0 of the window: H1 pinbar up `vol_dir` 0, M15 maru down `vol_dir` 0
(`c4_ms_callers.out`). The big-flag part is older than S4–S7; S7 adds row 0's `vol_dir`. With the user's "backtest mode =
the window + half a year before it" no decision sits on these rows — hence NOTE.

---

## Finding 3 — NOTE — `continuous` is `pending` on its second candle when its fail is already certain

**Where:** `structure_patterns.py:238-252` (`_first_candles_hold` tests must-haves only), `:270-271`.
**Claim attacked** — `MARKET_STRUCTURE_SPEC.md:609` (and the docstring at `structure_patterns.py:262`): `fail` = "it cannot
succeed any more"; my prompt's "pending / wait never jump straight to a state that contradicts what was already visible".

**Example, real candles** (`c8_examples.py`; H1 2025-11-17, up, `T=None`):

| H1 | time | o | h | l | c | type | big as0 / as1 / as2 |
|---|---|---|---|---|---|---|---|
| 6 | 04:00 | 0.56623 | 0.56674 | 0.56622 | 0.56674 | maru | 0 / 0 / 0 |
| 7 | 05:00 | 0.56674 | 0.56723 | 0.56674 | 0.56708 | maru | 0 / 0 / 0 |
| 8 | 06:00 | 0.56710 | 0.56746 | 0.56672 | 0.56740 | normal | 1 / 1 / 1 |

Shape 3; its first condition (6 is big) and second (7 is big) are both false on candle 7, so at most 1 of 3 can hold —
it can neither succeed nor wait. `status_at("continuous", 6, +1, None, k)` for k = 6, 7, 8: `pending, pending, fail`.

**Measured** (`c4_ms_callers.py`, `T=None`, both directions): H1 108 of 476 second-candle `pending` reads, M15 260 of
1,928.

This is the user's own definition (PLAN_Y §10.6c: pending = "the must-have conditions of the candles that exist are
met"; §10.6d: "If c1 does not break a must have, then status remains pending until we evaluate c2") — not to be argued.
Two consequences to know: the spec table's `fail` wording is wider than the code; and in S8 a watch whose last live
pattern is such a `continuous` holds its lock one candle longer than the visible candles require.

---

## Finding 4 — NOTE (planned: S10) — one first candle at a time in the market structure

`market_structure.py:886-940`: a winner chosen at first candle `i` back-fills to its apply candle and the step returns
`apply + 1`; first candles `i+1 … apply` are never asked for a breakout / pullback.

**Measured** (`c4_ms_callers.py`: 634 single-structure runs — 84 on the H1 candles, 70 on M15, 480 on random frames; the
starts are mine, not the replay's structures): of 1,268 breakout / pullback winners applying two or more candles after
their first candle, **36 hide a later first candle whose pattern (same direction, same threshold) succeeds earlier**, 480
tie on the same candle (the earliest first candle wins — the user's order).

Example (M15 2025-11-27, up, `T=None`; `c8_examples.out`): from 860 (21:00, small maru) `one_maru_continuous` waits and
is confirmed on 863; from 861 (21:15, big maru) `one_maru_continuous` succeeds on 862.

This is exactly PLAN_Y §10.8.6 S10 / §10.8.10 item 4. Nothing here the plan does not say.

**The scan loops do honour it** (`c3_handbuilt.py` part C, hand-built rows: first candle 2 confirmed on 6, first candle 3
succeeds on 4): `find_cross_limit_break` → `(3, 4)`, the same with `known_at = t` and on the frame cut at `t` for every
t (None before 4); `find_true_first_breakout` → first candle 3, effect 4, the same on `BreakoutPatterns(df, end_idx=t)`.
Neither loop stops at the first first-candle with an answer (`cross_limit_watch.py:62`, `true_first_breakout.py:195`
stop only at a first candle at or after the best effect candle).

---

## Finding 5 — NOTE — the re-ask at a breakout's apply (claim 5b)

`market_structure.py:1363-1370`: when the cycle is CONFIRMED at the apply and `winner_break_th != cts_threshold`, the
pattern is asked again against `cts_threshold`; anything but (same name, same apply candle) is VOID.

**Measured** (`c4_ms_callers.py`): the branch was entered 10 times (all on random frames, 0 on the real candles); all 10:
first ask `T=None`, the cycle confirmed by `sd_zone_proximity` inside the back-fill, **`again` is None 10 of 10**.

**Why it can only be None there (inference from the code, consistent with the 10):** the branch needs the confirmation to
happen inside the winner's back-fill (a cycle confirmed before the first candle has an active range whose bound IS
`cts_threshold`). The back-fill's raw path (`_maybe_update_cts_pre_confirm`) runs on the first candle before any
proximity check, so the CTS at confirmation ≥ the first candle's high ≥ its close, and `check_break` needs a close
strictly beyond. So the second ask cannot return a different pattern or a different candle: the question "is the later
one honoured" does not arise today. (One case I did not close: a range that already exists, frozen during the
back-fill, whose stale bound is synced into `cts_threshold` at the proximity confirmation — then both thresholds are
equal and the branch is skipped. PLAN_J's ground, not S4–S7's; UNVERIFIED either way.)

**A fact the comparison rests on, measured** (`c3_handbuilt.py` part D): `T=None` is not the loosest threshold. Same four
candles, first candle 1, up: `T=None` → `one_maru_continuous` waits, CONFIRMED on 4; `T=1.110` → `one_maru_continuous`
SUCCESS on 2 (the alternative path through `c1_tail_check`, which `None` switches off — `structure_patterns.py:545, 550,
634, 637`). So a watch asked with no threshold (a breakout with no active range) can be SLOWER than the same candles
asked against a number. Older than S4–S7; worth knowing before S9 gives the trend side a tracker.

---

## Finding 6 — NOTE — what IS stamped before it is knowable (claim 5a)

`c2_ms_bounds.py` part B: for every event of the natural-end run, the smallest bound `B ≥ ev.idx` at which the bounded
run (what a live reader has at B) holds the same event. 16 frames (2 suite fixtures + 14 random, seeds 500–506, plain
and adversarial) × sd ±1 × plain / first-breakout mode.

- Lag 0, every one: `CTS_ESTABLISHED` 57, `CTS_CONFIRMED` via a pattern 46, `CTS_UPDATED` via a pattern 169,
  `CTS_RECONFIRMED` 5, `BOS_CONFIRMED` 57, `STATE_CHANGED` breakout 80 / pullback 51 / reversal 21, `RANGE_STARTED` 79,
  `REVERSAL_WATCH_START` 26, both `BOS_THRESHOLD_UPDATED` kinds 9.
- Lag > 0: `REVERSAL_CANDIDATE` 21 of 21 (lag = apply − first candle: 1 ×17, 2 ×3, 4 ×1) — S8, planned;
  `RANGE_UPDATED` 33 of 326 (lag 1–3) — re-stepped candles widening a range whose label is confirmed later, the
  documented "range label's look-ahead" (`MARKET_STRUCTURE_SPEC` "Look-ahead windows without rewinds").
- No event of a bounded run at `idx ≤ B − 6` is missing from the natural run.

Not measured: the per-row output columns of back-filled candles (the frozen back-fill; PLAN_Y §10.8.5 step 0 (iii)
already lists them), and anything on the multi-TF pool path.

---

## The claims I could not break, and how hard I tried

**Claim 1 — "a status at k reads no candle after k".** NOT broken.
- `c1_evaluator_fuzz.py` (seeds 1000–1023; 144 frames of 64 candles = 24 seeds × {plain, adversarial: gap opens, closes ON
  the previous close, dojis} × 3 parameter sets: no floor / rolling floor window 8 `final` / window 8 `natural`).
  Features come from the real `compute_candle_features` and are **recomputed on every prefix cut**:
  9,216 cut frames, **0** with a read column (`o h l c candle_type direction candle_len body_len mid_price`, the five big
  flags, `vol_dir`) different from the full frame's; **2,550,528** status reads (4 patterns × 2 directions × 6
  thresholds incl. `None`, the close itself, the body's middle × every k in the watch), each compared on the full
  frame, the recomputed cut frame and `BreakoutPatterns(df, end_idx=k)`: **0** differ. The frames held 126 split
  candles, 342 with `vol_dir` 0, 153 dojis with a volume direction.
- `c5_real_cuts.py` (seed 77): the reference window's H1 candles (32 prefix cuts) and 1,500 M15 candles (16 cuts),
  features recomputed: 0 frames differ, 0 of 334 compared first candles answer otherwise.
- Do `direction`, `vol_dir`, the type, the big flags read a later candle? No (read + measured): `direction` own candle;
  `vol_dir` `c.shift(1)`; big flags = the previous five marus strictly before `i − shift`; the type's floor = the 90
  pinbars strictly before `i`; no whole-frame statistic. The first row: Finding 2.

**Claim 2 — "`fail` and `success` are final".** NOT broken: 442,368 status rows, 0 where a `fail` / `success` is followed by
anything else; 1,181,952 reads asked PAST `i + WATCH_REACH`, 0 that differ from the status at the reach. The one
wrinkle is Finding 3 (a `pending` that is already lost).

**Claim 3 — "the winner is the first success; on a cut frame this answer or none, never another pattern".** NOT broken:
110,592 watches, 0 where `detect_best_for_anchor` is not the first `status_at` success in `PATTERN_ORDER`; 1,672,704
cut reads (every t from the first candle to the watch's end + 2, on the recomputed cut frame and with `end_idx`,
including first candles on the frame's last rows and `T=None`), 0 mismatches. Winners in the corpus: `continuous` 279,
`one_maru_opposite` 2,228, `one_maru_continuous` 3,174, `double_maru` 375; 2,527 confirmed.

**Claim 4 — the event's candles.** NOT broken: 6,056 events, 0 where `start_idx` / `end_idx` / `confirmation_idx` / status
are inconsistent with the first success candle, 0 where the reader cut AT the apply candle (features recomputed)
returns a different event object. At the apply candle no other pattern of the watch has succeeded, and a same-candle
tie is settled by a fixed order — there is nothing a live reader would still wait for. In the market structure:
Finding 6's lag 0 table.

**Claim 5 — the callers.**
- (a) Finding 6. Nothing new from S4–S7.
- (b) Finding 5.
- (c) Read, not measured as a separate count: `_best_bopb_pattern_at_anchor` sorts by (apply candle, reversal < breakout <
  pullback) — the earliest apply wins. A breakout and a pullback / reversal from one first candle cannot both exist
  (every pattern's first candle must be in its direction: `structure_patterns.py:243, 311, 422, 529, 605`). A pullback
  and a reversal can (same direction, other threshold); when the pullback applies first, the reversal from the same
  first candle survives only as the pending one that the back-fill's barrier step schedules — and not at all when a
  watch was already open. That is the path S8 replaces (PLAN_Y §10.8.5); no S4–S7 change in it.
- (d) Bounded runs: `c2_ms_bounds.py` part A — **2,660 bounds, 0 where the bounded run differs from the run on the
  truncated frame** (events with full meta, the 27 output columns, `reversal_idx`; features recomputed), 0 exceptions.
  Detector level: the `end_idx` readers in claims 1 and 3.
- (e) Finding 4, second half: both loops honour a later first candle's earlier success.

**Claim 6 — `vol_dir` on sub-frames.** Finding 2: computed before slicing at every site; only the two whole frames' row 0.

**Sanity:** the four landing test files + `test_true_first_breakout.py` pass at HEAD here (343 passed).

## Limits of this review

- Market-structure runs were single structures through `compute_bounded_structure` (synthetic frames, and the reference
  window's candles from my own start candles). I did not run the replay, the hourly check or the pool; sub / probe
  Phase 2 paths were read, not executed.
- The suffix-frame numbers of `c5_real_cuts.out` (features computed after slicing, no seed) include the floor windows'
  effect and overstate what a seeded frame shows; `c6_frame_start.out` is the figure with types held equal.
- Random frames are short (46–64 candles); a look-ahead that needs a long history (the `final` floor window's
  convergence) is outside what they can show.

## Scripts and outputs

| Script | Output | What |
|---|---|---|
| `c1_evaluator_fuzz.py` | `c1_evaluator_fuzz.out` | claims 1–4, features recomputed on every cut (764 s) |
| `c2_ms_bounds.py` | `c2_ms_bounds.out` | bounded == truncated at 2,660 bounds; the first-knowable lag table (478 s) |
| `c3_handbuilt.py` | `c3_handbuilt.out` | no-volume frame; row 0; the scan loops; `T=None` against a number |
| `c4_ms_callers.py` | `c4_ms_callers.out` | instrumented callers: winners, the re-ask, S10's shape, lost `pending` reads |
| `c5_real_cuts.py` | `c5_real_cuts.out` | real candles, prefix cuts recomputed |
| `c6_frame_start.py` | `c6_frame_start.out` | the same candles as a frame's first rows |
| `c7_plugin.py` | (printed) | pytest plugin: frames without `volume` in eight test files — 0 of 126 |
| `c8_examples.py` | `c8_examples.out` | the candle rows of Findings 3 and 4 |
