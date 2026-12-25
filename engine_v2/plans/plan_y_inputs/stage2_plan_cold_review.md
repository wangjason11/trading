# The cold review of the stage 2 plan, revision 1 (PLAN_Y sec. 10.8, commit 253f7cd) - 2026-12-25

Two read-only reviewers (no file changed, nothing run). Paths under `engine_v2/`. Each finding as reported, condensed;
the disposition of each is in PLAN_Y sec. 10.8.9. The landing numbers are revision 1's (L0..L13); revision 2 renumbers
them S0..S13 (L3 -> S11, L4 -> S3, L5..L8 -> S4..S7, L9 -> S8, L11 -> S9, L10 -> S10).

## Reviewer 1 - the engine mechanisms, L5..L11 (297k tokens)

1. BLOCKER. L9's "a reversal and a breakout on one candle -> the reversal, kept" is not today's behaviour and reverses
   a user decision. `structure/market_structure.py:1434`, `:2531-2536` (a new-cycle breakout drops a pending reversal
   that would confirm ON this candle too); `structure/MARKET_STRUCTURE_SPEC.md:132-135`; pin
   `tests/test_ms_new_cycle_ends_watch.py:157`. With a pullback / continuation-breakout winner both apply today (the
   winner at `:907`, then the pending at `:927` -> `:587`). The priority tie at `:1048` only arises for a reversal vs
   a pullback from the same first candle. (Verified by Claude.)
2. SHOULD-FIX. `zones/structure_lifecycle.py:111-116` asserts the last REVERSAL_WATCH_START's `bos_frozen` equals the
   reversal's (called at `structure/structure_engine.py:207`): a crash on an H1 reversal from a multi-watch set; 0 on
   five windows only because both H1 multi-watch sets fail (`watch_sets.txt:58,78`). (Verified by Claude.)
3. SHOULD-FIX. The knowable edge moving mid-set has no event (sec. 10.6c: H1 821 -> 822, 0.59108 -> 0.59054 while the
   set stays open); edges are written only with an event (`market_structure.py:678-682`, `:1863`).
4. SHOULD-FIX. "13 of 13 reversals unchanged" omits what changes around each reversal: today the reversal winner's
   candles are a frozen back-fill (`:896-897`) and its apply row is stepped already in REVERSAL (`:927`; spec
   `:180-184`); as ordinary anchors they get range updates and `range_sync` threshold updates (`:554`, `:1704`),
   PULLBACK <-> PULLBACK_RANGE (`:556-564`), a range candidate (`:935-956`, `:1114`), the raw CTS update and a
   proximity confirmation (`:568-583`).
5. SHOULD-FIX. L10's rule and its "3 of 242" presuppose L11's undecided design: `anchor_overlap.py:52-55` reads later
   first candles against the winner's threshold as of candle i; the user's set rule needs a close beyond the tracker.
   The headline case (M15 2025-12-22 14:45 -> 15:00) is in the candles of set 2465..2470, where 2467 (close 0.57968 <
   tracker 0.57982) opens no watch (`watch_sets.txt:282-289`).
6. SHOULD-FIX. `anchor_overlap.py` undercounts: a pattern whose first candle is the apply candle is never read
   (`market_structure.py:933`; the script loops `range(i+1, a)`); patterns taking effect after a are dropped; state
   and thresholds are as of i though proximity can start a range inside a back-fill (`:573`, `:2014`); kept range
   look-aheads (`:948-953`) not counted; measured on pre-L8 patterns with reversal winners L9 removes.
7. SHOULD-FIX. The first-breakout routine is outside every L5..L8 count: the spy wraps only `detect_best_for_anchor`
   (`watch_final_rules.py:70-89`); the routine calls the four functions directly
   (`structure/true_first_breakout.py:131-136`) and sets every structure's cycle 0. Its key `(est, prio)` (`:213`)
   ranks the pattern order before the earliest first candle. The plan never says whether `continuous()` etc. are
   rewritten on the evaluator.
8. SHOULD-FIX. L9 alone cannot clear cuts H1 897-901: REVERSAL_CANDIDATE keeps `idx` = the first candle;
   `replay_viewer/export_tape.py:12,44-45` draws the mark at `ev.idx`; `multitf/sub_structure_pool.py:101-106` clips
   by `ev.idx`.
9. SHOULD-FIX. Data edge, expiry, quiescence: `expires_idx = min(i + range_max_k, effective_end)` (`:748`) + the
   assertion at `:595-596` fires for a watch still pending on the run's last candle; a set can outlive one watch's
   expiry; the evaluator's cap is a fixed +5, the MS's horizon `range_max_k` (`:272`, `:864`);
   `_should_stop_after_cts` (`:528`) reads the removed state.
10. SHOULD-FIX. A close-break that opens no watch outside a set is unspecified (sec. 10.6b: no watch, the BOS updates
    at once); REVERSAL_WATCH_START is per close-break today (`:752`), not per watch.
11. NOTE. `pending_reversal_*` are output columns (`market_structure.py:2350-2360`), listed in
    `multitf/entity_df_mutation.py:97-100` and `structure/unified_probe.py:114-117`; `_check_invariants_df` and
    `charting/export_plotly.py:1586` read the watch columns; `ended_watch_pattern_anchor_idx` (`:2541`) is singular.
12. NOTE. "wait = 2 of its conditions hold" is true only for `continuous`; the two-candle patterns wait on an XOR
    (`patterns/structure_patterns.py:432,546,630`) or `(not cand1_valid_alt) and cand2_valid_alt` (`:457`). The counts
    are right (the script calls the real functions).
13. NOTE. L8 can switch itself off: a missing column defaults (`structure_patterns.py:95-99`);
    `features/candles_v2.py:319-321` writes `vol_dir` 0 when there is no volume.
14. NOTE. L5 moves cross-limit break moments (`patterns/cross_limit_watch.py:65`).
15. NOTE. Suites L9 invalidates: `test_ms_reversal_on_expiry` (monkeypatches `detect_best_for_anchor`),
    `test_ms_new_cycle_ends_watch`, `test_ms_invariant_watch_identity`, `test_ms_stop_after_cts`,
    `test_ms_reversal_terminal`, `test_plan_x_reversal_candidate_pattern`, `test_ms_bounded_equals_truncated`.

Checked and fine: the caller list and its line numbers; status is read only through `_apply_idx`; the counts 74 / 122 /
91 / 67 match the totals file; the script's model of each rule matches the code; reversals ARE read on every
back-filled candle (`:583` -> `:793`), breakouts and pullbacks are not; watches in state NONE are unreachable;
snapshot / restore work if the set lives in `self.state`. Sound as written: L5..L8 (with 7, 12, 13).

## Reviewer 2 - the user's rules and the check, L0..L4, L12, L13 (353k tokens)

1. BLOCKER. L3's "final" is not well-posed. `structure/unified_probe.py:123-131, 646-652, 682-688`: Phase 2 also
   finalizes `no_retrace` at the probe's OWN cycle-0 CTS_CONFIRMED, and `reversal_in_probe`. Sub 0: CTS_CONFIRMED c0 at
   M15 802, 2nd CTS at 1020, so a probe bounded at any k in 802..1019 returns `no_retrace`, finalize 802. A probe
   bounded at k is always "finalized" (`:390-392, 606-609`); `fc_probe_live.py` drops `finalize_idx` in that mode and
   its output holds 1 probe, not 5. The code's bound is the parent CTS ANCHOR
   (`multitf/first_confluence_trigger.py:6-11, 84`). The user's words fit both readings ("wait for either 2 CTS or CTS
   confirmed"). (Verified by Claude: the four conditions and the finalize candidates.)
2. SHOULD-FIX. L9 cannot clear its own cuts while the tape change waits for L12 (`replay_viewer/export_tape.py:44-45,
   181-184`); trigger records must reach the tape in L0 (10.8.2 said both "L0" and "from L1").
3. SHOULD-FIX. L3 depends on L5..L9: Phase 2 is a bounded MS run (`unified_probe.py:550-567`); at its edge an
   unfinished reversal pattern is not found (`market_structure.py:793-795`); `_bos0_inner_at_start` reads up to 5
   candles past the bound (`unified_probe.py:367-370`).
4. SHOULD-FIX. L3 leaves the record undefined while the probe runs: a pending trigger is an `unresolved` row today
   (`multitf/lifecycle_sweep.py:280-282`); `TriggerRecord` needs probe fields and `seq` at creation (`:399-416`); the
   probe cache is "first to finalize is the truth" (`multitf/entity_df_mutation.py:637-647`).
5. SHOULD-FIX. L4: "ask at every CTS move" reproduces the MS's read, not what a cut run draws: `select_ic` also reads
   `ic_reference(evaluated_at)` (`zones/fib_tracker.py:483-495`); the drawn POI uses `evaluated_at=lifecycle_cap`, the
   structure's END (`zones/poi_zones.py:996-999, 1025`). Both reference-window changes fall on CTS_UPDATED (2841, 3027).
6. SHOULD-FIX. L4's reader table misses three asserts: `multitf/proximity_overlay.py:135`,
   `pipeline/orchestrator.py:930-934`, `zones/zone_proximity.py:936-940` (+ `_parent_rungs`, `:816-836`).
7. SHOULD-FIX. 10.8.2 (c) is not removed by L2 / L3: FIRE is queued at `t.trigger_idx` (`lifecycle_sweep.py:213`); the
   save's unresolved CSV has parent sid 1 triggers at 2815 / 2995 / 3283 / 3487 against floor 3611 (all collapsed).
8. SHOULD-FIX. The gate rests on one window's hourly audit; `sample` omits the trend-side forming patterns, records'
   `start_idx` and sub ends; `export_tape.py:42-43` hard-codes the window name.
9. SHOULD-FIX. L13 cannot pass if L11 slips: cuts 651, 747, 1038 remain.
10. SHOULD-FIX. Sec. 7.1 D6 is wider than the check (fib and WVMI lifecycles, ranges / market state, proximity
    triggers, imbalance fills); undetectable after all landings: stamps that are too LATE, artefacts both runs share,
    anything inside an hour if the M15 probe fails.
11. SHOULD-FIX. L8's default differs from the user's literal words (the strict reading); the `one_maru_opposite`
    second-candle rule is Claude's and was not listed as open.
12. SHOULD-FIX. Stable IDs: the sub ID is sound (the pool key, `lifecycle_sweep.py:348`); events drop the cycle
    (`export_tape.py:177`) and two watches ending on one candle collide; `POI@IC` collides if a pick goes A -> B -> A
    (unverified that it occurs); a trigger record needs its parent (sid, cycle); elements already carry an integer
    `id` (`export_tape.py:317-318`).
13. NOTE. L12: the feedback validator and the scenario loader accept only `{kind, save, m15}`
    (`replay_viewer/casebook.py:201-203`, `scenario.py:275`); a run tape needs the engine commit in its cache key; an
    `--m15` cut fails `build_tape`'s hour assertion (`export_tape.py:288-290`).
14. NOTE. L13: the nine `stage2-*` cases show S_X1's look-ahead and their text cannot be edited; after L4 the label
    "M15 sub 3 c2 POI" is ambiguous (`scenario.py:97`) in two cases.
15. NOTE. Numbers: every figure in 10.8 matches its source, except: 13 reversals (`watch_sets.txt`, lens events) vs 14
    (`anchor_overlap.txt`, incl. the probes' runs); "five running probes" - only one replayed; L1's pin is an identity
    (`lifecycle_sweep.py:344`).
16. NOTE. Marked open, arguably answered by "in all instances where candle patterns are being used, we should apply
    all this": L10's earlier pattern still forming, the first-breakout tie order. The tracker: the user asked for
    "idx and threshold"; L9 logged a value only.

Sound as written: L2; L1 with 7; L0's design with 8 and 12 (the pick hand-over is patchable:
`structure/structure_engine.py:10, 151`).
