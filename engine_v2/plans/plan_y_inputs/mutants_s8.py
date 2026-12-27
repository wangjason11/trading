"""Mutants of PLAN_Y stage 2 S8 (2026-12-26): the reversal WATCH SETS - a close beyond the BOS edge opens a watch that
locks the edge, the tracker follows the wicks, a later candle closing beyond the tracker opens its own watch, the
first success reverses on its candle (the earliest-started watch, then the pattern order), a failed watch drops its
lock on the candle it fails; + the readers (the pool's clip, the cross-fib limit's check, the tape, the check).

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s8.py --out DIR

Result on the S8 build (2026-12-26): 70 mutants - 66 KILLED on the first run; 2 more KILLED after two tests were added
(`released_edge_is_the_last_lock`: three watches, the first lock released -> the SECOND lock;
`the_reversals_winning_lock_is_the_first_lock`: the real terminal apply's `winning_lock`); 2 EQUIVALENT:
  * `a_reversal_in_the_barrier_step_is_not_terminal` - after a reversal the set is empty, so the per-watch assertion
    passes and the row is written either way: the early return changes nothing;
  * `tape_gives_every_decided_watch_the_winners_pattern` - `won_by` is keyed by the winning watch's first candle, which
    no other watch of that structure shares, so the `outcome == "reversed"` guard never decides (run in the working
    tree against the viewer's test files: the runner's copies hold no save, so those files fail in every copy).

After the S8 landing review's fixes (2026-12-26; the 70 again + the review's four survivors = 74): 70 KILLED, 4 survive -
the two above, and
  * `limit_check_takes_any_watch_of_the_sid` - EQUIVALENT since the review's stricter guard: `still_open` keeps only
    the watches whose `REVERSAL_WATCH_END` is on the reversal's candle, and only the last set's watches can end
    there (an earlier set is empty before the next one opens), so the same-set filter no longer decides;
  * `winner_detected_against_the_knowable_edge` - NOT equivalent, NOT killed: the line only looks up the winning
    pattern's event (its name, its deciding candle), and the assert on the next line turns any other answer into a
    crash. `one_maru_continuous` / `one_maru_opposite` do read the lock past the first candle's close (the share of
    its body beyond it, the second candle's tail), so the two locks CAN give different answers - but no test reaches
    such a case: 0 of 47 later-watch reversals in 9,000 random series, 0 in two hand-built grids (the earlier-started
    watch confirms on the same candle and wins first). The DECISION - each watch read against its own lock - is
    pinned (`open_watches_read_against_the_knowable_edge`, `own_watch_read_against_the_edge`: KILLED). An open pin.
Of the review's four, three are KILLED by its real-candle tests (`candidate_names_the_winner_as_the_set_start`,
`candidate_expiry_counted_from_the_set_start`, `watch_end_set_start_right_only_when_superseded`).

After the user's three answers to the review's corners (2026-12-26: fail first; no watch where no pattern can start;
a pullback and a reversal on one candle always both written): the mutants of the removed lines are gone
(`first_candle_never_released`, `release_reads_nothing_in_state_none`, the four `case_b_*`) and nine are added for
the new lines (`first_watch_*`, `no_pattern_close_break_*`, `fail_first_*`, `limit_guard_takes_a_watch_that_failed`).
Result (`mutants_s8_after_corners.txt`): 77 mutants, 73 KILLED - all nine new ones - and the same 4 survive (the three
EQUIVALENT ones and the open pin above). `limit_guard_takes_a_watch_that_failed_on_the_reversals_candle` SURVIVED the
first run only because its killers, the corner tests, read their candles from `plans/` (a mutation copy holds none):
the candles moved to `tests/_s8_corner_candles.py`, and it is KILLED.

Re-run 2026-12-26 with the trend-side watch sets (S9) ON by default (`mutants_s8_default.txt`): 77 mutants, 73 KILLED,
the same 4 survive. Four anchors had become ambiguous with the S9 build (its trend-side rows repeat the reversal
watch's `expires_idx` line and the tape's two watch lines) and were re-anchored on the reversal watch's own text:
`watch_expiry_clamped_at_the_data_edge`, `watch_expiry_one_candle_short`, `tape_decides_a_watch_at_its_own_candle`,
`tape_watch_without_its_outcome` - all four KILLED.
"""
MS = "engine_v2/structure/market_structure.py"
POOL = "engine_v2/multitf/sub_structure_pool.py"
LIFE = "engine_v2/zones/structure_lifecycle.py"
EDM = "engine_v2/multitf/entity_df_mutation.py"
EF = "engine_v2/structure/event_fields.py"
TAPE = "engine_v2/replay_viewer/export_tape.py"
CHECK = "engine_v2/replay_viewer/check_tape.py"

BEYOND = "        return a < b if self.struct_direction == 1 else a > b\n"
FIRST = "                self._open_watch(i, lock=bos)\n                st.watch_tracker, st.watch_tracker_idx = wick, int(i)\n"
FIRST_IF = "            if self._beyond_bos(close, bos) and st.state != MarketState.NONE and any(\n                    v != FAIL for v in self._watch_statuses(i, bos, i).values()):\n"
NO_PATTERN = '                st.bos_threshold = wick\n                self._emit_bos_threshold_updated(i, wick, meta={"prev": bos, "reason": "close_break_no_pattern"})\n'
FAIL_FIRST = "        if any(SUCCESS in self._watch_statuses(s, lock, i).values() for s, lock in st.watch_set):\n            self._release_failed_watches(i)\n"
READ_OPEN = "            won = next((p for p, s in self._watch_statuses(start, lock, i).items() if s == SUCCESS), None)\n"
LOOP = "        for start, lock in st.watch_set:\n" + READ_OPEN
CAND_IDX = '                    idx=int(start),\n                    category="STRUCTURE",\n                    type="REVERSAL_CANDIDATE",\n                    price=float(st.reversal_bos_th_frozen),\n'
CAND_FROZEN = '                        "bos_frozen": float(st.reversal_bos_th_frozen),\n                        "expires_idx": int(start) + int(self.range_max_k),\n'
ENDS = '                self._emit_watch_end(i, s2, lock2, "reversed" if s2 == start else "closed")\n'
OWN_IF = "        if (self._beyond_bos(close, tracker) and st.state != MarketState.NONE\n                and any(v != FAIL for v in self._watch_statuses(i, tracker, i).values())):\n"
OWN = OWN_IF + "            self._open_watch(i, lock=tracker)\n"
TRACK = "        if self._beyond_bos(wick, tracker):\n            st.watch_tracker, st.watch_tracker_idx = wick, int(i)\n"
TAIL = TRACK + "        self._release_failed_watches(i)\n        return False\n"
KEPT = "                if any(v != FAIL for v in self._watch_statuses(s, lock, i).values())]\n"
NEW_EDGE = "        new_edge = float(kept[0][1]) if kept else float(st.watch_tracker)\n"
REASON = '"reason": "watch_lock_released" if kept else "watch_set_failed",\n'
SYNC = "        st.reversal_watch_start_idx = int(st.watch_set[0][0])\n        st.reversal_bos_th_frozen = float(st.watch_set[0][1])\n"
SET_START = "        if not st.watch_set:\n            st.watch_set_start_idx = int(i)\n"
EXP_PRE = '                    "bos_frozen": float(lock),\n'    # the REVERSAL watch's row (the S9 trend-side row repeats the next line)
EXPIRES = EXP_PRE + '                    "expires_idx": int(i) + int(self.range_max_k),\n'
STEP = "        if self._bos_barrier_step(i):\n            # write row after terminal apply state updates\n            self._write_df_row(i)\n            return\n"
OPEN_AT_EXPIRY = "        assert all(int(i) < s + int(self.range_max_k) for s, _ in st.watch_set), (\n"
SUPER = "        for s, lock in st.watch_set:\n            self._emit_watch_end(apply_idx, s, lock, \"superseded\")\n        self._clear_reversal_watch()\n        return meta\n"
WIN_LOCK = '                    "winning_lock": next((float(lock) for s, lock in st.watch_set if s == int(ev.start_idx)), None),\n                },\n            )\n            self._clear_reversal_watch()\n'
QUIET = "        if st.reversal_watch_active:\n            return False\n"
ROW = '        out["watch_tracker"][i] = float(st.watch_tracker) if st.watch_tracker is not None else float("nan")\n        out["watch_tracker_idx"][i] = int(st.watch_tracker_idx) if st.watch_tracker_idx is not None else -1\n'
CLEAR = "        st.watch_set = []\n        st.watch_set_start_idx = None\n        st.watch_tracker = None\n        st.watch_tracker_idx = None\n"
FAILED_END = '                self._emit_watch_end(i, s, lock, "failed")\n'

MUT = [
    # ---- opening the first watch
    ("beyond_includes_equal", MS, BEYOND, "        return a <= b if self.struct_direction == 1 else a >= b\n"),
    ("first_watch_locked_on_its_wick", MS, FIRST, FIRST.replace("lock=bos", "lock=wick")),
    ("first_tracker_is_the_edge", MS, FIRST, FIRST.replace("= wick, int(i)", "= bos, int(i)")),
    ("first_tracker_candle_off_by_one", MS, FIRST, FIRST.replace("= wick, int(i)", "= wick, int(i) - 1")),
    ("first_watch_opens_though_no_pattern_can_start", MS, FIRST_IF, "            if self._beyond_bos(close, bos) and st.state != MarketState.NONE:\n"),
    ("first_watch_opens_in_state_none", MS, FIRST_IF, FIRST_IF.replace(" and st.state != MarketState.NONE", "")),
    ("first_watch_read_against_its_wick", MS, FIRST_IF, FIRST_IF.replace("(i, bos, i)", "(i, wick, i)")),
    ("no_pattern_close_break_holds_the_edge", MS, NO_PATTERN, "                pass\n"),
    ("no_pattern_close_break_moves_to_the_close", MS, NO_PATTERN, NO_PATTERN.replace("st.bos_threshold = wick", "st.bos_threshold = close")),
    ("no_pattern_close_break_reads_as_a_wick_probe", MS, NO_PATTERN, NO_PATTERN.replace("close_break_no_pattern", "probe_no_break")),
    # ---- fail first: a watch failing on the reversal candle gives up its lock before the reversal is written
    ("fail_first_off", MS, FAIL_FIRST, ""),
    ("fail_first_on_a_waiting_pattern", MS, FAIL_FIRST, FAIL_FIRST.replace("SUCCESS in", "WAIT in")),
    # ---- (1) reading the open watches
    ("open_watches_read_against_the_knowable_edge", MS, READ_OPEN, READ_OPEN.replace("(start, lock, i)", "(start, float(st.reversal_bos_th_frozen), i)")),
    ("latest_started_watch_wins", MS, LOOP, LOOP.replace("in st.watch_set:", "in list(reversed(st.watch_set)):")),
    ("last_pattern_in_order_wins", MS, READ_OPEN, READ_OPEN.replace("self._watch_statuses(start, lock, i).items()", "reversed(list(self._watch_statuses(start, lock, i).items()))")),
    ("a_waiting_pattern_reverses", MS, READ_OPEN, READ_OPEN.replace("if s == SUCCESS", "if s in (SUCCESS, WAIT)")),
    ("candidate_stamped_on_the_deciding_candle", MS, CAND_IDX, CAND_IDX.replace("idx=int(start)", "idx=int(i)")),
    ("candidate_price_is_the_winning_lock", MS, CAND_IDX, CAND_IDX.replace("price=float(st.reversal_bos_th_frozen)", "price=float(lock)")),
    ("candidate_barrier_is_the_winning_lock", MS, CAND_FROZEN, CAND_FROZEN.replace("float(st.reversal_bos_th_frozen)", "float(lock)")),
    ("candidate_apply_is_its_first_candle", MS, '                        "apply_idx": int(i),\n', '                        "apply_idx": int(start),\n'),
    ("candidate_winning_lock_is_the_edge", MS, '                        "winning_lock": float(lock),\n', '                        "winning_lock": float(st.reversal_bos_th_frozen),\n'),
    ("every_watch_ends_reversed", MS, ENDS, ENDS.replace('"reversed" if s2 == start else "closed"', '"reversed"')),
    ("ends_swapped", MS, ENDS, ENDS.replace("s2 == start", "s2 != start")),
    ("only_the_winner_gets_an_end", MS, "            for s2, lock2 in st.watch_set:\n" + ENDS, "            for s2, lock2 in [w for w in st.watch_set if w[0] == start]:\n" + ENDS),
    # ---- (2) a later candle's own watch
    ("own_watch_on_a_wick_beyond_the_tracker", MS, OWN_IF, OWN_IF.replace("self._beyond_bos(close, tracker)", "self._beyond_bos(wick, tracker)")),
    ("own_watch_on_a_close_beyond_the_edge", MS, OWN_IF, OWN_IF.replace("self._beyond_bos(close, tracker)", "self._beyond_bos(close, float(st.bos_threshold))")),
    ("own_watch_in_state_none", MS, OWN_IF, OWN_IF.replace(" and st.state != MarketState.NONE", "")),
    ("own_watch_though_failed_at_once", MS, OWN_IF, OWN_IF.replace("any(v != FAIL for v in self._watch_statuses(i, tracker, i).values())", "True")),
    ("own_watch_read_against_the_edge", MS, OWN_IF, OWN_IF.replace("(i, tracker, i)", "(i, float(st.bos_threshold), i)")),
    ("own_watch_locked_on_its_wick", MS, OWN, OWN.replace("lock=tracker", "lock=wick")),
    ("own_watch_locked_on_the_edge", MS, OWN, OWN.replace("lock=tracker", "lock=float(st.bos_threshold)")),
    # ---- (3) the tracker, (4) the release
    ("tracker_follows_the_close", MS, TRACK, TRACK.replace("self._beyond_bos(wick, tracker)", "self._beyond_bos(close, tracker)")),
    ("tracker_takes_every_wick", MS, TRACK, TRACK.replace("if self._beyond_bos(wick, tracker):", "if True:")),
    ("tracker_never_moves", MS, TRACK, TRACK.replace("if self._beyond_bos(wick, tracker):", "if False:")),
    ("tracker_keeps_its_candle", MS, TRACK, TRACK.replace("= wick, int(i)", "= wick, st.watch_tracker_idx")),
    ("no_release_after_the_first_candle", MS, TAIL, TRACK + "        return False\n"),
    ("a_pending_only_watch_is_released", MS, KEPT, KEPT.replace("any(v != FAIL", "any(v not in (FAIL, PENDING)")),
    ("release_reads_the_candle_before", MS, KEPT, KEPT.replace("(s, lock, i)", "(s, lock, i - 1)")),
    ("released_edge_is_always_the_tracker", MS, NEW_EDGE, "        new_edge = float(st.watch_tracker)\n"),
    ("released_edge_is_the_last_lock", MS, NEW_EDGE, NEW_EDGE.replace("kept[0][1]", "kept[-1][1]")),
    ("release_reasons_swapped", MS, REASON, '"reason": "watch_set_failed" if kept else "watch_lock_released",\n'),
    ("a_failed_watch_ends_closed", MS, FAILED_END, FAILED_END.replace('"failed"', '"closed"')),
    ("a_failed_watch_gets_no_end", MS, FAILED_END, "                pass\n"),
    # ---- the set's state
    ("knowable_edge_is_the_last_lock", MS, SYNC, SYNC.replace("float(st.watch_set[0][1])", "float(st.watch_set[-1][1])")),
    ("watch_start_is_the_last_watch", MS, SYNC, SYNC.replace("int(st.watch_set[0][0])", "int(st.watch_set[-1][0])")),
    ("set_start_moves_with_every_watch", MS, SET_START, "        if True:\n            st.watch_set_start_idx = int(i)\n"),
    ("watch_expiry_clamped_at_the_data_edge", MS, EXPIRES, EXP_PRE + '                    "expires_idx": min(int(i) + int(self.range_max_k), self._effective_end),\n'),
    ("watch_expiry_one_candle_short", MS, EXPIRES, EXP_PRE + '                    "expires_idx": int(i) + int(self.range_max_k) - 1,\n'),
    ("clear_keeps_the_tracker", MS, CLEAR, "        st.watch_set = []\n        st.watch_set_start_idx = None\n"),
    ("tracker_columns_swapped_off", MS, ROW, ROW.replace('float(st.watch_tracker) if st.watch_tracker is not None else float("nan")', 'float("nan")')),
    ("tracker_candle_column_off", MS, ROW, ROW.replace("int(st.watch_tracker_idx) if st.watch_tracker_idx is not None else -1", "-1")),
    # ---- the step around the set
    ("a_reversal_in_the_barrier_step_is_not_terminal", MS, STEP, "        self._bos_barrier_step(i)\n"),
    ("a_watch_may_stay_open_at_its_expiry", MS, OPEN_AT_EXPIRY, OPEN_AT_EXPIRY.replace("int(i) < s", "int(i) <= s")),
    ("a_watch_must_end_a_candle_early", MS, OPEN_AT_EXPIRY, OPEN_AT_EXPIRY.replace("int(i) < s + int(self.range_max_k)", "int(i) < s + int(self.range_max_k) - 1")),
    ("a_new_cycle_ends_only_the_first_watch", MS, SUPER, SUPER.replace("for s, lock in st.watch_set:", "for s, lock in st.watch_set[:1]:")),
    ("a_new_cycle_ends_the_watches_as_failed", MS, SUPER, SUPER.replace('"superseded"', '"failed"')),
    ("a_new_cycle_keeps_the_set", MS, SUPER, SUPER.replace("        self._clear_reversal_watch()\n", "")),
    ("the_reversal_keeps_the_set", MS, WIN_LOCK, WIN_LOCK.replace("            self._clear_reversal_watch()\n", "")),
    ("the_reversals_winning_lock_is_the_first_lock", MS, WIN_LOCK, WIN_LOCK.replace("next((float(lock) for s, lock in st.watch_set if s == int(ev.start_idx)), None)", "float(st.watch_set[0][1])")),
    ("an_open_watch_is_quiescent", MS, QUIET, "        if False:\n            return False\n"),
    # ---- the readers
    ("pool_clips_a_candidate_by_its_first_candle", POOL, '        return int(ev.meta["apply_idx"])\n', "        return int(ev.idx)\n"),
    ("limit_check_takes_any_watch_of_the_sid", LIFE, 'if int(w.meta["set_start_idx"]) == int(watches[-1].meta["set_start_idx"])]', "if True]"),
    ("limit_guard_takes_a_watch_that_failed_on_the_reversals_candle", LIFE, '\n                  and ends[int(w.idx)].meta["outcome"] != "failed"]', "]"),
    ("limit_check_takes_the_first_set_of_the_sid", LIFE, 'int(w.meta["set_start_idx"]) == int(watches[-1].meta["set_start_idx"])', 'int(w.meta["set_start_idx"]) == int(watches[0].meta["set_start_idx"])'),
    ("watch_end_first_candle_not_shifted_as_a_pattern_anchor", EF, '"REVERSAL_WATCH_END"', '"REVERSAL_WATCH_END_"'),
    ("tape_marks_the_candidate_of_a_new_save", TAPE, "    not_a_mark = CANDIDATE if watch_sets else WATCH\n", "    not_a_mark = WATCH\n"),
    ("tape_marks_every_watch_row_of_an_old_save", TAPE, "    not_a_mark = CANDIDATE if watch_sets else WATCH\n", "    not_a_mark = CANDIDATE\n"),
    ("tape_gives_every_decided_watch_the_winners_pattern", TAPE, 'if outcome == "reversed" else None', 'if outcome else None'),
    ("tape_decides_a_watch_at_its_own_candle", TAPE, 'reversal watch", end_k=None if end_idx is None else to_k(end_idx),', 'reversal watch", end_k=None if end_idx is None else to_k(int(r.idx)),'),
    ("tape_watch_without_its_outcome", TAPE, "                           outcome=outcome, outcome_pattern=won_by", "                           outcome=None, outcome_pattern=won_by"),
    ("check_reads_an_outcome_a_step_late", CHECK, 'e.get("end_k") is not None and e["end_k"] <= k:', 'e.get("end_k") is not None and e["end_k"] < k:'),
    ("check_reads_an_outcome_before_its_step", CHECK, 'e.get("end_k") is not None and e["end_k"] <= k:', 'e.get("end_k") is not None:'),
    ("check_ignores_the_winners_pattern", CHECK, '[e["end_k"], e["outcome"], e.get("outcome_pattern")]', '[e["end_k"], e["outcome"]]'),
    # the S8 landing review's four survivors (2026-12-26; killed by the real-candle multi-watch tests it added)
    ("winner_detected_against_the_knowable_edge", MS, "ev = self._bp.detect_best_for_anchor(start, -sd, lock)", "ev = self._bp.detect_best_for_anchor(start, -sd, float(st.reversal_bos_th_frozen))"),
    ("candidate_names_the_winner_as_the_set_start", MS, '                        "winning_lock": float(lock),\n                        "set_start_idx": int(st.watch_set_start_idx),\n', '                        "winning_lock": float(lock),\n                        "set_start_idx": int(start),\n'),
    ("candidate_expiry_counted_from_the_set_start", MS, '                        "expires_idx": int(start) + int(self.range_max_k),\n', '                        "expires_idx": int(st.watch_set_start_idx) + int(self.range_max_k),\n'),
    ("watch_end_set_start_right_only_when_superseded", MS, '                    "outcome": outcome,\n                    "structure_id": int(st.structure_id),\n                    "struct_direction": int(self.struct_direction),\n                    "set_start_idx": int(st.watch_set_start_idx),\n', '                    "outcome": outcome,\n                    "structure_id": int(st.structure_id),\n                    "struct_direction": int(self.struct_direction),\n                    "set_start_idx": int(st.watch_set_start_idx) if outcome == "superseded" else int(start),\n'),
]
