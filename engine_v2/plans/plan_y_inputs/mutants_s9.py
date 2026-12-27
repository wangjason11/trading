"""Mutants of PLAN_Y stage 2 S9 (2026-12-26): the TREND-SIDE watch sets behind the switch `TREND_WATCH_SETS` - a close
beyond the range's breakout bound opens a watch that holds the bound, the tracker follows the wicks, a later candle
closing beyond the tracker opens its own watch, the first success IS the breakout on its candle (the earliest-started
watch, then the pattern order; a watch failing on that candle gives up its lock first), a failed watch drops its lock
on the candle it fails; the scan asks no breakout from an active range; a frozen step still reads the trend side.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s9.py --out DIR

The switch is ON by default since 2026-12-26 (the user's yes), so every test of a whole run can kill a mutant of the
rule; `switch_default_off` (was `switch_default_on`) is killed by the switch's own test and the re-pinned ones. The
tape mutants at the end (the trend-side watch as one mark) are for `tests/test_replay_viewer_tape.py`.

Result 2026-12-26 (`mutants_s9.txt`): 71 mutants, 69 KILLED; 2 survive, both equivalent - `breakout_step_stays_frozen`
(a breakout always ends the range, so the rest of its candle's step is the same frozen or live) and
`trend_expiry_assert_off` (an assert guarding an invariant). The first run left 8: five tests were added for six of them.

Re-run 2026-12-26 with the switch ON by default (`mutants_s9_default.txt`): 71 mutants, 69 KILLED, the same 2 survive.
"""
MS = "engine_v2/structure/market_structure.py"
EF = "engine_v2/structure/event_fields.py"
TAPE = "engine_v2/replay_viewer/export_tape.py"

BEYOND = "        return a > b if self.struct_direction == 1 else a < b\n"
STAT = "        return {p: self._bp.status_at(p, start, self.struct_direction, lock, k) for p in PATTERN_ORDER}\n"
FIRST_IF = "                if any(v != FAIL for v in self._trend_statuses(i, edge0, i).values()):\n"
FIRST = ("                    self._open_trend_watch(i, lock=edge0)\n"
         "                    st.trend_watch_tracker, st.trend_watch_tracker_idx = wick, int(i)\n"
         "                    return edge0, None\n")
NO_PATTERN = '                return wick, {"reason": "close_break_no_pattern", "prev": float(edge0)}\n'
PROBE = "            return (wick if self._beyond_trend(wick, edge0) else edge0), None\n"
OWN_IF = ("        if self._beyond_trend(close, tracker) and any(\n"
          "                v != FAIL for v in self._trend_statuses(i, tracker, i).values()):\n")
OWN = OWN_IF + "            self._open_trend_watch(i, lock=tracker)\n"
TRACK = ("        if self._beyond_trend(wick, tracker):\n"
         "            st.trend_watch_tracker, st.trend_watch_tracker_idx = wick, int(i)\n")
KEPT = "                if any(v != FAIL for v in self._trend_statuses(s, lock, i).values())]\n"
FAILED_END = '                self._emit_trend_watch_end(i, s, lock, "failed")\n'
NEW_EDGE = "        new_edge = float(kept[0][1]) if kept else float(st.trend_watch_tracker)\n"
REASON = '        why = {"reason": "watch_lock_released" if kept else "watch_set_failed", "prev": float(edge0),\n'
RELEASE_CLEAR = "        st.trend_watch_set = kept\n        if not kept:\n            self._clear_trend_watch()\n"
FAIL_FIRST = "            edge1, why = self._release_failed_trend_watches(i, edge0)\n            if edge1 != edge0:\n"
FF_TH = "                if st.cts_threshold is not None and float(st.cts_threshold) != float(edge1):\n"
FF_FEED = "                                                     feed_fib=False)\n"
FF_SET = "                self._set_trend_edge(i, edge1, why, sync=False)\n"
LOOP = ("        for start, lock in st.trend_watch_set:\n"
        "            won = next((p for p, s in self._trend_statuses(start, lock, i).items() if s == SUCCESS), None)\n")
ENDS = ('                self._emit_trend_watch_end(i, s2, lock2, "broke_out" if s2 == start else "closed",\n'
        "                                           pattern=ev.name if s2 == start else None)\n")
WIN_CLEAR = "            self._clear_trend_watch()\n            # The breakout's recorded threshold"
WIN_TH = ('            st.winner_break_th = (float(st.cts_threshold) if st.cts_phase == "CONFIRMED" and st.cts_threshold is not None\n'
          "                                  else float(lock))\n")
APPLIED = "            st.trend_breakout_applied_idx = int(i)\n            return True\n"
STEP_READ = "        if self.trend_watch_sets and st.range_active and self._trend_watch_read(i):\n"
STEP_LIVE = "                return\n            freeze_range = False\n        elif self.trend_watch_sets and freeze_range and st.range_active:\n"
STEP_FROZEN = "        elif self.trend_watch_sets and freeze_range and st.range_active:\n"
BACKFILL = "                if self.trend_watch_sets and st.trend_breakout_applied_idx == k:\n"
SCAN = "        ev_b = (None if (self.trend_watch_sets and st.range_active)\n"
RANGE_RULE = "        if self.trend_watch_sets:\n            buy = self.struct_direction == 1\n"
RANGE_PB = "            if not trend_side_only:\n                if buy:\n"
ENSURE = "        if self.trend_watch_sets:\n            # S9: the breakout bound is the watch rule's"
DEACT = "        self._end_trend_watches(i, \"superseded\")\n        m = dict(meta or {})\n"
REV_END = '            self._end_trend_watches(apply_idx, "superseded")   # S9: the structure is over\n'
SET_START = "        if not st.trend_watch_set:\n            st.trend_watch_set_start_idx = int(i)\n        st.trend_watch_set.append((int(i), float(lock)))\n"
START_ROW = ('                type="BREAKOUT_WATCH_START",\n                price=float(lock),\n                meta={\n'
             '                    "pattern_anchor_idx": int(i),\n                    "lock": float(lock),\n'
             '                    "expires_idx": int(i) + int(self.range_max_k),\n')
END_ROW = ('                type="BREAKOUT_WATCH_END",\n                price=float(lock),\n                meta={\n'
           '                    "pattern_anchor_idx": int(start),\n')
CLEAR = "        st.trend_watch_set = []\n        st.trend_watch_set_start_idx = None\n        st.trend_watch_tracker = None\n        st.trend_watch_tracker_idx = None\n"
SYNC = "        if sync:\n            self._sync_thresholds_from_range(i)\n"
EXPIRY = "        assert all(int(i) < s + int(self.range_max_k) for s, _ in st.trend_watch_set), (\n"
DEFAULT = 'TREND_WATCH_SETS = os.environ.get("ENGINE_V2_TREND_WATCH_SETS", "1") == "1"\n'
CTOR = "        self.trend_watch_sets = TREND_WATCH_SETS if trend_watch_sets is None else bool(trend_watch_sets)\n"
FEED_KW = "        if feed_fib:\n            self._feed_fib_tracker(\"on_cts_threshold_updated\", self.events[-1], self._resolver_df())\n"

MUT = [
    # ---- the switch
    ("switch_default_off", MS, DEFAULT, DEFAULT.replace('"1") == "1"', '"0") == "1"')),
    ("ctor_ignores_the_argument", MS, CTOR, "        self.trend_watch_sets = TREND_WATCH_SETS\n"),
    # ---- reading a watch
    ("beyond_trend_includes_equal", MS, BEYOND, "        return a >= b if self.struct_direction == 1 else a <= b\n"),
    ("beyond_trend_is_the_other_side", MS, BEYOND, "        return a < b if self.struct_direction == 1 else a > b\n"),
    ("trend_patterns_read_against_the_structure", MS, STAT, STAT.replace("start, self.struct_direction", "start, -self.struct_direction")),
    ("trend_patterns_read_one_candle_ahead", MS, STAT, STAT.replace("lock, k)", "lock, k + 1)")),
    # ---- no set open
    ("first_trend_watch_opens_though_no_pattern_can_start", MS, FIRST_IF, "                if True:\n"),
    ("first_trend_watch_locked_on_its_wick", MS, FIRST, FIRST.replace("lock=edge0", "lock=wick")),
    ("first_trend_tracker_is_the_bound", MS, FIRST, FIRST.replace("= wick, int(i)", "= edge0, int(i)")),
    ("first_trend_tracker_candle_off_by_one", MS, FIRST, FIRST.replace("= wick, int(i)", "= wick, int(i) - 1")),
    ("first_trend_watch_moves_the_bound", MS, FIRST, FIRST.replace("return edge0, None", "return wick, None")),
    ("no_pattern_close_holds_the_bound", MS, NO_PATTERN, "                return edge0, None\n"),
    ("no_pattern_close_moves_without_its_reason", MS, NO_PATTERN, "                return wick, None\n"),
    ("no_pattern_close_moves_to_the_close", MS, NO_PATTERN, NO_PATTERN.replace("return wick,", "return close,")),
    ("wick_probe_holds_the_bound", MS, PROBE, "            return edge0, None\n"),
    ("a_wick_inside_the_range_moves_the_bound", MS, PROBE, "            return wick, None\n"),
    # ---- a set open
    ("own_trend_watch_on_a_close_beyond_the_bound", MS, OWN_IF, OWN_IF.replace("(close, tracker)", "(close, edge0)")),
    ("own_trend_watch_opens_though_no_pattern_can_start", MS, OWN_IF, "        if self._beyond_trend(close, tracker):\n"),
    ("own_trend_watch_read_against_the_bound", MS, OWN_IF, OWN_IF.replace("(i, tracker, i)", "(i, edge0, i)")),
    ("own_trend_watch_locked_on_the_bound", MS, OWN, OWN.replace("lock=tracker", "lock=edge0")),
    ("own_trend_watch_locked_on_its_wick", MS, OWN, OWN.replace("lock=tracker", "lock=wick")),
    ("trend_tracker_does_not_follow", MS, TRACK, TRACK.replace("if self._beyond_trend(wick, tracker):", "if False:")),
    ("trend_tracker_follows_every_wick", MS, TRACK, TRACK.replace("if self._beyond_trend(wick, tracker):", "if True:")),
    ("trend_tracker_candle_off_by_one", MS, TRACK, TRACK.replace("= wick, int(i)", "= wick, int(i) - 1")),
    # ---- a failed watch releases its lock
    ("trend_release_keeps_failed_watches", MS, KEPT, "                if True]\n"),
    ("trend_release_drops_a_waiting_watch", MS, KEPT, KEPT.replace("v != FAIL", "v == SUCCESS")),
    ("trend_failed_watch_ends_closed", MS, FAILED_END, FAILED_END.replace('"failed"', '"closed"')),
    ("trend_released_edge_is_the_last_lock", MS, NEW_EDGE, NEW_EDGE.replace("kept[0][1]", "kept[-1][1]")),
    ("trend_failed_set_holds_the_lock", MS, NEW_EDGE, NEW_EDGE.replace("float(st.trend_watch_tracker)", "float(edge0)")),
    ("trend_release_reasons_swapped", MS, REASON, REASON.replace('"watch_lock_released" if kept else "watch_set_failed"', '"watch_set_failed" if kept else "watch_lock_released"')),
    ("trend_failed_set_not_cleared", MS, RELEASE_CLEAR, RELEASE_CLEAR.replace("if not kept:", "if False:")),
    # ---- the breakout
    ("trend_fail_first_off", MS, FAIL_FIRST, FAIL_FIRST.replace("self._release_failed_trend_watches(i, edge0)", "edge0, None")),
    ("trend_fail_first_writes_no_threshold_row", MS, FF_TH, "                if False:\n"),
    ("trend_fail_first_row_fed_to_the_fib_tracker", MS, FF_FEED, FF_FEED.replace("feed_fib=False", "feed_fib=True")),
    ("trend_fail_first_bound_moved_with_a_fed_sync", MS, FF_SET, FF_SET.replace("sync=False", "sync=True")),
    ("feed_fib_argument_ignored", MS, FEED_KW, FEED_KW.replace("if feed_fib:", "if True:")),
    ("breakout_from_the_latest_started_watch", MS, LOOP, LOOP.replace("in st.trend_watch_set:", "in reversed(st.trend_watch_set):")),
    ("every_watch_of_the_set_ends_broke_out", MS, ENDS, ENDS.replace('"broke_out" if s2 == start else "closed"', '"broke_out"')),
    ("every_watch_of_the_set_ends_closed", MS, ENDS, ENDS.replace('"broke_out" if s2 == start else "closed"', '"closed"')),
    ("closed_watch_names_the_winners_pattern", MS, ENDS, ENDS.replace("pattern=ev.name if s2 == start else None", "pattern=ev.name")),
    ("set_stays_open_after_its_breakout", MS, WIN_CLEAR, "            # The breakout's recorded threshold"),
    ("breakout_recorded_against_the_winners_own_lock", MS, WIN_TH, "            st.winner_break_th = float(lock)\n"),
    ("breakout_candle_not_remembered", MS, APPLIED, "            return True\n"),
    # ---- the per-candle step, the scan, the range
    ("step_never_reads_the_watches", MS, STEP_READ, "        if False:\n"),
    ("breakout_step_stays_frozen", MS, STEP_LIVE, STEP_LIVE.replace("            freeze_range = False\n", "")),
    ("frozen_step_does_not_read_the_trend_side", MS, STEP_FROZEN, "        elif False:\n"),
    ("backfill_goes_on_after_a_watchs_breakout", MS, BACKFILL, "                if False:\n"),
    ("scan_still_picks_a_breakout_from_an_active_range", MS, SCAN, "        ev_b = (None if False\n"),
    ("range_bound_follows_every_wick", MS, RANGE_RULE, RANGE_RULE.replace("if self.trend_watch_sets:", "if False:")),
    ("frozen_step_moves_the_pullback_bound", MS, RANGE_PB, RANGE_PB.replace("if not trend_side_only:", "if True:")),
    ("live_step_holds_the_pullback_bound", MS, RANGE_PB, RANGE_PB.replace("if not trend_side_only:", "if False:")),
    ("pullback_range_expands_the_breakout_bound", MS, ENSURE, ENSURE.replace("if self.trend_watch_sets:", "if False:")),
    ("range_end_leaves_its_watches_open", MS, DEACT, DEACT.replace('self._end_trend_watches(i, "superseded")', "pass")),
    ("range_end_closes_its_watches_failed", MS, DEACT, DEACT.replace('"superseded"', '"failed"')),
    ("reversal_leaves_the_trend_watches_open", MS, REV_END, "            pass\n"),
    ("unfed_sync_of_a_released_lock", MS, SYNC, "        if True:\n            self._sync_thresholds_from_range(i)\n"),
    ("trend_expiry_assert_off", MS, EXPIRY, EXPIRY.replace("int(i) < s + int(self.range_max_k)", "True")),
    # ---- the rows
    ("set_start_is_each_watchs_own_candle", MS, SET_START, SET_START.replace("if not st.trend_watch_set:", "if True:")),
    ("start_row_expiry_off_by_one", MS, START_ROW, START_ROW.replace("int(i) + int(self.range_max_k)", "int(i) + int(self.range_max_k) - 1")),
    ("start_row_price_is_not_the_lock", MS, START_ROW, START_ROW.replace("price=float(lock)", "price=float(self._c[i])")),
    ("end_row_anchor_is_the_deciding_candle", MS, END_ROW, END_ROW.replace("int(start)", "int(i)")),
    ("clear_keeps_the_tracker", MS, CLEAR, CLEAR.replace("        st.trend_watch_tracker = None\n", "")),
    ("clear_keeps_the_set_start", MS, CLEAR, CLEAR.replace("        st.trend_watch_set_start_idx = None\n", "")),
    # ---- the tape: a trend-side watch is one mark, decided on its END row's candle
    ("tape_trend_watch_has_no_event_label", TAPE, '               TREND_WATCH: "BO watch"}', "               }"),
    ("tape_trend_watch_decided_by_its_own_candle", TAPE, '        watch = (owner_of(m), int(m["pattern_anchor_idx"]))\n        end = (int(r.idx), m["outcome"], m.get("pattern")', '        watch = (owner_of(m), int(r.idx))\n        end = (int(r.idx), m["outcome"], m.get("pattern")'),
    ("tape_every_decided_trend_watch_names_a_pattern", TAPE, 'm.get("pattern") if m["outcome"] == "broke_out" else None)', 'm.get("pattern"))'),
    ("tape_no_trend_watch_names_its_pattern", TAPE, 'm.get("pattern") if m["outcome"] == "broke_out" else None)', "None)"),
    ("tape_trend_watch_never_decided", TAPE, "end_idx, outcome, pattern = trend_decided.get((owner, int(r.idx)), (None, None, None))", "end_idx, outcome, pattern = None, None, None"),
    ("tape_trend_watch_is_called_a_reversal_watch", TAPE, 'out[-1].update(label=f"{owner} breakout watch"', 'out[-1].update(label=f"{owner} reversal watch"'),
    ("tape_trend_watch_without_its_outcome", TAPE, "                           outcome=outcome, outcome_pattern=pattern)", "                           outcome=None, outcome_pattern=pattern)"),
    ("watch_rows_have_no_pattern_anchor_role", EF, '                         "BREAKOUT_WATCH_START", "BREAKOUT_WATCH_END")', '                         )'),
]
