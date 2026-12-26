"""Mutants of PLAN_Y stage 2 S4 (2026-12-25): the one real-time pattern evaluator — the pattern order, the watch's
reach, the one confirming-candle test, the success candle, the statuses, the first-success selection, the
first-breakout routine's order.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s4.py

49 / 49 KILLED at S4 (the direction anchors re-pointed at S7's `in_direction`; 47 here since S5: two moved to `mutants_s5.py` with the shape test). Run 1 (50): 46 killed; `success_ignores_last`, `success_reach_from_the_last_candle` and
`success_reach_unbounded` survived (no test asked a status past the watch's last candle, or the success candle of a
reader that stops before it) and got tests; the fourth, `confirm_reach_from_the_last_candle`, is EQUIVALENT
(`mutants_s4_equivalent.py`: run, surviving).
"""
SP = "engine_v2/patterns/structure_patterns.py"
TF = "engine_v2/structure/true_first_breakout.py"

ORDER = 'PATTERN_ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")\n'
REACH = "WATCH_REACH = 5\n"
CONF_RANGE = "        for k in range(int(pattern_end_idx) + 1, min(int(last), self.n_visible - 1) + 1):\n"
CONF_DIR = "            if not in_direction(fwd, direction):\n                continue\n            if str(fwd.candle_type)"    # since S7 (was the candle direction)
CONF_TYPE = '            if str(fwd.candle_type) not in ("normal", "maru"):\n                continue\n            c = float(fwd.c)\n'
CONF_CLOSE = "            if (c >= float(threshold)) if int(direction) == 1 else (c <= float(threshold)):\n                return k\n"
SUCC_END = "            return int(event.end_idx) if int(event.end_idx) <= int(last) else None\n"
SUCC_REACH = "                                    min(int(last), int(event.start_idx) + WATCH_REACH))\n"
CONFIRM = "        conf_idx = self._success_idx(event, int(event.start_idx) + WATCH_REACH)\n"
HOLD_C0 = "        if not in_direction(c0, direction) or not self.check_break(c0, break_threshold, direction):\n            return False\n        if pattern != \"continuous\":\n"
HOLD_MARU = '            return str(c0.candle_type) == "maru"\n        if k == idx:\n'
HOLD_C1 = "        if not in_direction(c1, direction):\n            return False\n        return self._continuous_shape(c0, c1)"
HOLD_SHAPE = "        return self._continuous_shape(c0, c1) is not None\n"      # since S5 (was the shape test written out)
ST_BOUNDS = "        if not idx <= k < self.n_visible:\n"
ST_PENDING = "        if k < idx + PATTERN_CANDLES[pattern] - 1:\n"
ST_PENDING_RET = "            return PENDING if self._first_candles_hold(pattern, idx, direction, break_threshold, k) else FAIL\n"
ST_SUCCESS = "        if self._success_idx(event, k) is not None:\n            return SUCCESS\n"
ST_WAIT = "        if event.status == PatternStatus.FAIL_NEEDS_CONFIRM and k < idx + WATCH_REACH:\n            return WAIT\n"
BEST_WON = "            won_idx = self._success_idx(event, int(idx) + WATCH_REACH)\n"
BEST_KEY = "            if best_key is None or (won_idx, rank) < best_key:\n"
BEST_EVENT = "                best = self._confirm_if_needed(event)\n        return best\n"
CONT_CONFIRM = "                },\n            )\n\n            return self._confirm_if_needed(ev) if do_confirm else ev\n"
DM_CONFIRM = ('"cand2_valid_alt": cand2_valid_alt},\n                )\n'
              "                return self._confirm_if_needed(ev) if do_confirm else ev\n")
TFB_KEY = "            key = (int(est), int(idx), int(prio))\n"

MUT = [
    # ---- the pattern order (same-candle ties)
    ("order_continuous_last", SP, ORDER,
     'PATTERN_ORDER = ("one_maru_opposite", "one_maru_continuous", "double_maru", "continuous")\n'),
    ("order_omc_before_omo", SP, ORDER,
     'PATTERN_ORDER = ("continuous", "one_maru_continuous", "one_maru_opposite", "double_maru")\n'),
    ("order_dm_before_omc", SP, ORDER,
     'PATTERN_ORDER = ("continuous", "one_maru_opposite", "double_maru", "one_maru_continuous")\n'),
    # ---- the watch's reach
    ("reach_4", SP, REACH, "WATCH_REACH = 4\n"),
    ("reach_6", SP, REACH, "WATCH_REACH = 6\n"),
    # ---- the one confirming-candle test
    ("conf_starts_on_the_last_candle", SP, CONF_RANGE,
     "        for k in range(int(pattern_end_idx), min(int(last), self.n_visible - 1) + 1):\n"),
    ("conf_stops_one_early", SP, CONF_RANGE,
     "        for k in range(int(pattern_end_idx) + 1, min(int(last), self.n_visible - 1)):\n"),
    ("conf_reads_past_the_visible_end", SP, CONF_RANGE,
     "        for k in range(int(pattern_end_idx) + 1, min(int(last), len(self.df) - 1) + 1):\n"),
    ("conf_ignores_last", SP, CONF_RANGE,
     "        for k in range(int(pattern_end_idx) + 1, self.n_visible):\n"),
    ("conf_any_direction", SP, CONF_DIR,
     "            if False:\n                continue\n            if str(fwd.candle_type)"),
    ("conf_pinbar_counts", SP, CONF_TYPE,
     '            if str(fwd.candle_type) not in ("normal", "maru", "pinbar"):\n                continue\n            c = float(fwd.c)\n'),
    ("conf_maru_does_not_count", SP, CONF_TYPE,
     '            if str(fwd.candle_type) not in ("normal",):\n                continue\n            c = float(fwd.c)\n'),
    ("conf_close_strictly_beyond", SP, CONF_CLOSE,
     "            if (c > float(threshold)) if int(direction) == 1 else (c < float(threshold)):\n                return k\n"),
    ("conf_close_sides_swapped", SP, CONF_CLOSE,
     "            if (c <= float(threshold)) if int(direction) == 1 else (c >= float(threshold)):\n                return k\n"),
    # ---- the success candle
    ("success_ignores_last", SP, SUCC_END, "            return int(event.end_idx)\n"),
    ("success_strictly_before_last", SP, SUCC_END,
     "            return int(event.end_idx) if int(event.end_idx) < int(last) else None\n"),
    ("success_reach_from_the_last_candle", SP, SUCC_REACH,
     "                                    min(int(last), int(event.end_idx) + WATCH_REACH))\n"),
    ("success_reach_ignores_last", SP, SUCC_REACH,
     "                                    int(event.start_idx) + WATCH_REACH)\n"),
    ("success_reach_unbounded", SP, SUCC_REACH, "                                    int(last))\n"),
    ("continuous_never_confirmed", SP, CONT_CONFIRM, "                },\n            )\n\n            return ev\n"),
    ("continuous_always_confirmed", SP, CONT_CONFIRM,
     "                },\n            )\n\n            return self._confirm_if_needed(ev)\n"),
    ("double_maru_never_confirmed", SP, DM_CONFIRM,
     '"cand2_valid_alt": cand2_valid_alt},\n                )\n                return ev\n'),
    ("double_maru_always_confirmed", SP, DM_CONFIRM,
     '"cand2_valid_alt": cand2_valid_alt},\n                )\n                return self._confirm_if_needed(ev)\n'),
    # ---- the first candles of a pattern that is still forming
    ("hold_first_candle_any_direction", SP, HOLD_C0,
     "        if not self.check_break(c0, break_threshold, direction):\n            return False\n        if pattern != \"continuous\":\n"),
    ("hold_first_candle_no_break_needed", SP, HOLD_C0,
     "        if not in_direction(c0, direction):\n            return False\n        if pattern != \"continuous\":\n"),
    ("hold_two_candle_first_not_a_maru", SP, HOLD_MARU, "            return True\n        if k == idx:\n"),
    ("hold_second_candle_any_direction", SP, HOLD_C1,
     "        if False:\n            return False\n        return self._continuous_shape(c0, c1)"),
    ("hold_shape_always_possible", SP, HOLD_SHAPE, "        return True\n"),
    # `hold_shape_needs_a_pinbar_first` / `hold_shape_second_maru_counts`: the shape test moved into
    # `_continuous_shape` with S5 - they are `mutants_s5.py`'s `shape_first_pinbar_only` / `shape_second_maru_is_3`
    # ---- the status
    ("status_no_bounds", SP, ST_BOUNDS, "        if False:\n"),
    ("status_k_past_the_visible_end", SP, ST_BOUNDS, "        if not idx <= k <= self.n_visible:\n"),
    ("status_pending_one_candle_longer", SP, ST_PENDING, "        if k < idx + PATTERN_CANDLES[pattern]:\n"),
    ("status_pending_one_candle_shorter", SP, ST_PENDING, "        if k < idx + PATTERN_CANDLES[pattern] - 2:\n"),
    ("status_pending_never_fails", SP, ST_PENDING_RET, "            return PENDING\n"),
    ("status_success_reads_the_whole_watch", SP, ST_SUCCESS,
     "        if self._success_idx(event, idx + WATCH_REACH) is not None:\n            return SUCCESS\n"),
    ("status_wait_through_the_reach_candle", SP, ST_WAIT,
     "        if event.status == PatternStatus.FAIL_NEEDS_CONFIRM and k <= idx + WATCH_REACH:\n            return WAIT\n"),
    ("status_wait_ends_one_early", SP, ST_WAIT,
     "        if event.status == PatternStatus.FAIL_NEEDS_CONFIRM and k < idx + WATCH_REACH - 1:\n            return WAIT\n"),
    ("status_wait_never", SP, ST_WAIT,
     "        if False:\n            return WAIT\n"),
    # ---- the first-success selection
    ("best_rank_before_the_success_candle", SP, BEST_KEY,
     "            if best_key is None or (rank, won_idx) < best_key[::-1]:\n"),
    ("best_first_in_the_order_wins", SP, BEST_KEY, "            if best_key is None:\n"),
    ("best_latest_success_wins", SP, BEST_KEY,
     "            if best_key is None or (-won_idx, rank) < (-best_key[0], best_key[1]):\n"),
    ("best_last_in_the_order_on_a_tie", SP, BEST_KEY,
     "            if best_key is None or (won_idx, -rank) < (best_key[0], -best_key[1]):\n"),
    ("best_reach_one_short", SP, BEST_WON,
     "            won_idx = self._success_idx(event, int(idx) + WATCH_REACH - 1)\n"),
    ("best_returns_the_unconfirmed_event", SP, BEST_EVENT, "                best = event\n        return best\n"),
    # ---- the first-breakout routine's order
    ("tfb_pattern_order_before_the_first_candle", TF, TFB_KEY,
     "            key = (int(est), int(prio), int(idx))\n"),
    ("tfb_latest_first_candle", TF, TFB_KEY, "            key = (int(est), -int(idx), int(prio))\n"),
    ("tfb_no_pattern_order", TF, TFB_KEY, "            key = (int(est), int(idx), 0)\n"),
    ("tfb_reversed_pattern_order", TF, TFB_KEY, "            key = (int(est), int(idx), -int(prio))\n"),
]
