"""Reviewer B's hand mutants of S4-S7 (none of them is in mutants_s4 / s5 / s6 / s7.py)."""
SP = "engine_v2/patterns/structure_patterns.py"
TF = "engine_v2/structure/true_first_breakout.py"
CL = "engine_v2/patterns/cross_limit_watch.py"
CV = "engine_v2/features/candles_v2.py"

ORDER = 'PATTERN_ORDER = ("continuous", "one_maru_opposite", "one_maru_continuous", "double_maru")\n'
CONF_RANGE = "        for k in range(int(pattern_end_idx) + 1, min(int(last), self.n_visible - 1) + 1):\n"
CONF_DIR = "            if not in_direction(fwd, direction):\n                continue\n            if str(fwd.candle_type)"
CONF_TYPE = '            if str(fwd.candle_type) not in ("normal", "maru"):\n                continue\n            c = float(fwd.c)\n'
CONF_CLOSE = "            if (c >= float(threshold)) if int(direction) == 1 else (c <= float(threshold)):\n                return k\n"
HOLD_C0 = "        if not in_direction(c0, direction) or not self.check_break(c0, break_threshold, direction):\n            return False\n        if pattern != \"continuous\":\n"
HOLD_K = "        if k == idx:\n            return True\n        c1 = self._row(idx + 1)\n"
HOLD_C1 = "        if not in_direction(c1, direction):\n            return False\n        return self._continuous_shape(c0, c1)"
ST_SUCCESS = "        if self._success_idx(event, k) is not None:\n            return SUCCESS\n"
CONT_GUARD = "        if idx + 2 >= self.n_visible:\n            return None\n"
CONT_DIR = "        if not all(in_direction(c, direction) for c in [c0, c1, c2]):\n"
CONT_BREAK = ("        # Keep: only require the first candle to respect break_threshold\n"
              "        if not self.check_break(c0, break_threshold, direction):\n            return None\n")
EXTREME = "        extreme = max(float(c0.h), float(c1.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c1.l), float(c2.l))\n"
C2_BEYOND = "            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))\n"
NEAR_UP = "                abs(float(c1.c) - float(c0.h)) <= 0.00015\n"
NEAR_DN = "                else abs(float(c1.c) - float(c0.l)) <= 0.00015\n"
DM_TYPES = '        if not (c0.candle_type == "maru" and (c1.candle_type == "maru" or c1.candle_type == "normal")):\n            return None\n'
DM_C2 = ("        cand2_valid = (\n            (c1.c > c0.c if direction == 1 else c1.c < c0.c)\n"
         "            and c1.candle_len >= 0.7 * c0.candle_len\n        )\n")
DM_C2ALT = ("        cand2_valid_alt = (\n            (c1.c > c0.c if direction == 1 else c1.c < c0.c)\n"
            "            and c1.candle_len >= c0.candle_len\n            and int(c1.is_big_maru_as1) == 1\n        )\n")
DM_XOR = "            if cand1_valid ^ cand2_valid:\n                ev = PatternEvent(\n                    name=\"double_maru\",\n"
DM_ALT_WAIT = "            if (not cand1_valid_alt) and cand2_valid_alt:\n"
DM_ALT_OK = "            if cand1_valid_alt and cand2_valid_alt:\n"
DM_OK = "            if cand1_valid and cand2_valid:\n"
OMC_POS_UP = "            c1_pos_check = c1.l > c0.mid_price\n"
OMC_POS_DN = "            c1_pos_check = c1.h < c0.mid_price\n"
OMC_CLOSE_UP = "            c1_close_check = c1.c > c0.h # extra close check for long side\n"
OMC_ALT = '        cand2_valid_alt = c1_tail_check and c1_close_check and c1.candle_type in ["normal", "maru"] and int(c1.is_big_normal_as1) == 1\n'
OMC_OK = "        if (cand1_valid and cand2_valid) or (cand1_valid_alt and cand2_valid_alt):\n"
OMC_XOR = ("        if cand1_valid ^ cand2_valid:\n            ev = PatternEvent(\n                name=\"one_maru_continuous\",\n")
OMC_C1 = ("        cand1_valid = (\n            int(c0.is_big_maru_as0) == 1\n"
          "            and self.body_check(c0, break_threshold, break_percent, direction)\n        )\n\n        cand1_valid_alt = int(c0.is_big_maru_as0) == 1\n")
OMO_DIR = "        if not (in_direction(c0, direction) and not in_direction(c1, direction)):\n"
OMO_STRONG = '        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1 or c1.candle_len >= c0.candle_len):\n            return None\n'
OMO_LEN = "        c1_len_check = c1.candle_len < small_body_size * c0.candle_len\n"
OMO_C2 = "        cand2_valid = c1_pos_check and c1_len_check\n"
OMO_ALT = '        cand2_valid_alt = c1_tail_check and c1.candle_type == "pinbar"\n'
OMO_OK = "        if (cand1_valid and cand2_valid) or (cand1_valid and cand2_valid_alt):\n"
OMO_XOR = ("        if cand1_valid ^ cand2_valid:\n            ev = PatternEvent(\n                name=\"one_maru_opposite\",\n")
OMO_POS_UP = "            c1_pos_check = c1.l > (c0.l + small_body_tail * c0.candle_len)\n"
BEST_EVENT = "            event = getattr(self, name)(idx, direction, break_threshold, do_confirm=False)\n            won_idx = self._success_idx(event, int(idx) + WATCH_REACH)\n"
BEST_WON = "            won_idx = self._success_idx(event, int(idx) + WATCH_REACH)\n"
BEST_RET = "                best = self._confirm_if_needed(event)\n        return best\n"
CHECK_BREAK = "        return candle.c > threshold if direction == 1 else candle.c < threshold\n"
CONFIRM_REPLACE = "        return replace(event, status=PatternStatus.CONFIRMED, confirmation_idx=int(conf_idx))\n"
SUCC_WAIT = "        if event.status != PatternStatus.FAIL_NEEDS_CONFIRM or event.confirmation_threshold is None:\n"
NVIS = "        self.n_visible = len(df) if end_idx is None else min(len(df), int(end_idx) + 1)\n"
ZEROS = "                self._cols[name] = np.zeros(len(df), dtype=int)\n"
EXT_CONF = "    if pat.confirmation_idx is not None:\n        e = max(e, int(pat.confirmation_idx))\n"

TFB_RAW = ("    raw = [\n        bp.continuous(idx, direction, bos0_inner, do_confirm=True),\n"
           "        bp.double_maru(idx, direction, bos0_inner, do_confirm=True),\n"
           "        bp.one_maru_continuous(idx, direction, bos0_inner, do_confirm=True),\n"
           "        bp.one_maru_opposite(idx, direction, bos0_inner, do_confirm=True),\n    ]\n")
TFB_EST = "            if est is None or int(est) > hi:\n                continue\n"
TFB_STOP = "        if best_key is not None and idx >= best_key[0]:\n            break\n"
TFB_NEW = ("            if not _is_strict_new_extreme(\n                df, lo, pattern_extreme_idx, pattern_extreme_price, direction,\n"
           "            ):\n                continue\n")
TFB_STRICT_UP = '        return float(pattern_extreme_price) > float(prior["h"].astype(float).max())\n'
TFB_STRICT_DN = '    return float(pattern_extreme_price) < float(prior["l"].astype(float).min())\n'
CL_KNOWN = "        if known_at is not None and apply_idx > int(known_at):\n"
CL_BEST = "        if best is None or (apply_idx, a) < (best[1], best[0]):\n"
CL_OPEN = "        if not (c > thr if sd == 1 else c < thr):\n"
CL_STOP = "        if best is not None and a >= best[1]:\n"
AGREED = "    return np.where(d == 0, v, np.where((v == 0) | (v == d), d, AGREED_SPLIT))\n"

raw = lambda c: f"int({c}.direction) == int(direction)"      # noqa: E731
strict = lambda c: f"(int({c}.direction) == int(direction) and int({c}.vol_dir) == int(direction))"   # noqa: E731
vol = lambda c: f"int({c}.vol_dir) == int(direction)"        # noqa: E731

MUT = [
    # ---- the reader
    ("B01_missing_voldir_and_direction_defaults_to_one", SP, ZEROS, "                self._cols[name] = np.ones(len(df), dtype=int)\n"),
    ("B02_reader_sees_one_candle_past_end_idx", SP, NVIS, "        self.n_visible = len(df) if end_idx is None else min(len(df), int(end_idx) + 2)\n"),
    # ---- the confirming candle
    ("B03_conf_down_side_strictly_beyond", SP, CONF_CLOSE,
     "            if (c >= float(threshold)) if int(direction) == 1 else (c < float(threshold)):\n                return k\n"),
    ("B04_conf_up_side_strictly_beyond", SP, CONF_CLOSE,
     "            if (c > float(threshold)) if int(direction) == 1 else (c <= float(threshold)):\n                return k\n"),
    ("B05_conf_wrong_type_ends_the_search", SP, CONF_TYPE,
     '            if str(fwd.candle_type) not in ("normal", "maru"):\n                return None\n            c = float(fwd.c)\n'),
    ("B06_conf_wrong_direction_ends_the_search", SP, CONF_DIR,
     "            if not in_direction(fwd, direction):\n                return None\n            if str(fwd.candle_type)"),
    ("B07_conf_starts_two_after_the_last_candle", SP, CONF_RANGE,
     "        for k in range(int(pattern_end_idx) + 2, min(int(last), self.n_visible - 1) + 1):\n"),
    ("B08_conf_on_the_volume_direction_alone", SP, CONF_DIR,
     "            if int(fwd.vol_dir) != int(direction):\n                continue\n            if str(fwd.candle_type)"),
    ("B09_conf_strict_both_directions", SP, CONF_DIR,
     f"            if not {strict('fwd')}:\n                continue\n            if str(fwd.candle_type)"),
    ("B10_conf_short_close_ends_the_search", SP, CONF_CLOSE,
     "            if (c >= float(threshold)) if int(direction) == 1 else (c <= float(threshold)):\n                return k\n            return None\n"),
    # ---- the success candle / the confirmed event
    ("B11_success_no_threshold_test", SP, SUCC_WAIT, "        if event.status != PatternStatus.FAIL_NEEDS_CONFIRM:\n"),
    ("B12_confirmed_event_says_SUCCESS", SP, CONFIRM_REPLACE,
     "        return replace(event, status=PatternStatus.SUCCESS, confirmation_idx=int(conf_idx))\n"),
    ("B13_confirmed_event_one_candle_late", SP, CONFIRM_REPLACE,
     "        return replace(event, status=PatternStatus.CONFIRMED, confirmation_idx=int(conf_idx) + 1)\n"),
    # ---- a forming pattern's candles
    ("B14_forming_first_candle_already_reads_the_second", SP, HOLD_K, "        c1 = self._row(idx + 1)\n"),
    ("B15_forming_first_candle_needs_a_shape_type", SP, HOLD_K,
     '        if k == idx:\n            return str(c0.candle_type) in ("pinbar", "normal", "maru")\n        c1 = self._row(idx + 1)\n'),
    ("B16_forming_continuous_needs_no_break", SP, HOLD_C0,
     "        if not in_direction(c0, direction) or (pattern != \"continuous\" and not self.check_break(c0, break_threshold, direction)):\n            return False\n        if pattern != \"continuous\":\n"),
    ("B17_forming_two_candle_needs_no_break", SP, HOLD_C0,
     "        if not in_direction(c0, direction) or (pattern == \"continuous\" and not self.check_break(c0, break_threshold, direction)):\n            return False\n        if pattern != \"continuous\":\n"),
    ("B18_forming_first_candle_strict_both", SP, HOLD_C0,
     f"        if not {strict('c0')} or not self.check_break(c0, break_threshold, direction):\n            return False\n        if pattern != \"continuous\":\n"),
    ("B19_forming_first_candle_volume_alone", SP, HOLD_C0,
     f"        if not {vol('c0')} or not self.check_break(c0, break_threshold, direction):\n            return False\n        if pattern != \"continuous\":\n"),
    ("B20_forming_second_candle_strict_both", SP, HOLD_C1,
     f"        if not {strict('c1')}:\n            return False\n        return self._continuous_shape(c0, c1)"),
    ("B21_forming_second_candle_volume_alone", SP, HOLD_C1,
     f"        if not {vol('c1')}:\n            return False\n        return self._continuous_shape(c0, c1)"),
    # ---- the status
    ("B22_status_confirmed_one_candle_early", SP, ST_SUCCESS,
     "        if self._success_idx(event, k + 1) is not None:\n            return SUCCESS\n"),
    ("B23_status_confirmed_one_candle_late", SP, ST_SUCCESS,
     "        if self._success_idx(event, k - 1) is not None or (event.status == PatternStatus.SUCCESS):\n            return SUCCESS\n"),
    # ---- continuous
    ("B24_continuous_reads_one_candle_past_the_visible_end", SP, CONT_GUARD, "        if idx + 2 > self.n_visible:\n            return None\n"),
    ("B25_continuous_needs_no_break", SP, CONT_BREAK, "        if False:\n            return None\n"),
    ("B26_continuous_break_read_on_the_third_candle", SP, CONT_BREAK,
     "        if not self.check_break(c2, break_threshold, direction):\n            return None\n"),
    ("B27_continuous_break_read_on_the_second_candle", SP, CONT_BREAK,
     "        if not self.check_break(c1, break_threshold, direction):\n            return None\n"),
    ("B28_continuous_threshold_without_first_candle", SP, EXTREME,
     "        extreme = max(float(c1.h), float(c2.h)) if direction == 1 else min(float(c1.l), float(c2.l))\n"),
    ("B29_continuous_threshold_without_second_candle", SP, EXTREME,
     "        extreme = max(float(c0.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c2.l))\n"),
    ("B30_continuous_threshold_without_third_candle", SP, EXTREME,
     "        extreme = max(float(c0.h), float(c1.h)) if direction == 1 else min(float(c0.l), float(c1.l))\n"),
    ("B31_continuous_third_at_the_extreme_counts_down_only", SP, C2_BEYOND,
     "            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) <= min(float(c0.l), float(c1.l)))\n"),
    ("B32_continuous_third_at_the_extreme_counts_up_only", SP, C2_BEYOND,
     "            and (float(c2.c) >= max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))\n"),
    ("B33_shape2_near_is_2_pips_up", SP, NEAR_UP, "                abs(float(c1.c) - float(c0.h)) <= 0.0002\n"),
    ("B34_shape2_near_is_1_pip_down", SP, NEAR_DN, "                else abs(float(c1.c) - float(c0.l)) <= 0.0001\n"),
    ("B35_shape2_near_only_beyond_the_extreme_up", SP, NEAR_UP, "                0 <= (float(c1.c) - float(c0.h)) <= 0.00015\n"),
    ("B36_shape2_near_only_short_of_the_extreme_up", SP, NEAR_UP, "                0 <= (float(c0.h) - float(c1.c)) <= 0.00015\n"),
    ("B37_continuous_third_candle_strict_both", SP, CONT_DIR,
     f"        if not ({strict('c2')} and all(in_direction(c, direction) for c in [c0, c1])):\n"),
    ("B38_continuous_second_candle_volume_alone", SP, CONT_DIR,
     f"        if not ({vol('c1')} and all(in_direction(c, direction) for c in [c0, c2])):\n"),
    # ---- double_maru (rules untouched by S4-S7; the spec's "when each pattern waits" table names them)
    ("B40_dm_second_longer_than_07_strictly", SP, DM_C2, DM_C2.replace(">= 0.7 *", "> 0.7 *")),
    ("B41_dm_second_06_of_the_first", SP, DM_C2, DM_C2.replace("0.7 *", "0.6 *")),
    ("B42_dm_second_need_not_close_beyond", SP, DM_C2, DM_C2.replace("(c1.c > c0.c if direction == 1 else c1.c < c0.c)", "True")),
    ("B43_dm_waits_only_when_the_first_is_big", SP, DM_XOR, DM_XOR.replace("cand1_valid ^ cand2_valid", "cand1_valid and not cand2_valid")),
    ("B44_dm_waits_only_when_the_second_is_valid", SP, DM_XOR, DM_XOR.replace("cand1_valid ^ cand2_valid", "cand2_valid and not cand1_valid")),
    ("B45_dm_normal_second_waits_on_either", SP, DM_ALT_WAIT, "            if cand1_valid_alt ^ cand2_valid_alt:\n"),
    ("B46_dm_normal_second_never_waits", SP, DM_ALT_WAIT, "            if False:\n"),
    ("B47_dm_normal_second_needs_no_big_maru_flag", SP, DM_C2ALT, DM_C2ALT.replace("            and int(c1.is_big_maru_as1) == 1\n", "")),
    ("B48_dm_normal_second_may_be_shorter", SP, DM_C2ALT, DM_C2ALT.replace("            and c1.candle_len >= c0.candle_len\n", "")),
    ("B49_dm_maru_second_never_succeeds", SP, DM_OK, "            if False:\n"),
    ("B50_dm_normal_second_never_succeeds", SP, DM_ALT_OK, "            if False:\n"),
    ("B51_dm_normal_second_has_no_pattern", SP, DM_TYPES,
     '        if not (c0.candle_type == "maru" and (c1.candle_type == "maru")):\n            return None\n'),
    # ---- one_maru_continuous
    ("B52_omc_second_low_at_the_mid_counts_up", SP, OMC_POS_UP, "            c1_pos_check = c1.l >= c0.mid_price\n"),
    ("B53_omc_second_high_at_the_mid_counts_down", SP, OMC_POS_DN, "            c1_pos_check = c1.h <= c0.mid_price\n"),
    ("B54_omc_waits_only_when_the_first_is_big", SP, OMC_XOR, OMC_XOR.replace("cand1_valid ^ cand2_valid", "cand1_valid and not cand2_valid")),
    ("B55_omc_waits_only_when_the_second_is_valid", SP, OMC_XOR, OMC_XOR.replace("cand1_valid ^ cand2_valid", "cand2_valid and not cand1_valid")),
    ("B56_omc_alt_needs_no_big_second", SP, OMC_ALT, OMC_ALT.replace(" and int(c1.is_big_normal_as1) == 1", "")),
    ("B57_omc_alt_any_second_type", SP, OMC_ALT, OMC_ALT.replace(' and c1.candle_type in ["normal", "maru"]', "")),
    ("B58_omc_alt_needs_no_close_beyond", SP, OMC_CLOSE_UP, "            c1_close_check = True\n"),
    ("B59_omc_alt_never", SP, OMC_OK, "        if (cand1_valid and cand2_valid):\n"),
    ("B60_omc_first_needs_no_body_beyond_the_edge", SP, OMC_C1, OMC_C1.replace("            and self.body_check(c0, break_threshold, break_percent, direction)\n", "")),
    # ---- one_maru_opposite
    ("B61_omo_strong_opposing_maru_allowed", SP, OMO_STRONG, "        if False:\n            return None\n"),
    ("B62_omo_strong_maru_only_by_the_flag", SP, OMO_STRONG, '        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1):\n            return None\n'),
    ("B63_omo_strong_maru_only_by_the_length", SP, OMO_STRONG, '        if c1.candle_type == "maru" and (c1.candle_len >= c0.candle_len):\n            return None\n'),
    ("B64_omo_second_length_at_the_limit_counts", SP, OMO_LEN, "        c1_len_check = c1.candle_len <= small_body_size * c0.candle_len\n"),
    ("B65_omo_second_need_not_be_small", SP, OMO_C2, "        cand2_valid = c1_pos_check\n"),
    ("B66_omo_second_need_not_stay_above_the_mid", SP, OMO_C2, "        cand2_valid = c1_len_check\n"),
    ("B67_omo_alt_any_second_type", SP, OMO_ALT, "        cand2_valid_alt = c1_tail_check\n"),
    ("B68_omo_alt_never", SP, OMO_OK, "        if (cand1_valid and cand2_valid):\n"),
    ("B69_omo_waits_only_when_the_first_is_big", SP, OMO_XOR, OMO_XOR.replace("cand1_valid ^ cand2_valid", "cand1_valid and not cand2_valid")),
    ("B70_omo_waits_only_when_the_second_is_valid", SP, OMO_XOR, OMO_XOR.replace("cand1_valid ^ cand2_valid", "cand2_valid and not cand1_valid")),
    ("B71_omo_second_split_does_not_qualify", SP, OMO_DIR,
     "        if not (in_direction(c0, direction) and int(c1.agreed) in (-int(direction), 0)):\n"),
    ("B72_omo_second_flat_does_not_qualify", SP, OMO_DIR,
     "        if not (in_direction(c0, direction) and int(c1.agreed) in (-int(direction), 2)):\n"),
    ("B73_omo_second_low_at_the_mid_counts_up", SP, OMO_POS_UP, "            c1_pos_check = c1.l >= (c0.l + small_body_tail * c0.candle_len)\n"),
    # ---- the first success
    ("B74_best_reads_the_confirmed_events", SP, BEST_EVENT, BEST_EVENT.replace("do_confirm=False", "do_confirm=True")),
    ("B75_best_reach_one_long", SP, BEST_WON, "            won_idx = self._success_idx(event, int(idx) + WATCH_REACH + 1)\n"),
    ("B76_double_maru_beats_continuous_in_a_tie", SP, BEST_RET,
     "                best = self._confirm_if_needed(event)\n"
     "        if best is not None and best.name == \"continuous\":\n"
     "            dm = self.double_maru(idx, direction, break_threshold, do_confirm=False)\n"
     "            if self._success_idx(dm, int(idx) + WATCH_REACH) == best_key[0]:\n"
     "                return self._confirm_if_needed(dm)\n"
     "        return best\n"),
    ("B77_one_maru_continuous_beats_continuous_in_a_tie", SP, BEST_RET,
     "                best = self._confirm_if_needed(event)\n"
     "        if best is not None and best.name == \"continuous\":\n"
     "            dm = self.one_maru_continuous(idx, direction, break_threshold, do_confirm=False)\n"
     "            if self._success_idx(dm, int(idx) + WATCH_REACH) == best_key[0]:\n"
     "                return self._confirm_if_needed(dm)\n"
     "        return best\n"),
    # ---- the order: orders the four lists do not hold
    ("B78_order_omc_first", SP, ORDER, 'PATTERN_ORDER = ("one_maru_continuous", "continuous", "one_maru_opposite", "double_maru")\n'),
    ("B79_order_dm_first", SP, ORDER, 'PATTERN_ORDER = ("double_maru", "continuous", "one_maru_opposite", "one_maru_continuous")\n'),
    ("B80_order_omo_first", SP, ORDER, 'PATTERN_ORDER = ("one_maru_opposite", "continuous", "one_maru_continuous", "double_maru")\n'),
    ("B81_order_omo_last", SP, ORDER, 'PATTERN_ORDER = ("continuous", "one_maru_continuous", "double_maru", "one_maru_opposite")\n'),
    # ---- check_break / the pattern extreme
    ("B82_break_close_at_the_edge_counts_down", SP, CHECK_BREAK, "        return candle.c > threshold if direction == 1 else candle.c <= threshold\n"),
    ("B83_break_close_at_the_edge_counts_up", SP, CHECK_BREAK, "        return candle.c >= threshold if direction == 1 else candle.c < threshold\n"),
    ("B84_pattern_extreme_without_the_confirming_candle", SP, EXT_CONF, "    if False:\n        e = max(e, int(pat.confirmation_idx))\n"),
    # ---- the first-breakout routine
    ("B85_tfb_first_success_closes_the_anchor", TF, TFB_RAW, "    raw = [bp.detect_best_for_anchor(idx, direction, bos0_inner)]\n"),
    ("B86_tfb_effect_on_the_bound_rejected", TF, TFB_EST, "            if est is None or int(est) >= hi:\n                continue\n"),
    ("B87_tfb_stops_at_the_first_anchor_with_a_candidate", TF, TFB_STOP, "        if best_key is not None:\n            break\n"),
    ("B88_tfb_no_new_extreme_needed", TF, TFB_NEW, "            if False:\n                continue\n"),
    ("B90_tfb_a_tie_is_a_new_extreme_up", TF, TFB_STRICT_UP, '        return float(pattern_extreme_price) >= float(prior["h"].astype(float).max())\n'),
    ("B91_tfb_a_tie_is_a_new_extreme_down", TF, TFB_STRICT_DN, '    return float(pattern_extreme_price) <= float(prior["l"].astype(float).min())\n'),
    # ---- the cross-limit watch
    ("B93_clw_known_at_strict", CL, CL_KNOWN, "        if known_at is not None and apply_idx >= int(known_at):\n"),
    ("B94_clw_first_found_wins", CL, CL_BEST, "        if best is None:\n"),
    ("B95_clw_close_at_the_limit_opens", CL, CL_OPEN, "        if not (c >= thr if sd == 1 else c <= thr):\n"),
    ("B96_clw_stops_one_anchor_late", CL, CL_STOP, "        if best is not None and a > best[1]:\n"),
    ("B97_clw_stops_at_the_first_break", CL, CL_STOP, "        if best is not None:\n"),
    # ---- the agreed direction itself (candles_v2; read by S7)
    ("B98_agreed_a_doji_takes_no_direction", CV, AGREED, "    return np.where(d == 0, 0, np.where((v == 0) | (v == d), d, AGREED_SPLIT))\n"),
    ("B99_agreed_flat_volume_is_split", CV, AGREED, "    return np.where(d == 0, v, np.where((v == d), d, AGREED_SPLIT))\n"),
]
