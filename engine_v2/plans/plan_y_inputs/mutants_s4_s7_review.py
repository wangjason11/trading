"""Mutants from the landing review of PLAN_Y stage 2 S4-S7 (2026-12-26): reviewer B's hand mutants that SURVIVED the
suite as S7 left it (`s4_s7_landing_review/reviewer_b_evidence.md`, "Surviving mutants" - the 17 that change an
answer), and the mutants of the review's two fixes. The tests that kill them: `tests/test_plan_y_s4_s7_review.py`.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s4_s7_review.py --out DIR
"""
SP = "engine_v2/patterns/structure_patterns.py"
TF = "engine_v2/structure/true_first_breakout.py"
CL = "engine_v2/patterns/cross_limit_watch.py"
CV = "engine_v2/features/candles_v2.py"

EXTREME = "        extreme = max(float(c0.h), float(c1.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c1.l), float(c2.l))\n"
NEAR_UP = "                abs(float(c1.c) - float(c0.h)) <= 0.00015\n"
NEAR_DN = "                else abs(float(c1.c) - float(c0.l)) <= 0.00015\n"
DM_C2 = ("        cand2_valid = (\n            (c1.c > c0.c if direction == 1 else c1.c < c0.c)\n"
         "            and c1.candle_len >= 0.7 * c0.candle_len\n        )\n")
DM_C2ALT = ("        cand2_valid_alt = (\n            (c1.c > c0.c if direction == 1 else c1.c < c0.c)\n"
            "            and c1.candle_len >= c0.candle_len\n            and int(c1.is_big_maru_as1) == 1\n        )\n")
NO_VOLUME = "    if COL_V not in out.columns:\n        # Volume not available - placeholder columns for the volume's own features\n"

MUT = [
    # ---- the cross-limit watch (the pin S4's rewrite of the PLAN_K tests had removed)
    ("clw_a_tie_goes_to_the_later_first_candle", CL, "        if best is None or (apply_idx, a) < (best[1], best[0]):\n",
     "        if best is None or apply_idx <= best[1]:\n"),
    # ---- `continuous`
    ("continuous_threshold_without_the_second_candle", SP, EXTREME,
     "        extreme = max(float(c0.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c2.l))\n"),
    ("shape2_near_is_2_pips_up", SP, NEAR_UP, "                abs(float(c1.c) - float(c0.h)) <= 0.0002\n"),
    ("shape2_near_is_1_pip_down", SP, NEAR_DN, "                else abs(float(c1.c) - float(c0.l)) <= 0.0001\n"),
    # ---- going down
    ("break_a_close_at_the_edge_counts_down", SP, "        return candle.c > threshold if direction == 1 else candle.c < threshold\n",
     "        return candle.c > threshold if direction == 1 else candle.c <= threshold\n"),
    ("tfb_a_tie_is_a_new_extreme_down", TF, '    return float(pattern_extreme_price) < float(prior["l"].astype(float).min())\n',
     '    return float(pattern_extreme_price) <= float(prior["l"].astype(float).min())\n'),
    # ---- `double_maru`
    ("dm_second_06_of_the_first", SP, DM_C2, DM_C2.replace("0.7 * c0", "0.6 * c0")),
    ("dm_second_need_not_close_beyond", SP, DM_C2, DM_C2.replace("(c1.c > c0.c if direction == 1 else c1.c < c0.c)", "True")),
    ("dm_normal_second_waits_on_either", SP, "            if (not cand1_valid_alt) and cand2_valid_alt:\n",
     "            if cand1_valid_alt ^ cand2_valid_alt:\n"),
    ("dm_normal_second_may_be_shorter", SP, DM_C2ALT, DM_C2ALT.replace("            and c1.candle_len >= c0.candle_len\n", "")),
    # ---- `one_maru_continuous`
    ("omc_second_low_at_the_mid_counts_up", SP, "            c1_pos_check = c1.l > c0.mid_price\n", "            c1_pos_check = c1.l >= c0.mid_price\n"),
    ("omc_second_high_at_the_mid_counts_down", SP, "            c1_pos_check = c1.h < c0.mid_price\n", "            c1_pos_check = c1.h <= c0.mid_price\n"),
    ("omc_alt_any_second_type", SP,
     '        cand2_valid_alt = c1_tail_check and c1_close_check and c1.candle_type in ["normal", "maru"] and int(c1.is_big_normal_as1) == 1\n',
     "        cand2_valid_alt = c1_tail_check and c1_close_check and int(c1.is_big_normal_as1) == 1\n"),
    ("omc_alt_needs_no_close_beyond_up", SP, "            c1_close_check = c1.c > c0.h # extra close check for long side\n",
     "            c1_close_check = True\n"),
    ("omc_alt_needs_no_close_beyond_down", SP, "            c1_close_check = c1.c < c0.l # extra close check for short side\n",
     "            c1_close_check = True\n"),
    # ---- `one_maru_opposite`
    ("omo_strong_maru_only_by_the_flag", SP,
     '        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1 or c1.candle_len >= c0.candle_len):\n',
     '        if c1.candle_type == "maru" and (int(c1.is_big_maru_as1) == 1):\n'),
    ("omo_second_need_not_stay_beyond_the_level", SP, "        cand2_valid = c1_pos_check and c1_len_check\n", "        cand2_valid = c1_len_check\n"),
    ("omo_second_low_at_the_level_counts_up", SP, "            c1_pos_check = c1.l > (c0.l + small_body_tail * c0.candle_len)\n",
     "            c1_pos_check = c1.l >= (c0.l + small_body_tail * c0.candle_len)\n"),
    ("omo_second_high_at_the_level_counts_down", SP, "            c1_pos_check = c1.h < (c0.l + small_body_tail * c0.candle_len)\n",
     "            c1_pos_check = c1.h <= (c0.l + small_body_tail * c0.candle_len)\n"),
    # ---- the two direction columns (the review's fixes)
    ("vol_dir_flat_on_a_frame_without_volume", CV, NO_VOLUME, NO_VOLUME + '        out["vol_dir"] = 0\n'),
    ("a_frame_without_the_candle_direction_is_read", SP,
     '        if "vol_dir" in df.columns and "direction" not in df.columns:\n', "        if False:\n"),
]
