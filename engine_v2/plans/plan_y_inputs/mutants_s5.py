"""Mutants of PLAN_Y stage 2 S5 (2026-12-26): `continuous` read on its OWN shape — the shape function
(`BreakoutPatterns._continuous_shape`), the gate, each shape's three conditions, the count.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s5.py --out DIR

One of them (`shape_first_pinbar_only`) was in `mutants_s4.py` on the second-candle test that S5 moved into the
shape function. Re-pointed at S6 (shape 3 takes a maru): the anchors `SECOND` and `S3_C0` are S6's lines, and the two
mutants that WERE S6's rule (`shape_second_maru_is_3`, `shape3_a_maru_first_candle_counts`) are gone - their
opposites are in `mutants_s6.py`. 51 here since S6.
"""
SP = "engine_v2/patterns/structure_patterns.py"

PIN_FIRST = '        if c0.candle_type == "pinbar":\n            return 2\n'
FIRST_TYPES = '        if c0.candle_type not in ("normal", "maru"):\n            return None\n        if c1.candle_type == "pinbar":\n'
PIN_SECOND = '        if c1.candle_type == "pinbar":\n            return 1\n'
SECOND = '        return 3 if c1.candle_type in ("normal", "maru") else None\n'
GATE = '        if shape is None or c2.candle_type != "maru":\n            return None\n'
BIG0 = '        big0 = int(getattr(c0, "is_big_normal_as0", 0)) == 1\n'
C2_BIG = '        c2_cond = (\n            (int(getattr(c2, "is_big_normal_as2", 0)) == 1)\n'
C2_BEYOND = ("            and (float(c2.c) > max(float(c0.h), float(c1.h)) if direction == 1 else float(c2.c) < min(float(c0.l), float(c1.l)))\n"
             "        )\n        if shape == 1:\n")
S1 = '            conds = {"c0": big0, "c1": True, "c2": c2_cond}\n'
S2 = '            conds = {"c0": big0, "c1": bool(c1_close_near_c0_extreme), "c2": c2_cond}\n'
NEAR_UP = "                abs(float(c1.c) - float(c0.h)) <= 0.00015\n                if direction == 1\n"
NEAR_DN = "                else abs(float(c1.c) - float(c0.l)) <= 0.00015\n            )\n            conds = {"
S3_C0 = '                "c0": big0,\n'
S3_C1 = '                "c1": int(getattr(c1, "is_big_normal_as1", 0)) == 1,\n'
MET3 = "        success = (met == 3)\n"
MET2 = "        need_confirm = (met == 2)\n"
VARIANT = '        variant = f"pattern{shape}"\n'


def _beyond(up, down):
    return (f"            and ({up} if direction == 1 else {down})\n"
            "        )\n        if shape == 1:\n")


MUT = [
    # ---- the shape
    ("shape_pinbar_first_is_1", SP, PIN_FIRST, '        if c0.candle_type == "pinbar":\n            return 1\n'),
    ("shape_pinbar_first_is_3", SP, PIN_FIRST, '        if c0.candle_type == "pinbar":\n            return 3\n'),
    ("shape_pinbar_first_has_no_shape", SP, PIN_FIRST, '        if c0.candle_type == "pinbar":\n            return None\n'),
    ("shape_first_pinbar_only", SP, FIRST_TYPES,
     '        if True:\n            return None\n        if c1.candle_type == "pinbar":\n'),
    ("shape_first_maru_has_no_shape", SP, FIRST_TYPES,
     '        if c0.candle_type not in ("normal",):\n            return None\n        if c1.candle_type == "pinbar":\n'),
    ("shape_first_normal_has_no_shape", SP, FIRST_TYPES,
     '        if c0.candle_type not in ("maru",):\n            return None\n        if c1.candle_type == "pinbar":\n'),
    ("shape_first_any_type", SP, FIRST_TYPES,
     '        if False:\n            return None\n        if c1.candle_type == "pinbar":\n'),
    ("shape_pinbar_second_is_3", SP, PIN_SECOND, '        if c1.candle_type == "pinbar":\n            return 3\n'),
    ("shape_pinbar_second_is_2", SP, PIN_SECOND, '        if c1.candle_type == "pinbar":\n            return 2\n'),
    ("shape_pinbar_second_has_no_shape", SP, PIN_SECOND, '        if c1.candle_type == "pinbar":\n            return None\n'),
    ("shape_second_any_is_3", SP, SECOND, "        return 3\n"),
    ("shape_normal_second_has_no_shape", SP, SECOND, "        return None\n"),
    ("shape_normal_second_is_1", SP, SECOND, '        return 1 if c1.candle_type in ("normal", "maru") else None\n'),
    ("shape_normal_second_is_2", SP, SECOND, '        return 2 if c1.candle_type in ("normal", "maru") else None\n'),
    # ---- the gate
    ("gate_third_candle_any_type", SP, GATE, "        if shape is None:\n            return None\n"),
    ("gate_no_shape_passes", SP, GATE, '        if c2.candle_type != "maru":\n            return None\n'),
    ("gate_third_candle_a_normal_one", SP, GATE, '        if shape is None or c2.candle_type != "normal":\n            return None\n'),
    # ---- the first candle's size
    ("big0_always", SP, BIG0, "        big0 = True\n"),
    ("big0_reads_the_second_candles_flag", SP, BIG0, '        big0 = int(getattr(c0, "is_big_normal_as1", 0)) == 1\n'),
    ("big0_reads_the_third_candles_flag", SP, BIG0, '        big0 = int(getattr(c0, "is_big_normal_as2", 0)) == 1\n'),
    # ---- the third candle
    ("c2_need_not_be_big", SP, C2_BIG, "        c2_cond = (\n            True\n"),
    ("c2_reads_the_first_candles_flag", SP, C2_BIG, '        c2_cond = (\n            (int(getattr(c2, "is_big_normal_as0", 0)) == 1)\n'),
    ("c2_need_not_close_beyond", SP, C2_BEYOND, "            and True\n        )\n        if shape == 1:\n"),
    ("c2_at_the_extreme_counts", SP, C2_BEYOND,
     _beyond("float(c2.c) >= max(float(c0.h), float(c1.h))", "float(c2.c) <= min(float(c0.l), float(c1.l))")),
    ("c2_beyond_the_first_candle_only", SP, C2_BEYOND, _beyond("float(c2.c) > float(c0.h)", "float(c2.c) < float(c0.l)")),
    ("c2_beyond_the_second_candle_only", SP, C2_BEYOND, _beyond("float(c2.c) > float(c1.h)", "float(c2.c) < float(c1.l)")),
    ("c2_up_reads_the_lows", SP, C2_BEYOND,
     _beyond("float(c2.c) > max(float(c0.l), float(c1.l))", "float(c2.c) < min(float(c0.l), float(c1.l))")),
    ("c2_down_reads_the_highs", SP, C2_BEYOND,
     _beyond("float(c2.c) > max(float(c0.h), float(c1.h))", "float(c2.c) < min(float(c0.h), float(c1.h))")),
    # ---- shape 1
    ("shape1_first_need_not_be_big", SP, S1, '            conds = {"c0": True, "c1": True, "c2": c2_cond}\n'),
    ("shape1_second_never_counts", SP, S1, '            conds = {"c0": big0, "c1": False, "c2": c2_cond}\n'),
    ("shape1_third_always_counts", SP, S1, '            conds = {"c0": big0, "c1": True, "c2": True}\n'),
    # ---- shape 2
    ("shape2_first_need_not_be_big", SP, S2, '            conds = {"c0": True, "c1": bool(c1_close_near_c0_extreme), "c2": c2_cond}\n'),
    ("shape2_second_always_counts", SP, S2, '            conds = {"c0": big0, "c1": True, "c2": c2_cond}\n'),
    ("shape2_second_never_counts", SP, S2, '            conds = {"c0": big0, "c1": False, "c2": c2_cond}\n'),
    ("shape2_third_always_counts", SP, S2, '            conds = {"c0": big0, "c1": bool(c1_close_near_c0_extreme), "c2": True}\n'),
    ("shape2_near_is_3_pips_up", SP, NEAR_UP, "                abs(float(c1.c) - float(c0.h)) <= 0.0003\n                if direction == 1\n"),
    ("shape2_near_is_half_a_pip_up", SP, NEAR_UP, "                abs(float(c1.c) - float(c0.h)) <= 0.00005\n                if direction == 1\n"),
    ("shape2_near_reads_the_low_up", SP, NEAR_UP, "                abs(float(c1.c) - float(c0.l)) <= 0.00015\n                if direction == 1\n"),
    ("shape2_near_is_3_pips_down", SP, NEAR_DN, "                else abs(float(c1.c) - float(c0.l)) <= 0.0003\n            )\n            conds = {"),
    ("shape2_near_is_half_a_pip_down", SP, NEAR_DN, "                else abs(float(c1.c) - float(c0.l)) <= 0.00005\n            )\n            conds = {"),
    ("shape2_near_reads_the_high_down", SP, NEAR_DN, "                else abs(float(c1.c) - float(c0.h)) <= 0.00015\n            )\n            conds = {"),
    # ---- shape 3
    ("shape3_first_need_not_be_big", SP, S3_C0, '                "c0": True,\n'),
    ("shape3_first_never_counts", SP, S3_C0, '                "c0": False,\n'),
    ("shape3_second_always_counts", SP, S3_C1, '                "c1": True,\n'),
    ("shape3_second_reads_the_first_candles_flag", SP, S3_C1, '                "c1": int(getattr(c1, "is_big_normal_as0", 0)) == 1,\n'),
    ("shape3_second_reads_the_third_candles_flag", SP, S3_C1, '                "c1": int(getattr(c1, "is_big_normal_as2", 0)) == 1,\n'),
    # ---- the count
    ("success_on_two_of_three", SP, MET3, "        success = (met >= 2)\n"),
    ("success_never", SP, MET3, "        success = False\n"),
    ("waits_on_one_of_three", SP, MET2, "        need_confirm = (met >= 1)\n"),
    ("waits_never", SP, MET2, "        need_confirm = False\n"),
    ("variant_label_fixed", SP, VARIANT, '        variant = "pattern1"\n'),
]
