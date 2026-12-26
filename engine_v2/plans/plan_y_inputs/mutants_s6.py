"""Mutants of PLAN_Y stage 2 S6 (2026-12-26): `continuous` shape 3 takes a maru - a maru second candle is in the
shape, and a maru counts in the shape's first and second condition.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s6.py --out DIR

The shape function's other mutants, the gate, the third candle and the count: `mutants_s5.py` (re-pointed at S6).
"""
SP = "engine_v2/patterns/structure_patterns.py"

PIN_SECOND = '        if c1.candle_type == "pinbar":\n            return 1\n'
SECOND = '        return 3 if c1.candle_type in ("normal", "maru") else None\n'
BIG0 = '        big0 = int(getattr(c0, "is_big_normal_as0", 0)) == 1\n'
S3_C0 = '                "c0": big0,\n'
S3_C1 = '                "c1": int(getattr(c1, "is_big_normal_as1", 0)) == 1,\n'

MUT = [
    # ---- the shape: a maru second candle
    ("shape_maru_second_has_no_shape", SP, SECOND, '        return 3 if c1.candle_type == "normal" else None\n'),      # the rule before S6
    ("shape_only_a_maru_second_is_3", SP, SECOND, '        return 3 if c1.candle_type == "maru" else None\n'),
    ("shape_maru_second_is_1", SP, PIN_SECOND, '        if c1.candle_type in ("pinbar", "maru"):\n            return 1\n'),
    # ---- shape 3's first condition: normal or maru, and big
    ("shape3_a_maru_first_candle_does_not_count", SP, S3_C0, '                "c0": (c0.candle_type == "normal") and big0,\n'),   # before S6
    ("shape3_a_normal_first_candle_does_not_count", SP, S3_C0, '                "c0": (c0.candle_type == "maru") and big0,\n'),
    ("big0_reads_the_big_maru_flag", SP, BIG0, '        big0 = int(getattr(c0, "is_big_maru_as0", 0)) == 1\n'),
    # ---- shape 3's second condition: normal or maru, and big
    ("shape3_a_maru_second_candle_does_not_count", SP, S3_C1,
     '                "c1": (c1.candle_type == "normal") and int(getattr(c1, "is_big_normal_as1", 0)) == 1,\n'),               # before S6
    ("shape3_a_normal_second_candle_does_not_count", SP, S3_C1,
     '                "c1": (c1.candle_type == "maru") and int(getattr(c1, "is_big_normal_as1", 0)) == 1,\n'),
    ("shape3_second_reads_the_big_maru_flag", SP, S3_C1, '                "c1": int(getattr(c1, "is_big_maru_as1", 0)) == 1,\n'),
    ("shape3_a_maru_second_candle_always_counts", SP, S3_C1,
     '                "c1": (c1.candle_type == "maru") or int(getattr(c1, "is_big_normal_as1", 0)) == 1,\n'),
]
