"""Mutants of PLAN_Y stage 2 S7 (2026-12-26): the direction rule of the breakout patterns - a candle is in a direction
when candle AND volume direction agree on it (the agreed direction); `one_maru_opposite`'s second candle is any
candle NOT in the breakout direction; the volume direction is a required column.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s7.py --out DIR

The "any direction" mutants of the confirming candle and of a forming pattern's first candles: `mutants_s4.py`
(re-pointed at `in_direction`).
"""
SP = "engine_v2/patterns/structure_patterns.py"

RULE = "    return int(candle.agreed) == int(direction)\n"
AGREED = '        self._cols["agreed"] = agreed_direction(self._cols["direction"], self._cols["vol_dir"])\n'
REQUIRED = '            elif "direction" in df.columns:\n'
CONF = "            if not in_direction(fwd, direction):\n"
HOLD_C0 = "        if not in_direction(c0, direction) or not self.check_break(c0, break_threshold, direction):\n"
HOLD_C1 = "        if not in_direction(c1, direction):\n            return False\n"
CONT = "        if not all(in_direction(c, direction) for c in [c0, c1, c2]):\n"
PAIR = "        if not (in_direction(c0, direction) and in_direction(c1, direction)):\n"
DM = '(c1.candle_type == "maru" or c1.candle_type == "normal")):\n            return None\n\n' + PAIR
OMC = '        #     )\n\n        if not c0.candle_type == "maru":\n            return None\n\n' + PAIR
OMO = "        if not (in_direction(c0, direction) and not in_direction(c1, direction)):\n"


def raw(c):
    """The reading until S7: the candle direction alone."""
    return f"int({c}.direction) == int(direction)"


def pair(first, second):
    return f"        if not ({first} and {second}):\n"


IN0, IN1 = "in_direction(c0, direction)", "in_direction(c1, direction)"

MUT = [
    # ---- the rule
    ("rule_reads_the_candle_direction_alone", SP, RULE, "    return int(candle.direction) == int(direction)\n"),      # before S7
    ("rule_reads_the_volume_direction_alone", SP, RULE, "    return int(candle.vol_dir) == int(direction)\n"),
    ("rule_strict_both_equal", SP, RULE,
     "    return int(candle.direction) == int(direction) and int(candle.vol_dir) == int(direction)\n"),
    ("rule_no_doji_takes_its_volume_direction", SP, RULE,
     "    return int(candle.direction) == int(direction) and int(candle.vol_dir) != -int(direction)\n"),
    ("rule_no_flat_volume", SP, RULE,
     "    return int(candle.vol_dir) == int(direction) and int(candle.direction) != -int(direction)\n"),
    ("rule_a_flat_candle_is_in_both_directions", SP, RULE, "    return int(candle.agreed) in (int(direction), 0)\n"),
    ("rule_a_split_candle_is_in_both_directions", SP, RULE, "    return int(candle.agreed) in (int(direction), 2)\n"),
    ("rule_a_split_candle_takes_its_candle_direction", SP, RULE,
     "    return int(candle.agreed) == int(direction) or int(candle.direction) == int(direction)\n"),
    ("rule_a_split_candle_takes_its_volume_direction", SP, RULE,
     "    return int(candle.agreed) == int(direction) or int(candle.vol_dir) == int(direction)\n"),
    # ---- the reader's columns
    ("agreed_is_the_candle_direction", SP, AGREED,
     '        self._cols["agreed"] = agreed_direction(self._cols["direction"], self._cols["direction"])\n'),
    ("agreed_is_the_volume_direction", SP, AGREED,
     '        self._cols["agreed"] = agreed_direction(self._cols["vol_dir"], self._cols["vol_dir"])\n'),
    ("a_missing_volume_direction_defaults_to_flat", SP, REQUIRED, "            elif False:\n"),
    # ---- every read goes through the rule: each one back on the candle direction
    ("confirming_candle_on_the_candle_direction", SP, CONF, "            if int(fwd.direction) != int(direction):\n"),
    ("forming_first_candle_on_the_candle_direction", SP, HOLD_C0,
     "        if int(c0.direction) != int(direction) or not self.check_break(c0, break_threshold, direction):\n"),
    ("forming_second_candle_on_the_candle_direction", SP, HOLD_C1,
     "        if int(c1.direction) != int(direction):\n            return False\n"),
    ("continuous_on_the_candle_direction", SP, CONT,
     "        if not all(int(c.direction) == int(direction) for c in [c0, c1, c2]):\n"),
    ("continuous_first_candle_on_the_candle_direction", SP, CONT,
     f"        if not ({raw('c0')} and all(in_direction(c, direction) for c in [c1, c2])):\n"),
    ("continuous_second_candle_on_the_candle_direction", SP, CONT,
     f"        if not ({raw('c1')} and all(in_direction(c, direction) for c in [c0, c2])):\n"),
    ("continuous_third_candle_on_the_candle_direction", SP, CONT,
     f"        if not ({raw('c2')} and all(in_direction(c, direction) for c in [c0, c1])):\n"),
    ("double_maru_first_candle_on_the_candle_direction", SP, DM, DM.replace(PAIR, pair(raw("c0"), IN1))),
    ("double_maru_second_candle_on_the_candle_direction", SP, DM, DM.replace(PAIR, pair(IN0, raw("c1")))),
    ("one_maru_continuous_first_candle_on_the_candle_direction", SP, OMC, OMC.replace(PAIR, pair(raw("c0"), IN1))),
    ("one_maru_continuous_second_candle_on_the_candle_direction", SP, OMC, OMC.replace(PAIR, pair(IN0, raw("c1")))),
    ("one_maru_opposite_first_candle_on_the_candle_direction", SP, OMO, pair(raw("c0"), "not " + IN1)),
    # ---- `one_maru_opposite`'s second candle: any candle not in the breakout direction
    ("opposite_second_on_the_candle_direction", SP, OMO, pair(IN0, "int(c1.direction) != int(direction)")),      # before S7
    ("opposite_second_must_be_against_the_direction", SP, OMO, pair(IN0, "in_direction(c1, -direction)")),
    ("opposite_second_also_not_the_candle_direction", SP, OMO,
     pair(IN0, "not in_direction(c1, direction) and int(c1.direction) != int(direction)")),
    ("opposite_second_any_candle", SP, OMO, pair(IN0, "True")),
]
