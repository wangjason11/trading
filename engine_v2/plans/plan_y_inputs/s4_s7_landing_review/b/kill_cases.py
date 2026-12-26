"""Hand cases that separate the surviving mutants from the code (the tests' own helpers; nothing written)."""
import sys, types
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import engine_v2.patterns.structure_patterns as sp
from engine_v2.tests.test_plan_y_s4_first_success import _k, _frame
from engine_v2.tests.test_plan_y_s5_own_shape import N0, P1_FAR, REST, _mirror

S = "<review-scratch>/b/"
SRC = open(sp.__file__, encoding="utf-8").read()

def mutant(old, new):
    assert SRC.count(old) == 1
    m = types.ModuleType("sp_mut"); m.__dict__["__name__"] = "sp_mut"; sys.modules["sp_mut"] = m
    exec(compile(SRC.replace(old, new), "sp_mut", "exec"), m.__dict__)
    return m

def show(tag, mod, df, i, d, T=None):
    bp = mod.BreakoutPatterns(df)
    ev = bp.detect_best_for_anchor(i, d, T)
    print(f"   {tag:8s}", None if ev is None else (ev.name, ev.status.value, ev.end_idx, ev.confirmation_idx, ev.confirmation_threshold))

# ---- B29: `continuous` waits; the SECOND candle's wick is the highest of the three
M2_IN = _k(1.112, 1.1165, 1.111, 1.116, "maru", is_big_normal_as2=1)      # closes under the second candle's high 1.118
CONF = _k(1.116, 1.1175, 1.1155, 1.117, "normal")                          # closes 1.117: over 1.1165, under 1.118
rows = (REST, N0, P1_FAR, M2_IN, CONF, REST)
EXTREME = "        extreme = max(float(c0.h), float(c1.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c1.l), float(c2.l))\n"
b29 = mutant(EXTREME, "        extreme = max(float(c0.h), float(c2.h)) if direction == 1 else min(float(c0.l), float(c2.l))\n")
for d, fr in ((1, _frame(*rows)), (-1, _frame(*map(_mirror, rows)))):
    print(f"B29 case, direction {d:+d}: normal (high 1.112) / pinbar (high 1.118) / maru closing 1.116 / a normal candle closing 1.117")
    show("code", sp, fr, 1, d); show("B29", b29, fr, 1, d)

# ---- B82: a first candle closing AT the edge, direction down
c0 = _mirror(_k(1.100, 1.150, 1.098, 1.148, "maru", is_big_normal_as0=1, is_big_maru_as0=1))
c1 = _mirror(_k(1.148, 1.190, 1.147, 1.188, "maru", is_big_normal_as1=1, is_big_maru_as1=1))
fr = _frame(_mirror(REST), c0, c1, _mirror(REST))
b82 = mutant("        return candle.c > threshold if direction == 1 else candle.c < threshold\n",
             "        return candle.c > threshold if direction == 1 else candle.c <= threshold\n")
print("B82 case, direction -1: the first candle closes AT the edge", float(fr.at[1, "c"]))
show("code", sp, fr, 1, -1, float(fr.at[1, "c"])); show("B82", b82, fr, 1, -1, float(fr.at[1, "c"]))

# ---- B33: shape 2, the second candle closes 2.0 pips beyond the first candle's high (the rule: within 1.5 pips)
from engine_v2.tests.test_plan_y_s5_own_shape import P0, M2
P1_2 = _k(1.110, 1.118, 1.108, 1.1122, "pinbar")
fr = _frame(REST, P0, P1_2, M2, REST)
b33 = mutant("                abs(float(c1.c) - float(c0.h)) <= 0.00015\n", "                abs(float(c1.c) - float(c0.h)) <= 0.00021\n")
print("B33 case (near = 2.1 pips), direction +1: pinbar (high 1.112) / pinbar closing 1.1122 (2.0 pips beyond) / big maru beyond both")
for tag, mod in (("code", sp), ("B33", b33)):
    ev = mod.BreakoutPatterns(fr).continuous(1, 1, do_confirm=False)
    print(f"   {tag:8s}", None if ev is None else (ev.status.value, ev.debug.get("variant")))
