"""Reviewer A, check 2: the J2 re-read at market_structure.py:1364-1365.

    again = self._bp.detect_best_for_anchor(int(ev.start_idx), self.struct_direction, st.cts_threshold)
    if again is None or again.name != ev.name or self._apply_idx(again) != int(apply_idx):  -> VOID

The spec says "unless the same pattern (name, apply) qualifies, the breakout is VOID". Since S4 `detect_best_for_anchor`
returns the FIRST success of the watch, and a threshold switches on branches that do not exist without one
(`c1_tail_check` is False with threshold None). So: the pattern picked with no threshold can STILL qualify against the
threshold while the watch against the threshold is won earlier by another pattern -> the comparison fails -> VOID.
"""
import importlib.util
import sys

sys.stdout.reconfigure(encoding="utf-8")

from engine_v2.common.types import PatternStatus
from engine_v2.patterns.structure_patterns import BreakoutPatterns
from engine_v2.tests.test_plan_y_s4_first_success import _frame, _k

spec = importlib.util.spec_from_file_location("pre_s4", __file__.replace("a1_void_reread.py", "pre_s4_structure_patterns.py"))
pre = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pre)


def apply_idx(ev):
    return ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx


REST = _k(1.000, 1.001, 0.990, 0.992, "pinbar")
# c0: a big maru up, closes 1.148, mid 1.124, high 1.150
C0 = _k(1.100, 1.150, 1.098, 1.148, "maru", is_big_maru_as0=1, is_big_normal_as0=1)
# c1: a big normal up; its LOW 1.120 is under c0's mid 1.124 (one_maru_continuous' main check fails) and above the
# threshold T = 1.110; it closes 1.160 above c0's high 1.150 (the alt check, which exists only WITH a threshold)
C1 = _k(1.146, 1.164, 1.120, 1.160, "normal", is_big_normal_as1=1)
# c2: a big maru up closing beyond both highs
C2 = _k(1.160, 1.200, 1.158, 1.198, "maru", is_big_normal_as2=1)
df = _frame(REST, C0, C1, C2, REST, REST, REST, REST)
T = 1.110   # the cts_threshold "as it stands at the apply": c0 closes 1.148 above it

for label, mod in (("HEAD", None), ("pre-S4 (38d51d0)", pre)):
    bp = BreakoutPatterns(df) if mod is None else mod.BreakoutPatterns(df.drop(columns=["vol_dir"]))
    ev = bp.detect_best_for_anchor(1, 1, None)          # the winner picked at the anchor, no range active
    again = bp.detect_best_for_anchor(1, 1, T)          # line 1364
    own = getattr(bp, ev.name)(1, 1, T)                 # ev's OWN pattern function against the threshold
    void = again is None or again.name != ev.name or apply_idx(again) != apply_idx(ev)   # line 1365
    print(f"{label}:")
    print(f"  picked at the anchor (threshold None): {ev.name} {ev.status.value} apply {apply_idx(ev)}")
    print(f"  the same pattern against T={T}:        {own.name} {own.status.value} apply {apply_idx(own)}"
          f"  -> 'the same pattern (name, apply) qualifies': {own.name == ev.name and apply_idx(own) == apply_idx(ev)}")
    print(f"  line 1364 `again` against T={T}:       {again.name} {again.status.value} apply {apply_idx(again)}")
    print(f"  line 1365 -> VOID: {void}")
