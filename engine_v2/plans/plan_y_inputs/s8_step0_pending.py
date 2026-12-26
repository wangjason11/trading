"""PLAN_Y stage 2 S8, step 0 - one open reading (the S4-S7 landing review, reviewer C 3): `continuous` on its SECOND
candle reads `pending` while its fail is already certain - its shape is fixed by the first two candles, and when that
shape's first two conditions are both false at most 1 of 3 can hold. The user's rule (sec. 10.6d): "If c1 does not
break a must have, then status remains pending until we evaluate c2" - conditions are not must-haves, so today's
reading is the rule as said. In a watch set the difference is the LOCK: a watch whose last live pattern is such a
`continuous` holds the edge one candle longer.

Both readings, with the watch sets on, per window: the sets that end otherwise, and the tables that differ.

    PYTHONIOENCODING=utf-8 PYTHONPATH=. python -W ignore engine_v2/plans/plan_y_inputs/s8_step0_pending.py WORK...
"""
import sys
from collections import Counter
from pathlib import Path

import engine_v2.patterns.structure_patterns as sp
import engine_v2.plans.plan_y_inputs.s8_step0 as t

BP, STATUS = sp.BreakoutPatterns, sp.BreakoutPatterns.status_at
seen = Counter()


def early(self, pattern, idx, direction, break_threshold, k):
    s = STATUS(self, pattern, idx, direction, break_threshold, k)
    if pattern != "continuous" or s != sp.PENDING or int(k) != int(idx) + 1:
        return s
    c0, c1 = self._row(idx), self._row(idx + 1)
    shape = self._continuous_shape(c0, c1)
    big0 = int(getattr(c0, "is_big_normal_as0", 0)) == 1
    if shape == 1:
        second = True
    elif shape == 2:
        ext = float(c0.h) if direction == 1 else float(c0.l)
        second = abs(float(c1.c) - ext) <= 0.00015
    else:
        second = int(getattr(c1, "is_big_normal_as1", 0)) == 1
    if big0 or second:
        return s
    seen[f"shape {shape}"] += 1
    return sp.FAIL


def main():
    tot = Counter()
    for w in sys.argv[1:]:
        work = Path(w)
        a = t.run(work, True)
        BP.status_at = early
        seen.clear()
        try:
            b = t.run(work, True)
        finally:
            BP.status_at = STATUS
        print(f"\n================ {work.name}: second-candle reads turned from pending to fail inside the run: {dict(seen)}")
        sa, sb = t.structures(a), t.structures(b)
        n = 0
        for key in sorted(set(sa) | set(sb), key=lambda k: (k[0], k[2])):
            x = t.sets_of(sa[key][1]) if key in sa else None
            y = t.sets_of(sb[key][1]) if key in sb else None
            if x != y:
                n += 1
                print(f"  {key[0]} structure / sub starting {key[2]} (direction {key[1]:+d}):")
                for label, sets in (("pending until the third candle", x), ("fail on the second candle", y)):
                    for s in sets or []:
                        print(f"      {label}: set {s[0]}..{s[3]} watches {[(i, round(l, 5)) for i, l in s[1]]} {s[2]} {s[4]} released {s[5]}")
        ta, tb = t.tables(a), t.tables(b)
        changed = [k for k in sorted(set(ta) | set(tb)) if ta.get(k) != tb.get(k)]
        print(f"  structures whose sets differ: {n}; tables that differ: {len(changed)} {changed}")
        for k in changed:
            if k.endswith(" events"):
                ca, cb = Counter(ta[k]), Counter(tb[k])
                for mark, rows in (("-", (ca - cb).elements()), ("+", (cb - ca).elements())):
                    for r in sorted(rows, key=lambda r: int(r.split(" @")[1].split(" ")[0])):
                        print(f"        {mark} {r.split(' || ')[0]}")
        tot["structures whose sets differ"] += n
        tot["tables that differ"] += len(changed)
        tot["reads turned to fail"] += sum(seen.values())
    print("\n================ all windows:", dict(tot))


if __name__ == "__main__":
    main()
