"""Item 4(b): the hand-built pattern frames with `vol_dir` RECOMPUTED from the fixture's own closes (sign(c - previous c))
wherever the helper's default (vol_dir = the candle's own direction) was left untouched. Which tests change outcome?

    PYTHONPATH=. python voldir_recomputed.py            (read-only; pytest in-process, no cache)
Only frames of at most 12 rows are recomputed (the hand-built ones; the seeded random frames are left alone).
"""
import json
import os
import sys

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
import pytest

import engine_v2.tests.test_plan_y_s4_first_success as t4
import engine_v2.tests.test_plan_y_s5_own_shape as t5
import engine_v2.tests.test_plan_y_s6_shape3_maru as t6
import engine_v2.tests.test_plan_y_s7_direction_rule as t7

LOG = dict(frames=0, frames_changed=0, rows_changed=0, split_made=0, per_test={})
CUR = {"test": None}
orig_frame = t4._frame


def frame(*rows):
    df = orig_frame(*rows)
    if len(df) > 12 or "vol_dir" not in df.columns:
        return df
    LOG["frames"] += 1
    c, o = df["c"].to_numpy(float), df["o"].to_numpy(float)
    d, v = df["direction"].to_numpy().copy(), df["vol_dir"].to_numpy().copy()
    changed = []
    for i in range(1, len(df)):
        untouched = int(d[i]) == int(np.sign(c[i] - o[i])) and int(v[i]) == int(d[i])
        real = int(np.sign(round(c[i] - c[i - 1], 9)))
        if untouched and real != int(v[i]):
            changed.append((i, int(v[i]), real))
            LOG["split_made"] += int(real == -int(d[i]) and d[i] != 0)
            v[i] = real
    if changed:
        LOG["frames_changed"] += 1
        LOG["rows_changed"] += len(changed)
        LOG["per_test"].setdefault(CUR["test"], []).append(changed)
        df["vol_dir"] = v
    return df


for m in (t4, t5, t6, t7):
    m._frame = frame


class Plugin:
    def pytest_runtest_setup(self, item):
        CUR["test"] = item.nodeid.split("::", 1)[1]

    def pytest_terminal_summary(self, terminalreporter):
        failed = [r.nodeid.split("::", 1)[1] for r in terminalreporter.stats.get("failed", [])]
        passed = [r.nodeid.split("::", 1)[1] for r in terminalreporter.stats.get("passed", [])]
        touched = set(LOG["per_test"])
        out = dict(frames=LOG["frames"], frames_changed=LOG["frames_changed"], rows_changed=LOG["rows_changed"],
                   rows_that_became_split=LOG["split_made"], tests_run=len(failed) + len(passed), tests_failed=len(failed),
                   tests_with_a_changed_frame=len(touched), failed_with_a_changed_frame=len(touched & set(failed)),
                   passed_with_a_changed_frame=sorted(touched & set(passed)), failed=sorted(failed),
                   failed_without_a_changed_frame=sorted(set(failed) - touched), detail={t: LOG['per_test'][t] for t in failed if t in LOG['per_test']})
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "voldir_recomputed.json"), "w"), indent=1)


T = "engine_v2/tests/"
rc = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=no", T + "test_plan_y_s4_first_success.py", T + "test_plan_y_s5_own_shape.py",
                  T + "test_plan_y_s6_shape3_maru.py", T + "test_plan_y_s7_direction_rule.py"], plugins=[Plugin()])
