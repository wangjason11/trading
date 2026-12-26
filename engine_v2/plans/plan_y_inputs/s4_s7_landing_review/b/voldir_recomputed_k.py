"""The same recomputation as voldir_recomputed.py for tests/test_plan_k_landing_a.py (its own `_k` / `_frame`)."""
import sys
sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pytest
import engine_v2.tests.test_plan_k_landing_a as tk

LOG = dict(frames=0, changed=0, rows=[])
orig = tk._frame
def frame(*rows):
    df = orig(*rows)
    if "vol_dir" not in df.columns:
        return df
    LOG["frames"] += 1
    c, o = df["c"].to_numpy(float), df["o"].to_numpy(float)
    d, v = df["direction"].to_numpy(), df["vol_dir"].to_numpy().copy()
    ch = []
    for i in range(1, len(df)):
        real = int(np.sign(round(c[i] - c[i - 1], 9)))
        if int(v[i]) == int(d[i]) and real != int(v[i]):
            ch.append((i, int(v[i]), real)); v[i] = real
    if ch:
        LOG["changed"] += 1; LOG["rows"].append(ch); df["vol_dir"] = v
    return df
tk._frame = frame
rc = pytest.main(["-q", "-p", "no:cacheprovider", "--tb=line", "engine_v2/tests/test_plan_k_landing_a.py"])
print("frames built:", LOG["frames"], "| frames with a row whose stated vol_dir is not its closes':", LOG["changed"])
for r in LOG["rows"][:12]: print("   ", r)
