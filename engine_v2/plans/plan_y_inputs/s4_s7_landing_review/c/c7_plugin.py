"""pytest plugin (reviewer C): count calls of candles_v2.compute_volume_features on frames WITHOUT a `volume` column
(the placeholder path writes vol_dir = 0 on every row), per test file. Nothing in the repo is changed."""
import collections
from engine_v2.features import candles_v2
CALLS = collections.Counter(); NOVOL = collections.Counter(); CUR = {"f": "?"}
_orig = candles_v2.compute_volume_features
def _wrapped(df):
    CALLS[CUR["f"]] += 1
    if "volume" not in df.columns:
        NOVOL[CUR["f"]] += 1
    return _orig(df)
candles_v2.compute_volume_features = _wrapped
def pytest_runtest_setup(item):
    CUR["f"] = item.nodeid.split("::")[0].split("/")[-1]
def pytest_sessionfinish(session, exitstatus):
    print("\n[reviewer C] compute_volume_features calls per test file: total / on a frame without `volume`")
    for f in sorted(CALLS):
        print(f"   {f}: {CALLS[f]} / {NOVOL[f]}")
    print(f"   ALL: {sum(CALLS.values())} / {sum(NOVOL.values())}")
