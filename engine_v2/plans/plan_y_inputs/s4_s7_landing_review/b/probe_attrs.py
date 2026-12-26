import contextlib, io, pickle, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
import engine_v2.multitf.data_bridge as db
import engine_v2.pipeline.orchestrator as orch
import engine_v2.replay_viewer.check_tape as ct
work = Path(sys.argv[1])
d = pickle.load(open(work / "data.pkl", "rb"))
h1, m15 = d["h1"], d["m15"]; h1.attrs["pair"] = d["pair"]
def cached(pair, tf, s, e, chunk_days=14):
    o = m15.copy(); o.attrs["pair"] = pair; return o
db.fetch_lower_tf_data = cached
assert ct.hand_over_pick(work, "base", h1)
with contextlib.redirect_stdout(io.StringIO()):
    res = orch.run_pipeline(h1, lower_timeframes=d["lower"], floor_seeds=d["seeds"])
def desc(v):
    return f"{type(v).__name__}" + (f"[{len(v)}]" if hasattr(v, "__len__") and not isinstance(v, str) else "")
print("res.meta:", {k: desc(v) for k, v in res.meta.items()})
print("res.df.attrs:", {k: desc(v) for k, v in res.df.attrs.items()})
for lens, df in (res.meta.get("sub_lens_dfs") or {}).items():
    print(lens, "attrs:", {k: desc(v) for k, v in df.attrs.items()})
