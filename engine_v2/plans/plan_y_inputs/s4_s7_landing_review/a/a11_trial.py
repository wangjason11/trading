"""Reviewer A: ONE trial of the WAVES synthetic stream (random_tail_search.py) through whichever engine_v2 tree is
first on PYTHONPATH. usage: a11_trial.py TOOL_PATH SEED TRIAL [dump]"""
import contextlib, importlib.util, io, json, sys, traceback
sys.stdout.reconfigure(encoding="utf-8")
tool, seed, want = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = importlib.util.spec_from_file_location("rts", tool)
rts = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rts)
import engine_v2
from engine_v2.structure.structure_engine import _make_market_structure, _pip_size_from_pair
for t, sd, tf, base, rows, n_waves in rts.wave_trials(seed):
    if t == want:
        break
log = io.StringIO()
err = None
ms = None
try:
    with contextlib.redirect_stdout(log):
        df = rts._prepare_df(rows)
        ms = _make_market_structure(df, cycle0_proximity_blocked=True, cross_fib_limit=rts._NO_P, struct_direction=sd,
                                    start_idx=0, structure_id=0, timeframe=tf, pip_size=_pip_size_from_pair(df),
                                    debug_invariants=False)
        rts._ms_run(ms)
except Exception as e:  # noqa: BLE001
    err = f"{type(e).__name__}: {str(e)[:300]}"
print(f"tree {engine_v2.__file__}")
print(f"  seed {seed} trial {want}: sd {sd} tf {tf} base {base} candles {len(rows)} -> {'ERROR ' + err if err else 'ran to the end'}")
if ms is not None:
    for e in ms.events:
        if e.type in ("CTS_ESTABLISHED", "CTS_CONFIRMED", "BOS_CONFIRMED", "CTS_RECONFIRMED") or (e.type == "STATE_CHANGED" and e.meta.get("to") in ("pullback", "reversal")):
            m = e.meta
            print(f"    {int(e.idx):3d} {e.type:16s} cycle {m.get('cycle_id')} via {m.get('via') or m.get('pat')} pattern_anchor {m.get('pattern_anchor_idx')} cts_anchor {m.get('cts_anchor_idx')} bos_anchor {m.get('bos_anchor_idx')} price {e.price}")
    for line in log.getvalue().splitlines():
        if "VOID" in line or "WARNING" in line:
            print("    log:", line[:230])
if len(sys.argv) > 4:
    print(json.dumps(dict(sd=sd, tf=tf, rows=rows)))
