import contextlib, io, sys
sys.stdout.reconfigure(encoding="utf-8")
from engine_v2.structure.structure_engine import _make_market_structure, _pip_size_from_pair
from engine_v2.tests._cross_fib_limits import NO_P
from engine_v2.tests.test_unified_probe import _make_multicycle_data, _prepare_df
rows = _make_multicycle_data()[:12]
for i, r in enumerate(rows): print(i, r)
df = _prepare_df(rows)
ms = _make_market_structure(df, cycle0_proximity_blocked=True, cross_fib_limit=NO_P, struct_direction=1, start_idx=0, structure_id=0, timeframe="H1", pip_size=_pip_size_from_pair(df))
with contextlib.redirect_stdout(io.StringIO()):
    ms.run()
st = ms.state
print("state", st.state, "cts", st.cts, "phase", st.cts_phase, "cycle", st.cts_cycle_id, "bos", st.bos, "bos_th", st.bos_threshold,
      "bos_inner", st.bos_inner_for_cycle, "poi_inners", st.poi_inners_for_cycle, "prox pips", ms.proximity_pips, "min gap", ms._min_gap_threshold, "range", st.range_active, st.range_hi, st.range_lo, "cts_th", st.cts_threshold)
for e in ms.events:
    if e.type in ("CTS_ESTABLISHED", "CTS_CONFIRMED", "BOS_CONFIRMED", "CTS_UPDATED"): print(e.idx, e.type, e.price, {k: e.meta.get(k) for k in ("cycle_id", "via", "cts_anchor_idx", "bos_anchor_idx")})
print(df[["o","h","l","c","candle_type","direction","vol_dir","is_big_normal_as0","is_big_maru_as0","candle_len"]].to_string())
