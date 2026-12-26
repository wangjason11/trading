"""Reviewer A: the state at the apply that raises `_select_bos_on_breakout`'s assertion (seed 99 trial 2332)."""
import contextlib, importlib.util, io, sys
sys.stdout.reconfigure(encoding="utf-8")
spec = importlib.util.spec_from_file_location("rts", "engine_v2/plans/plan_e_inputs/review_scripts/random_tail_search.py")
rts = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rts)
from engine_v2.structure.structure_engine import _make_market_structure, _pip_size_from_pair
seed, want = int(sys.argv[1]), int(sys.argv[2])
for t, sd, tf, base, rows, n_waves in rts.wave_trials(seed):
    if t == want:
        break
MS = rts.MS
notes = []
_o = MS._apply_pattern_at_apply_idx
def spy(self, ev, apply_idx, kind):
    st = self.state
    if kind == "breakout":
        notes.append(f"apply {self._apply_idx(ev)} breakout {ev.name} {ev.status.value} first candle {ev.start_idx}: cts {st.cts} phase {st.cts_phase} "
                     f"cts_threshold {st.cts_threshold} winner_break_th {st.winner_break_th} confirmed by {st.cts_confirmed_method} at {st.cts_confirmed_idx} "
                     f"pullback_fired {st.pullback_fired_for_cycle} last_pullback_apply {st.last_pullback_pat_apply_idx} range_active {st.range_active}")
    return _o(self, ev, apply_idx, kind)
MS._apply_pattern_at_apply_idx = spy
log = io.StringIO()
try:
    with contextlib.redirect_stdout(log):
        df = rts._prepare_df(rows)
        ms = _make_market_structure(df, cycle0_proximity_blocked=True, cross_fib_limit=rts._NO_P, struct_direction=sd, start_idx=0,
                                    structure_id=0, timeframe=tf, pip_size=_pip_size_from_pair(df), debug_invariants=False)
        rts._ms_run(ms)
except AssertionError as e:
    print("AssertionError:", str(e)[:200])
print("\n".join(notes[-2:]))
for e in ms.events[-14:]:
    print(f"   {int(e.idx):3d} {e.type:22s} {e.price} { {k: v for k, v in e.meta.items() if k in ('via', 'reason', 'cycle_id', 'cts_anchor_idx', 'pattern_anchor_idx', 'to', 'pat', 'prev')} }")
print(df.iloc[max(0, len(df) - 8):][["o", "h", "l", "c", "candle_type", "direction", "vol_dir"]].to_string())
