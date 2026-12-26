"""Reviewer A, check 2 at the market-structure level: the J2 re-read (market_structure.py:1363-1370) on the WAVES
synthetic stream of `plans/plan_e_inputs/review_scripts/random_tail_search.py` (the PLAN_J corpus generator).

For every J2 re-read (cts CONFIRMED and winner_break_th != cts_threshold) classify:
  same      - `again` = the same (name, apply): applied
  genuine   - VOID, and the picked pattern's OWN function no longer qualifies against cts_threshold
  other_won - VOID although the picked pattern's own function STILL gives the same (name, apply) against
              cts_threshold: another pattern of the watch succeeds first against it (name / apply mismatch)
  earlier   - VOID although the picked pattern's own function qualifies against cts_threshold on an EARLIER candle

usage: a2_void_corpus.py SEED N
"""
import contextlib
import importlib.util
import io
import json
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

REPO_TOOL = "engine_v2/plans/plan_e_inputs/review_scripts/random_tail_search.py"
spec = importlib.util.spec_from_file_location("rts", REPO_TOOL)
rts = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(rts)

from engine_v2.common.types import PatternStatus  # noqa: E402
from engine_v2.structure.structure_engine import _make_market_structure, _pip_size_from_pair  # noqa: E402

MS = rts.MS
found = []
counts = Counter()


def _ap(ev):
    return ev.confirmation_idx if ev.status == PatternStatus.CONFIRMED else ev.end_idx


_o = MS._apply_pattern_at_apply_idx


def _spy(self, ev, apply_idx, kind):
    st = self.state
    if kind == "breakout" and st.cts is not None and st.cts_phase == "CONFIRMED" and st.winner_break_th != st.cts_threshold:
        thr = st.cts_threshold
        again = self._bp.detect_best_for_anchor(int(ev.start_idx), self.struct_direction, thr)
        own = getattr(self._bp, ev.name)(int(ev.start_idx), self.struct_direction, thr)
        own_ok = own is not None and own.status in (PatternStatus.SUCCESS, PatternStatus.CONFIRMED)
        void = again is None or again.name != ev.name or _ap(again) != _ap(ev)
        if not void:
            kind_ = "same"
        elif not own_ok:
            kind_ = "genuine"
        elif _ap(own) == _ap(ev):
            kind_ = "other_won"
        elif _ap(own) < _ap(ev):
            kind_ = "earlier"
        else:
            kind_ = "later"
        counts[kind_] += 1
        if kind_ in ("other_won", "earlier", "later"):
            found.append(dict(trial=self._trial, kind=kind_, tf=self.timeframe, sd=self.struct_direction,
                              picked=f"{ev.name}@{int(ev.start_idx)}->{_ap(ev)} ({ev.status.value})",
                              detected_against=st.winner_break_th, cts_threshold=thr,
                              own=f"{own.name}->{_ap(own)} ({own.status.value})",
                              again=None if again is None else f"{again.name}->{_ap(again)} ({again.status.value})"))
    return _o(self, ev, apply_idx, kind)


MS._apply_pattern_at_apply_idx = _spy

seed, n = int(sys.argv[1]), int(sys.argv[2])
errs = 0
for t, sd, tf, base, rows, n_waves in rts.wave_trials(seed):
    if t >= n:
        break
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            df = rts._prepare_df(rows)
            ms = _make_market_structure(df, cycle0_proximity_blocked=True, cross_fib_limit=rts._NO_P,
                                        struct_direction=sd, start_idx=0, structure_id=0, timeframe=tf,
                                        pip_size=_pip_size_from_pair(df), debug_invariants=False)
            ms._trial = (seed, t)
            rts._ms_run(ms)
    except Exception as e:  # noqa: BLE001
        errs += 1
        import traceback
        print(f'ERROR trial {t} sd {sd} tf {tf} base {base} n {len(rows)}: {type(e).__name__}: {str(e)[:400]}')
        print('   ', ' | '.join(traceback.format_exc().splitlines()[-7:-1]))
print(f"seed {seed}, {n} trials, {errs} errors; J2 re-reads by kind: {dict(counts)}")
for f in found:
    print(json.dumps(f))
