"""The order / reach / candle-count mutants, to be run with the constants test deselected (does a BEHAVIOUR test kill them?)."""
import importlib.util, os
def _load(p):
    spec = importlib.util.spec_from_file_location("x", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.MUT
HERE = os.path.dirname(os.path.abspath(__file__))
SP = "engine_v2/patterns/structure_patterns.py"
s4 = [m for m in _load("engine_v2/plans/plan_y_inputs/mutants_s4.py") if m[0].startswith(("order_", "reach_"))]
mine = [m for m in _load(os.path.join(HERE, "my_mutants.py")) if "_order_" in m[0]]
CANDLES = 'PATTERN_CANDLES = {"continuous": 3, "one_maru_opposite": 2, "one_maru_continuous": 2, "double_maru": 2}\n'
extra = [
    ("C01_candles_double_maru_3", SP, CANDLES, 'PATTERN_CANDLES = {"continuous": 3, "one_maru_opposite": 2, "one_maru_continuous": 2, "double_maru": 3}\n'),
    ("C02_candles_continuous_2", SP, CANDLES, 'PATTERN_CANDLES = {"continuous": 2, "one_maru_opposite": 2, "one_maru_continuous": 2, "double_maru": 2}\n'),
]
MUT = s4 + mine + extra
