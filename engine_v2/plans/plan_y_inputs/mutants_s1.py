"""PLAN_Y stage 2, S1 (`created_idx`; a trigger is processed at it) — each rule broken on purpose, the full suite per mutant.

Run (repo root): python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s1.py
"""
P = "engine_v2/multitf/sub_structure_pool.py"
S = "engine_v2/multitf/lifecycle_sweep.py"
E = "engine_v2/debug/export_sub_tables.py"
MUT = [
    ("created_is_the_trigger", P, "return max(int(self.trigger_idx), int(self.parent_floor_idx))", "return int(self.trigger_idx)"),
    ("created_is_the_floor", P, "return max(int(self.trigger_idx), int(self.parent_floor_idx))", "return int(self.parent_floor_idx)"),
    ("created_is_the_earlier", P, "return max(int(self.trigger_idx), int(self.parent_floor_idx))", "return min(int(self.trigger_idx), int(self.parent_floor_idx))"),
    ("fire_at_the_trigger", S, "return max(int(t.trigger_idx), int(self.tables.floor(S, C)))", "return int(t.trigger_idx)"),
    ("fire_at_the_floor", S, "return max(int(t.trigger_idx), int(self.tables.floor(S, C)))", "return int(self.tables.floor(S, C))"),
    ("run_pushes_at_the_trigger", S, "self._push(self._fire_idx(t), _PHASE_FIRE", "self._push(t.trigger_idx, _PHASE_FIRE"),
    ("proximity_pushes_at_the_trigger", S, "self._push(self._fire_idx(trig), _PHASE_FIRE", "self._push(trig.trigger_idx, _PHASE_FIRE"),
    ("collapsed_cycle_fires_at_the_floor", S, "if not self.tables.has_cycle(S, C) or self.tables.is_collapsed(S, C):", "if not self.tables.has_cycle(S, C):"),
    ("no_processed_before_created_check", S, "assert int(idx) >= max(int(t.trigger_idx), floor), (", "assert True, ("),
    ("created_idx_not_exported", E, '+ ["is_zero_length", "created_idx"])', '+ ["is_zero_length"])'),
    ("created_idx_not_last", E, '+ ["is_zero_length", "created_idx"])', '+ ["created_idx", "is_zero_length"])'),
]
