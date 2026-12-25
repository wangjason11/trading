"""PLAN_Y stage 2, S2 (a duplicate first_confluence probe is known at its trigger) — each rule broken on purpose, the full
suite per mutant.

Run (repo root): python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s2.py
"""
E = "engine_v2/multitf/entity_df_mutation.py"
S = "engine_v2/multitf/lifecycle_sweep.py"
MUT = [
    ("no_lookup_without_a_bound", E, "known = None if pool is None else _cached_probe_hit(", "known = None if True else _cached_probe_hit("),
    ("lookup_only_when_pending", E, "known = None if pool is None else _cached_probe_hit(", "known = None if pool is None or raw_end is not None else _cached_probe_hit("),
    ("lookup_with_the_other_direction", E, "direction=int(trigger.lower_sd),\n            input_idx=int(m15_input_idx), reference_zone=ref_zone, probe_end_idx=None",
     "direction=-int(trigger.lower_sd),\n            input_idx=int(m15_input_idx), reference_zone=ref_zone, probe_end_idx=None"),
    ("duplicate_not_flagged_as_a_cache_hit", E, "probe_input_idx=int(m15_input_idx), cache_hit=True,\n        )\n\n    starting_idx, finalize_idx, cond, bos0_inner, status, cache_hit = _probe_with_cache(",
     "probe_input_idx=int(m15_input_idx), cache_hit=False,\n        )\n\n    starting_idx, finalize_idx, cond, bos0_inner, status, cache_hit = _probe_with_cache("),
    ("duplicate_loses_its_m15_input", E, "probe_input_idx=int(m15_input_idx), cache_hit=True,\n        )\n\n    starting_idx, finalize_idx, cond, bos0_inner, status, cache_hit = _probe_with_cache(",
     "probe_input_idx=None, cache_hit=True,\n        )\n\n    starting_idx, finalize_idx, cond, bos0_inner, status, cache_hit = _probe_with_cache("),
    ("a_pending_trigger_warns", E, 'no_bound = "probe pending"', 'no_bound = warn = "probe pending"'),
    ("an_empty_window_is_probed", E, "            m15_probe_end_idx = None\n", "            pass\n"),
    ("a_bad_bound_no_longer_named_first", E, "if warn is not None:                             # a bad bound is named first, as before S2", "if False:"),
    ("the_log_hides_the_missing_bound", E, 'bound = f"no probe bound ({no_bound})"', 'bound = "probe_end_idx=None"'),
    ("the_reference_tripwire_skipped_without_a_bound", E, "    if cached_ref is None or not math.isclose(ref_inner, float(cached_ref), abs_tol=1e-9):\n        print(\n            f\"[probe_cache] REF-ZONE DIFFERS",
     "    if probe_end_idx is not None and (cached_ref is None or not math.isclose(ref_inner, float(cached_ref), abs_tol=1e-9)):\n        print(\n            f\"[probe_cache] REF-ZONE DIFFERS"),
    ("pending_never_asked", S, "if self.tables.has_cycle(S, C) and not self.tables.is_collapsed(S, C):", "if False:"),
    ("pending_asked_in_a_collapsed_cycle", S, "if self.tables.has_cycle(S, C) and not self.tables.is_collapsed(S, C):", "if self.tables.has_cycle(S, C):"),
    ("pending_asked_in_a_cycle_that_is_not_there", S, "if self.tables.has_cycle(S, C) and not self.tables.is_collapsed(S, C):", "if not self.tables.has_cycle(S, C) or not self.tables.is_collapsed(S, C):"),
    ("a_probe_without_its_bound_accepted", S, "assert known.cache_hit, ", "assert True, "),
    ("the_duplicate_is_asked_twice", S, "if resolved is not None:                  # already asked", "if False:  # already asked"),
    ("a_pending_duplicate_stays_unresolved", S, "                    self._resolve_and_record(t, idx, resolved=known)\n                    return\n", "                    pass\n"),
]
