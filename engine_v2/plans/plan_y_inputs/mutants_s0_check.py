"""PLAN_Y stage 2, S0 (the no-look-ahead check, `replay_viewer/check_tape.py`) — each part of the comparison, the
report's verdict and a cut run's data broken on purpose, the full suite per mutant. Written after the landing review of
S1-S3 (2026-12-25) found the tool's comparison almost unpinned (18 of 20 hand mutants passed its 15 tests).

Run (repo root): python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s0_check.py

Re-run 2026-12-26 on the code of S_Y9 (after S4-S9 had changed the tape and the check's comments):
50 / 50 KILLED (`mutants_s0_check_rerun_20261226.txt`).
"""
C = "engine_v2/replay_viewer/check_tape.py"
MUT = [
    # what is compared of a zone
    ("zone_side_not_compared", C, '            st[key + ("side",)] = z["side"]\n', ''),
    ("zone_collapsed_not_compared", C, '            st[key + ("collapsed",)] = z["collapsed"]\n', ''),
    ("zone_candle_not_compared", C, '            st[key + ("base / IC candle",)] = z["left_time"]\n', ''),
    ("zone_known_from_not_compared", C, '            st[key + ("known from step",)] = z["known_k"]\n            st[key + ("base', '            st[key + ("base'),
    ("zone_end_reason_not_compared", C, '[z["end_k"], z["end_reason"]] if ended else None', '[z["end_k"]] if ended else None'),
    ("zone_bounds_now_not_compared", C, '            st[key + ("top, bottom now",)] = [steps[-1][2], steps[-1][3]]\n', ''),
    ("zone_bound_steps_not_compared", C, '            st[key + ("bound steps so far",)] = [[s[0], s[2], s[3], s[4]] for s in steps]\n', ''),
    ("zone_stretches_not_compared", C, '            st[key + ("active stretches so far",)] = stretches\n', ''),
    ("zone_hovers_but_lenses_skipped", C, '            for h, v in z["hover"].items():\n', '            for h, v in z["hover"].items():\n                if h != "lenses":\n                    continue\n'),
    ("only_the_first_zone_of_a_group", C, '        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))):',
     '        for n, z in enumerate(sorted(g, key=lambda z: (z["left_time"], z["known_k"]))[:1]):'),
    # as of the step
    ("zone_end_shown_before_its_step", C, 'ended = z["end_k"] is not None and z["end_k"] <= k', 'ended = z["end_k"] is not None'),
    ("zone_known_before_its_step", C, '        if z["type"] == "zone" and z["known_k"] <= k:', '        if z["type"] == "zone":'),
    ("zone_bound_steps_after_the_step", C, '            steps = [s for s in z["steps"] if s[0] <= k]', '            steps = list(z["steps"])'),
    ("zone_stretch_end_after_the_step", C, '[a, b if b is not None and b <= k else None] for a, b in z["active"] if a <= k]', '[a, b] for a, b in z["active"] if a <= k]'),
    ("event_known_before_its_step", C, '        if e["type"] == "event" and e["known_k"] <= k:', '        if e["type"] == "event":'),
    ("line_corner_after_the_step", C, '                st[("line", owner, f"c{c[\'c\']}", part)] = [p for p in c[part] if p[0] <= k]', '                st[("line", owner, f"c{c[\'c\']}", part)] = list(c[part])'),
    ("record_known_before_its_step", C, '        if r["known_k"] > k:\n            continue\n        key = ("record"', '        key = ("record"'),
    # events, lines, records
    ("event_price_not_compared", C, '            st[key + ("price",)] = e["price"]\n', ''),
    ("event_hover_not_compared", C, '            st[key + ("hover",)] = e["hover"]\n', ''),
    ("event_known_from_not_compared", C, '            st[key + ("exists",)] = True\n            st[key + ("known from step",)] = e["known_k"]\n', '            st[key + ("exists",)] = True\n'),
    ("line_bos_conf_not_compared", C, '            for part in ("bos", "conf"):', '            for part in ():'),
    ("line_cts_not_compared", C, '            for part in ("cts", "cand"):', '            for part in ("cand",):'),
    ("line_candidates_not_compared", C, '            for part in ("cts", "cand"):', '            for part in ("cts",):'),
    ("line_end_not_compared", C, 'st[("line", owner, "structure", "ended at step")] = line["end_k"] if line["end_k"] is not None and line["end_k"] <= k else None', 'pass'),
    ("record_sub_not_compared", C, '        st[key + ("its sub",)] = stable(r["sub"])\n', ''),
    ("record_end_reason_not_compared", C, '[r["end_k"], r["end_reason"]] if r["end_k"] is not None', '[r["end_k"]] if r["end_k"] is not None'),
    ("record_known_from_not_compared", C, '        st[key + ("known from step",)] = r["known_k"]\n', ''),
    ("subs_matched_by_their_number", C, '        return re.sub(r"M15 sub (\\d+)", lambda m: "M15 sub" + tape["subs"][m.group(1)], owner)', '        return owner'),
    # the difference lines
    ("only_in_the_cut_dropped", C, '    for key in sorted(new):\n        lines.append(("only in the cut", key + ("",), describe(b, key, clock)))\n', ''),
    ("only_on_the_tape_dropped", C, '    for key in sorted(gone):\n        lines.append(("only on the tape", key + ("",), describe(a, key, clock)))\n', ''),
    ("a_whole_structure_dropped_silently", C, '            lines.append((side, ("structure", owner, "all of it", ""),', '            (lambda *a: None)((side, ("structure", owner, "all of it", ""),'),
    # the report
    ("a_failed_cut_counts_clean", C, '            summary.append((n, "FAILED " + why[:160]))', '            summary.append((n, "0 differences (failed)"))'),
    ("every_differing_cut_allowed", C, '    bad = differ - allowed', '    bad = set()'),
    ("no_cut_allowed", C, '    bad = differ - allowed', '    bad = set(differ)'),
    ("any_failed_cut_before_a_tape_is_clean", C, 'if cut["error"] and re.search(r"min\\(\\) .*empty", cut["error"]) and not state_at(base, k):', 'if cut["error"] and not state_at(base, k):'),
    ("an_empty_run_failure_is_clean_anywhere", C, 'if cut["error"] and re.search(r"min\\(\\) .*empty", cut["error"]) and not state_at(base, k):', 'if cut["error"] and re.search(r"min\\(\\) .*empty", cut["error"]):'),
    ("the_cut_size_is_not_checked", C, '        assert cut["n_m15"] == k + 1, (n, cut["n_m15"], k)\n', ''),
    ("the_cut_compared_one_step_late", C, '        k = max(i for i, h in enumerate(hour_of) if h <= n)\n', '        k = max(i for i, h in enumerate(hour_of) if h <= n) + 1\n        cut["n_m15"] += 1\n'),
    ("the_report_always_passes", C, '    return len(bad)\n', '    return 0\n'),
    # a cut run
    ("the_cut_run_sees_the_whole_m15_frame", C, '        m15 = m15[pd.to_datetime(m15["time"], utc=True) < hour_end].copy().reset_index(drop=True)', '        m15 = m15.copy().reset_index(drop=True)'),
    ("the_cut_run_sees_one_more_hour", C, '        h1 = h1.iloc[:int(name) + 1].copy().reset_index(drop=True)', '        h1 = h1.iloc[:int(name) + 2].copy().reset_index(drop=True)'),
    ("the_m15_cut_keeps_the_next_candle", C, 'm15 = m15[pd.to_datetime(m15["time"], utc=True) < hour_end]', 'm15 = m15[pd.to_datetime(m15["time"], utc=True) <= hour_end]'),
    ("a_cut_at_the_pick_candle_is_skipped", C, '        if int(name) < int(handed["start_idx"]):', '        if int(name) <= int(handed["start_idx"]):'),
    ("a_cut_before_the_pick_still_runs", C, '        if int(name) < int(handed["start_idx"]):\n            return False\n', ''),
    ("the_handed_pick_given_to_every_frame", C, '            if not is_main(df):\n                return orig(df, **kw)\n            return StartDecision(', '            return StartDecision('),
    ("the_pick_recorded_for_any_frame", C, '            if is_main(df):\n                json.dump(', '            if True:\n                json.dump('),
    ("the_handed_direction_flipped", C, 'struct_direction=int(handed["struct_direction"]),', 'struct_direction=-int(handed["struct_direction"]),'),
    ("a_failed_run_raises_nothing_and_records_nothing", C, '        result["error"] = traceback.format_exc()', '        pass'),
    # the sample
    ("the_sample_skips_the_hours_around_a_stamp", C, '            hours.update((hour_of[k] - 1, hour_of[k], hour_of[k] + 1))', '            hours.update((hour_of[k],))'),
    ("the_sample_skips_zone_ends", C, '            if e["end_k"] is not None:\n                ks.add(e["end_k"])\n', ''),
]
