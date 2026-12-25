"""PLAN_Y stage 2, S3 (every as-of POI pick kept) — each rule broken on purpose, the full suite per mutant.

Run (repo root): python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s3.py
"""
P = "engine_v2/zones/poi_zones.py"
F = "engine_v2/zones/fib_tracker.py"
O = "engine_v2/pipeline/orchestrator.py"
B = "engine_v2/multitf/pooled_structure_build.py"
V = "engine_v2/multitf/proximity_overlay.py"
Z = "engine_v2/zones/zone_proximity.py"
M = "engine_v2/multitf/entity_df_mutation.py"
T = "engine_v2/replay_viewer/export_tape.py"
MUT = [
    # the asks
    ("ask_on_the_whole_frame", P, "        frame = bare.iloc[: t + 1]\n        frame.attrs = {**stamps, \"imbalances\": [inst for inst in imbalances if inst.formed_at <= t]}",
     "        frame = bare.iloc[:]\n        frame.attrs = {**stamps, \"imbalances\": [inst for inst in imbalances if inst.formed_at <= t]}"),
    ("ask_with_every_imbalance", P, "[inst for inst in imbalances if inst.formed_at <= t]}", "list(imbalances)}"),
    ("ask_with_the_reference_as_of_the_end", P, "ic_reference=fib_tracker.ic_reference(fs, df, evaluated_at=t))\n            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)",
     "ic_reference=fib_tracker.ic_reference(fs, df, evaluated_at=last_idx))\n            if sel.pick is not None:\n                return (t, int(sel.pick.ic_idx), fs, sel)"),
    ("ask_skips_the_record_gate", P, "            if not _poi_record_gate(fs):\n                continue\n            sel = select_ic(frame, fs, config, ic_reference=fib_tracker.ic_reference(fs, df, evaluated_at=t))",
     "            sel = select_ic(frame, fs, config, ic_reference=fib_tracker.ic_reference(fs, df, evaluated_at=t))"),
    ("no_ask_on_the_candle_after", P, "            for t in (moment, moment + 1):", "            for t in (moment,):"),
    ("ask_at_the_cycle_end_too", P, "(end is not None and t >= end)", "(end is not None and t > end)"),
    ("ask_past_the_next_change", P, "(nxt is not None and t >= nxt)", "(nxt is not None and t > nxt)"),
    ("asks_before_the_established_moment", P, "            [c for c in lst if c[0] >= est]\n", "            [c for c in lst]\n"),
    ("a_record_standing_before_is_not_asked", P, "([(int(est), ahead[-1][1])] if ahead and not any(c[0] == est for c in lst) else [])", "([])"),
    ("a_record_standing_before_asked_on_its_first_state", P, "[(int(est), ahead[-1][1])]", "[(int(est), ahead[0][1])]"),
    ("a_cycle_never_established_is_asked", P, "        if est is None:\n            continue\n        life = cycle_life.get(key)", "        if est is None:\n            est = 0\n        life = cycle_life.get(key)"),
    # the records
    ("picked_at_the_ask_not_the_lifecycle_start", P, "        at = max(int(t), int(live_from))", "        at = int(t)"),
    ("a_no_pick_stretch_not_opened", P, "                open_rec[\"gaps\"].append([at, None])", "                pass"),
    ("a_no_pick_stretch_not_closed_when_picked_again", P, "            if open_rec[\"gaps\"] and open_rec[\"gaps\"][-1][1] is None:\n                open_rec[\"gaps\"][-1][1] = at\n            open_rec[\"fs\"], open_rec[\"sel\"] = fs, sel",
     "            open_rec[\"fs\"], open_rec[\"sel\"] = fs, sel"),
    ("a_no_pick_stretch_not_closed_when_another_is_picked", P, "                open_rec[\"gaps\"][-1][1] = at                     # no pick up to the candle the other one is picked", "                pass"),
    ("a_replaced_pick_is_forgotten", P, "            earlier.append(_earlier_record(open_rec, cts_established_idx, replaced_idx=at))", "            pass"),
    ("a_replaced_pick_never_ends", P, "            earlier.append(_earlier_record(open_rec, cts_established_idx, replaced_idx=at))", "            earlier.append(_earlier_record(open_rec, cts_established_idx, replaced_idx=None))"),
    ("a_dropped_pick_is_forgotten", P, "        earlier.append(_earlier_record(open_rec, cts_established_idx, replaced_idx=None))", "        pass"),
    ("the_current_record_gets_no_picked_idx", P, "            current = replace(current, picked_idx=int(open_rec[\"picked\"]), not_picked=gaps)", "            pass"),
    ("the_current_record_loses_its_no_pick_stretches", P, "            current = replace(current, picked_idx=int(open_rec[\"picked\"]), not_picked=gaps)", "            current = replace(current, picked_idx=int(open_rec[\"picked\"]), not_picked=())"),
    ("a_pick_change_off_the_asks_is_silent", P, "    elif final_ic is not None and asks:\n        print(", "    elif False:\n        print("),
    ("a_warning_on_every_cycle", P, "    if open_rec is not None and open_rec[\"ic\"] == final_ic:\n        gaps", "    if open_rec is not None and open_rec[\"ic\"] == final_ic and False:\n        gaps"),
    ("never_lived_picks_get_records", P, "    earlier = [r for r in earlier if _is_pick_on_a_candle(\n        r.picked_idx, live_to if r.replaced_idx is None else r.replaced_idx, r.not_picked)]\n", ""),
    ("a_never_lived_current_pick_gets_picked_idx", P, "        if _is_pick_on_a_candle(int(open_rec[\"picked\"]), live_to, gaps):\n            current", "        if True:\n            current"),
    ("on_a_candle_ignores_the_end", P, "    return until is None or at < int(until)", "    return True"),
    ("on_a_candle_end_inclusive", P, "    return until is None or at < int(until)", "    return until is None or at <= int(until)"),
    ("on_a_candle_ignores_an_open_stretch", P, "        if b is None:\n            return False\n        at = max(at, int(b))", "        if b is None:\n            break\n        at = max(at, int(b))"),
    ("on_a_candle_ignores_closed_stretches", P, "        at = max(at, int(b))\n    return until", "        pass\n    return until"),
    ("an_empty_stretch_is_kept", P, "    gaps = tuple((a, b) for a, b in open_rec[\"gaps\"] if b is None or b > a)\n    return ICRecordSelection(", "    gaps = tuple((a, b) for a, b in open_rec[\"gaps\"])\n    return ICRecordSelection("),
    ("an_earlier_record_not_marked", P, "picked_idx=int(open_rec[\"picked\"]), earlier=True,", "picked_idx=int(open_rec[\"picked\"]), earlier=False,"),
    # select_ic_records
    ("the_switch_is_ignored", P, "    if not pick_history:\n        return out\n", ""),
    ("the_history_never_runs", P, "    if not pick_history:\n        return out\n", "    if True:\n        return out\n"),
    ("a_cycle_with_two_records_gets_a_history", P, "        if len(positions) > 1:\n            continue\n", ""),
    ("the_lifecycle_start_ignored", P, "        live_from = int(life[0]) if life is not None else est_moment_by_key[key]", "        live_from = est_moment_by_key[key]"),
    ("the_lifecycle_end_ignored", P, "            None if life is None or life[1] is None else int(life[1]), f\"sid=", "            None, f\"sid="),
    ("earlier_picks_after_the_current_one", P, "        merged.extend(before.get(n, []))\n        merged.append(rec)", "        merged.append(rec)\n        merged.extend(before.get(n, []))"),
    ("orphan_picks_are_dropped", P, "    return merged + orphans", "    return merged"),
    # derive_poi_zones
    ("a_replaced_pick_keeps_its_cycle_end", P, "            end_idx, end_reason = int(rec.replaced_idx), POI_END_REPICKED", "            pass"),
    ("a_replaced_pick_ends_with_the_cycle_reason", P, "            end_idx, end_reason = int(rec.replaced_idx), POI_END_REPICKED", "            end_idx = int(rec.replaced_idx)"),
    ("a_replacement_after_the_cycle_end_accepted", P, "            assert end_idx is None or rec.replaced_idx < end_idx, (", "            assert True, ("),
    ("the_activation_is_not_cut_to_the_pick", P, "        activation_history = _mask_to_picked(walked, rec.picked_idx, rec.not_picked, scan_end)", "        activation_history = walked"),
    ("the_cut_of_a_current_pick_is_silent", P, "        if not rec.earlier and activation_history is not walked:", "        if False:"),
    ("the_cut_warns_on_earlier_picks", P, "        if not rec.earlier and activation_history is not walked:", "        if activation_history is not walked:"),
    ("no_picked_idx_in_the_meta", P, "                \"picked_idx\": rec.picked_idx,", "                \"picked_idx\": None,"),
    ("not_picked_idx_from_a_closed_stretch", P, "if rec.not_picked and rec.not_picked[-1][1] is None else None),", "if rec.not_picked else None),"),
    ("not_picked_idx_never_set", P, "if rec.not_picked and rec.not_picked[-1][1] is None else None),", "if False else None),"),
    ("earlier_picks_in_the_ic_csv", P, "        if rec.earlier:\n            # An earlier pick of the cycle (PLAN_Y stage 2 S3): the debug rows are the CURRENT selection's.\n            continue\n", ""),
    # the mask
    ("mask_always_returns_the_walk", P, "    if picked_idx is None or (not not_picked and (not history or int(history[0][\"idx\"]) >= int(picked_idx))):\n        return history", "    if True:\n        return history"),
    ("mask_ignores_picked_idx", P, "        return k >= int(picked_idx) and not any(", "        return not any("),
    ("mask_ignores_the_stretches", P, " and not any(a <= k and (b is None or k < b) for a, b in not_picked)", ""),
    ("mask_stretch_end_inclusive", P, "(b is None or k < b) for a, b in not_picked)", "(b is None or k <= b) for a, b in not_picked)"),
    ("mask_off_reason_always_the_walk", P, "walk_reason if not walk_on else POI_OFF_NOT_PICKED", "walk_reason"),
    ("mask_off_reason_always_not_picked", P, "walk_reason if not walk_on else POI_OFF_NOT_PICKED", "POI_OFF_NOT_PICKED"),
    ("mask_first_on_not_initial", P, "\"reason\": \"initial\" if not out else \"conditions_re-met\"})\n        elif was and not on:", "\"reason\": \"conditions_re-met\"})\n        elif was and not on:"),
    ("mask_runs_past_the_scan_end", P, "        if k > scan_end:\n            break\n        walk_on, walk_reason = walk_at(k)", "        walk_on, walk_reason = walk_at(k)"),
    # is_current_pick
    ("a_repicked_pick_is_current", P, "    return poi.meta.get(\"end_reason\") != POI_END_REPICKED and poi.meta.get(\"not_picked_idx\") is None", "    return poi.meta.get(\"not_picked_idx\") is None"),
    ("a_dropped_pick_is_current", P, "    return poi.meta.get(\"end_reason\") != POI_END_REPICKED and poi.meta.get(\"not_picked_idx\") is None", "    return poi.meta.get(\"end_reason\") != POI_END_REPICKED"),
    # the tracker's record log
    ("the_log_is_never_written", F, "        self._record_log.append((ef.event_moment(event), snap))", "        pass"),
    ("the_log_keeps_unchanged_events", F, "            if len(last) == len(snap) and all(last.get(k) is v for k, v in snap.items()):\n                return", "            pass"),
    ("the_log_stamps_the_anchor", F, "        self._record_log.append((ef.event_moment(event), snap))", "        self._record_log.append((int(event.idx) - 1, snap))"),
    ("the_log_shares_the_live_dict", F, "        snap = dict(self._fibs)\n        if self._record_log:", "        snap = self._fibs\n        if self._record_log:"),
    ("established_not_logged", F, "        self._log_records(event)\n        return out\n\n    def _on_cts_established(", "        return out\n\n    def _on_cts_established("),
    ("updated_not_logged", F, "        self._log_records(event)\n        return out\n\n    def _on_cts_updated(", "        return out\n\n    def _on_cts_updated("),
    ("confirmed_not_logged", F, "        self._log_records(event)\n        return out\n\n    def _handle_cross_cycle_cts_confirmed(", "        return out\n\n    def _handle_cross_cycle_cts_confirmed("),
    ("threshold_not_logged", F, "        self._log_records(event)\n\n    def _on_cts_threshold_updated(", "        pass\n\n    def _on_cts_threshold_updated("),
    # the readers and the switch
    ("the_overlay_check_reads_every_pick", O, " and is_current_pick(p)]", "]"),
    ("the_pipeline_ignores_the_switch", O, "                                   pick_history=poi_pick_history)", "                                   pick_history=True)"),
    ("the_projection_drops_the_switch", B, "        poi_pick_history=poi_pick_history,", "        poi_pick_history=True,"),
    ("the_sub_view_reads_every_pick", V, " and is_current_pick(p)]", "]"),
    ("the_sub_view_runs_the_history", V, "        poi_pick_history=False,", "        poi_pick_history=True,"),
    ("the_ladder_reads_every_pick", Z, "            and is_current_pick(pz)\n", ""),
    ("picked_idx_not_mirrored", M, "    \"picked_idx\",\n", ""),
    ("not_picked_idx_not_mirrored", M, "    \"not_picked_idx\",       # POI", "    # POI"),
    # the tape
    ("the_tape_merges_two_picks_of_one_candle", T, "        key = (owner, \"POI\", int(r.ic_idx), picked)", "        key = (owner, \"POI\", int(r.ic_idx), None)"),
    ("the_tape_key_without_the_picked_candle", T, "            if e.get(\"picked_time\") is not None:\n                kind += f\"@{_stamp(e['picked_time'])}\"", "            pass"),
    ("the_tape_has_no_picked_time", T, "        z[\"picked_time\"] = None if picked is None else to_t(picked)", "        z[\"picked_time\"] = None"),
]
