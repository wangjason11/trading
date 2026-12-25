"""Mutants of PLAN_Y stage 2 S3b (2026-12-25): the market structure's own POI read asked as of its candle — the one
as-of cut, the read on it, the second ask on the first candle after the CTS anchor that uses the read.

    python engine_v2/plans/plan_e_inputs/review_scripts/mutant_runner.py engine_v2/plans/plan_y_inputs/mutants_s3b.py
"""
PZ = "engine_v2/zones/poi_zones.py"
MS = "engine_v2/structure/market_structure.py"

CUT = "        frame = bare.iloc[: int(t) + 1]\n"
GAPS = "[inst for inst in imbalances if inst.formed_at <= int(t)]}"
READ = "        sel = select_ic(_as_of_frames(df)(int(evaluated_at)), fib_state, POIConfig(fill_threshold=fill_threshold),\n"
REF = "        ref = tracker.ic_reference(fib_state, df, evaluated_at=int(evaluated_at))\n"
AGAIN = ("        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at <= st.cts.idx:\n"
         "            self._refresh_poi_inners_for_cycle(int(i))\n")
STAMP = "        st.poi_inners_evaluated_at = int(moment)\n"

MUT = [
    # ---- the one as-of cut (`_as_of_frames`)
    ("cut_one_candle_late", PZ, CUT, "        frame = bare.iloc[: int(t) + 2]\n"),
    ("cut_one_candle_early", PZ, CUT, "        frame = bare.iloc[: int(t)]\n"),
    ("cut_no_candle_cut", PZ, CUT, "        frame = bare.iloc[:]\n"),
    ("cut_gap_formed_strictly_before", PZ, GAPS, "[inst for inst in imbalances if inst.formed_at < int(t)]}"),
    ("cut_gap_formed_the_next_candle", PZ, GAPS, "[inst for inst in imbalances if inst.formed_at <= int(t) + 1]}"),
    ("cut_gap_by_its_first_gap_candle", PZ, GAPS, "[inst for inst in imbalances if inst.start_idx <= int(t)]}"),
    ("cut_every_gap", PZ, GAPS, "list(imbalances)}"),
    ("cut_no_stamps", PZ, '        frame.attrs = {**stamps, "imbalances":', '        frame.attrs = {"imbalances":'),
    ("cut_lists_go_on_the_frame", PZ, "if isinstance(v, (str, int, float, bool))}\n    imbalances: List[ImbalanceInstance]",
     "if isinstance(v, (str, int, float, bool, list))}\n    imbalances: List[ImbalanceInstance]"),
    ("cut_the_frames_own_attrs_kept", PZ, "    bare = df.copy(deep=False)\n    bare.attrs = {}\n    stamps",
     "    bare = df.copy(deep=False)\n    stamps"),
    # ---- the read (`poi_inner_for_fib`)
    ("read_on_the_whole_frame", PZ, READ,
     "        sel = select_ic(df, fib_state, POIConfig(fill_threshold=fill_threshold),\n"),
    ("read_cut_at_the_anchor", PZ, READ,
     "        sel = select_ic(_as_of_frames(df)(int(fib_state.cts_idx)), fib_state, POIConfig(fill_threshold=fill_threshold),\n"),
    ("read_cut_one_candle_late", PZ, READ,
     "        sel = select_ic(_as_of_frames(df)(int(evaluated_at) + 1), fib_state, POIConfig(fill_threshold=fill_threshold),\n"),
    ("read_reference_on_the_cut_frame", PZ, REF,
     "        ref = tracker.ic_reference(fib_state, _as_of_frames(df)(int(evaluated_at)), evaluated_at=int(evaluated_at))\n"),
    ("read_reference_as_of_the_anchor", PZ, REF,
     "        ref = tracker.ic_reference(fib_state, df, evaluated_at=int(fib_state.cts_idx))\n"),
    # ---- the pick history's asks use the same cut
    ("asks_one_candle_late", PZ, "        frame = frame_at(t)\n", "        frame = frame_at(t + 1)\n"),
    ("asks_on_the_whole_frame", PZ, "        frame = frame_at(t)\n", "        frame = df\n"),
    # ---- the second ask (`_maybe_confirm_cts_via_proximity`)
    ("again_never", MS, AGAIN, "        if False:\n            self._refresh_poi_inners_for_cycle(int(i))\n"),
    ("again_not_when_asked_on_the_anchor", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at < st.cts.idx:\n"
     "            self._refresh_poi_inners_for_cycle(int(i))\n"),
    ("again_on_every_tested_candle", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is not None:\n            self._refresh_poi_inners_for_cycle(int(i))\n"),
    ("again_also_when_asked_the_candle_after", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at <= st.cts.idx + 1:\n"
     "            self._refresh_poi_inners_for_cycle(int(i))\n"),
    ("again_a_never_asked_snapshot_too", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is None or st.poi_inners_evaluated_at <= st.cts.idx:\n"
     "            self._refresh_poi_inners_for_cycle(int(i))\n"),
    ("again_as_of_the_anchor", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at <= st.cts.idx:\n"
     "            self._refresh_poi_inners_for_cycle(int(st.cts.idx))\n"),
    ("again_as_of_the_next_candle", MS, AGAIN,
     "        if st.poi_inners_evaluated_at is not None and st.poi_inners_evaluated_at <= st.cts.idx:\n"
     "            self._refresh_poi_inners_for_cycle(int(i) + 1)\n"),
    ("again_after_the_test", MS, AGAIN + "        hit = self._check_proximity_at_candle(i)\n",
     "        hit = self._check_proximity_at_candle(i)\n" + AGAIN),
    # ---- the asked candle on the state
    ("stamp_not_written", MS, STAMP, "        pass\n"),
    ("stamp_one_candle_late", MS, STAMP, "        st.poi_inners_evaluated_at = int(moment) + 1\n"),
    ("stamp_the_anchor", MS, STAMP, "        st.poi_inners_evaluated_at = int(st.cts.idx)\n"),
    ("stamp_only_with_a_tracker", MS, STAMP + "        if self._fib_tracker is None:\n            st.poi_inners_for_cycle = []\n            return\n",
     "        if self._fib_tracker is None:\n            st.poi_inners_for_cycle = []\n            return\n" + STAMP),
]
