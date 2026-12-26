"""Reviewer B, third batch: the cross-limit watch's tie (two anchors confirmed on one candle -> the EARLIER anchor)."""
CL = "engine_v2/patterns/cross_limit_watch.py"
MUT = [
    ("B104_clw_a_tie_goes_to_the_later_anchor", CL, "        if best is None or (apply_idx, a) < (best[1], best[0]):\n",
     "        if best is None or apply_idx <= best[1]:\n"),
]
