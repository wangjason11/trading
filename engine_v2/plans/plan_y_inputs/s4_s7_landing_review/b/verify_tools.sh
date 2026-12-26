#!/bin/bash
# Re-run the measurement tools on exported trees (scratch); nothing is written into the repo.
REPO="<repo>"
S="<review-scratch>/b"
SW="<review-scratch>/b"
W="$SW/work"
WS="$W/2025-11-15_2026-01-20_s3b $W/2025-06-01_2025-07-20_s0b $W/2025-08-01_2025-09-20_s0b $W/2025-10-01_2025-11-15_s0b $W/2026-02-01_2026-03-20_s0b"
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONPATH=.
export GIT_DIR="<repo>/.git"
T=engine_v2/plans/plan_y_inputs
cd "$REPO" && python -W ignore $T/pattern_reads_between.py 874bb62 $WS --hash > "$S/v_s7_hash_emulated.txt" 2> "$S/v_s7_hash_emulated.err"
cd "$S/tree_874bb62" && python -W ignore $T/pattern_reads_between.py 874bb62 $WS --hash --as-is > "$S/v_s7_hash_asis.txt" 2> "$S/v_s7_hash_asis.err"
cd "$S/tree_874bb62" && python -W ignore $T/pattern_reads_between.py 03213a1 $WS > "$S/v_s6_rerun.txt" 2> "$S/v_s6_rerun.err"
cd "$S/tree_874bb62" && python -W ignore $T/pattern_reads_between.py 03213a1 $WS --hash > "$S/v_s6_hash_emulated.txt" 2> "$S/v_s6_hash_emulated.err"
cd "$S/tree_03213a1" && python -W ignore $T/pattern_reads_between.py 03213a1 $WS --hash --as-is > "$S/v_s6_hash_asis.txt" 2> "$S/v_s6_hash_asis.err"
cd "$S/tree_03213a1" && python -W ignore $T/pattern_reads_between.py f225011 $WS > "$S/v_s5_rerun.txt" 2> "$S/v_s5_rerun.err"
cd "$S/tree_03213a1" && python -W ignore $T/pattern_reads_between.py f225011 $WS --hash > "$S/v_s5_hash_emulated.txt" 2> "$S/v_s5_hash_emulated.err"
cd "$S/tree_f225011" && python -W ignore $T/pattern_reads_between.py f225011 $WS --hash --as-is > "$S/v_s5_hash_asis.txt" 2> "$S/v_s5_hash_asis.err"
cd "$S/tree_f225011" && python -W ignore $T/s4_first_success.py $WS > "$S/v_s4_rerun.txt" 2> "$S/v_s4_rerun.err"
cd "$S/tree_f225011" && python -W ignore $T/s4_first_success.py $WS --hash > "$S/v_s4_hash_emulated.txt" 2> "$S/v_s4_hash_emulated.err"
cd "$S/tree_38d51d0" && python -W ignore $T/s4_first_success.py $WS --hash --as-is > "$S/v_s4_hash_asis.txt" 2> "$S/v_s4_hash_asis.err"
echo done
