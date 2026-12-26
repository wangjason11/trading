#!/bin/bash
REPO="<repo>"
S="<review-scratch>/b"
SW="<review-scratch>/b"
W="$SW/work2"
WS="$W/2025-11-15_2026-01-20_s3b $W/2025-06-01_2025-07-20_s0b $W/2025-08-01_2025-09-20_s0b $W/2025-10-01_2025-11-15_s0b $W/2026-02-01_2026-03-20_s0b"
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONPATH=.
export GIT_DIR="<repo>/.git"
cd "$REPO" && python -W ignore "$SW/wide_tables.py" prb 874bb62 $WS > "$S/wide_tables_s7.txt" 2> "$S/wide_tables_s7.err"
cd "$S/tree_874bb62" && python -W ignore "$SW/wide_tables.py" prb 03213a1 $WS > "$S/wide_tables_s6.txt" 2> "$S/wide_tables_s6.err"
cd "$S/tree_03213a1" && python -W ignore "$SW/wide_tables.py" prb f225011 $WS > "$S/wide_tables_s5.txt" 2> "$S/wide_tables_s5.err"
cd "$S/tree_f225011" && python -W ignore "$SW/wide_tables.py" s4 - $WS > "$S/wide_tables_s4.txt" 2> "$S/wide_tables_s4.err"
echo done
