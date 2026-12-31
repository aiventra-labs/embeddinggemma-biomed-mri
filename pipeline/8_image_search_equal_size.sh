#!/usr/bin/env bash
# Step 8: REAL run of the follow-up checks image search and equal size (rule method/prereg_followup_2026-12-20.md):
# once each, on $MRI_EVAL_OUT_DIR/emb; outputs $MRI_EVAL_OUT_DIR/image_search and equal_size (run.log + results.csv each),
# stdout in image_search_stdout.log and equal_size_stdout.log. CPU only. Stops at the first error.
# Each script refuses to run if its run.log already exists. equal_size.py reads the linear-probe and truncation results of the same output folder.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT=${MRI_EVAL_OUT_DIR:-outputs}
PY=${PYTHON:-python3}
EMB=$OUT/emb
PLOG=$OUT/prepare_ixi.log
echo "=== image_search.py  $(date -Is)"
"$PY" -I -m embeddinggemma_mri.image_search --emb-dir "$EMB" --out "$OUT/image_search" --prepare-log "$PLOG" > "$OUT/image_search_stdout.log" 2>&1
echo "=== image_search.py finished  $(date -Is)"
echo "=== equal_size.py  $(date -Is)"
"$PY" -I -m embeddinggemma_mri.equal_size --emb-dir "$EMB" --out "$OUT/equal_size" --prepare-log "$PLOG" \
    --compare-csv "$OUT/linear_probes/results.csv" "$OUT/truncation/results.csv" > "$OUT/equal_size_stdout.log" 2>&1
echo "=== equal_size.py finished  $(date -Is)"
echo "IMAGE SEARCH AND EQUAL SIZE FINISHED"
