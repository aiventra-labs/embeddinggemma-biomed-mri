#!/usr/bin/env bash
# Step 5: REAL run of the main analysis (rule of 2026-12-19 with addenda 1-3): MRI literacy, linear probes,
# processing sensitivity, truncation and cardiac, once each, on $MRI_EVAL_OUT_DIR/emb; outputs
# $MRI_EVAL_OUT_DIR/mri_literacy ... cardiac (run.log + results.csv each).
# Stops at the first error. Each script refuses to run if its run.log already exists.
# To be started only after the extraction is complete.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${MRI_EVAL_OUT_DIR:-outputs}
PY=${PYTHON:-python3}
EMB=$OUT/emb
PLOG=$OUT/prepare_ixi.log
for e in mri_literacy linear_probes processing_sensitivity truncation cardiac; do
    echo "=== $e.py  $(date -Is)"
    "$PY" -m embeddinggemma_mri.$e --emb-dir "$EMB" --out "$OUT/$e" --prepare-log "$PLOG" > "$OUT/${e}_stdout.log" 2>&1
    echo "=== $e.py finished  $(date -Is)"
done
echo "ALL FIVE FINISHED"
