#!/bin/bash
# Step 4: extraction chain: one model at a time (one process, one model in memory), all datasets + text.
# Run after step 3 (prepare) has finished for ixi, sunnybrook, mrart and ixi_processing.
# Paths come from MRI_EVAL_OUT_DIR (default ./outputs) and the other variables in embeddinggemma_mri/paths.py; PYTHON defaults to python3.
cd "$(dirname "$0")/.."; export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
OUT=${MRI_EVAL_OUT_DIR:-outputs}; PY=${PYTHON:-python3}
for d in ixi sunnybrook mrart ixi_processing; do [ -f "$OUT/emb/${d}__index.csv" ] || { echo "preparation of $d missing" >> "$OUT/extract_chain.log"; exit 1; }; done
for m in rawpix egb eg2 medsiglip siglip2 untrained_all untrained_vision; do
  /usr/bin/time -v "$PY" -m embeddinggemma_mri.extract all $m > "$OUT/extract_all__${m}_stdout.log" 2>&1
  echo "exit $m $? $(date +%T)" >> "$OUT/extract_chain.log"
done
