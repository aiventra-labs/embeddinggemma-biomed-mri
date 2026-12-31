#!/usr/bin/env bash
# Step 3: prepare the images, one dataset at a time (resampling, central slices, crop, 8-bit PNG, processed variants).
# Outputs: $MRI_EVAL_OUT_DIR/img/<dataset>/, $MRI_EVAL_OUT_DIR/emb/<dataset>__index.csv and prepare_<dataset>.log.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
for d in ixi sunnybrook mrart ixi_processing; do
    "$PY" -m embeddinggemma_mri.prepare "$d"
done
