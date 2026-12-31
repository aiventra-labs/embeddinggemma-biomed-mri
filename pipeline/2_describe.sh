#!/usr/bin/env bash
# Step 2: describe the downloads (file inventory, demographics, Sunnybrook case list) into $MRI_EVAL_OUT_DIR.
# Reads $MRI_EVAL_DATA_DIR/ixi and $MRI_EVAL_DATA_DIR/sunnybrook. No model, no result.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${MRI_EVAL_DATA_DIR:-data}
OUT=${MRI_EVAL_OUT_DIR:-outputs}
PY=${PYTHON:-python3}
mkdir -p "$OUT"
"$PY" -I embeddinggemma_mri/ixi_describe.py --root "$DATA/ixi" --out "$OUT"
"$PY" -I embeddinggemma_mri/sunnybrook_describe.py "$DATA/sunnybrook" "$OUT"
