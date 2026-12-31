#!/usr/bin/env bash
# Step 1: download the public datasets (licences and terms: data/README.md).
#   IXI T1, T2 and PD archives and IXI.xls -> $MRI_EVAL_DATA_DIR/ixi        (resumable; checks free disk space)
#   Sunnybrook Cardiac Data                -> $MRI_EVAL_DATA_DIR/sunnybrook
# MR-ART and the four models are downloaded by hand (data/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${MRI_EVAL_DATA_DIR:-data}
PY=${PYTHON:-python3}
bash embeddinggemma_mri/ixi_download.sh
"$PY" -I embeddinggemma_mri/sunnybrook_download.py "$DATA/sunnybrook"
