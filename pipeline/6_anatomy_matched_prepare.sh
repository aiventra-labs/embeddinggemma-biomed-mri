#!/usr/bin/env bash
# Step 6: anatomy-matched scan type, preparation and extraction (rule method/prereg_followup_2026-12-20.md, anatomy-matched section).
#   anatomy_matched_prepare: new T1 axial slice at the height of each person's T2 slice -> $MRI_EVAL_OUT_DIR/img/ixi_anatomy/,
#                            emb/ixi_anatomy__index.csv, prepare_ixi_anatomy.log and the contact sheet img_check_ixi_anatomy.png
#   anatomy_matched_tilt:    header-only description of the slice planes -> prepare_ixi_anatomy_obliquity.log
#   extraction:              the seven representations, one process (one model in memory) at a time. Extraction only, no result.
#                            Log: $MRI_EVAL_OUT_DIR/extract_ixi_anatomy.log (written by anatomy_matched_extract);
#                            stdout / stderr: $MRI_EVAL_OUT_DIR/extract_ixi_anatomy_stdout.log
# The rule asks for a check by eye of img_check_ixi_anatomy.png before step 7 is run.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${MRI_EVAL_OUT_DIR:-outputs}
PY=${PYTHON:-python3}
"$PY" -m embeddinggemma_mri.anatomy_matched_prepare || exit 1
"$PY" -m embeddinggemma_mri.anatomy_matched_tilt || exit 1
for m in egb eg2 medsiglip siglip2 untrained_all untrained_vision rawpix; do
    echo "=== $m $(date -Is)"
    HF_HUB_OFFLINE=1 "$PY" -I -m embeddinggemma_mri.anatomy_matched_extract "$m" || echo "FAILED $m exit $?"
done >> "$OUT/extract_ixi_anatomy_stdout.log" 2>&1
echo "ANATOMY-MATCHED EXTRACTION CHAIN FINISHED $(date -Is)" >> "$OUT/extract_ixi_anatomy_stdout.log"
echo "Check $OUT/img_check_ixi_anatomy.png by eye before step 7."
