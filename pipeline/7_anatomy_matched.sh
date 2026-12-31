#!/usr/bin/env bash
# Step 7: REAL run of the anatomy-matched scan-type analysis, once, on $MRI_EVAL_OUT_DIR/emb (dataset ixi_anatomy);
# output $MRI_EVAL_OUT_DIR/anatomy_matched (run.log + results.csv). CPU only. Refuses to run if its run.log already exists.
# Run only after step 6 and after the contact sheet img_check_ixi_anatomy.png has been checked by eye (the script does not check this).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -m embeddinggemma_mri.anatomy_matched
