#!/usr/bin/env bash
#
# Runs the whole study, steps 1 to 8, in order.
#
# Usage (from the repository root, inside the environment made by `uv sync`):
#   uv run bash pipeline/run_pipeline.sh
#
# We recommend running the steps one at a time: steps 1 and 4 take hours, step 4 needs a GPU,
# and the rule asks for a check by eye of the anatomy-matched contact sheet between steps 6 and 7.
# This script therefore stops after step 6 unless CONTACT_SHEET_CHECKED=1 is set; set it and
# run steps 7 and 8 (or this script with START=7) once the sheet has been checked.
#
# Paths come from MRI_EVAL_DATA_DIR, MRI_EVAL_MODELS_DIR and MRI_EVAL_OUT_DIR
# (defaults ./data, ./data/models, ./outputs); see embeddinggemma_mri/paths.py.

set -euo pipefail
cd "$(dirname "$0")"
START=${START:-1}

step() { echo ""; echo "=== Step $1: $2 ==="; }

if [ "$START" -le 1 ]; then step 1 "Downloading IXI and Sunnybrook"; bash 1_download.sh; fi
if [ "$START" -le 2 ]; then step 2 "Describing the downloads"; bash 2_describe.sh; fi
if [ "$START" -le 3 ]; then step 3 "Preparing the images"; bash 3_prepare.sh; fi
if [ "$START" -le 4 ]; then step 4 "Extracting embeddings (GPU)"; bash 4_extract.sh; fi
if [ "$START" -le 5 ]; then step 5 "Main experiments"; bash 5_main_experiments.sh; fi
if [ "$START" -le 6 ]; then step 6 "Anatomy-matched preparation and extraction"; bash 6_anatomy_matched_prepare.sh; fi

if [ "${CONTACT_SHEET_CHECKED:-0}" != 1 ]; then
    echo ""
    echo "Stopped before step 7: check the contact sheet img_check_ixi_anatomy.png by eye,"
    echo "then run: CONTACT_SHEET_CHECKED=1 START=7 bash pipeline/run_pipeline.sh"
    exit 0
fi

if [ "$START" -le 7 ]; then step 7 "Anatomy-matched scan type"; bash 7_anatomy_matched.sh; fi
if [ "$START" -le 8 ]; then step 8 "Image search and equal-size comparison"; bash 8_image_search_equal_size.sh; fi

echo ""
echo "=== Pipeline complete ==="
echo "Results: ${MRI_EVAL_OUT_DIR:-outputs}/<experiment>/results.csv"
