# Running the study

This directory contains the 8-step pipeline that produced the tables in `results/`, from the
downloads to the last analysis.

## Requirements

- The environment from `uv sync` (or `pip install -e .`) at the repository root. The steps call
  the code as `python -m embeddinggemma_mri.<module>`, so the package must be installed.
- The datasets and the four model folders described in [`data/README.md`](../data/README.md).
  Two of the models are gated under the HAI-DEF terms.
- One GPU for steps 4 and 6 (embedding extraction). Everything else runs on CPU.
- GNU time at `/usr/bin/time` for step 4, which records time and memory with `/usr/bin/time -v`.

All paths come from three environment variables (see `embeddinggemma_mri/paths.py`):

```bash
export MRI_EVAL_DATA_DIR=$PWD/data           # ixi/, sunnybrook/, mrart/
export MRI_EVAL_MODELS_DIR=$PWD/data/models  # one folder per model
export MRI_EVAL_OUT_DIR=$PWD/outputs         # everything the scripts write
mkdir -p "$MRI_EVAL_OUT_DIR"
```

These are also the defaults when the variables are not set. The shell scripts use `python3`
unless you set `PYTHON`; run them with `uv run bash pipeline/<step>` or inside the activated
environment.

## Full pipeline

```bash
uv run bash pipeline/run_pipeline.sh
```

We recommend running the steps one at a time instead:

- Steps 1 and 4 take hours. Step 4 needs a GPU.
- The rule asks for a check by eye of the anatomy-matched contact sheet
  `img_check_ixi_anatomy.png` before step 7. `run_pipeline.sh` stops after step 6 unless
  `CONTACT_SHEET_CHECKED=1` is set; `START=7` resumes from step 7.
- Every analysis writes `run.log` and `results.csv` into `$MRI_EVAL_OUT_DIR/<experiment>/` and
  refuses to run if that `run.log` already exists. Delete the folder to run it again.
- The downloads, the preparation and the extraction can be resumed: finished files are skipped.

## Step-by-step instructions

### 1. Download the data

```bash
bash pipeline/1_download.sh
```

Downloads the IXI T1, T2 and PD archives and the demographics spreadsheet `IXI.xls` into
`$MRI_EVAL_DATA_DIR/ixi/` (`embeddinggemma_mri/ixi_download.sh`, with
`embeddinggemma_mri/ixi_fetch_part.sh` fetching each 16 MB part; free disk space is checked
before each archive), and the Sunnybrook Cardiac Data into `$MRI_EVAL_DATA_DIR/sunnybrook/`
(`embeddinggemma_mri/sunnybrook_download.py`). MR-ART and the model weights are downloaded by hand
(`data/README.md`).

### 2. Describe the downloads

```bash
bash pipeline/2_describe.sh
```

Reads file headers and the IXI spreadsheet, checks every archive member, and writes
`ixi_index.csv`, `ixi_files.csv`, `ixi_describe_stats.txt` and the Sunnybrook case, series and
contour tables (`sunnybrook_*.csv`, `sunnybrook_describe_summary.json`) to `$MRI_EVAL_OUT_DIR`.
No image intensities are used.

### 3. Prepare the images

```bash
bash pipeline/3_prepare.sh
```

Runs `python -m embeddinggemma_mri.prepare <dataset>` for `ixi`, `sunnybrook`, `mrart` and
`ixi_processing`: resampling to 1 mm, central slices, the central 172 x 172 mm crop, the
percentile window and the processed variants. Writes `img/<dataset>/*.png`,
`emb/<dataset>__index.csv`, a contact sheet `img_check_<dataset>.png` and `prepare_<dataset>.log`.

### 4. Extract embeddings

```bash
bash pipeline/4_extract.sh
```

Embeds every prepared image and every label text with each of the seven representations
(`egb`, `eg2`, `medsiglip`, `siglip2`, `untrained_all`, `untrained_vision`, `rawpix`), one model
in memory at a time, in float32. Writes `emb/<dataset>__<model>.npz` with a `.meta.json` side
file, per-run logs and `extract_chain.log`.

### 5. Main experiments

```bash
bash pipeline/5_main_experiments.sh
```

Runs MRI literacy, linear probes, processing sensitivity, shortened embeddings (`truncation`) and
cardiac MRI, in this order, on `$MRI_EVAL_OUT_DIR/emb`. Each writes
`$MRI_EVAL_OUT_DIR/<experiment>/run.log` and `results.csv`. CPU only.

A single experiment can be run directly with the same arguments:

```bash
python -m embeddinggemma_mri.mri_literacy \
    --emb-dir "$MRI_EVAL_OUT_DIR/emb" \
    --out "$MRI_EVAL_OUT_DIR/mri_literacy" \
    --prepare-log "$MRI_EVAL_OUT_DIR/prepare_ixi.log"
```

### 6. Anatomy-matched preparation and extraction

```bash
bash pipeline/6_anatomy_matched_prepare.sh
```

Makes a new T1 axial slice for each person at the height of their T2 slice
(`anatomy_matched_prepare`), logs how the T1 and T2 slice planes are tilted against each other
(`anatomy_matched_tilt`, headers only), and embeds the new image set `ixi_anatomy` with the seven
representations (`anatomy_matched_extract`). Check the contact sheet
`$MRI_EVAL_OUT_DIR/img_check_ixi_anatomy.png` by eye before step 7.

### 7. Anatomy-matched scan type

```bash
bash pipeline/7_anatomy_matched.sh
```

Repeats the MRI-literacy scan-type test on the anatomy-matched slices. Writes
`$MRI_EVAL_OUT_DIR/anatomy_matched/`.

### 8. Image search and equal-size comparison

```bash
bash pipeline/8_image_search_equal_size.sh
```

Runs image search after processing, then the equal-size comparison, which also reads the linear
probe and truncation results from step 5. Writes `$MRI_EVAL_OUT_DIR/image_search/` and
`$MRI_EVAL_OUT_DIR/equal_size/`. CPU only.

## Tests

The scripts in `tests/` check the setup and the analysis code. None of them produces a result.

- `python tests/smoke_test.py` (GPU): loads the four models and the untrained control on one
  MR-ART scan and checks embedding size, norm and repeatability against limits written before
  the run. Run it before step 4.
- `python tests/make_synthetic.py`, then `python tests/synthetic_check.py`: writes random
  embeddings with planted structure to `$MRI_EVAL_OUT_DIR/synthetic_emb` and checks that the
  five main experiments recover the planted effects.
- `python tests/synthetic_check_anatomy_matched.py` and
  `python tests/synthetic_check_search_size.py`: the same kind of check for the anatomy-matched,
  image-search and equal-size analyses.
