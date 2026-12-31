# Data

No images, scans or derived data are included in this repository. To repeat the study,
download the three public datasets and the four models yourself.

By default the scripts expect everything under this folder (`data/`). You can put it
elsewhere and point the scripts at it with environment variables (see `embeddinggemma_mri/paths.py`):

| Variable | Default | Contents |
|---|---|---|
| `MRI_EVAL_DATA_DIR` | `./data` | `ixi/`, `sunnybrook/`, `mrart/` |
| `MRI_EVAL_MODELS_DIR` | `$MRI_EVAL_DATA_DIR/models` | one folder per model, see below |
| `MRI_EVAL_OUT_DIR` | `./outputs` | everything the scripts write |

## IXI (brain MRI, used in every experiment except cardiac MRI)

- Source: https://brain-development.org/ixi-dataset/
- Licence: CC BY-SA 3.0.
- What we used: the T1, T2 and PD archives and the demographics spreadsheet `IXI.xls`.
  MRA and DTI were not used.
- Please acknowledge the source of the IXI data, as the IXI page asks (for example by
  linking https://brain-development.org/ixi-dataset/).
- Download: `bash embeddinggemma_mri/ixi_download.sh` fetches the three archives and the spreadsheet into
  `$MRI_EVAL_DATA_DIR/ixi/` (resumable; it checks free disk space before each archive).
- 577 people have all three scans. Four were left out of the axial analyses because their
  T1 axial slice needed padding, which leaves 573 (addendum 3 in `method/`). Sex and age
  are usable for 557 and 553 of them.

## Sunnybrook Cardiac Data (used in the cardiac MRI experiment only)

- Source: https://www.cardiacatlas.org/sunnybrook-cardiac-data/
- Licence: CC0 1.0, as stated on that page.
- 45 cine MRI cases in four groups (healthy, hypertrophy, heart failure without infarct,
  heart failure with infarct), with expert contours.
- Download: `python3 -I embeddinggemma_mri/sunnybrook_download.py "$MRI_EVAL_DATA_DIR/sunnybrook"`. The script
  uses the public download links printed on the page above.
- Please cite: Radau P, Lu Y, Connelly K, Paul G, Dick AJ, Wright GA. Evaluation Framework
  for Algorithms Segmenting Short Axis Cardiac MRI. The MIDAS Journal: Cardiac MR Left
  Ventricle Segmentation Challenge (2009). http://hdl.handle.net/10380/3070

## MR-ART (brain MRI, used in the processing-sensitivity experiment and in the setup smoke test)

- Source: the Movement-Related Artefacts (MR-ART) dataset on OpenNeuro, accession ds004173:
  https://openneuro.org/datasets/ds004173
- Licence: CC0.
- What we used: the still (no-motion) T1-weighted scan, `acq-standard`, of the 28
  subjects listed in `mrart_subjects.txt`. The second column of that file is the index
  that seeds the small random rigid transform of the resampling variants in the
  processing-sensitivity experiment.
- Expected layout: `$MRI_EVAL_DATA_DIR/mrart/<subject>/anat/<subject>_acq-standard_T1w.nii.gz`
  (the BIDS layout of the OpenNeuro download).
- Please cite: Nárai Á, Hermann P, Auer T, et al. Movement-related artefacts (MR-ART)
  dataset of matched motion-corrupted and clean structural MRI brain scans. Scientific Data
  9, 630 (2022). https://doi.org/10.1038/s41597-022-01694-8. Dataset:
  doi:10.18112/openneuro.ds004173.v1.0.2

## Models

Model weights are not included. Download each model yourself from Hugging Face and put it
in a folder with the name below under `$MRI_EVAL_MODELS_DIR`. Two of the models are gated: you
must accept the Health AI Developer Foundations (HAI-DEF) Terms of Use on their model pages
first (https://developers.google.com/health-ai-developer-foundations/terms). Use of
EmbeddingGemma for Biomedicine and MedSigLIP is subject to those terms and to the HAI-DEF
Prohibited Use Policy. The other two models are released under Apache 2.0.

| Folder | Hugging Face model | Licence | Role in the study |
|---|---|---|---|
| `embeddinggemma-biomed` | `google/embeddinggemma-biomed` | HAI-DEF terms (gated) | EmbeddingGemma for Biomedicine, the model under test |
| `embeddinggemma-2` | `google/embeddinggemma-2` | Apache 2.0 | its general base model |
| `medsiglip-448` | `google/medsiglip-448` | HAI-DEF terms (gated) | Google's earlier medical image-text model |
| `siglip2-so400m-patch14-384` | `google/siglip2-so400m-patch14-384` | Apache 2.0 | a general image-text model |

For example: `hf download google/medsiglip-448 --local-dir "$MRI_EVAL_MODELS_DIR/medsiglip-448"`.
The scripts load the models from these folders only and run with the Hugging Face Hub set
to offline mode.
