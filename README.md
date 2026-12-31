# Testing EmbeddingGemma for Biomedicine on brain MRI

Code, pre-registered rules and result tables for an independent first test of Google's
EmbeddingGemma for Biomedicine on public brain MRI, against three other image-text models and
three controls. The model named T1 and T2 scans far more reliably than the other models we
tested, but it missed most PD scans. After JPEG compression at quality 90 its image search found
only 27 of 99 original slices, where its general base model and MedSigLIP found all 99. The
write-up is at https://aiventra.org/blog/embeddinggemma-biomed-mri. This is research use only: it
is not a clinical evaluation, it is not peer reviewed, and we are not affiliated with Google.

<p align="center">
  <img src="img/processing_search.png" width="800" alt="Share of processed slices that found their own original among 99, for each model and processing step">
</p>

<p align="center"><em>Image search after processing: share of 99 processed slices whose closest match among the 99 originals is their own original, by model and processing step.</em></p>

## Overview

Each experiment has one analysis module in `embeddinggemma_mri/` and one results table in
`results/`, both named after what it tests.

| Experiment | What it tests | Module | Results |
|---|---|---|---|
| MRI literacy | Scan type (T1 / T2 / PD), slice plane and "is this MRI" from text prompts alone, with five wordings (zero-shot); scan type and plane again with linear probes on 1, 5 or 20 people per class (few-shot) | `mri_literacy.py` | `results/mri_literacy/` |
| Linear probes | Scanner site, sex and age read out from frozen T1 axial embeddings, within and across sites, and whether a sex probe takes a site shortcut | `linear_probes.py` | `results/linear_probes/` |
| Processing sensitivity | How far rigid resampling, half resolution, brightness windows, JPEG and noise move an embedding, and how many zero-shot answers change | `processing_sensitivity.py` | `results/processing_sensitivity/` |
| Shortened embeddings | MRI literacy and the linear probes for the two EmbeddingGemma models at 768, 512 and 256 dimensions | `truncation.py` | `results/truncation/` |
| Cardiac MRI | Cardiac phase, slice level and disease group on Sunnybrook, zero-shot and with leave-one-case-out probes (exploratory) | `cardiac.py` | `results/cardiac/` |
| Anatomy-matched scan type | The scan-type test repeated with each T1 slice taken at the height of the same person's T2 slice | `anatomy_matched.py` | `results/anatomy_matched/` |
| Image search after processing | Whether a processed slice finds its own original among 99, and whether neighbours in a mixed archive cluster by processing state | `image_search.py` | `results/image_search/` |
| Equal-size comparison | Sex and age probes with MedSigLIP and SigLIP 2 reduced to 768 and 256 dimensions, to check whether embedding size explains their lead | `equal_size.py` | `results/equal_size/` |

All models were used as released, in float32, each with its own default image processing. The
short names below are the ones used in the code and in the result tables.

| Short name | Model or control |
|---|---|
| `egb` | EmbeddingGemma for Biomedicine (`google/embeddinggemma-biomed`), the model under test, 768 dimensions |
| `eg2` | EmbeddingGemma 2 (`google/embeddinggemma-2`), the general model it was adapted from, 768 dimensions |
| `medsiglip` | MedSigLIP-448 (`google/medsiglip-448`), Google's earlier medical image-text model, 1152 dimensions |
| `siglip2` | SigLIP 2 so400m/14-384 (`google/siglip2-so400m-patch14-384`), a general image-text model, 1152 dimensions |
| `untrained_all` | EmbeddingGemma for Biomedicine with every weight re-initialised (fixed seed) |
| `untrained_vision` | the same model with only the image part re-initialised |
| `rawpix` | raw pixels: the slice shrunk to 32 x 32, flattened and standardised |

## Installation

```bash
git clone https://github.com/aiventra-labs/embeddinggemma-biomed-mri.git
cd embeddinggemma-biomed-mri

# Install with uv (recommended)
uv sync
```

Or, with pip, in an environment with Python 3.12: `pip install -e .`

`pyproject.toml` and `uv.lock` pin the versions of the reported runs (Python 3.12, PyTorch
2.15.0; the runs used its CUDA 13.2 build). If you need a different PyTorch build for your
machine, install it first. Embedding extraction used one GPU; the analyses run on CPU.

## Data and models

No data or model weights are included. [`data/README.md`](data/README.md) explains where to get
IXI (brain MRI, 573 people in the main analyses), Sunnybrook Cardiac Data (45 cine cardiac MRI
cases, cardiac experiment only) and MR-ART (28 still scans, processing-sensitivity experiment),
their licences, and where the scripts expect them. EmbeddingGemma for Biomedicine and MedSigLIP
are gated: accept the Health AI Developer Foundations (HAI-DEF) terms on their Hugging Face pages
before downloading them. The other two models are under Apache 2.0.

## Running the pipeline

The study runs in eight numbered steps:

1. **Download** IXI and Sunnybrook (`pipeline/1_download.sh`)
2. **Describe** the downloads (`pipeline/2_describe.sh`)
3. **Prepare** the images (`pipeline/3_prepare.sh`)
4. **Extract** embeddings with the seven representations (`pipeline/4_extract.sh`, GPU)
5. **Run** the five main experiments (`pipeline/5_main_experiments.sh`)
6. **Prepare and extract** the anatomy-matched images (`pipeline/6_anatomy_matched_prepare.sh`)
7. **Run** the anatomy-matched scan-type test (`pipeline/7_anatomy_matched.sh`)
8. **Run** image search and the equal-size comparison (`pipeline/8_image_search_equal_size.sh`)

See [`pipeline/README.md`](pipeline/README.md) for inputs, outputs and the tests in `tests/`.
Each analysis writes `run.log` and `results.csv` into `$MRI_EVAL_OUT_DIR/<experiment>/` and
refuses to overwrite an existing run.

These are the scripts of the reported runs. For this release, fixed paths were replaced by three
environment variables (`embeddinggemma_mri/paths.py`), the MR-ART subject list was moved into
`data/mrart_subjects.txt`, two rigid-transform helpers (`RigidParams`) were copied unchanged into
`embeddinggemma_mri/prepare.py`, the code was moved into a package, and scripts, folders and
labels were given descriptive names. Seeds, thresholds, model folders, prompts and metrics are
unchanged. We have not re-run the full pipeline from this copy, so please tell us if a step
fails.

## Results

All numbers are taken from the `results.csv` file of each experiment. Brackets are 95%
percentile intervals from 2,000 bootstrap resamples of people.

- **Naming scan types from text.** On anatomy-matched slices (573 people, 1,719 images, mean over
  five prompt wordings, chance 0.333), EmbeddingGemma for Biomedicine reached 0.714 [0.706, 0.722],
  against 0.413 for MedSigLIP, 0.357 for EmbeddingGemma 2 and 0.358 for SigLIP 2. It recognised
  more than 99% of T1 and T2 images but only 15% of PD images (recall 0.150 [0.127, 0.175]). With
  20 labelled people per scan type, a linear probe on its embeddings recognised PD at 0.983, so
  the information is in the image embedding and the text prompt fails to use it.
- **Image search after processing.** After JPEG at quality 90, 0.273 [0.192, 0.364] of its
  processed slices found their own original among 99, against 1.000 for EmbeddingGemma 2,
  MedSigLIP and raw pixels. Both untrained copies of the model found all 99.
- **Sex and age from one T1 slice.** Linear probes gave a sex balanced accuracy of 0.764
  [0.727, 0.800] and an age error of 11.01 years [10.38, 11.66], against 0.853 [0.823, 0.882] and
  8.77 years [8.24, 9.29] for MedSigLIP. Raw pixels reached 0.808 on sex.

The full tables are in `results/`, and the note discusses every setting, class and control.

## Pre-registration

The prompts, statistics and decision rules of every analysis were written down in `method/`
before that analysis was run, and nothing was tuned after results were seen. The anatomy-matched,
image-search and equal-size checks were planned after the first results had been seen; their rule
is dated 20 December 2026 and was written before any of them was computed. `method/README.md`
explains how the rules were redacted for publication.

## Limitations

- One dataset per organ. The brain results come from IXI only, whose participants were healthy
  volunteers, so we cannot say how the model behaves on scans that show disease.
- Single 2D slices of 172 x 172 pixels, cut from 3D volumes and enlarged by each model's own
  processor. Full-size images may behave differently, particularly under JPEG.
- The five prompt wordings are ours; other wordings may give different numbers. SigLIP 2 may
  expect lowercase text, so its scan-type scores may be too low.
- In IXI, scanner site, vendor and field strength cannot be separated, and site can be read from
  raw pixels. T1 scans are stored with a different geometry from T2 and PD, so scan type may be
  partly confounded with through-plane blur; slice tilt was not corrected.
- The cardiac experiment has 45 cases from one scanner and is exploratory.
- We do not claim that the model is unsuited to MRI, that it fails at finding similar patients
  (we asked for the same slice back), or that MedSigLIP's embeddings are better in general. We
  ran no clinical test and make no claim about diagnosis or clinical use.

## License

The code is under the MIT licence (`LICENSE`). The text of the README files and `method/`, and
the result tables in `results/`, are under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). The datasets and models keep their own licences
and terms (see `data/README.md`). The result tables contain only aggregate statistics, not images
or other data from the datasets.

## Cite

You can cite this work as follows:

```bibtex
@misc{jha2026embeddinggemma,
  author = {Jha, Prabhash Kumar},
  title = {Testing EmbeddingGemma for Biomedicine on brain MRI},
  institution = {Aiventra Labs},
  howpublished = {Aiventra Research Notes, \url{https://aiventra.org/blog/embeddinggemma-biomed-mri}},
  url = {https://aiventra.org/blog/embeddinggemma-biomed-mri},
  year = {2026}
}
```

## Contact

Questions, corrections and collaboration requests: https://aiventra.org/collaborate
