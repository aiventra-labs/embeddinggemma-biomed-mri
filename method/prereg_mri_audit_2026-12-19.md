# EmbeddingGemma for Biomedicine RULE

(LOCKED 2026-12-19 [redacted: internal reference] before any embedding of any evaluation image was computed; the blocks FILLED and AT LOCKING at the end take precedence): independent MRI audit of EmbeddingGemma for Biomedicine. Drafted 2026-12-19 [redacted: internal reference] before any embedding of any evaluation image was computed

**PURPOSE:** a public, independent evaluation (blog / posts, later perhaps a short paper) on a modality the model card does not cover. [redacted: internal reference]

**MODELS** (frozen, as released, local copies under data/raw/models/):

- **M1** EmbeddingGemma for Biomedicine (text + vision, float32 or bfloat16, never float16);
- **M2** EmbeddingGemma 2 (the general model it was adapted from);
- **M3** MedSigLIP-448 (its predecessor);
- **M4** SigLIP 2 so400m-384 (general).

**CONTROLS** for every probe (Rahbar et al. 2026):

- **C1** an UNTRAINED copy of M1's vision path (same architecture, random weights, fixed seed; if the library cannot give one, a randomly initialised ViT-B/16 and this is said);
- **C2** RAW PIXELS (slice downsampled to 32 x 32, flattened, z-scored).

Every table has the majority-class baseline.

**IMAGE PREPARATION** (one fixed rule for all models): from each volume, 2D slices reoriented to RAS; intensity window = 0.5 to 99.5 percentile of the slice, 8-bit, grey replicated to RGB; no resampling of the slice by us (each model's own processor resizes). Slices per volume: the central slice of each plane (axial, coronal, sagittal) = 3 images. No cropping, no skull stripping.

**DATA** (company-usable licences): IXI (CC BY-SA 3.0; T1, T2, PD; three sites: Guy's Philips 1.5T, Hammersmith Philips 3T, IoP GE 1.5T; sex, age); structure in results/egb/ixi_structure.md (TO BE FILLED: counts, geometry, site-by-sex and site-by-age tables). Sunnybrook (CC0; 45 cases, 4 groups) for the cardiac experiment, rule added when its structure is known. MR-ART [redacted: internal reference] still scans (CC0) for the processing-sensitivity experiment. [redacted: internal reference]

**SPLITS:** IXI subjects split ONCE by hash of the subject id into 5 folds (seed string "egb-2026-12-19"); all probes are 5-fold cross-validated BY SUBJECT; cross-site probes train on two sites and test on the third (all three rotations). No hyper-parameter search on test folds: logistic regression (L2, C = 1.0, standardised features, max_iter 2000) for classification; ridge (alpha 1.0) for age.

**ZERO-SHOT MRI LITERACY** (no training). Tasks on IXI: (a) sequence: T1 / T2 / PD, 3 classes, axial central slice; (b) plane: axial / coronal / sagittal, T1 only; (c) modality sanity: MRI against CT against X-ray against ultrasound (only MRI images exist, so this is "fraction called MRI"). Text side: for each task FIVE prompt templates fixed now (below), class score = cosine similarity; prediction = arg max. Reported per model: accuracy and macro-F1 per template, the mean over templates (PRIMARY), the best and worst template (prompt sensitivity), and the majority baseline. Text encoding uses each model's documented query format (M1 / M2: prompt_name "SearchQuery"; M3 / M4: plain text). 95 % intervals: bootstrap over subjects, 2000 resamples, seed 20261219.

- Templates (X = class phrase): "X"; "an MRI image, X"; "a brain MRI, X"; "radiology image: X"; "this is X".
- Class phrases: sequence: "T1-weighted" / "T2-weighted" / "proton density-weighted"; plane: "axial plane" / "coronal plane" / "sagittal plane"; modality: "magnetic resonance imaging (MRI)" / "computed tomography (CT)" / "X-ray radiograph" / "ultrasound".
- Pre-set reading for sequence and plane, per model: BELOW BASELINE (interval of the mean accuracy not above the majority baseline), ABOVE BASELINE, or STRONG (lower bound at least 0.90). Stated in advance: the predecessor was reported below baseline on pelvic MRI sequences by others.

**FEW-SHOT MRI LITERACY:** same tasks with a linear probe on k = 1, 5, 20 labelled subjects per class (10 random draws each, seed 0..9), tested on held-out subjects; reported as curves for M1-M4 and C1-C2.

**LINEAR PROBES: ACQUISITION VERSUS BIOLOGY** (linear probes on frozen image embeddings, T1 axial central slice; repeated for T2 as a check). Targets: site (3 classes; in IXI site = vendor x field strength, so vendor and field strength cannot be separated and this is said), sex (2 classes), age (ridge, mean absolute error and R2). Reported for M1-M4, C1, C2: cross-validated balanced accuracy (site, sex), MAE (age), with intervals.

- Confound control fixed now: sex and age probes are ALSO evaluated within each site and cross-site (train two sites, test the third); the site probe is also evaluated on a subset matched for sex and age decade across sites (exact counts logged), because site and demographics may be confounded (results/egb/ixi_structure.md).
- Text side (new for text-image models): for each image the zero-shot sequence score margin from the zero-shot MRI-literacy test; reported = how much of the variance of that margin is explained by site (one-way eta squared) within one sequence. Reading: if eta squared exceeds 0.14 (conventional "large"), "zero-shot scores shift with the scanner site".
- Pre-set reading per model: ENCODES SITE if the site probe's balanced accuracy on the matched subset exceeds BOTH controls' by an interval that excludes 0; ONLY AS MUCH AS RAW PIXELS otherwise. No claim about harm from this alone.
- Consequence test: a sex probe trained on a site-confounded sample (site A mostly one sex, site B mostly the other; ratio 90:10, built by subsampling, seed fixed) and tested on the reversed ratio; drop in balanced accuracy against a balanced training sample, per model. This is the "shortcut" demonstration; reading: SHORTCUT TAKEN if the drop's interval excludes 0.

**PROCESSING-HISTORY SENSITIVITY** (MR-ART [redacted: internal reference] still scans, 28 subjects [redacted: internal reference], plus 100 IXI T1 volumes drawn by hash). Variants of the same slice: as stored; volume resampled once with the small rigid transform [redacted: internal reference] (linear, cubic, order 5); in-plane downsample to half and back (bilinear, bicubic); intensity window 1-99 and 5-95 percentile instead of 0.5-99.5; 8-bit against 16-bit-to-8-bit with a fixed global window; JPEG quality 90 and 50; Gaussian noise at 2 % of the 99th percentile. Reported per model: cosine distance between the variant and the original, as a fraction of the median cosine distance between DIFFERENT subjects (same site, same sequence) = "how many patients apart"; whether a linear probe can tell each variant from the original (cross-validated by subject); change of the MRI-literacy zero-shot predictions. Reading per variant and model: NEGLIGIBLE (below 0.1 of the between-subject distance), NOTICEABLE (0.1 to 0.5), LARGE (above 0.5).

**TRUNCATION** (M1 and M2 only): MRI literacy (zero-shot and few-shot) and the linear probes at 768, 512 and 256 dimensions (re-normalised), per class and per target, not only the mean. Reading: a class or target "loses" if its interval at 256 lies below its value at 768.

**REPORTING:** everything is reported whatever it shows, including where M1 does well. Wording rules: "independent, research use, not a clinical evaluation"; no claim about diagnosis; no implied endorsement by the model's authors; numbers only from logs under results/egb/. One script and one log per experiment; embeddings cached with a hash of the model files and of the image-preparation code.

**OPEN POINTS before locking:** fill IXI counts and the site-by-demographics tables; decide the matched-subset rule from those tables; confirm that an untrained copy of M1 can be instantiated; the cardiac block after the Sunnybrook structure report.

## FILLED FROM THE STRUCTURE REPORTS

2026-12-19; results/egb/ixi_structure.md, results/egb/sunnybrook_structure.md; headers, names and spreadsheets only; takes precedence over the text above

- **F1.** IXI on disk: T1 581, T2 578, PD 578 volumes; all three sequences: Guys 319, HH 185, IOP 73. Sex and age known for 562 of 582 subjects (others left out of sex / age analyses; 2 subjects with conflicting duplicate rows left out of them as well). Sex is balanced across sites; AGE DIFFERS BY SITE (IOP younger), so every age result is given within site and the site probe uses the matched subset (F3).
- **F2.** Geometry leak found before any embedding: T1 is stored PSR with 150 sagittal slices (IOP 146) and T2 / PD are LAS with 130 axial slices at 1.25 mm (IOP 136 at 1.2 mm). Array orientation and matrix size alone would give away the sequence and the IOP site. IMAGE PREPARATION is therefore replaced for IXI by: reorient to RAS; resample the volume to 1.0 mm isotropic with cubic B-spline (order 3); take the central slice of each plane through the centre of the field of view; centre crop every slice to 172 x 172 mm (inside the field of view of every site and sequence, so no padded border); then the fixed intensity window and 8-bit conversion. What cannot be removed and is said in every report: T1 is a 3D sagittal acquisition and T2 / PD are 2D axial multi-slice acquisitions, so through-plane blur differs by sequence (part of what "sequence" means in IXI); and site, vendor and field strength are one variable in IXI (the IOP field strength is even inconsistent between the website and the headers), so we say "site" only.
- **F3.** Matched subset for the site probe: strata = sex x age decade; in each stratum the same number of subjects per site (the minimum over the three sites), drawn with seed 20261219; counts logged. Because IOP is small, a second two-site version (Guys against HH) is reported next to it.
- **F4.** MRI-literacy plane task uses T1 only; MRI-literacy sequence task uses the axial slice. All MRI-literacy / linear-probe tasks are repeated on the coronal and sagittal slices as a check and reported in a supplement table.
- **F5.** CARDIAC (Sunnybrook, CC0, 45 cases: healthy 9, hypertrophy 12, heart failure without infarct 12, heart failure with infarct 12; one scanner model, so no acquisition analysis here). Pixel data only: DICOM header text (study description, ids) reveals the group and is never given to a model; images are read as pixel arrays and re-windowed by the fixed rule. Images per case from the cine short-axis stack: the mid-ventricular slice (middle of the contoured slices) at end-diastole and end-systole (frames from the contour map), plus the basal and apical contoured slices at end-diastole.

  Tasks: (a) cardiac phase, end-diastole against end-systole, mid slice: zero-shot (five templates; phrases "end-diastole" / "end-systole") and leave-one-case-out linear probe; (b) slice level, basal / mid / apical at end-diastole: zero-shot and leave-one-case-out probe; (c) disease group, 4 classes, and healthy against any disease: leave-one-case-out probe on (i) the end-diastolic mid slice alone, (ii) the model's MULTI-VIEW input of the end-diastolic and end-systolic mid slices together (M1 and M2 only; for M3 / M4 the two embeddings are concatenated), (iii) zero-shot with phrases "normal heart" / "left ventricular hypertrophy" / "heart failure" / "heart failure with myocardial infarction". Majority baseline and controls C1, C2 in every table.

  Reading fixed now: with 45 cases the intervals are wide (exact binomial given); any group result is called "exploratory"; the question of interest is whether the two-phase multi-view input beats one phase (paired comparison over cases, sign test), since ejection is what separates the heart-failure groups.
- **F6.** Cases with known file problems (SCD0003401 lacks two frames; SCD0003901 has an unnamed folder) are used if the needed frames exist, otherwise listed and left out; decided from the index, not from results.

## AT LOCKING

2026-12-19; from results/egb/setup.md and smoke.log, a code test on three slices of one MR-ART [redacted: internal reference] subject, not a result

- **K1.** Precision: float32 for every model (bfloat16 embeddings change slightly with batch composition). Batch size free.
- **K2.** Controls: C1 = M1 with vision tower, projection AND shared encoder re-initialised (load_untrained_control(scope="all", seed=0)); C1v = vision tower and projection only (scope="vision", seed=0), reported next to it; C2 = raw pixels as stated.
- **K3.** Zero-shot for M1 / M2: label text with prompt_name "SearchQuery", raw image, cosine similarity (the model card's image-text route); M3 / M4: their documented text and image towers. Scores are never compared across models as raw cosines, only as predictions and accuracies.
- **K4.** All evaluation slices are square after the 172 mm crop, so no model squashes them. Sunnybrook slices: centre crop to the largest centred square.
- **K5.** Smoke already seen (disclosed): on three slices of one MR-ART subject all models named "brain MRI"; plane naming depended on the wording. No IXI or Sunnybrook image has been embedded.
- **K6.** FILE INTERFACE (so that extraction and analysis scripts fit): `results/egb/emb/<dataset>__<model>.npz` with arrays emb [n, d] float32 (L2-normalised as the model returns it; raw pixels z-scored), key [n] (string, unique image key), and `results/egb/emb/<dataset>__index.csv` with one row per image key: dataset, subject, site, sequence, plane, sex, age, group, phase, level, variant, path. Text: `results/egb/emb/text__<model>.npz` with emb [m, d] and key `"<task>|<template index>|<class phrase>"`. Multi-view (cardiac): keys `"<case>|ED+ES"`. Datasets: ixi, sunnybrook, mrart [redacted: internal reference] (processing-sensitivity originals and variants, variant column), ixi_processing (the 100 IXI T1 volumes of the processing-sensitivity experiment). Models: egb (M1), eg2 (M2), medsiglip (M3), siglip2 (M4), untrained_all (C1), untrained_vision (C1v), rawpix (C2). Truncation is done at analysis time from the 768-d files of egb and eg2.
- **K7.** Order: extraction (one script per dataset, resumable, one model in memory at a time) -> analysis scripts for zero-shot MRI literacy, few-shot MRI literacy, linear probes, truncation, processing sensitivity and cardiac, each one script and one log under results/egb/. Analysis scripts are tested on synthetic embeddings before the real ones exist. Nothing is tuned after results are seen; any later change is logged as post hoc.
- **K8.** [redacted: internal reference]
