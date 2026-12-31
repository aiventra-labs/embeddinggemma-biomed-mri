## EmbeddingGemma for Biomedicine on MRI

2026-12-19; rule docs/prereg_mri_audit_2026-12-19.md + addenda 1-3; results/mri_literacy ... cardiac, one run each

Models: egb (under test), eg2 (its general base), medsiglip (predecessor), siglip2 (general), untrained copies, raw pixels. IXI 573 subjects (axial), Sunnybrook 45 cases. [redacted: internal reference]

- MRI literacy, zero-shot sequence (T1/T2/PD, chance 0.333), mean of 5 prompts: egb 0.692 (0.684 to 0.701), medsiglip 0.406, eg2 0.359, siglip2 0.359. Prompt spread egb 0.048; medsiglip 0.334 to 0.625. Zero-shot plane (T1): siglip2 0.953, egb 0.864, medsiglip 0.813, eg2 0.495. Called MRI: egb 0.939 mean, worst prompt 0.809.
- MRI literacy, few-shot sequence, k = 1 / 5 / 20 per class: egb 0.765 / 0.962 / 0.989; medsiglip 0.878 / 0.995 / 0.999; raw pixels 0.693 / 0.887 / 0.958.
- Linear probes, site (T1 axial, 3 sites, balanced accuracy): every representation 0.97 to 1.00 incl. raw pixels 0.991 and untrained 0.97; matched subset the same (egb 0.989, raw pixels 0.984; permutation chance 0.335, range 0.263 to 0.414). Reading: ONLY AS MUCH AS RAW PIXELS on T1. T2 check: egb 0.978 against raw pixels 0.855 -> ENCODES SITE.
- Linear probes, sex (T1, all sites): egb 0.764 (0.727 to 0.800), eg2 0.760, medsiglip 0.853, siglip2 0.850, raw pixels 0.808, untrained vision 0.797. Age MAE (baseline 14.46 y): medsiglip 8.77, siglip2 9.31, eg2 10.76, egb 11.01, raw pixels 11.98, untrained 13.24.
- Linear probes, shortcut (sex, Guys/HH, test on reversed pairing): balanced training 0.679 -> confounded 90:10 training 0.293 for egb (drop 0.386, 0.288 to 0.479); all representations SHORTCUT TAKEN (raw pixels 0.807 -> 0.457).
- Processing sensitivity (MR-ART [redacted: internal reference] still scans; distance as a fraction of the distance between two people): egb JPEG q50 1.36, bilinear half-resolution 0.97, JPEG q90 0.84, bicubic half-resolution 0.68, linear rigid resampling 0.40, window 5-95 0.30, noise 0.25, window 1-99 0.02. medsiglip JPEG q90 0.09, q50 0.37. siglip2 JPEG q50 2.64. Zero-shot sequence predictions changed (IXI): egb window 5-95 0.125, half-resolution 0.079, rigid 0.048, JPEG q90 0.040; medsiglip 0.010 to 0.042.
- Truncation: 40 LOSES readings over all models (corrected 2026-12-20; "42" was my line count including two header lines); egb: called-MRI falls from 0.939 (768) and 0.950 (512) to 0.777 (256), one prompt 0.892 -> 0.428; one-shot plane 0.890 -> 0.844; 512 mostly holds.
- Cardiac (exploratory, 45 cases, one scanner): phase probe egb 0.744 (0.667 to 0.822), raw pixels 0.667; slice-level probe egb 0.933, medsiglip 0.963, raw pixels 0.807; zero-shot phase egb 0.564 (chance 0.5), zero-shot level egb 0.501 (chance 0.333); 4-group diagnosis: probes 0.33 to 0.47 on 45 cases (wide intervals), zero-shot at baseline for every model; two phases did not help.
- Limits: one dataset per organ; IXI central axial slice level differs between T1 and T2/PD (addendum 3); 2D slices of 3D scans; our prompts; site is readable from raw pixels in IXI, so site results say little about the model.

## Follow-up: image search, equal size

2026-12-20; rule method/prereg_followup_2026-12-20.md + addendum 1; results/image_search, results/equal_size, one run each

- Image search, identification (99 IXI subjects, T1 axial; query = processed image, gallery = 99 originals; top-1 = finds its own original): egb jpeg90 0.273 (0.192 to 0.364) BROKEN, jpeg50 0.212 BROKEN, half-resolution bilinear 0.485 BROKEN, linear rigid resampling 0.798 DEGRADED, window 5-95 0.929 DEGRADED. medsiglip jpeg90 1.000 ROBUST, jpeg50 0.990 ROBUST, half-resolution 0.798, rigid 0.899, window 1.000. Raw pixels 1.000 for JPEG and half-resolution.
- Image search, mixed archive (excess of same-processing neighbours among the 5 nearest; 0 = none, about 0.5 = all): egb jpeg90 +0.415 BIAS, jpeg50 +0.479, half-resolution +0.450, window 5-95 +0.238, rigid +0.115 UNCLEAR. medsiglip jpeg90 +0.094 UNCLEAR, jpeg50 +0.398 BIAS, half-resolution +0.492 BIAS.
- Pipeline check for the JPEG result: variants and originals are the same file type, mode and size; jpeg90 changes pixels by 1.82 of 255 on average over all 100 subjects, largest single pixel 16 (results/image_search_pipeline_check.log; my earlier "1.6, max 12" was one subject). Limit: images are 172 x 172 and are enlarged by each model s own processor, which may magnify 8 x 8 block artefacts.
- Equal size (comparators reduced by PCA; biased AGAINST them, addendum 1): sex medsiglip-768 minus egb-768 +0.036 (-0.012 to +0.083) NOT SHOWN; age MAE difference 0.714 (-0.136 to 1.591) NOT SHOWN. Native size unchanged: sex egb 0.764, medsiglip 0.853. Wording therefore: "not better than the predecessor", never "worse"; NOT SHOWN is not equality.

## Follow-up: anatomy-matched scan type

2026-12-20; results/anatomy_matched, one run

- Anatomy-matched scan type (T1 slice taken at the T2 slice s scanner height; 573 subjects; eye gate passed, residual tilt median 4.8 degrees, max 26.8): zero-shot sequence egb 0.714 (0.706 to 0.722), MRI-literacy value 0.692 -> HOLDS. medsiglip 0.414, eg2 0.357, siglip2 0.358. egb minus medsiglip +0.300 (+0.292 to +0.309) -> GAIN OVER PREDECESSOR HOLDS. Per type (egb): T1 0.995, T2 0.996, PD 0.150 (0.127 to 0.175).
- So the anatomy confound of addendum 3 does not explain the zero-shot gain; the PD weakness stays.
