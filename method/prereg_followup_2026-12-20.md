# EmbeddingGemma for Biomedicine FOLLOW-UP: three checks that test the headline findings

(rule written 2026-12-20, BEFORE any of them is computed)

Seen so far: the main analyses, MRI literacy to cardiac (results/mri_literacy ... cardiac). These checks exist because of three weaknesses of those results; each can weaken or confirm a headline. Same models, same controls, same statistics (subject bootstrap 2000, seed 20261219, percentile interval), same tuning for every representation. One run each, one log each (results/anatomy_matched, image_search, equal_size). Whatever comes out is reported.

## Anatomy-matched scan type

(weakness: in the MRI-literacy test the central axial T1 slice lies lower in the head than the T2 / PD slice, addendum 3 C2)

- **Images:** per IXI subject with T1, T2 and PD, the T2 and PD axial images as in the MRI-literacy test; a NEW T1 axial image taken at the scanner (world) z coordinate of that subject's T2 central slice, otherwise prepared exactly as before (RAS, 1 mm, 172 mm centre crop in-plane). Subjects whose T1 field of view does not contain that z, or whose T1 axial slice would need padding, are left out and counted.
- **Gate before any model output is looked at:** a contact sheet of 12 random subjects (T1 new, T2) is checked by eye [redacted: internal reference]; if the levels visibly disagree (scanner coordinates not comparable between the two series), the anatomy-matched check is reported as NOT DONE, with no result.
- **Endpoints:** zero-shot sequence accuracy (mean over the same 5 prompts) and few-shot (k = 1, 5, 20), all models and controls.
- **Readings for the model under test (egb):** HOLDS if the interval lies above the majority baseline AND the accuracy is within 0.10 of the MRI-literacy value (0.692); PARTLY ANATOMY if it falls by more than 0.10; GONE if the interval includes the baseline. GAIN OVER PREDECESSOR HOLDS if the interval of (egb - medsiglip) excludes 0 on the positive side.

## Image search: retrieval under routine processing

(weakness: the processing-sensitivity experiment reported distances, not consequences)

- **Data:** the existing embeddings of 100 IXI subjects x 12 variants (T1 axial; `results/emb/ixi_processing__*.npz`). No new embedding.
- **(a) Identification:** query = variant v of subject i, gallery = the originals of all 100 subjects, cosine; top-1 accuracy per variant and model. Reading: ROBUST at least 0.95, DEGRADED 0.50 to below 0.95, BROKEN below 0.50.
- **(b) Processing bias in a mixed archive:** for each query subject i (original image), the gallery is the other 99 subjects, each present ONCE, as variant v for the subjects with an odd hash (sha256("egb-e8:" + subject)) and as original for the others; endpoint = fraction of the 5 nearest neighbours that are in the query's own state (original), against the expected fraction (share of originals among the 99). The same with the query in variant v. Reported as the mean of both directions minus the expected fraction ("excess same-state neighbours"). Reading: BIAS if the interval of the excess lies above +0.10; NO BIAS if the interval lies inside -0.10 to +0.10; otherwise UNCLEAR.
- **Variants:** all 11; the headline ones are jpeg90, jpeg50, down2_bilinear, down2_bicubic, rigid_o1, win_5_95.

## Equal size: size-matched image probes

(weakness: MedSigLIP and SigLIP 2 embeddings have 1152 dimensions, the model under test 768)

Sex (balanced accuracy) and age (MAE), T1 axial, 5-fold as in the linear probes (same folds, same probes, inner-CV ridge), with medsiglip and siglip2 reduced to 768 dimensions by PCA fitted on the training fold only (features standardised after the PCA as before). Also all models at 256 (PCA for the comparators, trained truncation for egb and eg2).

Reading per task: ADVANTAGE HOLDS AT EQUAL SIZE if the paired interval of (medsiglip-768 minus egb-768) excludes 0 in MedSigLIP's favour; NOT SHOWN otherwise. Stated limit: input resolution is not matched (each model at its native size).

## Use

The blog may say "worse" for the image side only if the equal-size comparison reads ADVANTAGE HOLDS for that task; otherwise "not better". The scan-type headline is worded according to the anatomy-matched check. JPEG advice is worded according to the image-search check (distance alone is not a consequence).
