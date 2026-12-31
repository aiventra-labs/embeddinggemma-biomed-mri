# EmbeddingGemma for Biomedicine FOLLOW-UP ADDENDUM 1

2026-12-20, before the image-search or equal-size check is run on real embeddings; from the synthetic check results/synthetic_check_search_size.log, 60 PASS, 0 FAIL

1. Image search uses 99 subjects (IXI026 has a padded T1 axial slice, excluded as in the processing-sensitivity experiment; addendum 3), gallery 98. Ties count as wrong; readings use the point value with the interval given.
2. Equal size: a training fold holds about 440 images, so a PCA can keep at most about 440 components; "768" for the comparators therefore means min(768, rank), logged. On synthetic data with identical planted information the PCA-reduced model scored BELOW the 768-d model (sex 0.941 against 0.989): the equal-size comparison is biased AGAINST MedSigLIP. Consequence fixed now: ADVANTAGE HOLDS AT EQUAL SIZE is conservative and may be reported as such; NOT SHOWN does NOT mean the models are equal and the blog must not say so. The native-size results of the linear probes stay the primary description ("not better than the predecessor").
3. On pure noise 3 of 12 single-probe intervals excluded 0.5: single cross-validated accuracies near chance are not read as signal anywhere in the equal-size comparison; only the paired difference carries a reading.
