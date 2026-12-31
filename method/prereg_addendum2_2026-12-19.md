# EmbeddingGemma for Biomedicine ADDENDUM 2

2026-12-19, before any analysis script was run on real embeddings; reason: synthetic re-check results/egb/synthetic_check_v2.log, 128 PASS, 1 FAIL

- **B1.** Age probe: ridge with standardised features and alpha 1 overfits 768 features on about 450 subjects (a model with NO age signal scored R2 -1.41 on synthetic data). The penalty is therefore chosen INSIDE each training fold by 5-fold inner cross-validation (subject-level) from the fixed grid {1, 10, 100, 1e3, 1e4, 1e5}; the test fold is never used for the choice. The chosen alphas are logged. Same rule for every representation including the controls.
- **B2.** Site probe on the matched subset: next to each balanced accuracy the script reports an empirical chance level from 200 label permutations (site labels permuted within matched sets, seed 20261219): its mean and 95 % range. The reading ENCODES SITE additionally requires the observed value to lie above that range. Reason: on synthetic data a model with no site signal scored 0.26 (interval 0.18 to 0.34) where nominal chance is 0.33.
- **B3.** The logistic probes keep C = 1.0 (their null cases passed the synthetic checks).
