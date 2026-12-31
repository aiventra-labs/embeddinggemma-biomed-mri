# Pre-registered analysis rules

These files are the analysis rules for this study as they were locked before the results
they govern were computed. Each file carries its own date and states what had and had not
been seen when it was written.

| File | Written | Covers |
|---|---|---|
| `prereg_mri_audit_2026-12-19.md` | 19 Dec 2026, before any evaluation image was embedded | MRI literacy, linear probes, processing sensitivity, truncation and cardiac MRI: models, controls, image preparation, splits, statistics and readings. The blocks FILLED and AT LOCKING at the end take precedence over the text above them. |
| `prereg_addendum1_2026-12-19.md` | before any analysis on real embeddings | fixes found by testing the analysis code on synthetic embeddings |
| `prereg_addendum2_2026-12-19.md` | before any analysis on real embeddings | penalty choice for the age probe, permutation chance for the site probe |
| `prereg_addendum3_2026-12-19.md` | before any analysis on real embeddings | consequences of the image-preparation check (padded borders, slice level) |
| `prereg_followup_2026-12-20.md` | 20 Dec 2026, after the main analyses, before the follow-up checks | the three follow-up checks: anatomy-matched scan type, image search, equal size |
| `prereg_followup_addendum1_2026-12-20.md` | before image search and equal size were run on real embeddings | details found by testing those two checks on synthetic embeddings |
| `findings.md` | after the runs | short summary of the results as written down at the time; not a rule |

## What was changed for publication

The files are lightly redacted to remove references to unrelated internal projects. Where a
passage contained such a reference, only that fragment was replaced with
`[redacted: internal reference]`. Apart from these redactions, the experiment labels used in the
original files (numbered codes) were replaced by the descriptive names used throughout this
repository, and the layout was tidied; no other wording, number or rule was changed. To go
with the new names, the study abbreviation in the titles was written out as "EmbeddingGemma
for Biomedicine", and file names and paths that contained a code or that abbreviation were
changed to match (for example `prereg_mri_audit_2026-12-19.md`,
`results/processing_sensitivity` and the data set label `ixi_processing`). Other paths from
the original working copy (for example `results/egb/...` or `docs/...`) are as they were,
and so are typos. The seed strings quoted in the rules are unchanged, because the code uses
them as written. Tidying the layout meant: long title lines were split into a short heading
and a paragraph, section labels were set as headings or in bold, numbered items were turned
into lists, and line breaks were tidied.

Two consequences:

- The run logs of the original analysis recorded the SHA-256 of each rule file. Because of
  the redaction and the renaming, the files here no longer match those hashes. The scripts
  in `embeddinggemma_mri/` compute the hash of whichever rule file they find, so a re-run prints the hash
  of these copies.
- In the code and in `results/processing_sensitivity/results.csv` the MR-ART image set is
  called `mrart`. In item K6 of the main rule, the original label of that image set was
  shortened to `mrart` and its suffix redacted.

Item labels such as F1 to F6, K1 to K8, A1 to A5, B1 to B3 and C1 to C3 refer to numbered
items inside these files.
