"""ANATOMY-MATCHED SCAN TYPE on IXI (follow-up rule of 2026-12-20, anatomy-matched section; analysed as the zero-shot and few-shot MRI-literacy tests of the rule of 2026-12-19).

Images (dataset ixi_anatomy): per subject the existing T2 and PD axial images of the MRI-literacy test and a NEW T1 axial image at the scanner z of the T2
central slice. Endpoints: zero-shot sequence accuracy (mean over the same five templates; PRIMARY) and few-shot (k = 1, 5, 20, 10 draws),
all models and controls, majority baseline, subject bootstrap (2000, seed 20261219, percentile interval). The functions of mri_literacy.py and
stats.py are used unchanged.

Readings for the model under test (egb), zero-shot mean accuracy, fixed in the rule:
  GONE            the interval includes the majority baseline (implemented as the MRI-literacy test's "not above": lower bound not above the baseline);
  PARTLY ANATOMY  interval above the baseline, and the accuracy falls by more than 0.10 against the MRI literacy value 0.692;
  HOLDS           interval above the baseline and the accuracy within 0.10 of 0.692.
  GAIN OVER PREDECESSOR HOLDS if the paired subject-bootstrap interval of (egb - medsiglip), zero-shot mean accuracy, lies above 0;
  otherwise printed as GAIN OVER PREDECESSOR NOT SHOWN.
RULE AMBIGUITY (most literal reading implemented, each marked in the log):
  (1) order of the tests: GONE first, then PARTLY ANATOMY, then HOLDS (an accuracy at baseline has also fallen by more than 0.10);
  (2) a RISE by more than 0.10 is not named by the rule: printed as "HOLDS (ROSE BY MORE THAN 0.10; not named in the rule)";
  (3) the readings use the zero-shot endpoint only (the rule's 0.692 is the MRI literacy zero-shot value); few-shot is reported without a reading;
  (4) the MRI literacy value is taken as 0.692 as written in the rule, the comparison uses the unrounded anatomy-matched accuracy;
  (5) the paired difference is the difference of the template-mean accuracies on the same subjects with the same resamples.
The gate of the rule (contact sheet checked by eye before this run) is NOT checked by this script.
"""
from __future__ import annotations

import os

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np

from embeddinggemma_mri import mri_literacy as ML

DATASET = "ixi_anatomy"
FOLLOWUP_RULE = os.path.join(S.METHOD_DIR, "prereg_followup_2026-12-20.md")
MRI_LITERACY_VALUE = 0.692   # follow-up rule, anatomy-matched: "within 0.10 of the MRI literacy value (0.692)"
MARGIN = 0.10
TEST_MODEL, PREDECESSOR = "egb", "medsiglip"
SETTING = S.fmt_setting(slice="axial", role="anatomy_T1_at_T2_z")


def anatomy_reading(acc, ci_low, baseline):
    """Pre-set anatomy-matched reading of the model under test (see module docstring for the order)."""
    if not ci_low > baseline:
        return "GONE"
    if MRI_LITERACY_VALUE - acc > MARGIN:
        return "PARTLY ANATOMY"
    if acc - MRI_LITERACY_VALUE > MARGIN:
        return "HOLDS (ROSE BY MORE THAN 0.10; not named in the rule)"
    return "HOLDS"


def gain_reading(ci_low):
    return "GAIN OVER PREDECESSOR HOLDS" if ci_low > 0 else "GAIN OVER PREDECESSOR NOT SHOWN"


def template_sum_conf(pred, y, subj, classes):
    """Per-subject confusion counts summed over templates [n_subj, K, K] and the sorted subjects. Every template has the same
    images, so the accuracy of the summed counts is the mean over templates of the accuracies, also in every bootstrap resample."""
    lut = {c: i for i, c in enumerate(classes)}
    yt = np.array([lut[v] for v in y])
    u, codes = S.subject_codes(subj)
    C = sum(S.conf_by_subject(codes, len(u), yt, pred[t], len(classes)) for t in range(pred.shape[0]))
    return C, u


def main():
    a = S.make_parser("anatomy_matched", __doc__.split("\n")[0]).parse_args()
    out = S.Out("anatomy_matched", a.out, a.emb_dir, __file__)
    out.say(f"FOLLOW-UP RULE FILE: {FOLLOWUP_RULE}")
    out.say(f"FOLLOW-UP RULE SHA256: {S.sha256_file(FOLLOWUP_RULE)}")
    out.say("TEMPLATES (X = class phrase): " + " ; ".join(f'{i}: "{t}"' for i, t in enumerate(S.TEMPLATES))
            + "  (template numbers in this log = sorted order of the template index in the text keys)")
    out.say(f"Anatomy-matched: dataset {DATASET}; sequence task only (T1 new / T2 / PD, axial); zero-shot and few-shot k = {ML.KS}, "
            f"{len(ML.DRAWS)} draws; MRI literacy value {MRI_LITERACY_VALUE}, margin {MARGIN}; model under test {TEST_MODEL}, predecessor {PREDECESSOR}.")
    out.say("ANATOMY-MATCHED GATE: the contact sheet check of the rule is made by eye before this run, not by this script.")
    out.say("RULE AMBIGUITY (anatomy-matched): order GONE, PARTLY ANATOMY, HOLDS; a rise by more than 0.10 is printed as HOLDS with a flag; "
            "readings on the zero-shot endpoint only; MRI literacy value 0.692 as written; paired difference = difference of the "
            "template-mean accuracies, same subjects, same resamples.")
    df_all = S.load_index(a.emb_dir, DATASET)
    if df_all is None:
        out.say(f"MISSING: {DATASET}__index.csv - anatomy-matched not run")
        out.close()
        return
    df_all = S.drop_padded_axial(df_all, S.padded_t1_axial_subjects(a.prepare_log, out), out, DATASET)
    classes = S.CLASSES["sequence"]
    df_all = df_all[(df_all["plane"] == "axial") & df_all["sequence"].isin(classes)].reset_index(drop=True)
    nseq = df_all.groupby("subject")["sequence"].nunique()
    incomplete = sorted(nseq.index[nseq < len(classes)])
    if incomplete or df_all.duplicated(["subject", "sequence"]).any():
        out.say(f"Anatomy-matched: {len(incomplete)} subjects without all three sequences removed (first: {incomplete[:5]}); duplicated "
                f"subject-sequence rows: {int(df_all.duplicated(['subject', 'sequence']).sum())}")
        df_all = df_all[~df_all["subject"].isin(incomplete)].drop_duplicates(["subject", "sequence"]).reset_index(drop=True)
    out.say(f"Anatomy-matched: {len(df_all)} images of {df_all['subject'].nunique()} subjects; per sequence "
            f"{df_all['sequence'].value_counts().to_dict()}; per site (subjects) "
            f"{df_all.drop_duplicates('subject')['site'].value_counts().to_dict()}")
    zs, summary = {}, []
    for model in S.models_with_missing(a.emb_dir, DATASET, out):
        df, X, _ = S.load_emb(a.emb_dir, DATASET, model, df_all)
        if df is None:
            out.say(f"{X}: {DATASET}__{model}.npz - not analysed")
            continue
        out.say(f"--- {model} ({S.MODEL_LABEL.get(model, model)}): {len(df)} images, {df['subject'].nunique()} subjects, "
                f"{X.shape[1]} dimensions; index rows without embedding: {df.attrs['n_index_without_emb']}")
        X = S.unit(X) if model != S.CONTROL_C2 else X
        y, subj = df["sequence"].to_numpy(), df["subject"].to_numpy()
        text = S.load_text(a.emb_dir, model)
        T, why = S.text_matrix(text, "sequence") if text is not None else (None, "no text file")
        if T is None:
            out.say(f"{out.experiment} | zero-shot sequence | {model} | {SETTING} | NOT AVAILABLE ({why})")
        else:
            r = ML.run_zero_shot(out, "zero-shot sequence", model, SETTING, y, subj, X, T, classes, per_class=True)
            C, u = template_sum_conf(r["pred"], y, subj, classes)
            zs[model] = dict(r=r, C=C, u=u)
            summary.append((model, r["reading"], r["mean"], r["baseline"]))
        ML.run_few_shot(out, "few-shot sequence", model, SETTING, y, subj, X, classes, per_class=True)
    out.say("=== SUMMARY: MRI-LITERACY-STYLE READINGS OF ALL MODELS (zero-shot sequence, mean accuracy over templates, bootstrap interval) ===")
    for model, label, (m, lo, hi), base in summary:
        out.say(f"ANATOMY-MATCHED MRI-LITERACY-STYLE READING | zero-shot sequence | {model} | {label} | {m:.4f} [{lo:.4f}, {hi:.4f}] | baseline {base:.4f}")
    out.say("=== ANATOMY-MATCHED PRE-SET READINGS (follow-up rule) ===")
    if TEST_MODEL not in zs:
        out.say(f"ANATOMY-MATCHED READING | NOT AVAILABLE: no zero-shot result for {TEST_MODEL}")
    else:
        (m, lo, hi), base = zs[TEST_MODEL]["r"]["mean"], zs[TEST_MODEL]["r"]["baseline"]
        label = anatomy_reading(m, lo, base)
        out.rec("zero-shot sequence", TEST_MODEL, f"{SETTING};template=mean", "change_vs_mri_literacy_value", m - MRI_LITERACY_VALUE, n=len(zs[TEST_MODEL]["u"]),
                note=f"Anatomy-matched accuracy {m:.4f} minus the MRI literacy value {MRI_LITERACY_VALUE} of the rule")
        out.reading("zero-shot sequence", TEST_MODEL, f"{SETTING};template=mean;rule=anatomy_matched", label,
                    note=f"mean accuracy {m:.4f} [{lo:.4f}, {hi:.4f}]; majority baseline {base:.4f}; MRI literacy value {MRI_LITERACY_VALUE}; "
                         f"change {m - MRI_LITERACY_VALUE:+.4f}; margin {MARGIN}")
        out.say(f"ANATOMY-MATCHED READING | zero-shot sequence | {TEST_MODEL} | {label} | {m:.4f} [{lo:.4f}, {hi:.4f}] | baseline {base:.4f} | "
                f"MRI literacy value {MRI_LITERACY_VALUE} | change {m - MRI_LITERACY_VALUE:+.4f}")
        if PREDECESSOR not in zs:
            out.say(f"ANATOMY-MATCHED GAIN READING | NOT AVAILABLE: no zero-shot result for {PREDECESSOR}")
        else:
            d, dlo, dhi, n = S.paired_boot_diff(zs[TEST_MODEL]["C"], zs[TEST_MODEL]["u"], zs[PREDECESSOR]["C"], zs[PREDECESSOR]["u"],
                                                metric="accuracy")
            g = gain_reading(dlo)
            pair = f"{TEST_MODEL}-minus-{PREDECESSOR}"
            out.rec("zero-shot sequence", pair, f"{SETTING};template=mean", "accuracy_difference", d, dlo, dhi, n,
                    note="paired subject bootstrap, same resamples for both models")
            out.reading("zero-shot sequence", pair, f"{SETTING};template=mean;rule=anatomy_matched", g,
                        note=f"difference {d:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
            out.say(f"ANATOMY-MATCHED GAIN READING | zero-shot sequence | {pair} | {g} | {d:+.4f} [{dlo:+.4f}, {dhi:+.4f}] | n={n}")
    out.close()


if __name__ == "__main__":
    main()
