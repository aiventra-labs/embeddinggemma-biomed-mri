"""CARDIAC MRI (Sunnybrook, 45 cases, 4 groups; rule of 2026-12-19, block F5 with F6, K6).

(a) cardiac phase, end-diastole against end-systole, mid slice: zero-shot (five templates) and
leave-one-case-out linear probe; (b) slice level basal / mid / apical at end-diastole:
zero-shot and leave-one-case-out probe; (c) disease group (4 classes) and healthy against
any disease: leave-one-case-out probe on (i) the end-diastolic mid slice alone, (ii) the
MULTI-VIEW input of the end-diastolic and end-systolic mid slices (keys "<case>|ED+ES";
M3 / M4: the two embeddings concatenated), (iii) zero-shot. Exact binomial intervals; every
group result is EXPLORATORY; the question of interest is whether the two-phase input beats
one phase (paired over cases, sign test).
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np

from embeddinggemma_mri import mri_literacy

EXPL = "EXPLORATORY (45 cases, wide intervals)"
MV_NATIVE = ("egb", "eg2")  # models whose rule-defined two-phase input is their multi-view input


def loco_predict(out, X, y, case):
    """Leave-one-case-out predictions with the fixed logistic regression."""
    y = np.asarray(y)
    pred = np.empty(len(y), dtype=y.dtype)
    for c in np.unique(case):
        te = case == c
        pred[te] = S.fit_predict_lr(X[~te], y[~te], X[te], out)
    return pred


def report_probe(out, task, model, setting, y, pred, case, classes, exploratory=False):
    r = S.eval_classification(y, pred, case, classes)
    k = int((np.asarray(y) == np.asarray(pred)).sum())
    n = len(y)
    lo, hi = S.exact_binomial_ci(k, n)
    base, bc = S.majority_baseline(y)
    note = EXPL if exploratory else ""
    out.rec(task, model, setting, "majority_baseline_accuracy", base, n=n, note=f"majority class {bc}")
    # RULE AMBIGUITY: "exact binomial given": n = number of predictions; for the phase and
    # level tasks a case gives 2 or 3 images, which a binomial treats as independent. The
    # bootstrap over cases is listed next to it for those tasks.
    out.rec(task, model, setting, "accuracy", k / n, lo, hi, n, note=("exact binomial; " + note).strip("; "))
    if r["_n"] != n:
        out.rec(task, model, setting, "accuracy_case_bootstrap", *r["accuracy"], r["_n"], note="bootstrap over cases")
    out.rec(task, model, setting, "balanced_accuracy", *r["balanced_accuracy"], r["_n"], note=("bootstrap over cases; " + note).strip("; "))
    out.rec(task, model, setting, "macro_f1", *r["macro_f1"], r["_n"], note=("bootstrap over cases; " + note).strip("; "))
    return np.asarray(y) == np.asarray(pred)


def paired_sign(out, task, model, setting, ok_multi, ok_single, how):
    n_plus = int((ok_multi & ~ok_single).sum())
    n_minus = int((~ok_multi & ok_single).sum())
    p = S.sign_test(n_plus, n_minus)
    out.rec(task, model, setting, "multi_view_right_one_phase_wrong", n_plus, n=len(ok_multi))
    out.rec(task, model, setting, "one_phase_right_multi_view_wrong", n_minus, n=len(ok_multi))
    out.rec(task, model, setting, "accuracy_difference_two_phase_minus_one_phase",
            float(ok_multi.mean() - ok_single.mean()), n=len(ok_multi))
    out.rec(task, model, setting, "sign_test_p_two_sided", p, n=n_plus + n_minus,
            note=f"paired over cases, ties dropped; two-phase input = {how}; {EXPL}")
    return n_plus, n_minus, p


def run_model(out, model, df, X, extra, text):
    X = S.unit(X) if model != S.CONTROL_C2 else X
    case = df["subject"].to_numpy()
    summary = {}
    # ------------------------------------------------------------- (a) phase, mid slice
    m = ((df["level"] == "mid") & df["phase"].isin(["ED", "ES"])).to_numpy()
    if m.sum():
        y = df["phase"].to_numpy()[m]
        T, why = S.text_matrix(text, "phase")
        if T is None:
            out.say(f"Cardiac | (a) phase zero-shot | {model} | NOT AVAILABLE ({why})")
        else:
            mri_literacy.run_zero_shot(out, "(a) phase zero-shot", model, "slice=mid", y, case[m], X[m], T,
                                 S.CLASSES["phase"], reading=False, exact_binomial=True)
        if len(set(y)) == 2:
            report_probe(out, "(a) phase probe", model, "slice=mid;eval=leave_one_case_out", y,
                         loco_predict(out, X[m], y, case[m]), case[m], S.CLASSES["phase"])
    else:
        out.say(f"MISSING: no mid-slice ED / ES images for {model}")
    # ------------------------------------------------------------- (b) slice level at ED
    m = ((df["phase"] == "ED") & df["level"].isin(S.CLASSES["level"])).to_numpy()
    if m.sum():
        y = df["level"].to_numpy()[m]
        T, why = S.text_matrix(text, "level")
        if T is None:
            out.say(f"Cardiac | (b) level zero-shot | {model} | NOT AVAILABLE ({why})")
        else:
            mri_literacy.run_zero_shot(out, "(b) level zero-shot", model, "phase=ED", y, case[m], X[m], T,
                                 S.CLASSES["level"], reading=False, exact_binomial=True)
        if len(set(y)) >= 2:
            report_probe(out, "(b) level probe", model, "phase=ED;eval=leave_one_case_out", y,
                         loco_predict(out, X[m], y, case[m]), case[m], S.CLASSES["level"])
    # ------------------------------------------------------------- (c) disease group
    ed = df[(df["phase"] == "ED") & (df["level"] == "mid")].drop_duplicates("subject")
    es = df[(df["phase"] == "ES") & (df["level"] == "mid")].drop_duplicates("subject")
    ed = ed[ed["group"].isin(S.CLASSES["group"])]
    if len(ed) == 0:
        out.say(f"MISSING: no end-diastolic mid slice with a group label for {model}")
        return summary
    cases = ed["subject"].to_numpy()
    g4 = ed["group"].to_numpy()
    g2 = np.where(g4 == "N", "healthy", "disease")
    X_ed = X[ed.index.to_numpy()]
    out.say(f"Cardiac | (c) groups | {model} | cases with ED mid slice: {len(cases)}; per group "
            f"{ {g: int((g4 == g).sum()) for g in S.CLASSES['group']} }")
    # two-phase input
    mv_rows = df[df["phase"] == "ED+ES"].drop_duplicates("subject").set_index("subject")
    mv = {}
    for c in cases:
        if c in mv_rows.index:
            mv[c] = X[df.index[(df["subject"] == c) & (df["phase"] == "ED+ES")][0]]
        elif f"{c}|ED+ES" in extra:
            mv[c] = S.unit(extra[f"{c}|ED+ES"]) if model != S.CONTROL_C2 else extra[f"{c}|ED+ES"]
    es_pos = dict(zip(es["subject"], es.index))
    if len(mv) > 0:
        how = 'multi-view keys "<case>|ED+ES"'
        have = np.array([c in mv for c in cases])
        X_two = np.stack([mv[c] for c in cases[have]])
    elif model in MV_NATIVE:
        how, have, X_two = None, None, None
        out.say(f'MISSING: multi-view keys "<case>|ED+ES" for {model} (rule: multi-view input for M1 / M2) - (c)(ii) not run')
    else:
        how = "concatenation of the ED and ES mid-slice embeddings"
        have = np.array([c in es_pos for c in cases])
        X_two = np.concatenate([X_ed[have], X[[es_pos[c] for c in cases[have]]]], axis=1) if have.any() else None
    if have is not None and not have.all():
        out.say(f"Cardiac | (c) | {model} | cases without two-phase input, left out of (ii) and of the paired test: {list(cases[~have])}")
    for name, y, classes in (("group4", g4, S.CLASSES["group"]), ("healthy_vs_disease", g2, ["healthy", "disease"])):
        ok1 = report_probe(out, f"(c) {name} probe (i) ED mid slice", model, "eval=leave_one_case_out", y,
                           loco_predict(out, X_ed, y, cases), cases, classes, exploratory=True)
        if X_two is not None and have.sum() > 2:
            ok2 = report_probe(out, f"(c) {name} probe (ii) two phases", model, f"eval=leave_one_case_out;input={'multi_view' if 'multi-view' in how else 'concatenation'}",
                               y[have], loco_predict(out, X_two, y[have], cases[have]), cases[have], classes, exploratory=True)
            summary[name] = paired_sign(out, f"(c) {name} two phases vs one phase", model, "eval=leave_one_case_out", ok2, ok1[have], how)
    # (iii) zero-shot on the ED mid slice
    # RULE AMBIGUITY: (iii) names four phrases and no image; the end-diastolic mid slice is
    # used (as in (i)). "Healthy against any disease" zero-shot = the four-class prediction
    # collapsed ("normal heart" against the three others); no extra phrases are invented.
    T, why = S.text_matrix(text, "group")
    if T is None:
        out.say(f"Cardiac | (c) group zero-shot | {model} | NOT AVAILABLE ({why})")
    else:
        r = mri_literacy.run_zero_shot(out, "(c) group4 zero-shot (iii) ED mid slice", model, "exploratory", g4, cases, X_ed, T,
                                 S.CLASSES["group"], reading=False, exact_binomial=True)
        pred = r["pred"]  # [nt, n]
        is_h = (pred == S.CLASSES["group"].index("N"))
        acc_t = (is_h == (g4 == "N")[None, :]).mean(1)
        base, _ = S.majority_baseline(g2)
        out.rec("(c) healthy_vs_disease zero-shot (iii) ED mid slice", model, "exploratory", "majority_baseline_accuracy", base, n=len(g2))
        for t, v in enumerate(acc_t):
            k = int(round(v * len(g2)))
            out.rec("(c) healthy_vs_disease zero-shot (iii) ED mid slice", model, f"exploratory;template={t}", "accuracy",
                    float(v), *S.exact_binomial_ci(k, len(g2)), len(g2), note="exact binomial; four-class prediction collapsed")
        out.rec("(c) healthy_vs_disease zero-shot (iii) ED mid slice", model, "exploratory;template=mean", "accuracy", float(acc_t.mean()), n=len(g2))
    return summary


def main():
    a = S.make_parser("cardiac", __doc__.split("\n")[0]).parse_args()
    out = S.Out("cardiac", a.out, a.emb_dir, __file__)
    out.say(f"READING FIXED IN ADVANCE: every group result is {EXPL}; one scanner model, no acquisition analysis.")
    idx = S.load_index(a.emb_dir, "sunnybrook")
    if idx is None:
        out.say("MISSING: sunnybrook__index.csv - cardiac not run")
        out.close()
        return
    out.say(f"index: {len(idx)} rows, {idx['subject'].nunique()} cases; groups (cases) "
            f"{idx.drop_duplicates('subject')['group'].value_counts().to_dict()}; phases {idx['phase'].value_counts().to_dict()}; "
            f"levels {idx['level'].value_counts().to_dict()}")
    summary = []
    for model in S.models_with_missing(a.emb_dir, "sunnybrook", out):
        df, X, extra = S.load_emb(a.emb_dir, "sunnybrook", model, idx)
        if df is None:
            out.say(f"{X}: sunnybrook__{model}.npz - not analysed")
            continue
        # multi-view vectors: sunnybrook__<model>__multiview.npz (extraction script), or keys
        # "<case>|ED+ES" inside sunnybrook__<model>.npz (with or without an index row)
        mvf = S.load_multiview(a.emb_dir, "sunnybrook", model)
        extra = {**extra, **mvf}
        out.say(f"--- {model} ({S.MODEL_LABEL.get(model, model)}): {len(df)} indexed embeddings; multi-view vectors: "
                f"{len(mvf)} in sunnybrook__{model}__multiview.npz, {sum(k.endswith('|ED+ES') for k in extra) - len(mvf)} others outside the index")
        text = S.load_text(a.emb_dir, model)
        if text is None:
            out.say(f"MISSING: text__{model}.npz - zero-shot not available for {model}")
        s = run_model(out, model, df, X, extra, text)
        for name, (npl, nmi, p) in s.items():
            summary.append((model, name, npl, nmi, p))
    out.say("=== SUMMARY: two-phase input against one phase (paired over cases, sign test) - EXPLORATORY ===")
    for model, name, npl, nmi, p in summary:
        out.say(f"CARDIAC SIGN TEST | {name} | {model} | two-phase right / one-phase wrong: {npl} | one-phase right / two-phase wrong: {nmi} | p = {p:.4f} | EXPLORATORY")
    out.close()


if __name__ == "__main__":
    main()
