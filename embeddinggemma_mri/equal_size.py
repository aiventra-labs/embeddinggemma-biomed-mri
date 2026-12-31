"""EQUAL-SIZE (SIZE-MATCHED) IMAGE PROBES (follow-up rule of 2026-12-20, equal-size section).

Sex (balanced accuracy) and age (MAE; ridge with the penalty chosen by inner cross-validation,
addendum 2) on IXI T1 axial, 5 folds by subject, the same folds, exclusions (addendum 3) and
probes as in linear_probes.py. Representations: egb and eg2 at 768 and at 256 (first dimensions, re-normalised,
as in truncation.py); medsiglip and siglip2 at their native size and reduced to 768 and to 256 dimensions by
PCA fitted on the TRAINING fold only (inside the inner folds as well), features standardised
after the PCA as before; raw pixels and the untrained copies at their native size as controls.
Reading per task: ADVANTAGE HOLDS AT EQUAL SIZE if the paired interval of (medsiglip-768 minus
egb-768) excludes 0 in MedSigLIP's favour (higher balanced accuracy, lower MAE); NOT SHOWN
otherwise. The same for siglip2 as a secondary line. Stated limit: input resolution is not
matched (each model at its native size).
"""
from __future__ import annotations

import os

from embeddinggemma_mri import stats as S  # noqa: E402  first: sets the thread limits before numpy is loaded

import os

import numpy as np
import pandas as pd

from embeddinggemma_mri import linear_probes
from embeddinggemma_mri.image_search import followup_header

SEQ, PLANE, ROLE = "T1", "axial", "primary"
SEX_CLASSES = linear_probes.SEX_CLASSES
TRUNC_MODELS = ("egb", "eg2")            # trained truncation (as in truncation.py)
PCA_MODELS = ("medsiglip", "siglip2")    # PCA on the training fold
# RULE AMBIGUITY: "Also all models at 256" is read as the four models (PCA for the comparators,
# truncation for egb and eg2, as the bracket of the rule says); the controls (raw pixels,
# untrained copies) are run at their native size only.
CONTROL_MODELS = ("untrained_all", "untrained_vision", "rawpix")
DIMS = (768, 256)
PRIMARY = ("medsiglip", "egb", 768)
SECONDARY = ("siglip2", "egb", 768)

# Every PCA fit is reported here as (tag, rows used for the fit, rows it is applied to as
# held-out data); the synthetic check sets a callback. The script itself stops if a fit ever
# shares a row or a subject with the held-out rows it is applied to.
PCA_HOOK = None
N_PCA_FITS = 0


class PCA:
    """PCA fitted on the rows `fit_rows` of X only (centred with the mean of those rows).

    RULE AMBIGUITY: the rule asks for 768 dimensions "by PCA fitted on the training fold only",
    but a training fold has fewer images than 768 (and an inner training fold fewer still), so
    the centred training data have at most (images - 1) directions with any variance. The
    components kept are min(k, numerical rank of the centred training data); directions with no
    variance in the training data are not invented (standardising them would turn rounding
    noise into unit-variance features). The number kept is logged for every setting."""

    def __init__(self, X, fit_rows, k):
        A = np.asarray(X[fit_rows], dtype=np.float64)
        self.mu = A.mean(0)
        _, sv, Vt = np.linalg.svd(A - self.mu, full_matrices=False)
        tol = sv[0] * max(A.shape) * np.finfo(np.float64).eps if len(sv) else 0.0
        self.rank = int((sv > tol).sum())
        self.k = int(min(k, self.rank))
        self.Vt = Vt[:self.k]

    def __call__(self, Xrows):
        return (np.asarray(Xrows, dtype=np.float64) - self.mu) @ self.Vt.T


class Reducer:
    """Makes the features of (training rows, held-out rows): identity (k None) or PCA to k."""

    def __init__(self, X, subj, k, tag=""):
        self.X, self.subj, self.k, self.tag = X, np.asarray(subj), k, tag
        self.kept = []

    def __call__(self, fit_rows, heldout_rows, where):
        global N_PCA_FITS
        if self.k is None:
            return self.X[fit_rows], self.X[heldout_rows]
        if np.intersect1d(fit_rows, heldout_rows).size or np.intersect1d(self.subj[fit_rows], self.subj[heldout_rows]).size:
            raise RuntimeError(f"LEAK: PCA fit and held-out rows overlap ({self.tag}, {where})")
        p = PCA(self.X, fit_rows, self.k)
        N_PCA_FITS += 1
        if where.startswith("outer"):
            self.kept.append(p.k)
        if PCA_HOOK is not None:
            PCA_HOOK(self.tag, where, np.array(fit_rows), np.array(heldout_rows))
        return p(self.X[fit_rows]), p(self.X[heldout_rows])


def cv_cls(red, rows, y, fold, out):
    """As S.cv_predict(kind="cls"), with the reduction fitted on the training rows of each fold.
    rows: row numbers into red.X; y, fold aligned with rows."""
    y = np.asarray(y)
    pred = np.empty(len(y), dtype=y.dtype)
    for f in np.unique(fold):
        te = fold == f
        Ztr, Zte = red(rows[~te], rows[te], f"outer{f}")
        pred[te] = S.fit_predict_lr(Ztr, y[~te], Zte, out)
    return pred


def cv_reg(red, rows, y, fold):
    """As S.cv_predict(kind="reg") / S.fit_predict_ridge (addendum B1: alpha from the fixed grid
    by 5-fold inner subject-level cross-validation, smallest pooled squared error, then refit
    on the whole training fold), with the reduction REFITTED inside every inner training fold
    and again on the whole outer training fold. Returns (pred, baseline, alphas)."""
    y = np.asarray(y, dtype=float)
    pred = np.empty(len(y))
    base = np.full(len(y), np.nan)
    alphas = []
    for f in np.unique(fold):
        te = fold == f
        tr_rows, ytr = rows[~te], y[~te]
        inner = np.array([S.inner_fold_of(s) for s in red.subj[tr_rows]])
        sse = np.zeros(len(S.RIDGE_ALPHAS))
        for g in np.unique(inner):
            ite = inner == g
            if ite.all() or (~ite).sum() < 3:
                continue
            Zi_tr, Zi_te = red(tr_rows[~ite], tr_rows[ite], f"inner{f}.{g}")
            sse += ((S._ridge_path(Zi_tr, ytr[~ite], Zi_te, S.RIDGE_ALPHAS) - ytr[ite][None, :]) ** 2).sum(1)
        alpha = S.RIDGE_ALPHAS[int(np.argmin(sse))]
        Ztr, Zte = red(tr_rows, rows[te], f"outer{f}")
        pred[te] = S._ridge_path(Ztr, ytr, Zte, [alpha])[0]
        base[te] = ytr.mean()
        alphas.append(alpha)
    return pred, base, alphas


def paired_boot_mae_diff(err_a, subj_a, err_b, subj_b):
    """Bootstrap of MAE(a) - MAE(b) over the subjects common to both (paired; the same resample
    matrix as every other interval). err_*: absolute errors per image."""
    def per_subject(err, subj):
        u, c = S.subject_codes(subj)
        return u, np.bincount(c, weights=err, minlength=len(u)), np.bincount(c, minlength=len(u)).astype(float)
    ua, sa, na = per_subject(err_a, subj_a)
    ub, sb, nb = per_subject(err_b, subj_b)
    common = np.intersect1d(ua, ub)
    ia, ib = np.searchsorted(ua, common), np.searchsorted(ub, common)
    sa, na, sb, nb = sa[ia], na[ia], sb[ib], nb[ib]
    W = S.boot_weights(len(common)).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = (W @ sa) / (W @ na) - (W @ sb) / (W @ nb)
    return (float(sa.sum() / na.sum() - sb.sum() / nb.sum()),) + S.ci95(d) + (len(common),)


def representations(model, d_native):
    """List of (label, dim, kind) for a model; kind: native / truncation / pca."""
    if model in TRUNC_MODELS:
        return [(f"{model}-{k}", k, "native" if k == d_native else "truncation") for k in DIMS if k <= d_native]
    if model in PCA_MODELS:
        return [(f"{model}-{d_native}", d_native, "native")] + [(f"{model}-{k}", k, "pca") for k in DIMS if k < d_native]
    return [(f"{model}-{d_native}", d_native, "native")]


def run_rep(out, model, label, dim, kind, X, d, fold):
    """Sex and age probes of one representation. Returns the artefacts for the paired lines."""
    subj = d["subject"].to_numpy()
    setting = S.fmt_setting(sequence=SEQ, slice=PLANE, role=ROLE, eval="cv5", rep=label, reduction=kind)
    art = {"label": label}
    k = dim if kind == "pca" else None
    # --- sex
    ks = d["sex"].notna().to_numpy()
    sex = d["sex"].to_numpy()
    if ks.sum() > 10 and len(set(sex[ks])) == 2:
        rows = np.where(ks)[0]
        red = Reducer(X, subj, k, f"{label}|sex")
        pred = cv_cls(red, rows, sex[ks], fold[ks], out)
        res = S.eval_classification(sex[ks], pred, subj[ks], SEX_CLASSES)
        base, bc = S.majority_baseline(sex[ks])
        out.rec("sex", model, setting, "majority_baseline_accuracy", base, n=res["_n"],
                note=f"majority class {bc}; balanced-accuracy baseline 0.5000")
        linear_probes._rec_cls(out, "sex", model, setting, res)
        if red.kept:
            out.rec("sex", model, setting, "pca_components_kept_median", float(np.median(red.kept)), float(min(red.kept)),
                    float(max(red.kept)), len(red.kept), note="bracket = smallest and largest over the outer folds, not an interval")
        art["sex"] = res
    else:
        out.say(f"{out.experiment} | sex | {model} | {setting} | NOT RUN (sex unknown)")
    # --- age
    ka = d["age"].notna().to_numpy()
    age = d["age"].to_numpy(dtype=float)
    if ka.sum() > 10:
        rows = np.where(ka)[0]
        red = Reducer(X, subj, k, f"{label}|age")
        pred, base, alphas = cv_reg(red, rows, age[ka], fold[ka])
        res = S.eval_regression(age[ka], pred, subj[ka], base)
        linear_probes._rec_reg(out, "age", model, setting, res)
        linear_probes._alphas(out, model, setting, alphas)
        if red.kept:
            out.rec("age", model, setting, "pca_components_kept_median", float(np.median(red.kept)), float(min(red.kept)),
                    float(max(red.kept)), len(red.kept), note="bracket = smallest and largest over the outer folds, not an interval")
        art["age"] = res
        art["age_err"] = (np.abs(age[ka] - pred), subj[ka])
    else:
        out.say(f"{out.experiment} | age | {model} | {setting} | NOT RUN (age unknown)")
    return art


def paired_line(out, arts, a, b, task, with_reading):
    """(a minus b) for one task; a is the comparator, b the model under test. Returns the label."""
    setting = S.fmt_setting(sequence=SEQ, slice=PLANE, role=ROLE, eval="cv5", minus=b)
    model = a
    if a not in arts or b not in arts or task not in arts[a] or task not in arts[b]:
        missing = [x for x in (a, b) if x not in arts or task not in arts.get(x, {})]
        label = f"NOT EVALUABLE ({', '.join(missing)} MISSING)"
        if with_reading:
            out.reading(task, model, setting, label)
        else:
            out.say(f"{out.experiment} | {task} | {a} minus {b} | {label}")
        return label, None
    if task == "sex":
        ra, rb = arts[a]["sex"], arts[b]["sex"]
        dv, lo, hi, n = S.paired_boot_diff(ra["_C"], ra["_subjects"], rb["_C"], rb["_subjects"])
        metric, favour = "balanced_accuracy_difference", lo > 0
    else:
        (ea, sa), (eb, sb) = arts[a]["age_err"], arts[b]["age_err"]
        dv, lo, hi, n = paired_boot_mae_diff(ea, sa, eb, sb)
        metric, favour = "mae_difference", hi < 0
    out.rec(task, model, setting, metric, dv, lo, hi, n,
            note=f"{a} minus {b}, paired over subjects; in the comparator's favour = {'above' if task == 'sex' else 'below'} 0"
                 + ("" if with_reading else "; reported without a pre-set reading"))
    if not with_reading:
        return None, (dv, lo, hi)
    # the rule's reading is one-sided: only an interval that excludes 0 in the comparator's
    # favour gives ADVANTAGE HOLDS; everything else (including an interval wholly on the other
    # side) is NOT SHOWN.
    label = "ADVANTAGE HOLDS AT EQUAL SIZE" if favour else "NOT SHOWN"
    out.reading(task, model, setting, label, note=f"{a} minus {b}: {dv:.4f} [{lo:.4f}, {hi:.4f}]")
    return label, (dv, lo, hi)


def compare_with_earlier(out, paths):
    """Consistency only (no reading): the native / truncated lines of this run against the
    same lines of linear probes (native) and truncation (256) if their results.csv are given."""
    mine = {}
    for exp, task, model, setting, metric, value, lo, hi, n in out.rows:
        kv = dict(t.split("=", 1) for t in str(setting).split(";") if "=" in t)
        if metric in ("balanced_accuracy", "mae") and kv.get("reduction") in ("native", "truncation"):
            mine[(task, model, kv["reduction"], kv["rep"].rsplit("-", 1)[1], metric)] = float(value)
    for path in paths:
        if not os.path.exists(path):
            out.say(f"CONSISTENCY: {path} not found - no comparison")
            continue
        e = pd.read_csv(path, dtype=str, keep_default_na=False)
        base = f"sequence={SEQ};slice={PLANE};role={ROLE};eval=cv5"
        n_same = n_diff = 0
        for (task, model, kind, dim, metric), v in mine.items():
            want = base if kind == "native" else f"dim={dim};{base}"
            r = e[(e.task == task) & (e.model == model) & (e.setting == want) & (e.metric == metric)]
            if len(r) != 1:
                continue
            same = abs(float(r.iloc[0].value) - v) <= 1e-9
            n_same += same
            n_diff += not same
            out.say(f"CONSISTENCY with {r.iloc[0].experiment} | {task} | {model} | {kind} {dim} | {metric}: here {v:.6f}, "
                    f"there {float(r.iloc[0].value):.6f} -> {'SAME' if same else 'DIFFERENT'}")
        out.say(f"CONSISTENCY with {path}: {n_same} lines the same, {n_diff} different")


def main():
    p = S.make_parser("equal_size", __doc__.split("\n")[0])
    p.add_argument("--compare-csv", nargs="*", default=[],
                   help="results.csv of linear probes / truncation: the lines both runs share are compared (consistency only)")
    a = p.parse_args()
    out = S.Out("equal_size", a.out, a.emb_dir, __file__)
    followup_header(out)
    out.say(f"EQUAL SIZE SETTINGS: T1 axial, folds and probes as in linear_probes.py; truncation (first dimensions, re-normalised) for {list(TRUNC_MODELS)}; "
            f"PCA for {list(PCA_MODELS)} fitted on the training rows of each outer fold and refitted inside each inner fold "
            f"(age), components = min(target, rank of the centred training data), then standardised by the probe as before; "
            f"controls {list(CONTROL_MODELS)} at native size; sizes {list(DIMS)}. "
            f"Reading: ADVANTAGE HOLDS AT EQUAL SIZE if the paired interval of ({PRIMARY[0]}-{PRIMARY[2]} minus "
            f"{PRIMARY[1]}-{PRIMARY[2]}) excludes 0 in the comparator's favour (balanced accuracy above 0, MAE below 0); "
            f"NOT SHOWN otherwise; {SECONDARY[0]} as a secondary line.")
    out.say("STATED LIMIT: input resolution is not matched (each model at its native size).")
    df_all = S.load_index(a.emb_dir, "ixi")
    if df_all is None:
        out.say("MISSING: ixi__index.csv - equal size not run")
        out.close()
        return
    df_all = S.drop_padded_axial(df_all, S.padded_t1_axial_subjects(a.prepare_log, out), out, "ixi")
    arts = {}
    for model in S.models_with_missing(a.emb_dir, "ixi", out):
        if model not in TRUNC_MODELS + PCA_MODELS + CONTROL_MODELS:
            out.say(f"NOTE: {model} is not a representation of equal size - not analysed")
            continue
        df, X, _ = S.load_emb(a.emb_dir, "ixi", model, df_all)
        if df is None:
            out.say(f"{X}: ixi__{model}.npz - not analysed")
            continue
        m = ((df["sequence"] == SEQ) & (df["plane"] == PLANE)).to_numpy()
        d, X = df[m].reset_index(drop=True), X[m]
        if len(d) == 0:
            out.say(f"MISSING: no {SEQ} {PLANE} images for {model}")
            continue
        if d["subject"].duplicated().any():
            out.say(f"INTERFACE PROBLEM: several {SEQ} {PLANE} images per subject for {model} - not analysed")
            continue
        X = S.unit(X) if model != S.CONTROL_C2 else X  # as in linear_probes.py
        fold = S.folds_of(d["subject"].to_numpy())
        d_native = X.shape[1]
        out.say(f"--- {model}: {len(d)} images = subjects, {d_native} dimensions; subjects per fold "
                f"{np.bincount(fold, minlength=S.N_FOLDS).tolist()}; sex known {int(d['sex'].notna().sum())}, age known {int(d['age'].notna().sum())}")
        for k in DIMS:
            if model in TRUNC_MODELS + PCA_MODELS and k > d_native:
                out.say(f"MISSING: {model} has {d_native} dimensions, {k} not possible")
            elif model in PCA_MODELS and k == d_native:
                out.say(f"NOTE: {model} is already {k}-dimensional: no PCA at {k}, the native line serves")
        for label, dim, kind in representations(model, d_native):
            Xr = S.truncate(X, dim) if kind == "truncation" else X
            out.say(f"--- {label} ({kind})")
            arts[label] = run_rep(out, model, label, dim, kind, Xr, d, fold)
        del X
    out.say(f"PCA fits in this run: {N_PCA_FITS} (each on training rows only; the script stops on any overlap)")
    out.say("=== PAIRED COMPARISONS (comparator minus model under test, subject bootstrap) ===")
    summary = []
    for comp, test, k in (PRIMARY, SECONDARY):
        for task in ("sex", "age"):
            label, v = paired_line(out, arts, f"{comp}-{k}", f"{test}-{k}", task, True)
            summary.append(("primary" if (comp, test, k) == PRIMARY else "secondary", task, f"{comp}-{k} minus {test}-{k}", label, v))
    # RULE AMBIGUITY: the rule sets a reading only for the 768 comparison; the same paired
    # differences at 256 and for the native comparator size are listed WITHOUT a reading.
    for comp in PCA_MODELS:
        nat = next((l for l in arts if l.startswith(comp + "-") and l not in (f"{comp}-768", f"{comp}-256")), None)
        for a_, b_ in ((f"{comp}-256", "egb-256"), (nat, "egb-768")):
            if a_ is None:
                continue
            for task in ("sex", "age"):
                paired_line(out, arts, a_, b_, task, False)
    if a.compare_csv:
        compare_with_earlier(out, a.compare_csv)
    out.say("=== SUMMARY OF PRE-SET READINGS ===")
    for role, task, what, label, v in summary:
        vs = "" if v is None else f" | {'balanced accuracy' if task == 'sex' else 'MAE'} difference {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]"
        out.say(f"EQUAL SIZE READING | {role} | {task} | {what} | {label}{vs}")
    out.close()


if __name__ == "__main__":
    main()
