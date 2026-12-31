"""LINEAR PROBES: ACQUISITION VERSUS BIOLOGY on IXI (rule of 2026-12-19, with F1, F3, F4, K2, K6).

Linear probes on frozen image embeddings, T1 axial central slice (primary), repeated for T2
(check) and on the coronal / sagittal slices (supplement, F4). Targets: site (3 classes; in
IXI site = vendor x field strength, they cannot be separated), sex, age (ridge; MAE, R2).
Confound control: sex and age probes also within each site and cross-site (train two sites,
test the third); site probe also on the subset matched for sex and age decade (F3, three
sites and Guys against HH). Text side: one-way eta squared of the zero-shot sequence score
margin by site within one sequence. Reading per model: ENCODES SITE / ONLY AS MUCH AS RAW
PIXELS. Consequence test (shortcut): sex probe trained on a site-confounded 90:10 sample,
tested on the reversed ratio, against a balanced training sample: SHORTCUT TAKEN if the
drop's interval excludes 0.
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np
import pandas as pd

ETA_LARGE = 0.14
SEX_CLASSES = ["F", "M"]


def subject_table(d):
    return d.groupby("subject", sort=True).agg(site=("site", "first"), sex=("sex", "first"),
                                               age=("age", "first")).reset_index()


def _rec_cls(out, task, model, setting, res, per_class=False, classes=None, extra_note=""):
    for m in ("balanced_accuracy", "accuracy"):
        v, lo, hi = res[m]
        out.rec(task, model, setting, m, v, lo, hi, res["_n"], note=extra_note)
    if per_class:
        for c in classes:
            v, lo, hi = res[f"recall[{c}]"]
            out.rec(task, model, setting, f"recall[{c}]", v, lo, hi, res["_n"])


def _rec_reg(out, task, model, setting, res):
    for m in ("mae", "r2", "mae_baseline_train_mean"):
        if m in res:
            v, lo, hi = res[m]
            out.rec(task, model, setting, m, v, lo, hi, res["_n"])


def _alphas(out, model, setting, alphas):
    """B1: the ridge penalties chosen inside the training folds (one per outer fold)."""
    out.say(f"{out.experiment} | age | {model} | {setting} | ridge alpha chosen by inner cross-validation: {[float(a) for a in alphas]}")
    out.rec("age", model, setting, "ridge_alpha_chosen_median", float(np.median(alphas)), float(min(alphas)), float(max(alphas)), len(alphas),
            note="bracket = smallest and largest alpha over the outer folds, not an interval")


def probe_cls(out, task, model, setting, X, y, subj, fold, classes, per_class=False):
    pred, _ = S.cv_predict(X, y, fold, "cls", out)
    res = S.eval_classification(y, pred, subj, classes)
    base, bc = S.majority_baseline(y)
    out.rec(task, model, setting, "majority_baseline_accuracy", base, n=res["_n"],
            note=f"majority class {bc}; balanced-accuracy baseline {1 / len(classes):.4f}")
    _rec_cls(out, task, model, setting, res, per_class, classes)
    return res


def probe_split_cls(out, task, model, setting, X, y, subj, tr, te, classes):
    if te.sum() == 0 or len(np.unique(y[tr])) < 2:
        out.say(f"{out.experiment} | {task} | {model} | {setting} | NOT RUN (empty or one-class split)")
        return None
    pred = S.fit_predict_lr(X[tr], y[tr], X[te], out)
    res = S.eval_classification(y[te], pred, subj[te], classes)
    _rec_cls(out, task, model, setting, res, extra_note=f"train {int(tr.sum())} images")
    return res


def shortcut_samples(tbl, fold_by_subj, site_a, site_b):
    """Per fold: confounded training sample (site A 90 % men, site B 90 % women), balanced
    training sample of the same size per site, reversed test sample (site A 90 % women).

    RULE AMBIGUITY (consequence test): the rule fixes the 90:10 ratio, subsampling and a
    fixed seed, not the sites, the direction, the sizes or how training and test subjects are
    kept apart. Implemented: site A / B = Guys / HH (the two large sites, as in F3); training
    samples drawn from four of the five subject folds, the reversed test sample from the
    fifth, all five rotations pooled; seed 20261219 (+ fold); both probes are tested on the
    same reversed sample, the drop = balanced-trained minus confounded-trained."""
    t = tbl[tbl["site"].isin([site_a, site_b]) & tbl["sex"].notna()].copy()
    t["fold"] = t["subject"].map(fold_by_subj)
    plans = []
    for f in range(S.N_FOLDS):
        rng = np.random.default_rng([S.SHORTCUT_SEED, f])
        tr_pool, te_pool = t[t["fold"] != f], t[t["fold"] == f]
        conf, c1 = S.confounded_sample(tr_pool, site_a, site_b, "M", rng)
        bal, c2 = S.balanced_sample(tr_pool, site_a, site_b, len(conf) // 2, rng)
        rev, c3 = S.confounded_sample(te_pool, site_a, site_b, "F", rng)
        plans.append({"fold": f, "conf": conf, "bal": bal, "rev": rev, "n": (c1, c2, c3)})
    return plans


def shortcut_test(out, model, setting, X, d, plans):
    subj = d["subject"].to_numpy()
    sex = d["sex"].to_numpy()
    yt, p_conf, p_bal, ss = [], [], [], []
    for pl in plans:
        if not pl["conf"] or not pl["bal"] or not pl["rev"]:
            continue
        te = np.isin(subj, pl["rev"])
        trc = np.isin(subj, pl["conf"])
        trb = np.isin(subj, pl["bal"])
        if te.sum() == 0 or len(set(sex[trc])) < 2 or len(set(sex[trb])) < 2:
            continue
        p_conf.append(S.fit_predict_lr(X[trc], sex[trc], X[te], out))
        p_bal.append(S.fit_predict_lr(X[trb], sex[trb], X[te], out))
        yt.append(sex[te])
        ss.append(subj[te])
    if not yt:
        out.say(f"{out.experiment} | shortcut | {model} | {setting} | NOT RUN (samples could not be built)")
        return None
    yt, p_conf, p_bal, ss = map(np.concatenate, (yt, p_conf, p_bal, ss))
    rc = S.eval_classification(yt, p_conf, ss, SEX_CLASSES)
    rb = S.eval_classification(yt, p_bal, ss, SEX_CLASSES)
    v, lo, hi = rb["balanced_accuracy"]
    out.rec("shortcut", model, f"{setting};train=balanced;test=reversed", "balanced_accuracy", v, lo, hi, rb["_n"])
    v, lo, hi = rc["balanced_accuracy"]
    out.rec("shortcut", model, f"{setting};train=confounded_90_10;test=reversed", "balanced_accuracy", v, lo, hi, rc["_n"])
    dv, dlo, dhi, n = S.paired_boot_diff(rb["_C"], rb["_subjects"], rc["_C"], rc["_subjects"])
    out.rec("shortcut", model, setting, "drop_balanced_minus_confounded", dv, dlo, dhi, n)
    # RULE AMBIGUITY: "SHORTCUT TAKEN if the drop's interval excludes 0". A drop is a loss, so
    # the label is given when the whole interval is above 0; an interval wholly below 0 (the
    # confounded probe better) is reported in words and not labelled SHORTCUT TAKEN.
    if dlo > 0:
        label = "SHORTCUT TAKEN"
    elif dhi < 0:
        label = "NO SHORTCUT (interval excludes 0 on the negative side: confounded training was better)"
    else:
        label = "NO SHORTCUT SHOWN (interval includes 0)"
    out.reading("shortcut", model, setting, label, note=f"drop {dv:.4f} [{dlo:.4f}, {dhi:.4f}]")
    return {"drop": (dv, dlo, dhi), "label": label}


def text_side(out, model, setting, X, d, T, seq):
    """Eta squared of the zero-shot sequence score margin by site, within sequence `seq`.

    RULE AMBIGUITY: "the zero-shot sequence score margin from MRI literacy" is read as the cosine score
    of the image's true sequence minus the highest score of the other two sequences; the
    reading uses the margin of the scores averaged over the five templates (as the MRI-literacy test's primary
    number is the mean over templates); the same quantity per template is listed with it."""
    from embeddinggemma_mri import mri_literacy
    scores = mri_literacy.zero_shot_predictions(X, T)  # [nt, n, K]
    k = S.CLASSES["sequence"].index(seq)
    site = d["site"].to_numpy()
    subj = d["subject"].to_numpy()

    def margin(sc):
        other = np.delete(sc, k, axis=1).max(1)
        return sc[:, k] - other

    for t in range(scores.shape[0]):
        v, lo, hi, n = S.boot_eta_squared(margin(scores[t]), site, subj)
        out.rec("text-side eta2", model, f"{setting};template={t}", "eta_squared_margin_by_site", v, lo, hi, n)
    v, lo, hi, n = S.boot_eta_squared(margin(scores.mean(0)), site, subj)
    out.rec("text-side eta2", model, f"{setting};template=mean", "eta_squared_margin_by_site", v, lo, hi, n)
    label = ("zero-shot scores shift with the scanner site" if v > ETA_LARGE
             else "eta squared not above 0.14")
    out.reading("text-side eta2", model, f"{setting};template=mean", label, note=f"eta squared {v:.4f} [{lo:.4f}, {hi:.4f}]")
    return {"eta2": (v, lo, hi), "label": label}


def config_context(out, d_all, seq, plane, setting):
    """Subject-level objects of one (sequence, slice) configuration that do not depend on the
    model: sites, matched subsets (F3, counts logged), shortcut samples (sizes logged)."""
    d = d_all[(d_all["sequence"] == seq) & (d_all["plane"] == plane)]
    tbl = subject_table(d)
    sites = sorted(tbl["site"].unique())
    counts = tbl["site"].value_counts().to_dict()
    known = tbl[tbl["sex"].notna() & tbl["age"].notna()]
    out.say(f"--- CONFIGURATION {setting}: {len(d)} images, {len(tbl)} subjects; per site {counts}; "
            f"sex and age known for {len(known)} subjects "
            f"(sex known {int(tbl['sex'].notna().sum())}, age known {int(tbl['age'].notna().sum())})")
    ctx = {"sites": sites, "tbl": tbl, "fold": {s: S.fold_of(s) for s in tbl["subject"]}}
    out.say(f"folds (subjects per fold): {np.bincount(list(ctx['fold'].values()), minlength=S.N_FOLDS).tolist()}")
    out.say(f"site x sex (known): {pd.crosstab(known['site'], known['sex']).to_dict()}")
    out.say(f"age mean by site (known): {known.groupby('site')['age'].mean().round(2).to_dict()}")
    a, b, how = S.pick_two_sites(counts)
    ctx["two"] = (a, b)
    ctx["matched"] = {}
    for name, ss in (("matched3", sites), ("matched2", [a, b] if a is not None else [])):
        if len(ss) < 2:
            out.say(f"F3 {name}: NOT BUILT ({how})")
            continue
        chosen, tab, set_fold, set_id = S.matched_subset(known, ss)
        ctx["matched"][name] = (chosen, ss, set_fold, set_id)
        n_sets = len(set(set_id.values()))
        out.say(f"F3 {name}: number of matched sets = {n_sets}"
                + ("; low power: only strong site signal can exceed the permutation range" if n_sets < S.LOW_POWER_SETS else ""))
        out.say(f"F3 {name}: folds keep matched sets together (addendum A2); matched sets per fold: "
                f"{(np.bincount(list(set_fold.values()), minlength=S.N_FOLDS) // len(ss)).tolist()}")
        out.say(f"F3 {name} ({' / '.join(map(str, ss))}{'; sites chosen ' + how if name == 'matched2' else ''}): "
                f"{len(chosen)} subjects = {len(chosen) // len(ss)} per site; strata sex x age decade, seed {S.MATCH_SEED}; exact counts:")
        for r in tab.to_dict("records"):
            out.say("   " + ", ".join(f"{k}={v}" for k, v in r.items()))
    if a is not None:
        ctx["plans"] = shortcut_samples(tbl, ctx["fold"], a, b)
        out.say(f"SHORTCUT samples (site A = {a} mostly men in training, site B = {b} mostly women; reversed in test; "
                f"seed {S.SHORTCUT_SEED}, ratio {S.SHORTCUT_RATIO}):")
        for pl in ctx["plans"]:
            out.say(f"   test fold {pl['fold']}: confounded train {pl['n'][0]} | balanced train {pl['n'][1]} | reversed test {pl['n'][2]}")
    else:
        ctx["plans"] = None
    return ctx


def run_probe_model(out, d_all, X_all, model, seq, plane, setting, ctx, T=None, per_class=False):
    """All linear-probe lines of one model for one configuration. Returns artefacts for the readings."""
    m = ((d_all["sequence"] == seq) & (d_all["plane"] == plane)).to_numpy()
    d, X = d_all[m].reset_index(drop=True), X_all[m]
    if len(d) == 0:
        out.say(f"MISSING: no {seq} {plane} images for {model}")
        return {}
    subj = d["subject"].to_numpy()
    fold = np.array([ctx["fold"].get(s, S.fold_of(s)) for s in subj])
    site = d["site"].to_numpy()
    sites = ctx["sites"]
    art = {}
    # --- site
    art["site"] = probe_cls(out, "site", model, f"{setting};eval=cv5", X, site, subj, fold, sites, per_class)
    for name, (chosen, ss, set_fold, set_id) in ctx["matched"].items():
        mm = np.isin(subj, chosen)
        if mm.sum() < 2 * len(ss):
            continue
        mfold = np.array([set_fold[x] for x in subj[mm]])  # A2: matched sets stay together
        art[name] = probe_cls(out, f"site {name}", model, f"{setting};eval=cv5;subset={name}", X[mm], site[mm],
                              subj[mm], mfold, sorted(ss), per_class)
        # addendum B2: empirical chance level from label permutations within matched sets
        cm, clo, chi = S.permutation_chance(X[mm], site[mm], mfold, [set_id[x] for x in subj[mm]], sorted(ss), out)
        out.rec(f"site {name}", model, f"{setting};eval=cv5;subset={name}", "permutation_chance_balanced_accuracy", cm, clo, chi,
                int(mm.sum()), note=f"mean and 95 % range of {S.N_PERM} within-set label permutations, seed {S.PERM_SEED}; "
                                    f"observed {art[name]['balanced_accuracy'][0]:.4f} is {'ABOVE' if art[name]['balanced_accuracy'][0] > chi else 'NOT above'} the range")
        art[name]["_chance"] = (cm, clo, chi)
    # --- sex
    ks = d["sex"].notna().to_numpy()
    sex = d["sex"].to_numpy()
    if ks.sum() > 10 and len(set(sex[ks])) == 2:
        art["sex"] = probe_cls(out, "sex", model, f"{setting};eval=cv5", X[ks], sex[ks], subj[ks], fold[ks], SEX_CLASSES, per_class)
        for s in sites:
            w = ks & (site == s)
            if w.sum() > 10 and len(set(sex[w])) == 2:
                probe_cls(out, "sex", model, f"{setting};eval=cv5_within_site;site={s}", X[w], sex[w], subj[w], fold[w], SEX_CLASSES)
        for s in sites:
            probe_split_cls(out, "sex", model, f"{setting};eval=cross_site;test_site={s}", X, sex, subj,
                            ks & (site != s), ks & (site == s), SEX_CLASSES)
    else:
        out.say(f"{out.experiment} | sex | {model} | {setting} | NOT RUN (sex unknown)")
    # --- age
    ka = d["age"].notna().to_numpy()
    age = d["age"].to_numpy(dtype=float)
    if ka.sum() > 10:
        pred, base = S.cv_predict(X[ka], age[ka], fold[ka], "reg", subj=subj[ka])
        art["age"] = S.eval_regression(age[ka], pred, subj[ka], base)
        _rec_reg(out, "age", model, f"{setting};eval=cv5", art["age"])
        _alphas(out, model, f"{setting};eval=cv5", S.cv_predict.last_alphas)
        for s in sites:
            w = ka & (site == s)
            if w.sum() > 10:
                pred, base = S.cv_predict(X[w], age[w], fold[w], "reg", subj=subj[w])
                _rec_reg(out, "age", model, f"{setting};eval=cv5_within_site;site={s}", S.eval_regression(age[w], pred, subj[w], base))
                _alphas(out, model, f"{setting};eval=cv5_within_site;site={s}", S.cv_predict.last_alphas)
        for s in sites:
            tr, te = ka & (site != s), ka & (site == s)
            if tr.sum() > 10 and te.sum() > 1:
                pred, a_ = S.fit_predict_ridge(X[tr], age[tr], X[te], subj[tr])
                _alphas(out, model, f"{setting};eval=cross_site;test_site={s}", [a_])
                base = np.full(int(te.sum()), age[tr].mean())
                _rec_reg(out, "age", model, f"{setting};eval=cross_site;test_site={s}", S.eval_regression(age[te], pred, subj[te], base))
    else:
        out.say(f"{out.experiment} | age | {model} | {setting} | NOT RUN (age unknown)")
    # --- text side
    if T is not None and seq in S.CLASSES["sequence"]:
        art["eta"] = text_side(out, model, setting, X, d, T, seq)
    # --- consequence test
    if ctx.get("plans"):
        art["shortcut"] = shortcut_test(out, model, f"{setting};siteA={ctx['two'][0]};siteB={ctx['two'][1]}", X, d, ctx["plans"])
    return art


def site_readings(out, arts, setting):
    """ENCODES SITE if the site probe's balanced accuracy on the matched subset exceeds BOTH
    controls' (C1 = untrained_all, C2 = rawpix) by an interval that excludes 0; ONLY AS MUCH
    AS RAW PIXELS otherwise. The three-site matched subset (F3) carries the reading; the
    two-site version is reported next to it."""
    labels = {}
    for name in ("matched3", "matched2"):
        for model, art in arts.items():
            if name not in art:
                continue
            if model in (S.CONTROL_C1, S.CONTROL_C2):
                continue
            diffs, ok = [], True
            for ctrl in (S.CONTROL_C1, S.CONTROL_C2):
                if ctrl not in arts or name not in arts[ctrl]:
                    ok = False
                    out.say(f"{out.experiment} | site {name} | {model} | {setting} | control {ctrl} MISSING: reading not possible")
                    continue
                dv, lo, hi, n = S.paired_boot_diff(art[name]["_C"], art[name]["_subjects"],
                                                   arts[ctrl][name]["_C"], arts[ctrl][name]["_subjects"])
                out.rec(f"site {name}", model, f"{setting};subset={name};minus={ctrl}", "balanced_accuracy_difference", dv, lo, hi, n)
                diffs.append(lo)
            above_chance = "_chance" in art[name] and art[name]["balanced_accuracy"][0] > art[name]["_chance"][2]
            if not ok:
                label = "NOT EVALUABLE (control MISSING)"
            else:  # B2: also above the 95 % range of the permutation chance level
                label = "ENCODES SITE" if all(lo > 0 for lo in diffs) and above_chance else "ONLY AS MUCH AS RAW PIXELS"
            note = "reading of the rule (three-site matched subset)" if name == "matched3" else "two-site version, reported next to it"
            note += f"; above both controls: {ok and all(lo > 0 for lo in diffs)}; above the permutation chance range: {above_chance}"
            if model == "untrained_vision":
                note += "; C1v is a control variant, shown for completeness"
            out.reading(f"site {name}", model, f"{setting};subset={name}", label, note=note)
            labels[(model, name)] = label
    return labels


# addendum C1: the coronal / sagittal repeats (F4) are dropped; axial slices only
CONFIGS = [("T1", "axial", "primary"), ("T2", "axial", "check_T2")]


def main():
    a = S.make_parser("linear_probes", __doc__.split("\n")[0]).parse_args()
    out = S.Out("linear_probes", a.out, a.emb_dir, __file__)
    out.say("NOTE: in IXI site = vendor x field strength; they cannot be separated; 'site' only. No claim about harm from the site reading alone.")
    df_all = S.load_index(a.emb_dir, "ixi")
    if df_all is None:
        out.say("MISSING: ixi__index.csv - linear probes not run")
        out.close()
        return
    df_all = S.drop_padded_axial(df_all, S.padded_t1_axial_subjects(a.prepare_log, out), out, "ixi")
    models = S.models_with_missing(a.emb_dir, "ixi", out)
    summary = []
    for seq, plane, role in CONFIGS:
        setting = S.fmt_setting(sequence=seq, slice=plane, role=role)
        if ((df_all["sequence"] == seq) & (df_all["plane"] == plane)).sum() == 0:
            out.say(f"MISSING: no {seq} {plane} images in the index")
            continue
        ctx = config_context(out, df_all, seq, plane, setting)
        arts = {}
        for model in models:
            df, X, _ = S.load_emb(a.emb_dir, "ixi", model, df_all)
            if df is None:
                out.say(f"{X}: ixi__{model}.npz - not analysed")
                continue
            T, _why = S.text_matrix(S.load_text(a.emb_dir, model), "sequence")
            arts[model] = run_probe_model(out, df, S.unit(X) if model != S.CONTROL_C2 else X, model, seq, plane, setting, ctx, T)
            del X
        labels = site_readings(out, arts, setting)
        for model, art in arts.items():
            summary.append((setting, model, labels.get((model, "matched3"), "control" if model in (S.CONTROL_C1, S.CONTROL_C2) else "n/a"),
                            labels.get((model, "matched2"), "-"),
                            art.get("shortcut", {}).get("label", "n/a") if art.get("shortcut") else "n/a",
                            art.get("eta", {}).get("label", "no text side") if art.get("eta") else "no text side"))
    out.say("=== SUMMARY OF PRE-SET READINGS ===")
    for setting, model, l3, l2, sc, eta in summary:
        out.say(f"LINEAR PROBES READING | {setting} | {model} | site (matched, 3 sites): {l3} | site (Guys vs HH): {l2} | shortcut: {sc} | text side: {eta}")
    out.close()


if __name__ == "__main__":
    main()
