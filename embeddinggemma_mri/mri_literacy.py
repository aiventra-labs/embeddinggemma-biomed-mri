"""ZERO-SHOT MRI LITERACY and FEW-SHOT PROBES on IXI (rule of 2026-12-19, with F4, K3, K6).

Zero-shot: tasks sequence (T1 / T2 / PD, axial central slice), plane (T1 only), modality ("fraction
called MRI"); five templates; class score = cosine similarity, prediction = arg max; per
model: accuracy and macro-F1 per template, mean over templates (PRIMARY), best and worst
template, majority baseline; intervals: bootstrap over subjects. Reading for sequence and
plane: BELOW BASELINE / ABOVE BASELINE / STRONG. F4: repeated on the coronal and sagittal
slices as a supplement check.
Few-shot: linear probe on k = 1, 5, 20 labelled subjects per class, 10 draws (seeds 0..9), tested
on held-out subjects.
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np

KS = (1, 5, 20)
DRAWS = tuple(range(10))


def zero_shot_predictions(X, T):
    """X [n, d], T [n_templates, K, d] (both unit norm) -> scores [n_templates, n, K]."""
    return np.einsum("nd,tkd->tnk", S.unit(X), T)


def literacy_reading(ci_low, baseline):
    """Pre-set reading: BELOW BASELINE (interval of the mean accuracy not above the majority
    baseline), ABOVE BASELINE, or STRONG (lower bound at least 0.90)."""
    if not ci_low > baseline:
        return "BELOW BASELINE"
    if ci_low >= 0.90:
        return "STRONG"
    return "ABOVE BASELINE"


def run_zero_shot(out, task, model, setting, y, subj, X, T, classes, per_class=False,
                  reading=True, modality=False, exact_binomial=False):
    """Logs one zero-shot task. y: true class labels (for modality: all "MRI").
    Returns dict with the mean accuracy (value, lo, hi), reading and predictions."""
    scores = zero_shot_predictions(X, T)
    pred = scores.argmax(-1)  # [nt, n]
    lut = {c: i for i, c in enumerate(classes)}
    yt = np.array([lut[v] for v in y])
    u, codes = S.subject_codes(subj)
    K, nt = len(classes), T.shape[0]
    name_acc = "frac_called_mri" if modality else "accuracy"
    base, base_cls = S.majority_baseline(y)
    if not modality:
        out.rec(task, model, setting, "majority_baseline_accuracy", base, n=len(u),
                note=f"majority class {base_cls}; {len(yt)} images")
    Cs, pts, boots = [], [], []
    for t in range(nt):
        C = S.conf_by_subject(codes, len(u), yt, pred[t], K)
        Cs.append(C)
        pts.append(S.metrics_from_conf(C.sum(0)))
        boots.append(S.metrics_from_conf(S.boot_conf(C)))
        lo, hi = S.ci95(boots[-1]["accuracy"])
        out.rec(task, model, f"{setting};template={t}", name_acc, float(pts[-1]["accuracy"]), lo, hi, len(u))
        if exact_binomial:
            k_ok = int(round(float(np.trace(C.sum(0)))))
            blo, bhi = S.exact_binomial_ci(k_ok, len(yt))
            out.rec(task, model, f"{setting};template={t}", "accuracy_exact_binomial",
                    k_ok / len(yt), blo, bhi, len(yt), note="n = images")
        if not modality:
            lo, hi = S.ci95(boots[-1]["macro_f1"])
            out.rec(task, model, f"{setting};template={t}", "macro_f1", float(pts[-1]["macro_f1"]), lo, hi, len(u))
    acc_t = np.array([float(p["accuracy"]) for p in pts])
    mean_acc = float(acc_t.mean())
    lo, hi = S.ci95(np.mean([b["accuracy"] for b in boots], axis=0))
    out.rec(task, model, f"{setting};template=mean", name_acc, mean_acc, lo, hi, len(u), note="PRIMARY")
    if not modality:
        f1m = float(np.mean([float(p["macro_f1"]) for p in pts]))
        flo, fhi = S.ci95(np.mean([b["macro_f1"] for b in boots], axis=0))
        out.rec(task, model, f"{setting};template=mean", "macro_f1", f1m, flo, fhi, len(u))
    out.rec(task, model, f"{setting};template=best", name_acc, float(acc_t.max()), n=len(u),
            note=f"template {int(acc_t.argmax())}")
    out.rec(task, model, f"{setting};template=worst", name_acc, float(acc_t.min()), n=len(u),
            note=f"template {int(acc_t.argmin())}; prompt sensitivity best - worst = {acc_t.max() - acc_t.min():.4f}")
    if per_class:
        for i, c in enumerate(classes):
            if modality and i > 0:
                break
            v = float(np.mean([p["recall"][i] for p in pts]))
            rlo, rhi = S.ci95(np.mean([b["recall"][:, i] for b in boots], axis=0))
            out.rec(task, model, f"{setting};template=mean", f"recall[{c}]", v, rlo, rhi, len(u))
    label = None
    if reading and not modality:
        label = literacy_reading(lo, base)
        out.reading(task, model, f"{setting};template=mean", label,
                    note=f"mean accuracy {mean_acc:.4f} [{lo:.4f}, {hi:.4f}] against majority baseline {base:.4f}")
    return {"mean": (mean_acc, lo, hi), "reading": label, "pred": pred, "scores": scores,
            "baseline": base}


def few_shot_draw(subjects_by_class, k, seed):
    """k labelled subjects per class, disjoint between classes.
    RULE AMBIGUITY: "k = 1, 5, 20 labelled subjects per class": every IXI subject has all
    classes, so 'subjects per class' is read as k different subjects for each class, each
    giving only its image of that class; all images of the remaining subjects are the test set."""
    rng = np.random.default_rng(seed)
    used, train = set(), {}
    for c, subs in subjects_by_class.items():
        cand = [s for s in subs if s not in used]
        pick = list(rng.choice(cand, size=k, replace=False))
        train[c] = pick
        used.update(pick)
    return train, used


def run_few_shot(out, task, model, setting, y, subj, X, classes, per_class=False):
    """Few-shot curve for one task and model."""
    y = np.asarray(y, dtype=str)
    subj = np.asarray(subj, dtype=str)
    u, codes = S.subject_codes(subj)
    lut = {c: i for i, c in enumerate(classes)}
    yt = np.array([lut[v] for v in y])
    K = len(classes)
    by_class = {c: sorted(set(subj[y == c])) for c in classes}
    if min(len(v) for v in by_class.values()) < max(KS) * K + 1:
        out.say(f"{out.experiment} | {task} | {model} | {setting} | few-shot NOT RUN: too few subjects")
        return {}
    base, _ = S.majority_baseline(y)
    out.rec(task, model, setting, "majority_baseline_accuracy", base, n=len(u))
    res = {}
    for k in KS:
        Cd = []
        for seed in DRAWS:
            train, used = few_shot_draw(by_class, k, seed)
            tr = np.zeros(len(y), bool)
            for c, subs in train.items():
                tr |= (y == c) & np.isin(subj, subs)
            te = ~np.isin(subj, list(used))
            pred = S.fit_predict_lr(X[tr], yt[tr], X[te], out)
            Cd.append(S.conf_by_subject(codes[te], len(u), yt[te], pred, K))
        pts = [S.metrics_from_conf(C.sum(0)) for C in Cd]
        W = S.boot_weights(len(u))
        boots = [S.metrics_from_conf(np.tensordot(W, C, axes=(1, 0))) for C in Cd]
        st = f"{setting};k={k}"
        for m in ("accuracy", "macro_f1"):
            vals = np.array([float(p[m]) for p in pts])
            lo, hi = S.ci95(np.mean([b[m] for b in boots], axis=0))
            out.rec(task, model, st, m, float(vals.mean()), lo, hi, len(u),
                    note=f"mean of {len(DRAWS)} draws; draws min {vals.min():.4f} max {vals.max():.4f}; "
                         f"interval = subject bootstrap of the held-out predictions")
            out.rec(task, model, st, f"{m}_min_over_draws", float(vals.min()), n=len(DRAWS))
            out.rec(task, model, st, f"{m}_max_over_draws", float(vals.max()), n=len(DRAWS))
            res[(k, m)] = (float(vals.mean()), lo, hi)
        if per_class:
            for i, c in enumerate(classes):
                v = float(np.mean([p["recall"][i] for p in pts]))
                lo, hi = S.ci95(np.mean([b["recall"][:, i] for b in boots], axis=0))
                out.rec(task, model, st, f"recall[{c}]", v, lo, hi, len(u))
    return res


def task_subsets(df, plane):
    """Image subsets of the three MRI literacy tasks for one slice plane.
    sequence: slices of `plane`, all sequences; plane: T1 only, all three planes (F4; the
    same whatever `plane`, so it is run with the axial pass only); modality: as sequence."""
    seq_mask = (df["plane"] == plane) & df["sequence"].isin(S.CLASSES["sequence"])
    plane_mask = (df["sequence"] == "T1") & df["plane"].isin(S.CLASSES["plane"])
    return seq_mask.to_numpy(), plane_mask.to_numpy()


def run_literacy_model(out, df, X, text, model, planes=("axial",), dim=None,
                 per_class=False, few_shot=True, zero_shot=True):
    """All zero-shot and few-shot MRI-literacy lines of one model. X is already truncated if dim is given."""
    readings = {}
    dimtag = None if dim is None else dim
    for plane in planes:
        role = "primary" if plane == "axial" else "supplement_F4"
        seq_mask, plane_mask = task_subsets(df, plane)
        jobs = [("sequence", seq_mask, df["sequence"].to_numpy(), S.fmt_setting(dim=dimtag, slice=plane, role=role))]
        if plane == "axial":
            jobs.append(("plane", plane_mask, df["plane"].to_numpy(), S.fmt_setting(dim=dimtag, sequence="T1", role="primary")))
        for task, mask, labels, setting in jobs:
            if mask.sum() == 0:
                out.say(f"MISSING: no images for task {task} ({setting})")
                continue
            y, subj, Xm = labels[mask], df["subject"].to_numpy()[mask], X[mask]
            if zero_shot:
                T, why = S.text_matrix(text, task, dim)
                if T is None:
                    out.say(f"{out.experiment} | zero-shot {task} | {model} | {setting} | NOT AVAILABLE ({why})")
                else:
                    r = run_zero_shot(out, f"zero-shot {task}", model, setting, y, subj, Xm, T,
                                      S.CLASSES[task], per_class=per_class)
                    readings[(task, plane)] = r
            if few_shot:
                readings[("fewshot_" + task, plane)] = run_few_shot(
                    out, f"few-shot {task}", model, setting, y, subj, Xm, S.CLASSES[task], per_class=per_class)
        # modality: only MRI images exist -> fraction called MRI
        # RULE AMBIGUITY: the rule does not name the images of the modality task; the images
        # of the sequence task are used (central slice of the plane, all three sequences).
        # Macro-F1 is not given (one true class only), and no few-shot probe is possible
        # (few-shot "same tasks": a probe cannot be trained with one class).
        if zero_shot and seq_mask.sum() > 0:
            T, why = S.text_matrix(text, "modality", dim)
            setting = S.fmt_setting(dim=dimtag, slice=plane, role=role)
            if T is None:
                out.say(f"{out.experiment} | zero-shot modality | {model} | {setting} | NOT AVAILABLE ({why})")
            else:
                y = np.array(["MRI"] * int(seq_mask.sum()))
                readings[("modality", plane)] = run_zero_shot(
                    out, "zero-shot modality", model, setting, y, df["subject"].to_numpy()[seq_mask],
                    X[seq_mask], T, S.CLASSES["modality"], per_class=False, modality=True)
    return readings


def main():
    a = S.make_parser("mri_literacy", __doc__.split("\n")[0]).parse_args()
    out = S.Out("mri_literacy", a.out, a.emb_dir, __file__)
    out.say("TEMPLATES (X = class phrase): " + " ; ".join(f'{i}: "{t}"' for i, t in enumerate(S.TEMPLATES))
            + "  (template numbers in this log = sorted order of the template index in the text keys)")
    out.say("FEW-SHOT: modality task is NOT IMPLEMENTABLE (only MRI images exist); sequence and plane only.")
    out.say("ADDENDUM C1: no repeat on coronal / sagittal slices (their T2 / PD slices carry a padded border); "
            "coronal and sagittal slices are used only in the T1 plane task.")
    df_all = S.load_index(a.emb_dir, "ixi")
    if df_all is None:
        out.say("MISSING: ixi__index.csv - MRI literacy not run")
        out.close()
        return
    df_all = S.drop_padded_axial(df_all, S.padded_t1_axial_subjects(a.prepare_log, out), out, "ixi")
    summary = []
    for model in S.models_with_missing(a.emb_dir, "ixi", out):
        df, X, _ = S.load_emb(a.emb_dir, "ixi", model, df_all)
        if df is None:
            out.say(f"{X}: ixi__{model}.npz - not analysed")
            continue
        out.say(f"--- {model} ({S.MODEL_LABEL.get(model, model)}): {len(df)} images, "
                f"{df['subject'].nunique()} subjects, {X.shape[1]} dimensions; index rows without "
                f"embedding: {df.attrs['n_index_without_emb']}")
        text = S.load_text(a.emb_dir, model)
        if text is None:
            out.say(f"MISSING: text__{model}.npz - zero-shot not available for {model}; few-shot only")
        r = run_literacy_model(out, df, S.unit(X) if model != S.CONTROL_C2 else X, text, model)
        for (task, plane), v in r.items():
            if isinstance(v, dict) and v.get("reading"):
                summary.append((task, plane, model, v["reading"], v["mean"], v["baseline"]))
    out.say("=== SUMMARY OF PRE-SET READINGS (mean accuracy over templates, bootstrap interval) ===")
    for task, plane, model, label, (m, lo, hi), base in summary:
        out.say(f"MRI LITERACY READING | {task} | slice {plane if task == 'sequence' else 'T1, all planes'} | {model} | "
                f"{label} | {m:.4f} [{lo:.4f}, {hi:.4f}] | baseline {base:.4f}")
    out.close()


if __name__ == "__main__":
    main()
