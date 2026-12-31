"""PROCESSING-HISTORY SENSITIVITY (rule of 2026-12-19, with K6): datasets mrart and ixi_processing.

Per model and variant: (1) cosine distance between the variant and the original as a
fraction of the median cosine distance between DIFFERENT subjects (same site, same sequence)
= "how many patients apart", reading NEGLIGIBLE (below 0.1) / NOTICEABLE (0.1 to 0.5) /
LARGE (above 0.5); (2) whether a linear probe can tell the variant from the original
(cross-validated by subject); (3) change of the MRI literacy zero-shot predictions.
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np

from embeddinggemma_mri import mri_literacy

CHUNK = 200  # bootstrap resamples per block (keeps memory small)


def sensitivity_reading(frac):
    if frac < 0.1:
        return "NEGLIGIBLE"
    if frac <= 0.5:
        return "NOTICEABLE"
    return "LARGE"


def boot_weighted_median(values, w_fn, n_boot=S.N_BOOT):
    """Weighted (lower) median of `values` for every bootstrap resample; w_fn(b0, b1) returns
    the weights [b1 - b0, len(values)] in the original order."""
    order = np.argsort(values, kind="stable")
    sv = values[order]
    res = np.full(n_boot, np.nan)
    for b0 in range(0, n_boot, CHUNK):
        b1 = min(n_boot, b0 + CHUNK)
        idx = S.weighted_median_rows(w_fn(b0, b1)[:, order])
        res[b0:b1] = np.where(idx >= 0, sv[np.maximum(idx, 0)], np.nan)
    return res


def between_subject_pairs(orig, Xo, codes):
    """Pairs of ORIGINAL images of different subjects with the same site and sequence.

    RULE AMBIGUITY: the rule says "DIFFERENT subjects (same site, same sequence)"; the two
    slices are also required to be of the same plane (a patient-to-patient distance between
    an axial and a sagittal slice would measure the plane, not the patient)."""
    pi, pj, dist = [], [], []
    for _, g in orig.groupby(["site", "sequence", "plane"], sort=True, dropna=False):
        ix = g.index.to_numpy()
        if len(ix) < 2:
            continue
        Dm = 1.0 - Xo[ix] @ Xo[ix].T
        a, b = np.triu_indices(len(ix), k=1)
        keep = codes[ix[a]] != codes[ix[b]]
        pi.append(codes[ix[a]][keep])
        pj.append(codes[ix[b]][keep])
        dist.append(Dm[a, b][keep])
    if not dist:
        return None
    return np.concatenate(pi), np.concatenate(pj), np.concatenate(dist).astype(float)


def run_dataset(out, emb_dir, dataset, padded_ids=()):
    idx = S.load_index(emb_dir, dataset)
    if idx is None:
        out.say(f"MISSING: {dataset}__index.csv - dataset not analysed")
        return []
    if dataset == "ixi_processing":  # addendum C1: IXI subjects with a padded T1 axial slice are left out
        idx = S.drop_padded_axial(idx, padded_ids, out, dataset)
    variants = [v for v in sorted(idx["variant"].unique()) if v != "original"]
    out.say(f"=== DATASET {dataset}: {len(idx)} index rows, {idx['subject'].nunique()} subjects, sites "
            f"{idx['site'].value_counts().to_dict()}, sequences {idx['sequence'].value_counts().to_dict()}, "
            f"planes {idx['plane'].value_counts().to_dict()}; variants: {variants}; "
            f"originals: {int((idx['variant'] == 'original').sum())} rows")
    if (idx["variant"] == "original").sum() == 0:
        out.say(f"MISSING: no row with variant 'original' (accepted names: {sorted(S.ORIGINAL_VARIANT_NAMES)}) - dataset not analysed")
        return []
    summary = []
    for model in S.models_with_missing(emb_dir, dataset, out):
        df, X, _ = S.load_emb(emb_dir, dataset, model, idx)
        if df is None:
            out.say(f"{X}: {dataset}__{model}.npz - not analysed")
            continue
        X = S.unit(X)
        text = S.load_text(emb_dir, model)
        img_id = df["subject"] + "|" + df["sequence"].astype(str) + "|" + df["plane"].astype(str)
        orig = df[df["variant"] == "original"]
        if img_id[orig.index].duplicated().any():
            out.say(f"INTERFACE PROBLEM: several originals per subject / sequence / plane in {dataset} for {model} - not analysed")
            continue
        o_pos = dict(zip(img_id[orig.index], orig.index))
        subjects, codes_all = S.subject_codes(df["subject"])
        n_subj = len(subjects)
        W = S.boot_weights(n_subj)
        pairs = between_subject_pairs(orig, X, codes_all)
        if pairs is None:
            out.say(f"{dataset} | {model}: no between-subject pair - not analysed")
            continue
        pi, pj, pd_ = pairs
        d_med = float(np.median(pd_))
        d_boot = boot_weighted_median(pd_, lambda b0, b1: W[b0:b1][:, pi] * W[b0:b1][:, pj])
        lo, hi = S.ci95(d_boot)
        out.rec("between-subject distance", model, S.fmt_setting(dataset=dataset), "median_cosine_distance",
                d_med, lo, hi, n_subj, note=f"{len(pd_)} pairs of different subjects, same site, sequence and plane")
        T = {}
        for task in ("sequence", "plane", "modality"):
            T[task], _ = S.text_matrix(text, task)
        if text is None:
            out.say(f"MISSING: text__{model}.npz - change of zero-shot predictions not available for {model}")
        for v in variants:
            dv = df[df["variant"] == v]
            ok = img_id[dv.index].isin(o_pos)
            vi = dv.index[ok.to_numpy()].to_numpy()
            oi = np.array([o_pos[k] for k in img_id[vi]], dtype=int)
            setting = S.fmt_setting(dataset=dataset, variant=v)
            if len(vi) == 0:
                out.say(f"{out.experiment} | {model} | {setting} | MISSING: no variant image with an original")
                continue
            sc = codes_all[vi]
            # (1) how many patients apart
            dist = 1.0 - np.einsum("nd,nd->n", X[vi], X[oi]).astype(float)
            # RULE AMBIGUITY: the rule gives no summary over images; the median distance over
            # the images is used (the yardstick is a median as well).
            num = float(np.median(dist))
            n_boot = boot_weighted_median(dist, lambda b0, b1: W[b0:b1][:, sc])
            frac = num / d_med
            flo, fhi = S.ci95(n_boot / d_boot)
            out.rec("patients apart", model, setting, "median_cosine_distance_to_original", num, *S.ci95(n_boot), len(np.unique(sc)),
                    note=f"{len(vi)} images")
            out.rec("patients apart", model, setting, "fraction_of_between_subject_distance", frac, flo, fhi, len(np.unique(sc)))
            label = sensitivity_reading(frac)
            out.reading("patients apart", model, setting, label, note=f"{frac:.4f} [{flo:.4f}, {fhi:.4f}] of the between-subject distance")
            # (2) linear probe: variant against original, 5 folds by subject
            Xp = np.concatenate([X[oi], X[vi]])
            yp = np.array(["original"] * len(oi) + ["variant"] * len(vi))
            sp = np.concatenate([df["subject"].to_numpy()[oi], df["subject"].to_numpy()[vi]])
            fold = S.folds_of(sp)
            probe = None
            if len(np.unique(fold)) >= 2:
                pred, _ = S.cv_predict(Xp, yp, fold, "cls", out)
                r = S.eval_classification(yp, pred, sp, ["original", "variant"])
                probe = r["accuracy"]
                out.rec("probe variant vs original", model, setting, "accuracy", *probe, r["_n"], note="chance 0.5; 5 folds by subject")
            # (3) change of the MRI literacy zero-shot predictions
            for task, Tm in T.items():
                if Tm is None:
                    continue
                po = mri_literacy.zero_shot_predictions(X[oi], Tm).argmax(-1)
                pv = mri_literacy.zero_shot_predictions(X[vi], Tm).argmax(-1)
                changed = (po != pv).mean(0)  # per image, mean over templates
                val, (clo, chi), n = S.boot_mean_stat(np.stack([changed, np.ones_like(changed)], 1), df["subject"].to_numpy()[vi])
                out.rec(f"zero-shot change {task}", model, setting, "fraction_predictions_changed", val, clo, chi, n,
                        note="mean over templates")
            summary.append((dataset, model, v, label, frac, flo, fhi, probe))
        del X
    return summary


def main():
    a = S.make_parser("processing_sensitivity", __doc__.split("\n")[0]).parse_args()
    out = S.Out("processing_sensitivity", a.out, a.emb_dir, __file__)
    out.say("READING: NEGLIGIBLE below 0.1 of the between-subject distance, NOTICEABLE 0.1 to 0.5, LARGE above 0.5 (point value; interval given).")
    summary = []
    padded = S.padded_t1_axial_subjects(a.prepare_log, out)
    for dataset in ("mrart", "ixi_processing"):
        summary += run_dataset(out, a.emb_dir, dataset, padded)
    out.say("=== SUMMARY OF PRE-SET READINGS ===")
    for dataset, model, v, label, frac, lo, hi, probe in summary:
        p = "n/a" if probe is None else f"{probe[0]:.3f} [{probe[1]:.3f}, {probe[2]:.3f}]"
        out.say(f"PROCESSING SENSITIVITY READING | {dataset} | {model} | {v} | {label} | {frac:.4f} [{lo:.4f}, {hi:.4f}] patients apart | probe accuracy {p}")
    out.close()


if __name__ == "__main__":
    main()
