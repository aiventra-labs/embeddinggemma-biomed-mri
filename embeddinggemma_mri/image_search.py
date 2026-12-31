"""IMAGE SEARCH: RETRIEVAL UNDER ROUTINE PROCESSING (follow-up rule of 2026-12-20, image-search section).

Data: the existing embeddings ixi_processing__<model>.npz (IXI T1 axial, subjects x 12 variants).
No new embedding. Cosine similarity for every representation (raw pixels included).
(a) Identification: query = variant v of subject i, gallery = the originals of all subjects;
    top-1 accuracy per variant and model, subject-bootstrap interval.
    Reading: ROBUST at least 0.95, DEGRADED 0.50 to below 0.95, BROKEN below 0.50.
(b) Processing bias in a mixed archive: gallery = the other subjects, each present ONCE, as
    variant v for the subjects with an odd hash sha256("egb-e8:" + subject), as original for
    the others; endpoint = fraction of the 5 nearest neighbours in the query's own state
    minus the expected fraction (share of that state among the gallery of that query); query
    as original and query as variant v, mean of both = "excess same-state neighbours".
    Reading: BIAS if the interval lies above +0.10; NO BIAS if it lies inside -0.10 to
    +0.10; otherwise UNCLEAR.
"""
from __future__ import annotations

import os

from embeddinggemma_mri import stats as S  # noqa: E402  first: sets the thread limits before numpy is loaded

import hashlib
import os

import numpy as np

FOLLOWUP_RULE = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
                             "method", "prereg_followup_2026-12-20.md")
DATASET = "ixi_processing"
K_NN = 5
HASH_PREFIX = "egb-e8:"  # fixed seed string from the pre-registration; must not change
ROBUST_AT, BROKEN_BELOW = 0.95, 0.50
BIAS_MARGIN = 0.10
HEADLINE = ("jpeg90", "jpeg50", "down2_bilinear", "down2_bicubic", "rigid_o1", "win_5_95")
EXPECTED_VARIANTS = ("jpeg90", "jpeg50", "down2_bilinear", "down2_bicubic", "rigid_o1", "rigid_o3",
                     "rigid_o5", "win_1_99", "win_5_95", "globalwin", "noise2")
# RULE AMBIGUITY: the follow-up rule says "100 IXI subjects", but addendum 3 (C1) leaves the
# subjects with a zero-padded T1 axial slice out of ALL axial analyses, and one of the 100
# (seen in the index, not in any embedding) is such a subject; processing sensitivity left it out. Implemented:
# addendum 3 applies (as in processing sensitivity), so the analysis has one subject fewer than the rule's wording
# and the gallery of (b) has one entry fewer. Set to False to follow the wording "100" literally.
APPLY_C1_EXCLUSION = True


def followup_header(out):
    out.say(f"FOLLOW-UP RULE FILE: {FOLLOWUP_RULE}")
    out.say(f"FOLLOW-UP RULE SHA256: {S.sha256_file(FOLLOWUP_RULE)}")


def variant_state(subject):
    """True = this subject is stored as the VARIANT in the mixed archive.
    RULE AMBIGUITY: "odd hash (sha256("egb-e8:" + subject))" is read as: the sha256 digest of
    the UTF-8 string, taken as an integer, is odd."""
    return int(hashlib.sha256(f"{HASH_PREFIX}{subject}".encode()).hexdigest(), 16) % 2 == 1


def id_reading(acc):
    # RULE AMBIGUITY: the thresholds are applied to the point value (as in processing sensitivity); the interval
    # is given next to it.
    if acc >= ROBUST_AT:
        return "ROBUST"
    if acc >= BROKEN_BELOW:
        return "DEGRADED"
    return "BROKEN"


def bias_reading(lo, hi):
    if lo > BIAS_MARGIN:
        return "BIAS"
    if lo >= -BIAS_MARGIN and hi <= BIAS_MARGIN:
        return "NO BIAS"
    return "UNCLEAR"


def identification(O, V):
    """O, V: unit rows [n, d], row i = subject i (original / variant). Returns (correct [n]
    bool, number of queries whose best score is shared with another gallery image).
    RULE AMBIGUITY: ties are not addressed; a query counts as identified only if its own
    original is STRICTLY the most similar gallery image."""
    sim = (V @ O.T).astype(np.float64)
    own = np.diag(sim).copy()
    np.fill_diagonal(sim, -np.inf)
    best_other = sim.max(1)
    return own > best_other, int((own == best_other).sum())


def mixed_archive(O, V, is_var, k=K_NN):
    """Per query subject: fraction of the k nearest neighbours in the query's own state and
    the expected fraction, for the query as original (o) and as variant (v).
    The gallery of query i = all OTHER subjects, subject j as V[j] if is_var[j] else O[j].
    RULE AMBIGUITY: every subject is a query in BOTH states whatever its own hash (its own
    image is never in its gallery). Ties in the neighbour order (not addressed by the rule)
    are broken by the sorted subject id (stable sort)."""
    n = len(O)
    G = np.where(is_var[:, None], V, O)
    res = {}
    for name, Q, same in (("o", O, ~is_var), ("v", V, is_var)):
        sim = (Q @ G.T).astype(np.float64)
        np.fill_diagonal(sim, -np.inf)
        nn = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        frac = same[nn].mean(1)
        expected = (same.sum() - same.astype(int)) / (n - 1)  # own entry is not in the gallery
        res[name] = (frac, expected)
    return res


def run_model(out, model, df, X):
    X = S.unit(X)  # cosine; raw pixels (z-scored per image) are treated the same way
    orig = df[df["variant"] == "original"]
    if orig["subject"].duplicated().any():
        out.say(f"INTERFACE PROBLEM: several originals per subject for {model} - not analysed")
        return []
    variants = [v for v in sorted(df["variant"].unique()) if v != "original"]
    summary = []
    for v in variants:
        dv = df[df["variant"] == v]
        if dv["subject"].duplicated().any():
            out.say(f"INTERFACE PROBLEM: several '{v}' images per subject for {model} - variant not analysed")
            continue
        subj = np.array(sorted(set(orig["subject"]) & set(dv["subject"])))
        n_drop = len(set(orig["subject"]) | set(dv["subject"])) - len(subj)
        if n_drop:
            out.say(f"{out.experiment} | {model} | variant={v} | MISSING: {n_drop} subjects without both images, left out")
        n = len(subj)
        if n <= K_NN + 1:
            out.say(f"{out.experiment} | {model} | variant={v} | NOT RUN ({n} subjects)")
            continue
        o_ix = orig.set_index("subject").loc[subj, "_row"].to_numpy()
        v_ix = dv.set_index("subject").loc[subj, "_row"].to_numpy()
        O, V = X[o_ix], X[v_ix]
        setting = S.fmt_setting(dataset=DATASET, variant=v, headline=int(v in HEADLINE))
        # (a) identification
        # RULE AMBIGUITY: "subject bootstrap" for (a): the query subjects are resampled, the
        # gallery stays the originals of all subjects (the same convention as stated for (b)).
        correct, n_tie = identification(O, V)
        acc, (lo, hi), nn_ = S.boot_mean_stat(np.stack([correct.astype(float), np.ones(n)], 1), subj)
        out.rec("identification", model, setting, "top1_accuracy", acc, lo, hi, nn_,
                note=f"gallery = {n} originals; chance {1 / n:.4f}" + (f"; {n_tie} tied queries counted as wrong" if n_tie else ""))
        lab_a = id_reading(acc)
        out.reading("identification", model, setting, lab_a, note=f"top-1 {acc:.4f} [{lo:.4f}, {hi:.4f}]")
        # (b) mixed archive
        is_var = np.array([variant_state(s) for s in subj])
        res = mixed_archive(O, V, is_var)
        (fo, eo), (fv, ev) = res["o"], res["v"]
        ones = np.ones(n)
        for nm, f_, e_ in (("query_original", fo, eo), ("query_variant", fv, ev)):
            val, (l_, h_), _ = S.boot_mean_stat(np.stack([f_, ones], 1), subj)
            out.rec("mixed archive", model, setting, f"same_state_fraction_top{K_NN};{nm}", val, l_, h_, n)
            out.rec("mixed archive", model, setting, f"expected_fraction;{nm}", float(e_.mean()), n=n,
                    note="mean over queries of the share of the query's state among its gallery")
            val, (l_, h_), _ = S.boot_mean_stat(np.stack([f_ - e_, ones], 1), subj)
            out.rec("mixed archive", model, setting, f"excess_same_state;{nm}", val, l_, h_, n)
        excess = 0.5 * ((fo - eo) + (fv - ev))
        val, (lo_b, hi_b), _ = S.boot_mean_stat(np.stack([excess, ones], 1), subj)
        out.rec("mixed archive", model, setting, "excess_same_state_neighbours", val, lo_b, hi_b, n,
                note=f"mean of both query directions minus expected; gallery {n - 1} other subjects, "
                     f"{int(is_var.sum())} of {n} subjects stored as variant")
        lab_b = bias_reading(lo_b, hi_b)
        out.reading("mixed archive", model, setting, lab_b, note=f"excess {val:.4f} [{lo_b:.4f}, {hi_b:.4f}]")
        summary.append((model, v, lab_a, acc, lo, hi, lab_b, val, lo_b, hi_b))
    return summary


def main():
    a = S.make_parser("image_search", __doc__.split("\n")[0]).parse_args()
    out = S.Out("image_search", a.out, a.emb_dir, __file__)
    followup_header(out)
    out.say(f"IMAGE SEARCH SETTINGS: cosine; identification gallery = originals of all subjects, reading on the point value "
            f"(ROBUST >= {ROBUST_AT}, DEGRADED >= {BROKEN_BELOW}, BROKEN below); mixed archive: variant state = "
            f"sha256('{HASH_PREFIX}' + subject) odd, {K_NN} nearest neighbours, expected fraction per query from its own "
            f"gallery, bootstrap over query subjects (gallery fixed); BIAS if interval above +{BIAS_MARGIN}, NO BIAS if "
            f"inside -{BIAS_MARGIN} to +{BIAS_MARGIN}, otherwise UNCLEAR. Headline variants: {list(HEADLINE)}")
    idx = S.load_index(a.emb_dir, DATASET)
    if idx is None:
        out.say(f"MISSING: {DATASET}__index.csv - image search not run")
        out.close()
        return
    if APPLY_C1_EXCLUSION:
        idx = S.drop_padded_axial(idx, S.padded_t1_axial_subjects(a.prepare_log, out), out, DATASET)
    else:
        out.say("ADDENDUM C1 exclusion NOT applied (APPLY_C1_EXCLUSION = False)")
    keep = (idx["sequence"] == "T1") & (idx["plane"] == "axial")
    if (~keep).sum():
        out.say(f"{int((~keep).sum())} index rows that are not T1 axial left out")
    idx = idx[keep].reset_index(drop=True)
    variants = [v for v in sorted(idx["variant"].unique()) if v != "original"]
    out.say(f"=== DATASET {DATASET}: {len(idx)} index rows, {idx['subject'].nunique()} subjects, sites "
            f"{idx.drop_duplicates('subject')['site'].value_counts().to_dict()}; originals {int((idx['variant'] == 'original').sum())}; "
            f"variants ({len(variants)}): {variants}")
    for v in EXPECTED_VARIANTS:
        if v not in variants:
            out.say(f"MISSING: variant {v} is not in the index")
    for v in variants:
        if v not in EXPECTED_VARIANTS:
            out.say(f"NOTE: variant {v} is not named in the rule's list; analysed like the others")
    st = {s: variant_state(s) for s in sorted(idx["subject"].unique())}
    out.say(f"mixed archive split: {sum(st.values())} subjects with an odd hash (stored as variant), "
            f"{len(st) - sum(st.values())} stored as original")
    summary = []
    for model in S.models_with_missing(a.emb_dir, DATASET, out):
        df, X, _ = S.load_emb(a.emb_dir, DATASET, model, idx)
        if df is None:
            out.say(f"{X}: {DATASET}__{model}.npz - not analysed")
            continue
        if df.attrs.get("n_index_without_emb"):
            out.say(f"{model}: {df.attrs['n_index_without_emb']} index rows without an embedding")
        df = df.copy()
        df["_row"] = np.arange(len(df))
        out.say(f"--- {model}: {X.shape[0]} embeddings, {X.shape[1]} dimensions")
        summary += run_model(out, model, df, X)
        del X
    out.say("=== SUMMARY OF PRE-SET READINGS ===")
    for model, v, la, acc, lo, hi, lb, ex, lo_b, hi_b in summary:
        out.say(f"IMAGE SEARCH READING | {model} | {v}{' (headline)' if v in HEADLINE else ''} | identification: {la} "
                f"(top-1 {acc:.4f} [{lo:.4f}, {hi:.4f}]) | mixed archive: {lb} (excess {ex:.4f} [{lo_b:.4f}, {hi_b:.4f}])")
    out.close()


if __name__ == "__main__":
    main()
