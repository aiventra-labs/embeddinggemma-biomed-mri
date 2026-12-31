"""SYNTHETIC check of image_search.py and equal_size.py (follow-up rule of 2026-12-20). NOT A RESULT.

Makes small emb-dirs in the K6 layout from random vectors with PLANTED structure (no image, no
model, no real embedding is read), runs the two scripts on them and writes one PASS / FAIL line
per check to <out>/synthetic_check_search_size.log (<out> = MRI_EVAL_OUT_DIR) (never overwritten: a later run gets _v2, _v3, ...).

Image search planted (file names are the real model names only so that the scripts find them):
  egb        processing barely moves the embedding            -> ROBUST, NO BIAS (all variants)
  rawpix     the same, 1024-d, z-scored per image              -> ROBUST, NO BIAS
  eg2        jpeg50: large shared offset, subject signal weak  -> BIAS, identification not ROBUST
             jpeg90: large shared offset only                  -> BIAS
             other variants: barely moved                      -> ROBUST, NO BIAS
  siglip2    jpeg90: originals and variants in two tight clusters, subject signal intact
                                                               -> excess exactly 0.5, BIAS, ROBUST
  medsiglip  pure noise (1152-d)                               -> BROKEN, NO BIAS
Equal size planted:
  emb_size_adv    medsiglip (1152-d) strong sex and age signal, egb / eg2 weak, siglip2 none
                                               -> ADVANTAGE HOLDS (primary), NOT SHOWN (secondary)
  emb_size_equal  medsiglip = egb zero-padded to 1152 and rotated (same information), siglip2 none
                                               -> NOT SHOWN
  PCA: every fit is recorded; no fit may share a row with the held-out rows it is applied to.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I does not add the script folder (make_synthetic)

from embeddinggemma_mri import stats as S  # noqa: E402  first: sets the thread limits before numpy is loaded

import argparse
import hashlib
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from embeddinggemma_mri import image_search
from embeddinggemma_mri import equal_size
import make_synthetic as M

HERE = os.path.dirname(os.path.abspath(__file__))
RES = S.OUT_DIR
SEED = 20261220
VARIANTS = ["orig", "jpeg90", "jpeg50", "down2_bilinear", "down2_bicubic", "rigid_o1", "rigid_o3", "rigid_o5",
            "win_1_99", "win_5_95", "globalwin", "noise2"]
COLS = ["key", "dataset", "subject", "site", "sequence", "plane", "sex", "age", "group", "phase", "level", "variant", "path"]
lines, n_fail = [], 0


def say(t=""):
    print(t, flush=True)
    lines.append(t)


def check(name, ok, detail=""):
    global n_fail
    ok = bool(ok)
    n_fail += (not ok)
    say(f"{'PASS' if ok else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))


def safe(name, fn):
    try:
        fn()
    except Exception as e:  # a crashed check is a failed check
        check(name, False, f"check could not be evaluated: {type(e).__name__}: {e}")


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def zscore(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def save(emb_dir, name, emb, keys):
    np.savez(os.path.join(emb_dir, name), emb=np.asarray(emb, dtype=np.float32), key=np.asarray(keys, dtype=str))


def run(script, emb, out, plog, extra=()):
    t = time.time()
    p = subprocess.run([sys.executable, "-I", "-m", "embeddinggemma_mri." + script.removesuffix(".py"), "--emb-dir", emb, "--out", out, "--prepare-log", plog, *extra],
                       capture_output=True, text=True)
    return p.returncode, time.time() - t, p.stdout, p.stderr


class Res:
    def __init__(self, out):
        self.df = pd.read_csv(os.path.join(out, "results.csv"), dtype=str, keep_default_na=False)
        self.log = open(os.path.join(out, "run.log")).read()

    def rows(self, task, model, metric, **kv):
        d = self.df
        d = d[(d.task == task) & (d.model == model) & (d.metric == metric)]
        for k, v in kv.items():
            d = d[d.setting.map(lambda s: f"{k}={v}" in s.split(";"))]
        return d

    def get(self, task, model, metric, **kv):
        r = self.rows(task, model, metric, **kv)
        if len(r) != 1:
            raise KeyError(f"{len(r)} rows for {task} | {model} | {metric} | {kv}")
        r = r.iloc[0]
        f = lambda x: float(x) if x not in ("", "nan") else float("nan")
        return f(r.value), f(r.ci_low), f(r.ci_high)

    def label(self, task, model, **kv):
        r = self.rows(task, model, "reading", **kv)
        return " || ".join(r.value) if len(r) else "<no reading>"


# ----------------------------------------------------------------------------- synthetic data
def write_plog(path, padded):
    with open(path, "w") as f:
        f.write("SYNTHETIC preparation log (code test)\n")
        for s in padded:
            f.write(f"  CROP EXCEPTION {s}_T1_axial: synthetic -> zero padded\n")
        f.write("  CROP EXCEPTION IXI999_T2_coronal: synthetic -> zero padded\n")


def make_search_set(emb_dir, plog):
    os.makedirs(emb_dir)
    rng = np.random.default_rng(SEED)
    ids = np.sort(rng.choice(np.arange(2, 663), size=103, replace=False))
    subjects = [f"IXI{i:03d}" for i in ids[:100]]
    padded = [subjects[7]] + [f"IXI{i:03d}" for i in ids[100:]]  # one padded subject is among the 100
    write_plog(plog, padded)
    site = rng.choice(["Guys", "HH", "IOP"], size=100, p=[0.6, 0.32, 0.08])
    rows, keys = [], []
    for s, st_ in zip(subjects, site):
        for v in VARIANTS:
            k = f"{s}_T1_axial" + ("" if v == "orig" else f"_{v}")
            keys.append(k)
            rows.append({"key": k, "dataset": "ixi_processing", "subject": s, "site": st_, "sequence": "T1", "plane": "axial",
                         "sex": "F", "age": "40.00", "group": "", "phase": "", "level": "", "variant": v,
                         "path": f"synthetic/{k}.png"})
    idx = pd.DataFrame(rows)[COLS].sort_values("key").reset_index(drop=True)  # the real index is sorted by key
    idx.to_csv(os.path.join(emb_dir, "ixi_processing__index.csv"), index=False)
    si = {s: i for i, s in enumerate(subjects)}
    row_s = np.array([si[s] for s in idx["subject"]])
    row_v = idx["variant"].to_numpy()

    def build(d, fn, seed):
        r = np.random.default_rng([SEED, seed])
        subj_vec = unit(r.normal(size=(100, d)))
        offs = {v: unit(r.normal(size=d)) for v in VARIANTS}
        E = np.stack([fn(subj_vec[i], v, offs, r, d) for i, v in zip(row_s, row_v)])
        return E

    def robust(s, v, offs, r, d):
        return unit(s + (0 if v == "orig" else 0.02) * unit(r.normal(size=d)))

    def offset(s, v, offs, r, d):
        if v == "jpeg50":
            return unit(0.2 * s + 3.0 * offs[v] + 0.5 * unit(r.normal(size=d)))
        if v == "jpeg90":
            return unit(s + 3.0 * offs[v])
        return robust(s, v, offs, r, d)

    def clusters(s, v, offs, r, d):
        if v == "jpeg90":
            return unit(offs["jpeg90"] + 0.3 * s)
        return unit(offs["orig"] + 0.3 * s) if v == "orig" else robust(s, v, offs, r, d)

    def noise(s, v, offs, r, d):
        return unit(r.normal(size=d))

    perm = np.random.default_rng(SEED + 1).permutation(len(idx))  # npz order differs from the index order
    for model, d, fn, seed in (("egb", 768, robust, 1), ("eg2", 768, offset, 2), ("siglip2", 1152, clusters, 3),
                               ("medsiglip", 1152, noise, 4), ("rawpix", 1024, robust, 5)):
        E = build(d, fn, seed)
        if model == "rawpix":
            E = zscore(E)
        save(emb_dir, f"ixi_processing__{model}.npz", E[perm], idx["key"].to_numpy()[perm])
    return subjects, padded


def make_size_set(emb_dir, plog, scenario):
    os.makedirs(emb_dir)
    rng = np.random.default_rng([SEED, 9])
    sub = M.make_ixi_subjects(rng)
    padded = list(sub["subject"].iloc[[3, 50, 200, 400]])
    write_plog(plog, padded)
    rows = []
    for r in sub.itertuples():
        for seq in ("T1", "T2"):  # T2 rows only so that the script has something to leave out
            k = f"{r.subject}_{seq}_axial"
            rows.append({"key": k, "dataset": "ixi", "subject": r.subject, "site": r.site, "sequence": seq, "plane": "axial",
                         "sex": r.sex if r.known else "", "age": f"{r.age:.2f}" if r.known else "", "group": "", "phase": "",
                         "level": "", "variant": "", "path": f"synthetic/{k}.png"})
    idx = pd.DataFrame(rows)[COLS]
    idx.to_csv(os.path.join(emb_dir, "ixi__index.csv"), index=False)
    n = len(idx)
    sgn = np.repeat(np.where(sub["sex"].to_numpy() == "M", 1.0, -1.0), 2)
    agez = np.repeat(((sub["age"] - sub["age"].mean()) / sub["age"].std()).to_numpy(), 2)

    def model(d, a_sex, a_age, seed):
        r = np.random.default_rng([SEED, 90, seed])
        q, _ = np.linalg.qr(r.normal(size=(d, 2)))
        z = r.normal(size=(n, d)) / np.sqrt(d)
        return unit(z + a_sex * sgn[:, None] * q[:, 0] + a_age * agez[:, None] * q[:, 1])

    E = {"egb": model(768, 0.10, 0.10, 1), "eg2": model(768, 0.10, 0.10, 2), "siglip2": model(1152, 0.0, 0.0, 4),
         "untrained_all": model(768, 0.0, 0.0, 5), "untrained_vision": model(768, 0.0, 0.0, 6),
         "rawpix": zscore(model(1024, 0.03, 0.03, 7))}
    if scenario == "adv":
        E["medsiglip"] = model(1152, 0.5, 0.5, 3)
    else:  # the same information as egb: zero-padded to 1152 dimensions and rotated
        q, _ = np.linalg.qr(np.random.default_rng([SEED, 91]).normal(size=(1152, 1152)))
        E["medsiglip"] = unit(np.concatenate([E["egb"], np.zeros((n, 384))], 1) @ q)
    perm = np.random.default_rng(SEED + 2).permutation(n)
    for m, X in E.items():
        save(emb_dir, f"ixi__{m}.npz", X[perm], idx["key"].to_numpy()[perm])
    return idx, E, padded


# ----------------------------------------------------------------------------- independent image search
def brute_search(emb_dir, model, variant, drop):
    """Independent re-computation with plain loops (no code shared with image_search.py)."""
    idx = pd.read_csv(os.path.join(emb_dir, "ixi_processing__index.csv"), dtype=str, keep_default_na=False)
    z = np.load(os.path.join(emb_dir, f"ixi_processing__{model}.npz"))
    vec = {str(k): v.astype(np.float64) / np.linalg.norm(v.astype(np.float64)) for k, v in zip(z["key"], z["emb"])}
    idx = idx[~idx["subject"].isin(drop)]
    subs = sorted(idx["subject"].unique())
    o = {r.subject: vec[r.key] for r in idx[idx["variant"] == "orig"].itertuples()}
    v = {r.subject: vec[r.key] for r in idx[idx["variant"] == variant].itertuples()}
    odd = {s: int(hashlib.sha256(("egb-e8:" + s).encode()).hexdigest(), 16) % 2 == 1 for s in subs}  # fixed seed string from the pre-registration; must not change
    correct, excess = [], []
    for s in subs:
        sims = {t: float(v[s] @ o[t]) for t in subs}
        correct.append(float(all(sims[s] > sims[t] for t in subs if t != s)))
        ex = 0.0
        for q, q_is_var in ((o[s], False), (v[s], True)):
            gal = [(t, odd[t], float(q @ (v[t] if odd[t] else o[t]))) for t in subs if t != s]
            top = sorted(gal, key=lambda g: -g[2])[:5]
            same = sum(g[1] == q_is_var for g in top) / 5
            expected = sum(g[1] == q_is_var for g in gal) / len(gal)
            ex += 0.5 * (same - expected)
        excess.append(ex)

    def boot(vals):
        vals = np.asarray(vals)
        r = np.random.default_rng(20261219)
        b = np.array([vals[r.integers(0, len(vals), len(vals))].mean() for _ in range(2000)])
        return float(vals.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    return boot(correct), boot(excess), len(subs), sum(odd.values())


# ----------------------------------------------------------------------------- checks
def checks_search(root):
    emb, out, plog = os.path.join(root, "emb_search"), os.path.join(root, "out_search"), os.path.join(root, "prepare_search_synthetic.log")
    subjects, padded = make_search_set(emb, plog)
    rc, t, so, se = run("image_search.py", emb, out, plog)
    check("Image search runs on the synthetic emb-dir", rc == 0, f"exit {rc}, {t:.1f} s" + (f"; stderr: {se[-300:]}" if rc else ""))
    if rc:
        return
    R = Res(out)
    say(f"   image search run time on synthetic data: {t:.1f} s (5 representations, 99 subjects, 11 variants)")
    check("Image search log names the follow-up rule and its sha256",
          f"FOLLOW-UP RULE SHA256: {S.sha256_file(image_search.FOLLOWUP_RULE)}" in R.log and "RULE SHA256" in R.log)
    check("Image search log says SYNTHETIC CODE TEST", "SYNTHETIC CODE TEST, NOT A RESULT" in R.log)
    check("Image search results.csv has the common columns", list(R.df.columns) == S.Out.COLS, str(list(R.df.columns)))
    check("Image search leaves out the padded subject (addendum C1): 99 subjects", "12 axial rows of 1 listed subjects removed" in R.log
          and R.get("identification", "egb", "top1_accuracy", variant="jpeg50")[0] == 1.0
          and int(R.rows("identification", "egb", "top1_accuracy", variant="jpeg50").iloc[0].n) == 99)
    check("Image search has 11 variants x 5 representations of both readings",
          len(R.rows("identification", "egb", "reading")) == 11 and (R.df.metric == "reading").sum() == 2 * 11 * 5,
          f"{(R.df.metric == 'reading').sum()} readings")
    check("Image search logs the absent representations as MISSING", "MISSING: ixi_processing__untrained_all.npz" in R.log)
    check("Image search summary block", R.log.count("IMAGE SEARCH READING |") == 55 and "=== SUMMARY OF PRE-SET READINGS ===" in R.log)

    # (i) processing barely moves the embedding
    for m in ("egb", "rawpix"):
        la = set(R.rows("identification", m, "reading").value)
        lb = set(R.rows("mixed archive", m, "reading").value)
        check(f"Image search (i) {m}: barely moved -> ROBUST and NO BIAS for all 11 variants", la == {"ROBUST"} and lb == {"NO BIAS"}, f"{la} {lb}")
    # (ii) shared offset
    a50 = R.get("identification", "eg2", "top1_accuracy", variant="jpeg50")
    x50 = R.get("mixed archive", "eg2", "excess_same_state_neighbours", variant="jpeg50")
    check("Image search (ii) eg2 jpeg50: shared offset, weak subject signal -> BIAS", R.label("mixed archive", "eg2", variant="jpeg50") == "BIAS",
          f"excess {x50[0]:.3f} [{x50[1]:.3f}, {x50[2]:.3f}]")
    check("Image search (ii) eg2 jpeg50: identification DEGRADED or BROKEN", R.label("identification", "eg2", variant="jpeg50") in ("DEGRADED", "BROKEN"),
          f"{R.label('identification', 'eg2', variant='jpeg50')}, top-1 {a50[0]:.3f} [{a50[1]:.3f}, {a50[2]:.3f}]")
    check("Image search (ii) eg2 jpeg50: reading agrees with the thresholds",
          R.label("identification", "eg2", variant="jpeg50") == ("DEGRADED" if a50[0] >= 0.5 else "BROKEN") and x50[1] > 0.10)
    check("Image search (ii) eg2 jpeg90: shared offset only -> BIAS", R.label("mixed archive", "eg2", variant="jpeg90") == "BIAS",
          f"excess {R.get('mixed archive', 'eg2', 'excess_same_state_neighbours', variant='jpeg90')[0]:.3f}; identification "
          f"{R.label('identification', 'eg2', variant='jpeg90')}")
    others = R.df[(R.df.model == "eg2") & (R.df.metric == "reading") & ~R.df.setting.str.contains("variant=jpeg")]
    check("Image search (ii) eg2 other variants: ROBUST and NO BIAS", set(others.value) == {"ROBUST", "NO BIAS"} and len(others) == 18, str(set(others.value)))
    ex = R.get("mixed archive", "siglip2", "excess_same_state_neighbours", variant="jpeg90")
    check("Image search (ii) siglip2 jpeg90: two clusters -> excess exactly 0.5 (all 5 neighbours same state, both directions), BIAS, still ROBUST",
          abs(ex[0] - 0.5) < 1e-9 and R.label("mixed archive", "siglip2", variant="jpeg90") == "BIAS"
          and R.label("identification", "siglip2", variant="jpeg90") == "ROBUST", f"excess {ex[0]:.6f} [{ex[1]:.4f}, {ex[2]:.4f}]")
    fo = R.get("mixed archive", "siglip2", "same_state_fraction_top5;query_original", variant="jpeg90")[0]
    fv = R.get("mixed archive", "siglip2", "same_state_fraction_top5;query_variant", variant="jpeg90")[0]
    eo = R.get("mixed archive", "siglip2", "expected_fraction;query_original", variant="jpeg90")[0]
    ev = R.get("mixed archive", "siglip2", "expected_fraction;query_variant", variant="jpeg90")[0]
    check("Image search expected fractions of the two directions sum to 1 and differ from 0.5 only by the split", fo == 1.0 and fv == 1.0 and abs(eo + ev - 1) < 1e-9,
          f"expected original {eo:.4f}, variant {ev:.4f}")
    # (iii) pure noise
    la = set(R.rows("identification", "medsiglip", "reading").value)
    lb = set(R.rows("mixed archive", "medsiglip", "reading").value)
    accs = [float(x) for x in R.rows("identification", "medsiglip", "top1_accuracy").value]
    check("Image search (iii) medsiglip pure noise: BROKEN (top-1 near chance 0.01) and NO BIAS for all variants",
          la == {"BROKEN"} and lb == {"NO BIAS"} and max(accs) <= 0.06, f"{la} {lb}; top-1 max {max(accs):.3f}")
    # independent re-computation
    for m, v in (("eg2", "jpeg50"), ("medsiglip", "win_5_95"), ("rawpix", "noise2")):
        (a, alo, ahi), (b, blo, bhi), n, n_odd = brute_search(emb, m, v, padded)
        ga = R.get("identification", m, "top1_accuracy", variant=v)
        gb = R.get("mixed archive", m, "excess_same_state_neighbours", variant=v)
        ok = np.allclose(ga, (a, alo, ahi), atol=1e-6) and np.allclose(gb, (b, blo, bhi), atol=1e-6)
        check(f"Image search {m} {v}: values and intervals equal an independent loop implementation", ok,
              f"top-1 {ga[0]:.4f} vs {a:.4f}; excess {gb[0]:.4f} [{gb[1]:.4f}, {gb[2]:.4f}] vs {b:.4f} [{blo:.4f}, {bhi:.4f}]")
    check("Image search hash split as logged", f"mixed archive split: {n_odd} subjects with an odd hash" in R.log, f"{n_odd} of {n} odd")
    check("Image search reading functions at the thresholds",
          [image_search.id_reading(x) for x in (0.95, 0.9499, 0.50, 0.4999)] == ["ROBUST", "DEGRADED", "DEGRADED", "BROKEN"]
          and [image_search.bias_reading(*x) for x in ((0.101, 0.3), (0.10, 0.3), (-0.10, 0.10), (-0.11, 0.0), (0.05, 0.2), (-0.5, -0.2))]
          == ["BIAS", "UNCLEAR", "NO BIAS", "UNCLEAR", "UNCLEAR", "UNCLEAR"])
    # ties count as wrong
    O = np.eye(4, dtype=np.float32)
    c, nt = image_search.identification(O, np.tile(unit(np.ones((1, 4))), (4, 1)).astype(np.float32))
    check("Image search identical scores for every gallery image are not counted as identified", c.sum() == 0 and nt == 4)
    # refusal
    before = open(os.path.join(out, "run.log")).read()
    rc2, _, _, se2 = run("image_search.py", emb, out, plog)
    check("Image search refuses a second run into the same folder and leaves the log untouched", rc2 == 2 and "REFUSED" in se2
          and open(os.path.join(out, "run.log")).read() == before, f"exit {rc2}")


def checks_size(root):
    res = {}
    for sc in ("adv", "equal"):
        emb, out, plog = os.path.join(root, f"emb_size_{sc}"), os.path.join(root, f"out_size_{sc}"), os.path.join(root, f"prepare_size_{sc}_synthetic.log")
        idx, E, padded = make_size_set(emb, plog, sc)
        rc, t, so, se = run("equal_size.py", emb, out, plog)
        check(f"Equal size runs on the synthetic emb-dir ({sc})", rc == 0, f"exit {rc}, {t:.1f} s" + (f"; stderr: {se[-300:]}" if rc else ""))
        if rc:
            continue
        say(f"   equal size run time on synthetic data ({sc}): {t:.1f} s (7 representations, 573 subjects)")
        res[sc] = (Res(out), idx, E, padded, emb)
    if "adv" in res:
        R, idx, E, padded, emb = res["adv"]
        check("Equal size log names the follow-up rule and its sha256", f"FOLLOW-UP RULE SHA256: {S.sha256_file(image_search.FOLLOWUP_RULE)}" in R.log)
        check("Equal size results.csv has the common columns", list(R.df.columns) == S.Out.COLS)
        check("Equal size leaves out the 4 padded subjects and the T2 rows: 573 subjects",
              "8 axial rows of 4 listed subjects removed" in R.log and "573 images = subjects" in R.log)
        reps = sorted(set(s.split("rep=")[1].split(";")[0] for s in R.df.setting if "rep=" in s))
        want = sorted(["egb-768", "egb-256", "eg2-768", "eg2-256", "medsiglip-1152", "medsiglip-768", "medsiglip-256",
                       "siglip2-1152", "siglip2-768", "siglip2-256", "untrained_all-768", "untrained_vision-768", "rawpix-1024"])
        check("Equal size has exactly the 13 representations of the rule", reps == want, str(reps))
        check("Equal size number of PCA fits = 2 models x 2 sizes x (5 sex + 5 x 6 age)", "PCA fits in this run: 140 " in R.log)
        k768 = R.get("sex", "medsiglip", "pca_components_kept_median", rep="medsiglip-768")
        k256 = R.get("age", "medsiglip", "pca_components_kept_median", rep="medsiglip-256")
        check("Equal size PCA '768' keeps only the directions the training fold has (fewer than 768, logged); '256' keeps 256",
              k768[2] < 768 and k768[1] > 256 and k256[1] == k256[2] == 256, f"768: {k768[1]:.0f} to {k768[2]:.0f}; 256: {k256[0]:.0f}")
        # (i) advantage
        for task in ("sex", "age"):
            m = "balanced_accuracy_difference" if task == "sex" else "mae_difference"
            d = R.get(task, "medsiglip-768", m, minus="egb-768")
            check(f"Equal size (i) strong 1152-d model against weak 768-d model, {task}: ADVANTAGE HOLDS AT EQUAL SIZE",
                  R.label(task, "medsiglip-768", minus="egb-768") == "ADVANTAGE HOLDS AT EQUAL SIZE" and (d[1] > 0 if task == "sex" else d[2] < 0),
                  f"difference {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]")
            d = R.get(task, "siglip2-768", m, minus="egb-768")
            check(f"Equal size (i) comparator without signal (secondary line), {task}: NOT SHOWN although the interval excludes 0 on the other side",
                  R.label(task, "siglip2-768", minus="egb-768") == "NOT SHOWN" and (d[2] < 0 if task == "sex" else d[1] > 0),
                  f"difference {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]")
        b1152 = R.get("sex", "medsiglip", "balanced_accuracy", rep="medsiglip-1152")[0]
        b768 = R.get("sex", "medsiglip", "balanced_accuracy", rep="medsiglip-768")[0]
        b256 = R.get("sex", "medsiglip", "balanced_accuracy", rep="medsiglip-256")[0]
        m256 = R.get("age", "medsiglip", "mae", rep="medsiglip-256")[0]
        mbase = R.get("age", "medsiglip", "mae_baseline_train_mean", rep="medsiglip-256")[0]
        check("Equal size (i) the planted signal survives the PCA to 768 and to 256", b768 > 0.9 and b256 > 0.9 and m256 < 0.5 * mbase,
              f"sex balanced accuracy 1152 / 768 / 256: {b1152:.3f} / {b768:.3f} / {b256:.3f}; age MAE at 256 {m256:.2f} against baseline {mbase:.2f}")
        ctrl = [R.get("sex", m, "balanced_accuracy", rep=f"{m}-768") for m in ("untrained_all", "untrained_vision")]
        # A development run of this check asked for "interval includes 0.5" and failed for one of the two
        # controls (0.546); 12 pure-noise draws through the linear-probe code gave balanced accuracies 0.451 to 0.552
        # (mean 0.509) and 3 of 12 subject-bootstrap intervals excluded 0.5: the interval of a cross-validated
        # probe does not carry the training variability. The check therefore uses a band, and says so.
        check("Equal size controls without signal: sex balanced accuracy within 0.08 of 0.5 (band, not the interval: see the note in the code)",
              all(abs(c[0] - 0.5) <= 0.08 for c in ctrl), str([f"{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]" for c in ctrl]))
        check("Equal size summary block has the four pre-set readings", R.log.count("EQUAL SIZE READING |") == 4)
        # independent values: native and truncated lines through the linear probes / truncation functions
        def probe_values(model, dim):
            d = S.drop_padded_axial(S.load_index(emb, "ixi"), padded, type("Q", (), {"say": staticmethod(lambda t: None)})(), "ixi")
            df, X, _ = S.load_emb(emb, "ixi", model, d)
            m = ((df["sequence"] == "T1") & (df["plane"] == "axial")).to_numpy()
            df, X = df[m].reset_index(drop=True), S.truncate(S.unit(X[m]), dim)
            subj = df["subject"].to_numpy()
            fold = S.folds_of(subj)
            ks, ka = df["sex"].notna().to_numpy(), df["age"].notna().to_numpy()
            pred, _ = S.cv_predict(X[ks], df["sex"].to_numpy()[ks], fold[ks], "cls")
            r1 = S.eval_classification(df["sex"].to_numpy()[ks], pred, subj[ks], ["F", "M"])
            age = df["age"].to_numpy(dtype=float)
            pred, base = S.cv_predict(X[ka], age[ka], fold[ka], "reg", subj=subj[ka])
            r2 = S.eval_regression(age[ka], pred, subj[ka], base)
            return r1["balanced_accuracy"], r2["mae"], (np.abs(age[ka] - pred), subj[ka]), r1
        vals = {}
        for model, dim in (("egb", 768), ("egb", 256), ("medsiglip", 1152)):
            ba, mae, err, r1 = probe_values(model, dim)
            vals[(model, dim)] = (err, r1)
            g1 = R.get("sex", model, "balanced_accuracy", rep=f"{model}-{dim}")
            g2 = R.get("age", model, "mae", rep=f"{model}-{dim}")
            check(f"Equal size {model}-{dim}: sex and age lines equal the linear probes / truncation code path (values and intervals)",
                  np.allclose(g1, ba, atol=1e-9) and np.allclose(g2, mae, atol=1e-9), f"sex {g1[0]:.4f} vs {ba[0]:.4f}; MAE {g2[0]:.4f} vs {mae[0]:.4f}")
        # paired MAE difference against an independent loop
        (ea, sa), (eb, sb) = vals[("medsiglip", 1152)][0], vals[("egb", 768)][0]
        assert list(sa) == list(sb)
        r = np.random.default_rng(20261219)
        o = np.argsort(sa)
        da = ea[o] - eb[o]
        bs = np.array([da[r.integers(0, len(da), len(da))].mean() for _ in range(2000)])
        g = R.get("age", "medsiglip-1152", "mae_difference", minus="egb-768")
        check("Equal size paired MAE difference (native line) equals an independent bootstrap loop",
              np.allclose(g, (da.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)), atol=1e-6), f"{g[0]:.4f} [{g[1]:.4f}, {g[2]:.4f}]")
        ra, rb = vals[("medsiglip", 1152)][1], vals[("egb", 768)][1]
        g = R.get("sex", "medsiglip-1152", "balanced_accuracy_difference", minus="egb-768")
        check("Equal size paired balanced-accuracy difference (native line) equals S.paired_boot_diff on the linear-probe predictions",
              np.allclose(g, S.paired_boot_diff(ra["_C"], ra["_subjects"], rb["_C"], rb["_subjects"])[:3], atol=1e-9))
    if "equal" in res:
        R = res["equal"][0]
        for task in ("sex", "age"):
            m = "balanced_accuracy_difference" if task == "sex" else "mae_difference"
            d = R.get(task, "medsiglip-768", m, minus="egb-768")
            check(f"Equal size (ii) equal models (same information, 1152-d rotated copy), {task}: NOT SHOWN",
                  R.label(task, "medsiglip-768", minus="egb-768") == "NOT SHOWN", f"difference {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]")
        say("   (ii) for information: the same content gives, sex balanced accuracy / age MAE: "
            + "; ".join(f"{rep} {R.get('sex', rep.split('-')[0], 'balanced_accuracy', rep=rep)[0]:.3f} / {R.get('age', rep.split('-')[0], 'mae', rep=rep)[0]:.2f}"
                        for rep in ("egb-768", "medsiglip-1152", "medsiglip-768", "egb-256", "medsiglip-256")))
    # (iii) PCA never sees held-out rows (in process, on the synthetic 'adv' data)
    if "adv" in res:
        R, idx, E, padded, emb = res["adv"]
        t1 = (idx["sequence"] == "T1").to_numpy() & ~idx["subject"].isin(padded).to_numpy() & (idx["sex"] != "").to_numpy()
        d = idx[t1].reset_index(drop=True)
        X = S.unit(E["medsiglip"][t1])
        subj = d["subject"].to_numpy()
        fold = S.folds_of(subj)
        rows = np.arange(len(d))
        calls = []
        equal_size.PCA_HOOK = lambda tag, where, fit, held: calls.append((tag, where, fit, held))
        red = equal_size.Reducer(X, subj, 256, "check|sex")
        p_sex = equal_size.cv_cls(red, rows, d["sex"].to_numpy(), fold, None)
        red = equal_size.Reducer(X, subj, 256, "check|age")
        age = d["age"].to_numpy(dtype=float)
        p_age, _, _ = equal_size.cv_reg(red, rows, age, fold)
        equal_size.PCA_HOOK = None
        outer = [c for c in calls if c[1].startswith("outer")]
        inner = [c for c in calls if c[1].startswith("inner")]
        check("Equal size (iii) PCA fits recorded: 5 (sex) + 5 outer and 25 inner (age)", len(outer) == 10 and len(inner) == 25, f"{len(outer)} outer, {len(inner)} inner")
        check("Equal size (iii) no PCA fit shares a row or a subject with the held-out rows it is applied to",
              all(not np.intersect1d(c[2], c[3]).size and not np.intersect1d(subj[c[2]], subj[c[3]]).size for c in calls))
        ok = True
        for tag, where, fit, held in outer:
            f = int(where[5:])
            ok &= set(held) == set(rows[fold == f]) and set(fit) == set(rows[fold != f])
        check("Equal size (iii) outer fits use exactly the training folds, applied to exactly the test fold", ok)
        ok = True
        for tag, where, fit, held in inner:
            f, g = (int(x) for x in where[5:].split("."))
            test_rows = set(rows[fold == f])
            inner_f = np.array([S.inner_fold_of(s) for s in subj])
            ok &= not (set(fit) & test_rows) and not (set(held) & test_rows)
            ok &= set(held) == set(rows[(fold != f) & (inner_f == g)]) and set(fit) == set(rows[(fold != f) & (inner_f != g)])
        check("Equal size (iii) inner fits (age) never see the outer test fold nor their own inner held-out fold", ok)
        # behaviour: changing the held-out rows does not change the fitted PCA
        fit = rows[fold != 0]
        P1 = equal_size.PCA(X, fit, 256)
        X2 = X.copy()
        X2[fold == 0] = unit(np.random.default_rng(1).normal(size=X2[fold == 0].shape)).astype(np.float32)
        P2 = equal_size.PCA(X2, fit, 256)
        check("Equal size (iii) the fitted PCA is unchanged when the test-fold rows are replaced by noise", np.array_equal(P1.Vt, P2.Vt) and np.array_equal(P1.mu, P2.mu))
        try:
            equal_size.Reducer(X, subj, 256, "leak")(rows[:100], rows[90:120], "outer0")
            check("Equal size (iii) the script stops if a PCA fit overlaps its held-out rows", False, "no error raised")
        except RuntimeError as e:
            check("Equal size (iii) the script stops if a PCA fit overlaps its held-out rows", "LEAK" in str(e))
        from sklearn.decomposition import PCA as SKPCA
        sk = SKPCA(n_components=256, svd_solver="full").fit(X[fit].astype(np.float64))
        check("Equal size PCA equals scikit-learn's PCA (up to the sign of each component)",
              np.allclose(np.abs(sk.transform(X[fold == 0].astype(np.float64))), np.abs(P1(X[fold == 0])), atol=1e-8))
        P3 = equal_size.PCA(X, fit, 768)
        check("Equal size PCA to 768 on a training fold keeps images - 1 components", P3.k == len(fit) - 1 == P3.rank, f"{P3.k} of {len(fit)} images")
        # identity reduction = the linear-probe functions, exactly
        red = equal_size.Reducer(X, subj, None)
        q_sex = equal_size.cv_cls(red, rows, d["sex"].to_numpy(), fold, None)
        q_age, q_base, q_al = equal_size.cv_reg(red, rows, age, fold)
        s_sex, _ = S.cv_predict(X, d["sex"].to_numpy(), fold, "cls")
        s_age, s_base = S.cv_predict(X, age, fold, "reg", subj=subj)
        check("Equal size probes without reduction are identical to the probes of linear_probes.py (predictions, baseline, chosen alphas)",
              np.array_equal(q_sex, s_sex) and np.array_equal(q_age, s_age) and np.array_equal(q_base, s_base)
              and list(q_al) == list(S.cv_predict.last_alphas))
        # the csv lines of the PCA settings equal this in-process computation
        r1 = S.eval_classification(d["sex"].to_numpy(), p_sex, subj, ["F", "M"])
        g = R.get("sex", "medsiglip", "balanced_accuracy", rep="medsiglip-256")
        check("Equal size: the logged PCA-256 sex line equals the audited in-process computation", np.allclose(g, r1["balanced_accuracy"], atol=1e-9))
    # refusal
    if "adv" in res:
        out = os.path.join(root, "out_size_adv")
        before = open(os.path.join(out, "run.log")).read()
        rc2, _, _, se2 = run("equal_size.py", res["adv"][4], out, os.path.join(root, "prepare_size_adv_synthetic.log"))
        check("Equal size refuses a second run into the same folder and leaves the log untouched", rc2 == 2 and "REFUSED" in se2
              and open(os.path.join(out, "run.log")).read() == before, f"exit {rc2}")
    # end to end on the synthetic emb-dir of the earlier checks: equal size must reproduce linear probes / truncation lines
    old_emb, old_out = os.path.join(RES, "synthetic_emb"), os.path.join(RES, "synthetic_out_v4")
    if os.path.isdir(old_emb) and os.path.exists(os.path.join(old_out, "linear_probes", "results.csv")):
        out = os.path.join(root, "out_size_oldsynthetic")
        rc, t, so, se = run("equal_size.py", old_emb, out, os.path.join(old_out, "prepare_ixi_synthetic.log"),
                            ["--compare-csv", os.path.join(old_out, "linear_probes", "results.csv"), os.path.join(old_out, "truncation", "results.csv")])
        check("Equal size runs on the synthetic emb-dir of the main-study checks", rc == 0, f"exit {rc}, {t:.1f} s" + (f"; stderr: {se[-300:]}" if rc else ""))
        if rc == 0:
            log = open(os.path.join(out, "run.log")).read()
            same, diff = log.count("-> SAME"), log.count("-> DIFFERENT")
            check("Equal size reproduces the sex and age lines of the synthetic linear probes (native) and truncation (256) runs exactly", same >= 16 and diff == 0, f"{same} the same, {diff} different")
    else:
        say("   (earlier synthetic emb-dir not found: linear probes / truncation reproduction not checked)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(RES, "synthetic_check_search_size"), help="folder for the synthetic emb-dirs and outputs")
    ap.add_argument("--log", default=os.path.join(RES, "synthetic_check_search_size.log"))
    a = ap.parse_args()
    if "synthetic" not in os.path.abspath(a.root).lower():
        raise SystemExit("--root must contain 'synthetic'")
    log, v = a.log, 1
    while os.path.exists(log):
        v += 1
        log = a.log[:-4] + f"_v{v}.log"
    root = a.root if v == 1 else f"{a.root}_v{v}"
    if os.path.exists(root):
        raise SystemExit(f"{root} exists")
    os.makedirs(root)
    say(f"SYNTHETIC CHECK of image_search.py and equal_size.py - NOT A RESULT. {time.strftime('%Y-%m-%dT%H:%M:%S')}")
    say(f"follow-up rule sha256 {S.sha256_file(image_search.FOLLOWUP_RULE)}")
    say(f"image_search.py sha256 {S.sha256_file(image_search.__file__)}")
    say(f"equal_size.py sha256 {S.sha256_file(equal_size.__file__)}")
    say(f"synthetic data and outputs: {root}")
    say("=== Image search ===")
    safe("Image search checks", lambda: checks_search(root))
    say("=== Equal size ===")
    safe("Equal size checks", lambda: checks_size(root))
    say(f"SUMMARY: {sum(l.startswith('PASS') for l in lines)} PASS, {n_fail} FAIL")
    with open(log, "x") as f:
        f.write("\n".join(lines) + "\n")
    print(f"log: {log}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
