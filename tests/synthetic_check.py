"""Test of the main analysis scripts on SYNTHETIC embeddings (rule K7). NOT A RESULT.

Runs mri_literacy.py, linear_probes.py, processing_sensitivity.py, truncation.py and cardiac.py on <out>/synthetic_emb (output <out>/synthetic_out_v4/<e>; <out> = MRI_EVAL_OUT_DIR),
then checks that every planted effect of make_synthetic.py is recovered with the right
reading, that nulls stay null, that intervals contain planted values, that a second run is
refused and that missing models / datasets are reported as MISSING. Writes
<out>/synthetic_check_v4.log with one PASS / FAIL line per check.
Never touches <out>/emb.
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from embeddinggemma_mri import linear_probes

HERE = os.path.dirname(os.path.abspath(__file__))
EMB = os.path.join(S.OUT_DIR, "synthetic_emb")
OUT = os.path.join(S.OUT_DIR, "synthetic_out_v4")
LOG = os.path.join(S.OUT_DIR, "synthetic_check_v4.log")
EXPS = ["mri_literacy", "linear_probes", "processing_sensitivity", "truncation", "cardiac"]
lines, n_fail = [], 0


def say(t=""):
    print(t, flush=True)
    lines.append(t)


def check(name, ok, detail=""):
    global n_fail
    ok = bool(ok)
    n_fail += (not ok)
    say(f"{'PASS' if ok else 'FAIL'} | {name}" + (f" | {detail}" if detail else ""))


PLOG = os.path.join(OUT, "prepare_ixi_synthetic.log")  # small made-up preparation log (addendum C1)
PADDED = []


def run(script, emb, out, plog=None):
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "embeddinggemma_mri." + script.removesuffix(".py"), "--emb-dir", emb, "--out", out, "--prepare-log", plog or PLOG],
                       capture_output=True, text=True)
    return p.returncode, time.time() - t, p.stdout, p.stderr


class Res:
    def __init__(self, exp):
        self.df = pd.read_csv(os.path.join(OUT, exp, "results.csv"), dtype=str, keep_default_na=False)
        self.log = open(os.path.join(OUT, exp, "run.log")).read()

    def rows(self, task, model, setting, metric):
        d = self.df
        return d[(d.task == task) & (d.model == model) & (d.setting == setting) & (d.metric == metric)]

    def get(self, task, model, setting, metric):
        r = self.rows(task, model, setting, metric)
        if len(r) != 1:
            raise KeyError(f"{len(r)} rows for {task} | {model} | {setting} | {metric}")
        r = r.iloc[0]
        f = lambda x: float(x) if x not in ("", "nan") else float("nan")
        return f(r.value), f(r.ci_low), f(r.ci_high)

    def label(self, task, model, setting):
        r = self.rows(task, model, setting, "reading")
        return " || ".join(r.value) if len(r) else "<no reading>"


def safe(name, fn):
    try:
        fn()
    except Exception as e:  # a crashed check is a failed check
        check(name, False, f"check could not be evaluated: {type(e).__name__}: {e}")


TOLP = 0.01  # planted fractions were fixed on all 577 subjects; 4 are now left out (C1)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def inside(v, lo, hi, tol=1e-9):
    return lo - tol <= v <= hi + tol


def main():
    if not os.path.isdir(EMB):
        raise SystemExit("run make_synthetic.py first")
    os.makedirs(OUT, exist_ok=True)
    planted = json.load(open(os.path.join(EMB, "planted.json")))
    say("SYNTHETIC CODE TEST of the main analysis scripts - NOT A RESULT. No real embedding is read.")
    say(f"rule {S.RULE_PATH} sha256 {S.sha256_file(S.RULE_PATH)}")
    say(f"synthetic emb-dir {EMB}; outputs {OUT}; started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    subs = sorted(set(pd.read_csv(os.path.join(EMB, "ixi__index.csv"), dtype=str)["subject"]))
    PADDED.extend(sorted(np.random.default_rng(4).choice(subs, size=4, replace=False).tolist()))
    if not os.path.exists(PLOG):
        with open(PLOG, "w") as f:
            f.write("SYNTHETIC made-up image-preparation log for the code test (addendum C1). NOT A RESULT.\n")
            for x in subs[:6]:
                f.write(f"  CROP EXCEPTION {x}_T2_coronal: S axis FOV 162.5 mm -> zero padded\n  CROP EXCEPTION {x}_PD_sagittal: S axis FOV 162.5 mm -> zero padded\n")
            for x in PADDED:
                f.write(f"  CROP EXCEPTION {x}_T1_axial: S axis FOV 168.0 mm -> zero padded\n  CROP EXCEPTION {x}_T1_coronal: S axis FOV 168.0 mm -> zero padded\n")
    say(f"made-up preparation log {PLOG}: padded T1 axial subjects {PADDED}")
    say("--- runs")
    hashes = {}
    for e in EXPS:
        o = os.path.join(OUT, e)
        if os.path.exists(os.path.join(o, "run.log")):
            say(f"{e}: output already present, not re-run (run time in its run.log)")
        else:
            rc, dt, so, se = run(f"{e}.py", EMB, o)
            say(f"RUN TIME {e}.py on the synthetic set: {dt:.1f} s (exit code {rc})")
            if rc != 0:
                say(se[-2000:])
        ok = os.path.exists(os.path.join(o, "run.log")) and os.path.exists(os.path.join(o, "results.csv"))
        check(f"{e}: run.log and results.csv written", ok)
        if ok:
            hashes[e] = (S.sha256_file(os.path.join(o, "run.log")), S.sha256_file(os.path.join(o, "results.csv")))
    R = {e: Res(e) for e in EXPS if e in hashes}

    say("--- general")
    for e, r in R.items():
        head = r.log.splitlines()[:2]
        head = r.log.splitlines()[:8]
        check(f"{e}: log prints addendum 3 and its sha256 (C1 c)", head[6].startswith("ADDENDUM 3 FILE: ") and head[7] == f"ADDENDUM 3 SHA256: {S.sha256_file(S.ADDENDUM3_PATH)}")
        check(f"{e}: log starts with the rule file, both addenda and the three sha256",
              head[0].startswith("RULE FILE: ") and head[1] == f"RULE SHA256: {S.sha256_file(S.RULE_PATH)}"
              and head[2].startswith("ADDENDUM FILE: ") and head[3] == f"ADDENDUM SHA256: {S.sha256_file(S.ADDENDUM_PATH)}"
              and head[4].startswith("ADDENDUM 2 FILE: ") and head[5] == f"ADDENDUM 2 SHA256: {S.sha256_file(S.ADDENDUM2_PATH)}")
        check(f"{e}: log states RIDGE_STANDARDISE=True (A1)", "RIDGE_STANDARDISE=True" in r.log)
        check(f"{e}: results.csv columns", list(r.df.columns) == S.Out.COLS, f"{len(r.df)} rows")
    for e in R:
        rc, dt, so, se = run(f"{e}.py", EMB, os.path.join(OUT, e))
        same = hashes[e] == (S.sha256_file(os.path.join(OUT, e, "run.log")), S.sha256_file(os.path.join(OUT, e, "results.csv")))
        check(f"{e}: second run refused, files unchanged", rc == 2 and "REFUSED" in se and same, f"exit code {rc}")

    # ------------------------------------------------------------------ MRI literacy
    say("--- MRI literacy, zero-shot and few-shot")
    r = R["mri_literacy"]
    ax = "slice=axial;role=primary;template=mean"
    pl = "sequence=T1;role=primary;template=mean"

    def literacy_checks():
        v, lo, hi = r.get("zero-shot sequence", "egb", ax, "accuracy")
        check("MRI literacy egb sequence: planted accuracy 1.0 recovered, STRONG", close(v, planted["egb"]["zs_sequence_axial_acc_mean"]) and r.label("zero-shot sequence", "egb", ax) == "STRONG", f"{v:.4f}")
        check("MRI literacy egb plane: STRONG", r.label("zero-shot plane", "egb", pl) == "STRONG")
        d_ = r.df
        check("C1 (a) MRI literacy: no coronal / sagittal repeat; those slices only in the T1 plane task", not d_.setting.str.contains("coronal|sagittal|supplement").any() and len(r.rows("zero-shot plane", "egb", pl, "accuracy")) == 1)
        check("C1 (b) MRI literacy: the 4 listed subjects are printed and left out of the axial tasks (573 subjects)", str(PADDED) in r.log and r.rows("zero-shot sequence", "egb", ax, "accuracy").iloc[0].n == "573" and "12 axial rows of 4 listed subjects removed" in r.log)
        check("C1 (b) MRI literacy plane task: 577 subjects, the 4 padded T1 axial slices removed (1727 images)", r.rows("zero-shot plane", "egb", pl, "accuracy").iloc[0].n == "577" and "1727 images" in r.log)
        probes_df = R["linear_probes"].df
        check("C1 (a, b) linear probes: axial configurations only, 573 subjects", not probes_df.setting.str.contains("coronal|sagittal|supplement").any() and R["linear_probes"].rows("site", "egb", "sequence=T1;slice=axial;role=primary;eval=cv5", "balanced_accuracy").iloc[0].n == "573" and str(PADDED) in R["linear_probes"].log)
        check("Linear probes print the number of matched sets and the low-power sentence below 60 sets only", "F3 matched3: number of matched sets = " in R["linear_probes"].log and "low power: only strong site signal can exceed the permutation range" in [l for l in R["linear_probes"].log.splitlines() if l.startswith("F3 matched3: number")][0] and "low power" not in [l for l in R["linear_probes"].log.splitlines() if l.startswith("F3 matched2: number")][0],
              " | ".join(l for l in R["linear_probes"].log.splitlines() if l.startswith("F3 matched") and "number of matched sets" in l)[:300])
        check("C1 (b) processing sensitivity: ixi_processing leaves the listed subjects out; truncation uses 573 subjects", "ADDENDUM C1: ixi_processing:" in R["processing_sensitivity"].log and str(PADDED) in R["truncation"].log)
        shutil.rmtree(os.path.join(OUT, "nolog_mri_literacy"), ignore_errors=True)
        rc_, _, so_, se_ = run("mri_literacy.py", EMB, os.path.join(OUT, "nolog_mri_literacy"), plog=os.path.join(OUT, "does_not_exist.log"))
        check("C1 (b): a missing preparation log stops the script with an error", rc_ == 1 and "ERROR: image-preparation log" in so_ and not os.path.exists(os.path.join(OUT, "nolog_mri_literacy", "results.csv")), f"exit code {rc_}")
        v, lo, hi = r.get("zero-shot sequence", "eg2", ax, "accuracy")
        check("MRI literacy eg2 sequence (no information planted): BELOW BASELINE (null stays null)", r.label("zero-shot sequence", "eg2", ax) == "BELOW BASELINE", f"{v:.4f} [{lo:.4f}, {hi:.4f}]")
        v, lo, hi = r.get("zero-shot plane", "eg2", pl, "accuracy")
        p = planted["eg2"]["zs_plane_T1_acc_mean"]
        check("MRI literacy eg2 plane: planted accuracy recovered, in the interval, ABOVE BASELINE", close(v, p, TOLP) and inside(p, lo, hi) and r.label("zero-shot plane", "eg2", pl) == "ABOVE BASELINE", f"planted {p:.4f}, got {v:.4f} [{lo:.4f}, {hi:.4f}]")
        accs = [r.get("zero-shot sequence", "medsiglip", f"slice=axial;role=primary;template={t}", "accuracy")[0] for t in range(5)]
        pa = planted["medsiglip"]["zs_sequence_axial_acc_per_template"]
        check("MRI literacy medsiglip sequence: planted accuracy of every template recovered (template 4 has T2 / PD exchanged)", np.allclose(accs, pa, atol=TOLP), f"planted {np.round(pa, 4).tolist()}, got {np.round(accs, 4).tolist()}")
        v, lo, hi = r.get("zero-shot sequence", "medsiglip", ax, "accuracy")
        p = planted["medsiglip"]["zs_sequence_axial_acc_mean"]
        check("MRI literacy medsiglip sequence: mean over templates = planted, in the interval, ABOVE BASELINE", close(v, p, TOLP) and inside(p, lo, hi) and r.label("zero-shot sequence", "medsiglip", ax) == "ABOVE BASELINE", f"planted {p:.4f}, got {v:.4f} [{lo:.4f}, {hi:.4f}]")
        b = r.get("zero-shot sequence", "medsiglip", "slice=axial;role=primary;template=best", "accuracy")[0]
        w = r.get("zero-shot sequence", "medsiglip", "slice=axial;role=primary;template=worst", "accuracy")[0]
        check("MRI literacy medsiglip sequence: best / worst template = planted", close(b, max(pa), TOLP) and close(w, min(pa), TOLP), f"best {b:.4f} worst {w:.4f}")
        v, lo, hi = r.get("zero-shot plane", "medsiglip", pl, "accuracy")
        check("MRI literacy medsiglip plane: planted 0.95 recovered, STRONG", close(v, planted["medsiglip"]["zs_plane_T1_acc_mean"], TOLP) and r.label("zero-shot plane", "medsiglip", pl) == "STRONG", f"{v:.4f} [{lo:.4f}, {hi:.4f}]")
        v = r.get("zero-shot sequence", "siglip2", ax, "accuracy")[0]
        f = r.get("few-shot sequence", "siglip2", "slice=axial;role=primary;k=20", "accuracy")[0]
        check("MRI literacy siglip2 sequence: text side always wrong (accuracy 0, BELOW BASELINE) while the few-shot probe is high", close(v, 0) and r.label("zero-shot sequence", "siglip2", ax) == "BELOW BASELINE" and f > 0.95, f"zero-shot {v:.4f}, few-shot k=20 {f:.4f}")
        check("MRI literacy untrained_all (unrelated text): BELOW BASELINE for sequence and plane (null)", r.label("zero-shot sequence", "untrained_all", ax) == "BELOW BASELINE" and r.label("zero-shot plane", "untrained_all", pl) == "BELOW BASELINE")
        v, lo, hi = r.get("zero-shot modality", "eg2", ax, "frac_called_mri")
        p = planted["eg2"]["zs_modality_axial_frac_mri"]
        check("MRI literacy eg2 modality: planted fraction called MRI recovered, in the interval", close(v, p, TOLP) and inside(p, lo, hi), f"planted {p:.4f}, got {v:.4f} [{lo:.4f}, {hi:.4f}]")
        check("MRI literacy egb modality: fraction called MRI 1.0", close(r.get("zero-shot modality", "egb", ax, "frac_called_mri")[0], 1.0))
        f1 = r.get("few-shot sequence", "egb", "slice=axial;role=primary;k=1", "accuracy")[0]
        f20 = r.get("few-shot sequence", "egb", "slice=axial;role=primary;k=20", "accuracy")[0]
        check("Few-shot MRI literacy egb sequence: curve rises to >= 0.95 at k = 20", f20 >= 0.95 and f20 >= f1, f"k=1 {f1:.4f}, k=20 {f20:.4f}")
        for m in ("eg2", "untrained_all", "rawpix"):
            v, lo, hi = r.get("few-shot sequence", m, "slice=axial;role=primary;k=20", "accuracy")
            check(f"Few-shot MRI literacy {m} sequence (nothing planted): at chance at k = 20 (null)", abs(v - 1 / 3) < 0.02, f"{v:.4f} [{lo:.4f}, {hi:.4f}]")
        check("MRI literacy controls without text file reported, not an error", "MISSING: text__rawpix.npz" in r.log and "MISSING: text__untrained_vision.npz" in r.log)

    safe("MRI literacy checks", literacy_checks)

    # ------------------------------------------------------------------ Linear probes
    say("--- Linear probes")
    r = R["linear_probes"]
    cfg = "sequence=T1;slice=axial;role=primary"

    def probe_checks():
        m3, m2 = f"{cfg};subset=matched3", f"{cfg};subset=matched2"
        check("Linear probes egb (strong site signal): ENCODES SITE on the matched subset (3 sites) and Guys vs HH", r.label("site matched3", "egb", m3) == "ENCODES SITE" and r.label("site matched2", "egb", m2) == "ENCODES SITE")
        check("Linear probes egb, T2 check configuration: ENCODES SITE", r.label("site matched3", "egb", "sequence=T2;slice=axial;role=check_T2;subset=matched3") == "ENCODES SITE")
        for m in ("medsiglip", "eg2", "siglip2"):
            v = r.get("site matched3", m, f"{cfg};eval=cv5;subset=matched3", "balanced_accuracy")
            check(f"Linear probes {m} (site not above the controls): ONLY AS MUCH AS RAW PIXELS", r.label("site matched3", m, m3) == "ONLY AS MUCH AS RAW PIXELS", f"matched balanced accuracy {v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        full = r.get("site", "eg2", f"{cfg};eval=cv5", "balanced_accuracy")
        mat = r.get("site matched3", "eg2", f"{cfg};eval=cv5;subset=matched3", "balanced_accuracy")
        check("Linear probes eg2 (age only, IOP younger): site decodable on all subjects, gone on the matched subset", full[1] > 1 / 3 and not mat[1] > 1 / 3, f"all {full[0]:.4f} [{full[1]:.4f}, {full[2]:.4f}], matched {mat[0]:.4f} [{mat[1]:.4f}, {mat[2]:.4f}]")
        sc = f"{cfg};siteA=Guys;siteB=HH"
        d = r.get("shortcut", "egb", sc, "drop_balanced_minus_confounded")
        check("Linear probes egb (weak sex, strong site): SHORTCUT TAKEN", r.label("shortcut", "egb", sc) == "SHORTCUT TAKEN" and d[1] > 0, f"drop {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]")
        for m in ("siglip2", "eg2"):
            d = r.get("shortcut", m, sc, "drop_balanced_minus_confounded")
            check(f"Linear probes {m} (no site signal, strong sex): shortcut NOT taken (null)", r.label("shortcut", m, sc).startswith("NO SHORTCUT SHOWN") and inside(0.0, d[1], d[2]), f"drop {d[0]:.4f} [{d[1]:.4f}, {d[2]:.4f}]")
        e = r.get("text-side eta2", "egb", f"{cfg};template=mean", "eta_squared_margin_by_site")
        check("Linear probes egb (sequence strength differs by site): eta squared > 0.14, 'zero-shot scores shift with the scanner site'", e[0] > 0.14 and r.label("text-side eta2", "egb", f"{cfg};template=mean") == "zero-shot scores shift with the scanner site", f"{e[0]:.4f} [{e[1]:.4f}, {e[2]:.4f}]")
        for m in ("medsiglip", "siglip2"):
            e = r.get("text-side eta2", m, f"{cfg};template=mean", "eta_squared_margin_by_site")
            check(f"Linear probes {m} (same strength at every site): eta squared small, no label (null)", e[0] < 0.05 and r.label("text-side eta2", m, f"{cfg};template=mean") == "eta squared not above 0.14", f"{e[0]:.4f} [{e[1]:.4f}, {e[2]:.4f}]")
        v = r.get("sex", "siglip2", f"{cfg};eval=cv5", "balanced_accuracy")
        check("Linear probes siglip2 sex (planted strong): balanced accuracy > 0.95", v[0] > 0.95, f"{v[0]:.4f}")
        v = r.get("sex", "untrained_all", f"{cfg};eval=cv5", "balanced_accuracy")
        check("Linear probes untrained_all sex (nothing planted): interval contains 0.5 (null)", inside(0.5, v[1], v[2]), f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        v = r.get("age", "eg2", f"{cfg};eval=cv5", "r2")
        check("Linear probes eg2 age (planted strong): R2 > 0.9", v[0] > 0.9, f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        v = r.get("age", "siglip2", f"{cfg};eval=cv5", "r2")
        ma = r.get("age", "siglip2", f"{cfg};eval=cv5", "mae")
        mb = r.get("age", "siglip2", f"{cfg};eval=cv5", "mae_baseline_train_mean")
        check("Linear probes siglip2 age (nothing planted): R2 about 0, MAE = baseline within its interval (null)", abs(v[0]) < 0.05 and inside(mb[0], ma[1], ma[2]), f"R2 {v[0]:.4f}, MAE {ma[0]:.2f} [{ma[1]:.2f}, {ma[2]:.2f}], baseline {mb[0]:.2f}")
        # builders, tested directly on the synthetic index
        idx = S.load_index(EMB, "ixi")
        d = idx[(idx["sequence"] == "T1") & (idx["plane"] == "axial")]
        tbl = linear_probes.subject_table(d)
        known = tbl[tbl["sex"].notna() & tbl["age"].notna()]
        check("synthetic index: 577 subjects, sites 319 / 185 / 73, about 3 % without sex / age", len(tbl) == 577 and tbl["site"].value_counts().to_dict() == {"Guys": 319, "HH": 185, "IOP": 73} and len(known) == 560, f"known {len(known)}")
        chosen, tab, sf, sid = S.matched_subset(known, ["Guys", "HH", "IOP"])
        check("B2 matched-set ids: every set has one subject per site", all(sorted(site_of_[x] for x in chosen if sid[x] == g) == ["Guys", "HH", "IOP"] for g in set(sid.values())) if (site_of_ := dict(zip(known["subject"], known["site"]))) else False, f"{len(set(sid.values()))} sets")
        for m in ("eg2", "siglip2", "untrained_all", "egb"):
            ob = r.get("site matched3", m, f"{cfg};eval=cv5;subset=matched3", "balanced_accuracy")
            ch = r.get("site matched3", m, f"{cfg};eval=cv5;subset=matched3", "permutation_chance_balanced_accuracy")
            if m in ("eg2", "siglip2"):
                check(f"B2 {m} (no site signal): observed matched-subset value inside the permutation chance range (null)", inside(ob[0], ch[1], ch[2]), f"observed {ob[0]:.4f}, chance {ch[0]:.4f} [{ch[1]:.4f}, {ch[2]:.4f}]")
            else:
                check(f"B2 {m} (site signal planted, {'weak' if m != 'egb' else 'strong'}): observed above the permutation chance range", ob[0] > ch[2], f"observed {ob[0]:.4f}, chance {ch[0]:.4f} [{ch[1]:.4f}, {ch[2]:.4f}]")
        al = r.get("age", "siglip2", f"{cfg};eval=cv5", "ridge_alpha_chosen_median")
        al2 = r.get("age", "eg2", f"{cfg};eval=cv5", "ridge_alpha_chosen_median")
        check("B1 chosen alphas logged; no-signal model takes a large penalty, planted-age model a small one", "ridge alpha chosen by inner cross-validation" in r.log and al[0] >= 1e3 and al2[0] <= 100, f"siglip2 median alpha {al[0]:.0f}, eg2 {al2[0]:.0f}")
        Xu = np.random.default_rng(1).normal(size=(60, 20)); yu = Xu[:, 0] * 3 + 50; su = np.array([f"s{i}" for i in range(60)])
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler
        sc_ = StandardScaler().fit(Xu[:40])
        ref = Ridge(alpha=10.0).fit(sc_.transform(Xu[:40]), yu[:40]).predict(sc_.transform(Xu[40:]))
        check("B1 unit: SVD ridge path equals scikit-learn Ridge on standardised features", np.allclose(S._ridge_path(Xu[:40], yu[:40], Xu[40:], [10.0])[0], ref, atol=1e-8))
        site_of = dict(zip(known["subject"], known["site"]))
        per = pd.DataFrame({"fold": [sf[x] for x in chosen], "site": [site_of[x] for x in chosen]}).groupby(["fold", "site"]).size().unstack("site")
        check("A2 matched-set folds: every fold holds the same number of subjects of each site (training folds exactly balanced)", bool((per.nunique(axis=1) == 1).all()) and set(sf) == set(chosen), f"sets per fold {per.iloc[:, 0].tolist()}")
        ch2, _, sf2, _ = S.matched_subset(known[known["site"].isin(["Guys", "HH"])], ["Guys", "HH"])
        per2 = pd.DataFrame({"fold": [sf2[x] for x in ch2], "site": [site_of[x] for x in ch2]}).groupby(["fold", "site"]).size().unstack("site")
        check("A2 two-site version: matched pairs stay together", bool((per2.nunique(axis=1) == 1).all()), f"pairs per fold {per2.iloc[:, 0].tolist()}")
        mat_ = r.get("site matched3", "eg2", f"{cfg};eval=cv5;subset=matched3", "balanced_accuracy")
        check("A2 eg2 (age-encoding, no site signal): matched-subset site probe no longer pushed below chance (interval reaches 1/3)", mat_[2] >= 1 / 3, f"{mat_[0]:.4f} [{mat_[1]:.4f}, {mat_[2]:.4f}] (was 0.1852 [0.1178, 0.2597] with subject folds)")
        eg_ = r.get("site matched3", "egb", f"{cfg};eval=cv5;subset=matched3", "balanced_accuracy")
        check("A2 egb (pure site signal): still detected on the matched subset", eg_[0] > 0.95 and r.label("site matched3", "egb", m3) == "ENCODES SITE", f"{eg_[0]:.4f} [{eg_[1]:.4f}, {eg_[2]:.4f}]")
        k = known[known["subject"].isin(chosen)].copy()
        k["decade"] = S.age_decade(k["age"])
        ct = k.groupby(["sex", "decade", "site"]).size().unstack("site").fillna(0)
        chosen2, _, _, _ = S.matched_subset(known, ["Guys", "HH", "IOP"])
        check("F3 matched subset: equal number per site in every sex x decade stratum, reproducible", bool((ct.nunique(axis=1) == 1).all()) and chosen == chosen2 and len(chosen) > 0, f"{len(chosen)} subjects, {len(chosen) // 3} per site")
        folds = {s: S.fold_of(s) for s in tbl["subject"]}
        cnt = np.bincount(list(folds.values()), minlength=5)
        check("5 folds by hash of the subject id: all used, deterministic", cnt.min() > 0 and folds == {s: S.fold_of(s) for s in tbl["subject"]}, f"sizes {cnt.tolist()}")
        plans = linear_probes.shortcut_samples(tbl, folds, "Guys", "HH")
        ok = True
        for p in plans:
            c, b, t = p["n"]
            ok &= c["Guys_M"] == 9 * c["Guys_F"] and c["HH_F"] == 9 * c["HH_M"] and c["Guys_M"] == c["HH_F"]
            ok &= t["Guys_F"] == 9 * t["Guys_M"] and t["HH_M"] == 9 * t["HH_F"]
            ok &= len(set(b.values())) == 1
            ok &= not (set(p["conf"]) | set(p["bal"])) & set(p["rev"])
        check("shortcut samples: 90:10 at both sites, reversed in the test sample, balanced sample 50:50, no subject in training and test", ok, f"fold 0: {plans[0]['n']}")

    safe("Linear probes checks", probe_checks)

    # ------------------------------------------------------------------ Processing sensitivity
    say("--- Processing sensitivity")
    r = R["processing_sensitivity"]

    def sensitivity_checks():
        from embeddinggemma_mri.processing_sensitivity import sensitivity_reading
        for ds in ("mrart", "ixi_processing"):
            b = r.get("between-subject distance", "egb", f"dataset={ds}", "median_cosine_distance")
            check(f"Processing sensitivity {ds} egb: between-subject yardstick = planted {planted['_beta']} (same site only; other-site pairs would be far larger)", abs(b[0] - planted["_beta"]) < 0.01, f"{b[0]:.4f}")
            pf = planted["egb"][f"processing_{ds}_fraction"]
            for v, f in pf.items():
                st_ = f"dataset={ds};variant={v}"
                got = r.get("patients apart", "egb", st_, "fraction_of_between_subject_distance")
                lab = r.label("patients apart", "egb", st_)
                if v == "win_5_95":
                    ch = r.get("zero-shot change plane", "egb", st_, "fraction_predictions_changed")
                    cs = r.get("zero-shot change sequence", "egb", st_, "fraction_predictions_changed")
                    pc = planted["egb"][f"processing_{ds}_plane_change"][v]
                    check(f"Processing sensitivity {ds} egb {v}: LARGE; planted share of changed plane predictions {pc:.2f} recovered, sequence predictions unchanged", lab == "LARGE" and close(ch[0], pc, TOLP) and inside(pc, ch[1], ch[2]) and close(cs[0], 0), f"plane change {ch[0]:.4f} [{ch[1]:.4f}, {ch[2]:.4f}]; {got[0]:.4f} patients apart")
                    continue
                check(f"Processing sensitivity {ds} egb {v}: planted {f} patients apart -> {sensitivity_reading(f)}, in the interval", lab == sensitivity_reading(f) and inside(f, got[1], got[2]), f"got {got[0]:.4f} [{got[1]:.4f}, {got[2]:.4f}] {lab}")
            labs = [r.label("patients apart", "eg2", f"dataset={ds};variant={v}") for v in pf]
            got = [r.get("patients apart", "eg2", f"dataset={ds};variant={v}", "fraction_of_between_subject_distance") for v in pf]
            check(f"Processing sensitivity {ds} eg2: every variant planted at 0.05 -> all NEGLIGIBLE, 0.05 in every interval", all(l == "NEGLIGIBLE" for l in labs) and all(inside(0.05, g[1], g[2]) for g in got), f"range {min(g[0] for g in got):.4f} to {max(g[0] for g in got):.4f}")
            a = r.get("probe variant vs original", "egb", f"dataset={ds};variant=rigid_o5", "accuracy")
            check(f"Processing sensitivity {ds} egb rigid_o5 (tiny shift in ONE shared direction): NEGLIGIBLE distance but the probe finds it", a[0] > 0.95, f"probe accuracy {a[0]:.4f}")
            a = r.get("probe variant vs original", "egb", f"dataset={ds};variant=rigid_o3", "accuracy")
            check(f"Processing sensitivity {ds} egb rigid_o3 (tiny shift in a random direction per image): probe at chance (null)", inside(0.5, a[1], a[2]), f"probe accuracy {a[0]:.4f} [{a[1]:.4f}, {a[2]:.4f}]")
            ch = r.get("zero-shot change plane", "egb", f"dataset={ds};variant=jpeg50", "fraction_predictions_changed")
            check(f"Processing sensitivity {ds} egb jpeg50: no zero-shot prediction changes (null)", close(ch[0], 0))

    safe("Processing sensitivity checks", sensitivity_checks)

    # ------------------------------------------------------------------ Truncation
    say("--- Truncation")
    r = R["truncation"]

    def truncation_checks():
        cmp_ = "slice=axial;role=primary;template=mean;compare=256_vs_768"
        lab = r.label("zero-shot sequence", "egb", cmp_)
        check("Truncation egb zero-shot sequence (T2 / PD difference planted in dimensions 512-767): T2 and PD lose, T1 does not", "LOSES [recall[T2]]" in lab and "LOSES [recall[PD]]" in lab and "NO LOSS SHOWN [recall[T1]]" in lab and "LOSES [accuracy]" in lab, lab)
        lab = r.label("few-shot sequence", "egb", "slice=axial;role=primary;k=20;compare=256_vs_768")
        fs = {c: (r.get("few-shot sequence", "egb", "dim=768;slice=axial;role=primary;k=20", f"recall[{c}]")[0],
                  r.get("few-shot sequence", "egb", "dim=256;slice=axial;role=primary;k=20", f"recall[{c}]")) for c in ("T1", "T2", "PD")}
        check("Truncation egb few-shot sequence k = 20: T2 and PD lose (drop > 0.3), T1 stays within 0.01 of its value at 768",
              "LOSES [recall[T2]]" in lab and "LOSES [recall[PD]]" in lab and fs["T2"][0] - fs["T2"][1][0] > 0.3 and fs["PD"][0] - fs["PD"][1][0] > 0.3
              and fs["T1"][0] - fs["T1"][1][0] < 0.01,
              "; ".join(f"{c}: 768 {v[0]:.4f}, 256 {v[1][0]:.4f} [{v[1][1]:.4f}, {v[1][2]:.4f}]" for c, v in fs.items())
              + ("; NOTE: T1 is also labelled LOSES by the literal rule (interval at 256 below the ceiling value 1.0 at 768, a drop of under 0.01)" if "LOSES [recall[T1]]" in lab.replace("NO LOSS SHOWN [", "") else ""))
        v512 = r.get("zero-shot sequence", "egb", "dim=512;slice=axial;role=primary;template=mean", "accuracy")[0]
        check("Truncation egb zero-shot sequence: already lost at 512 (reported, the reading compares 256 with 768)", v512 < 0.75, f"512: {v512:.4f}")
        lab = r.label("zero-shot plane", "egb", "sequence=T1;role=primary;template=mean;compare=256_vs_768")
        check("Truncation egb zero-shot plane (planted in dimensions 0-255): no class loses (null)", "LOSES [" not in lab.replace("NO LOSS SHOWN [", ""), lab)
        lab = r.label("site", "egb", "sequence=T1;slice=axial;role=primary;eval=cv5;compare=256_vs_768")
        check("Truncation egb site probe: no loss (null)", "LOSES [" not in lab.replace("NO LOSS SHOWN [", ""), lab)
        lab = r.label("zero-shot plane", "eg2", "sequence=T1;role=primary;template=mean;compare=256_vs_768")
        v = r.get("zero-shot plane", "eg2", "dim=256;sequence=T1;role=primary;template=mean", "accuracy")
        check("Truncation eg2 zero-shot plane: accuracy keeps its planted value at 256, no loss (null)", "NO LOSS SHOWN [accuracy]" in lab and close(v[0], planted["eg2"]["zs_plane_T1_acc_mean"], TOLP), f"256: {v[0]:.4f}")
        a = r.get("zero-shot sequence", "egb", "dim=768;slice=axial;role=primary;template=mean", "accuracy")
        b = R["mri_literacy"].get("zero-shot sequence", "egb", "slice=axial;role=primary;template=mean", "accuracy")
        c = r.get("site", "eg2", "dim=768;sequence=T1;slice=axial;role=primary;eval=cv5", "balanced_accuracy")
        d = R["linear_probes"].get("site", "eg2", "sequence=T1;slice=axial;role=primary;eval=cv5", "balanced_accuracy")
        e = r.get("few-shot plane", "eg2", "dim=768;sequence=T1;role=primary;k=5", "accuracy")
        f = R["mri_literacy"].get("few-shot plane", "eg2", "sequence=T1;role=primary;k=5", "accuracy")
        check("Truncation at 768 dimensions reproduces MRI literacy (zero-shot and few-shot) and the linear probes exactly (value and interval)", np.allclose(a, b) and np.allclose(c, d) and np.allclose(e, f))
        check("Truncation only M1 and M2", set(r.df.model) == {"egb", "eg2"})
        from embeddinggemma_mri import truncation
        check("A3 unit: a 0.005 drop from ceiling with the interval below does not fire; 0.03 does; just under 0.02 does not",
              truncation.loses("accuracy", 1.0, 0.995, 0.992, 0.998) is False and truncation.loses("accuracy", 1.0, 0.97, 0.96, 0.98) is True
              and truncation.loses("recall[T1]", 1.0, 0.981, 0.975, 0.99) is False and truncation.loses("r2", 0.90, 0.80, 0.82, 0.95) is False)
        check("A3 unit: MAE needs the interval above and >= 5 % relative", truncation.loses("mae", 10.0, 10.3, 10.1, 10.5) is False
              and truncation.loses("mae", 10.0, 10.6, 10.2, 11.0) is True and truncation.loses("mae", 10.0, 10.6, 9.9, 11.3) is False)
        lab = r.label("few-shot sequence", "egb", "slice=axial;role=primary;k=20;compare=256_vs_768")
        check("A3 egb few-shot T1 recall (drop under 0.01 from ceiling, interval below): NO LOSS SHOWN now", "NO LOSS SHOWN [recall[T1]]" in lab, lab)

    safe("Truncation checks", truncation_checks)

    # ------------------------------------------------------------------ Cardiac
    say("--- Cardiac")
    r = R["cardiac"]

    def cardiac_checks():
        sb = planted["sunnybrook"]
        v = r.get("(a) phase zero-shot", "egb", "slice=mid;template=mean", "accuracy")
        check("Cardiac egb phase zero-shot: planted 1.0", close(v[0], sb["zs_phase_acc"]))
        v = r.get("(b) level zero-shot", "egb", "phase=ED;template=mean", "accuracy")
        check("Cardiac egb level zero-shot: planted 126 / 135 recovered, in the interval", close(v[0], sb["zs_level_acc"]) and inside(sb["zs_level_acc"], v[1], v[2]), f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        v = r.get("(c) group4 zero-shot (iii) ED mid slice", "egb", "exploratory;template=mean", "accuracy")
        check("Cardiac egb group zero-shot on one phase: planted 39 / 45 recovered", close(v[0], sb["one_phase_group_acc"]), f"{v[0]:.4f}")
        v = r.get("(c) group4 probe (ii) two phases", "egb", "eval=leave_one_case_out;input=multi_view", "accuracy")
        check("Cardiac egb multi-view probe: 45 / 45, exact binomial interval [0.025^(1/45), 1]", close(v[0], 1.0) and close(v[1], 0.025 ** (1 / 45)) and close(v[2], 1.0), f"{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]")
        t = "(c) group4 two phases vs one phase"
        npl = r.get(t, "egb", "eval=leave_one_case_out", "multi_view_right_one_phase_wrong")[0]
        nmi = r.get(t, "egb", "eval=leave_one_case_out", "one_phase_right_multi_view_wrong")[0]
        p = r.get(t, "egb", "eval=leave_one_case_out", "sign_test_p_two_sided")[0]
        check("Cardiac egb multi-view against one phase: at least the 6 planted cases gained, none lost, sign test p < 0.05", npl >= sb["sign_test_n_plus"] and nmi == 0 and p < 0.05 and close(p, 2 * 0.5 ** npl), f"gained {npl:.0f}, lost {nmi:.0f}, p {p:.4f} (planted: 6 cases carry the wrong group in one phase; more than 6 = wrongly-labelled neighbours in the leave-one-out probe)")
        npl = r.get(t, "siglip2", "eval=leave_one_case_out", "multi_view_right_one_phase_wrong")[0]
        nmi = r.get(t, "siglip2", "eval=leave_one_case_out", "one_phase_right_multi_view_wrong")[0]
        p = r.get(t, "siglip2", "eval=leave_one_case_out", "sign_test_p_two_sided")[0]
        check("Cardiac siglip2 (concatenation, group planted in end-systole): exactly the planted advantage 6 / 0, p = 0.03125", npl == 6 and nmi == 0 and close(p, sb["sign_test_p"]), f"gained {npl:.0f}, lost {nmi:.0f}, p {p:.5f}")
        check("Cardiac siglip2 two-phase input is the concatenation, egb the multi-view keys", len(r.rows("(c) group4 probe (ii) two phases", "siglip2", "eval=leave_one_case_out;input=concatenation", "accuracy")) == 1)
        for m in ("eg2", "medsiglip", "rawpix"):
            p = r.get(t, m, "eval=leave_one_case_out", "sign_test_p_two_sided")[0]
            check(f"Cardiac {m} (no two-phase advantage planted): sign test p > 0.05 (null)", p > 0.05, f"p {p:.4f}")
        v = r.get("(c) healthy_vs_disease probe (i) ED mid slice", "egb", "eval=leave_one_case_out", "accuracy")
        check("Cardiac egb healthy against any disease: 45 / 45", close(v[0], 1.0))
        check("Cardiac every group line carries EXPLORATORY", all("EXPLORATORY" in l for l in r.log.splitlines() if "(c) group4 probe" in l and "| accuracy =" in l))
        check("unit: sign test 6 / 0 = 0.03125, 3 / 3 = 1; exact binomial 0 / 10 upper = 1 - 0.025^(1/10)", close(S.sign_test(6, 0), 0.03125) and close(S.sign_test(3, 3), 1.0) and close(S.exact_binomial_ci(0, 10)[1], 1 - 0.025 ** 0.1))
        check("unit: eta squared of two separated groups = 1, of identical groups = 0", close(S.eta_squared([1, 1, 3, 3], list("aabb")), 1.0) and close(S.eta_squared([1, 3, 1, 3], list("aabb")), 0.0))

    safe("Cardiac checks", cardiac_checks)

    # ------------------------------------------------------------------ MISSING handling, key fallback
    say("--- missing files and key column")
    part = os.path.join(OUT, "partial_emb_synthetic")
    shutil.rmtree(part, ignore_errors=True)
    shutil.rmtree(os.path.join(OUT, "partial"), ignore_errors=True)
    os.makedirs(part)
    for f in os.listdir(EMB):
        if "siglip2" in f and "medsiglip" not in f:
            continue  # one model missing
        if f.startswith("mrart__") or f == "sunnybrook__index.csv":
            continue  # one dataset missing
        if f.startswith("ixi__") and f.endswith(".npz") and f not in ("ixi__egb.npz", "ixi__rawpix.npz"):
            continue
        if f == "ixi__index.csv":  # index WITHOUT a key column, npz keys = path column
            ix = pd.read_csv(os.path.join(EMB, f), dtype=str, keep_default_na=False)
            ix.drop(columns=["key"]).to_csv(os.path.join(part, f), index=False)
            for m in ("egb", "rawpix"):
                z = np.load(os.path.join(EMB, f"ixi__{m}.npz"))
                perm = np.random.default_rng(0).permutation(len(ix))  # npz in another order than the index
                np.savez(os.path.join(part, f"ixi__{m}.npz"), emb=z["emb"][perm], key=ix["path"].to_numpy()[perm].astype(str))
            continue
        if f.startswith("ixi__") and f.endswith(".npz"):
            continue
        os.symlink(os.path.join(EMB, f), os.path.join(part, f))
    rc1, _, so1, se1 = run("mri_literacy.py", part, os.path.join(OUT, "partial", "mri_literacy"))
    check("partial emb-dir: MRI literacy runs, absent models reported MISSING", rc1 == 0 and "MISSING: ixi__siglip2.npz" in so1 and "MISSING: ixi__eg2.npz" in so1, f"exit code {rc1}")
    try:
        a = pd.read_csv(os.path.join(OUT, "partial", "mri_literacy", "results.csv"), dtype=str, keep_default_na=False)
        a = a[a.model.isin(["egb", "rawpix"])].reset_index(drop=True)
        b = R["mri_literacy"].df
        b = b[b.model.isin(["egb", "rawpix"])].reset_index(drop=True)
        check("index without a key column, npz keys = path, npz rows shuffled: identical MRI literacy numbers (alignment by key, not by order)", a.equals(b), f"{len(a)} rows compared")
    except Exception as e:
        check("index without a key column: identical MRI literacy numbers", False, str(e))
    rc3, _, so3, se3 = run("processing_sensitivity.py", part, os.path.join(OUT, "partial", "processing_sensitivity"))
    check("partial emb-dir: processing sensitivity runs, absent dataset reported MISSING", rc3 == 0 and "MISSING: mrart__index.csv" in so3 and "MISSING: ixi_processing__siglip2.npz" in so3, f"exit code {rc3}")
    rc5, _, so5, se5 = run("cardiac.py", part, os.path.join(OUT, "partial", "cardiac"))
    check("partial emb-dir: cardiac runs, absent index reported MISSING", rc5 == 0 and "MISSING: sunnybrook__index.csv" in so5, f"exit code {rc5}")
    rc2, _, so2, se2 = run("linear_probes.py", part, os.path.join(OUT, "partial", "linear_probes"))
    check("partial emb-dir: linear probes without control C1 runs, site reading NOT EVALUABLE (control MISSING)", rc2 == 0 and "NOT EVALUABLE (control MISSING)" in so2 and "MISSING: ixi__untrained_all.npz" in so2, f"exit code {rc2}")
    shutil.rmtree(part, ignore_errors=True)

    say("--- run times on the synthetic set (from each run.log)")
    for e in EXPS:
        if e in R:
            say(f"{e}: " + [l for l in R[e].log.splitlines() if l.startswith("FINISHED")][-1])
    say(f"SUMMARY: {sum(l.startswith('PASS') for l in lines)} PASS, {n_fail} FAIL")
    with open(LOG, "x") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
