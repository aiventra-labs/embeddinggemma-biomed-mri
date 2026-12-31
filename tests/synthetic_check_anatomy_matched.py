"""Test of anatomy_matched.py on SYNTHETIC embeddings (rule K7). NOT A RESULT. No real embedding is read (<out>/emb is never opened).

usage: synthetic_check_anatomy_matched.py [tag]     -> <out>/synthetic_check_anatomy_matched<tag>.log (refused if it exists),
                                              <out>/synthetic_check_anatomy_matched<tag>_emb/<case>/, <out>/synthetic_check_anatomy_matched<tag>_out/<case>/

The synthetic generator make_synthetic.py is reused (its make_ixi with other planted sequence fractions); from its output an
ixi_anatomy emb-dir is cut in the layout of the real one (axial rows only, T1 key "<subject>_T1_axial_zT2", dataset ixi_anatomy, text files).
Planted cases (zero-shot sequence accuracy carried by the fake egb / fake medsiglip):
  A_holds_gain     egb 0.70, medsiglip 0.40            -> HOLDS;  GAIN OVER PREDECESSOR HOLDS   (index still holds the 4 padded subjects)
  B_falls_nogain   egb 0.55, medsiglip 0.55            -> PARTLY ANATOMY;  GAIN NOT SHOWN
  C_baseline       egb no sequence signal, medsiglip 0.40 -> GONE;  GAIN NOT SHOWN
  D_rose_gain      egb 0.90, medsiglip 0.75 with T2 / PD exchanged in template 4 -> HOLDS with the "rose" flag;  GAIN HOLDS
  E_holds_nogain   egb 0.65, medsiglip 0.70            -> HOLDS;  GAIN NOT SHOWN
  F_no_predecessor case A without the medsiglip file  -> HOLDS;  gain NOT AVAILABLE, MISSING reported
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # for make_synthetic in this folder

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import copy
import shutil
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from embeddinggemma_mri import anatomy_matched as AM
import make_synthetic as G

TAG = sys.argv[1] if len(sys.argv) > 1 else ""
BASE = S.OUT_DIR
EMB = os.path.join(BASE, f"synthetic_check_anatomy_matched{TAG}_emb")
OUT = os.path.join(BASE, f"synthetic_check_anatomy_matched{TAG}_out")
LOG = os.path.join(BASE, f"synthetic_check_anatomy_matched{TAG}.log")
PLOG = os.path.join(OUT, "prepare_ixi_synthetic.log")
SET = AM.SETTING
TOLP = 0.01  # the generator fixes the fractions on all 577 subjects; 4 are left out
CASES = {  # name: (egb p_seq or None, medsiglip p_seq, keep the generator's template-4 exchange for medsiglip, anatomy-matched reading, gain reading)
    "A_holds_gain": (0.70, 0.40, False, "HOLDS", "GAIN OVER PREDECESSOR HOLDS"),
    "B_falls_nogain": (0.55, 0.55, False, "PARTLY ANATOMY", "GAIN OVER PREDECESSOR NOT SHOWN"),
    "C_baseline": (None, 0.40, False, "GONE", "GAIN OVER PREDECESSOR NOT SHOWN"),
    "D_rose_gain": (0.90, 0.75, True, "HOLDS (ROSE BY MORE THAN 0.10; not named in the rule)", "GAIN OVER PREDECESSOR HOLDS"),
    "E_holds_nogain": (0.65, 0.70, False, "HOLDS", "GAIN OVER PREDECESSOR NOT SHOWN"),
}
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


def make_case(name, sub, padded, keep_padded):
    """Generator output for one case, cut to the ixi_anatomy layout. Returns the planted values of the case."""
    p_egb, p_med, keep_perm, _, _ = CASES[name]
    spec0 = copy.deepcopy(G.SPEC)
    try:
        if p_egb is None:
            G.SPEC["egb"].update(p_seq=None, seq_amp=None)
        else:
            G.SPEC["egb"]["p_seq"] = p_egb
        G.SPEC["medsiglip"]["p_seq"] = p_med
        if not keep_perm:
            G.SPEC["medsiglip"].pop("perm", None)
        planted = {}
        d = os.path.join(EMB, name)
        os.makedirs(d, exist_ok=False)
        with tempfile.TemporaryDirectory(dir=EMB, prefix="_full_synthetic_") as tmp:
            G.make_ixi(tmp, sub, planted)
            idx = pd.read_csv(os.path.join(tmp, "ixi__index.csv"), dtype=str, keep_default_na=False)
            m = np.array(idx["plane"] == "axial")
            if not keep_padded:
                m &= ~idx["subject"].isin(padded).to_numpy()
            sub_idx = idx[m].copy()
            old_keys = sub_idx["key"].tolist()
            t1 = sub_idx["sequence"] == "T1"
            sub_idx.loc[t1, "key"] = sub_idx.loc[t1, "key"] + "_zT2"
            sub_idx.loc[t1, "variant"] = "zT2"
            sub_idx.loc[t1, "path"] = "SYNTHETIC/ixi_anatomy/" + sub_idx.loc[t1, "subject"] + "_T1_axial.png"
            sub_idx["dataset"] = "ixi_anatomy"
            sub_idx.to_csv(os.path.join(d, "ixi_anatomy__index.csv"), index=False)
            for model in G.MODELS:
                z = np.load(os.path.join(tmp, f"ixi__{model}.npz"))
                pos = {k: i for i, k in enumerate(z["key"].tolist())}
                G.save_npz(d, f"ixi_anatomy__{model}.npz", z["emb"][[pos[k] for k in old_keys]], sub_idx["key"].tolist())
                t = os.path.join(tmp, f"text__{model}.npz")
                if os.path.exists(t):
                    shutil.copy(t, os.path.join(d, f"text__{model}.npz"))
        with open(os.path.join(d, "SYNTHETIC_README.txt"), "w") as f:
            f.write("SYNTHETIC embeddings for the code test of anatomy_matched.py. Random vectors with planted structure. NOT A RESULT.\n")
        return {m_: planted.get(m_, {}).get("zs_sequence_axial_acc_mean") for m_ in ("egb", "medsiglip")}
    finally:
        G.SPEC.clear()
        G.SPEC.update(spec0)


def run(case):
    t = time.time()
    p = subprocess.run([sys.executable, "-I", "-m", "embeddinggemma_mri.anatomy_matched", "--emb-dir", os.path.join(EMB, case), "--out",
                        os.path.join(OUT, case), "--prepare-log", PLOG], capture_output=True, text=True)
    return p.returncode, time.time() - t, p.stdout, p.stderr


class Res:
    def __init__(self, case):
        self.df = pd.read_csv(os.path.join(OUT, case, "results.csv"), dtype=str, keep_default_na=False)
        self.log = open(os.path.join(OUT, case, "run.log")).read()

    def rows(self, task, model, setting, metric):
        d = self.df
        return d[(d.task == task) & (d.model == model) & (d.setting == setting) & (d.metric == metric)]

    def get(self, task, model, setting, metric):
        r = self.rows(task, model, setting, metric)
        if len(r) != 1:
            raise KeyError(f"{len(r)} rows for {task} | {model} | {setting} | {metric}")
        r = r.iloc[0]
        f = lambda x: float(x) if x not in ("", "nan") else float("nan")
        return f(r.value), f(r.ci_low), f(r.ci_high), r.n

    def label(self, model):
        r = self.rows("zero-shot sequence", model, f"{SET};template=mean;rule=anatomy_matched", "reading")
        return " || ".join(r.value) if len(r) else "<no reading>"


def main():
    if os.path.exists(LOG):
        raise SystemExit(f"REFUSED: {LOG} exists")
    os.makedirs(EMB, exist_ok=False)
    os.makedirs(OUT, exist_ok=False)
    rule_sha = S.sha256_file(AM.FOLLOWUP_RULE)
    say("SYNTHETIC CODE TEST of anatomy_matched.py - NOT A RESULT. No real embedding is read.")
    say(f"follow-up rule {AM.FOLLOWUP_RULE} sha256 {rule_sha}")
    say(f"anatomy_matched.py sha256 {S.sha256_file(AM.__file__)}; make_synthetic.py sha256 {S.sha256_file(G.__file__)}")
    say(f"synthetic emb-dirs {EMB}; outputs {OUT}; started {time.strftime('%Y-%m-%d %H:%M:%S')}")
    sub = G.make_ixi_subjects(np.random.default_rng(G.SEED))
    subs = sorted(sub["subject"])
    padded = sorted(np.random.default_rng(4).choice(subs, size=4, replace=False).tolist())
    with open(PLOG, "w") as f:
        f.write("SYNTHETIC made-up image-preparation log for the code test (addendum C1). NOT A RESULT.\n")
        for x in padded:
            f.write(f"  CROP EXCEPTION {x}_T1_axial: R axis FOV 168.0 mm -> zero padded\n")
    say(f"made-up preparation log {PLOG}: padded T1 axial subjects {padded}")

    say("--- reading functions (boundaries)")
    b = 1 / 3
    check("anatomy_reading: lower bound equal to the baseline -> GONE", AM.anatomy_reading(0.70, b, b) == "GONE")
    check("anatomy_reading: interval below the baseline -> GONE", AM.anatomy_reading(0.20, 0.15, b) == "GONE")
    check("anatomy_reading: at baseline although 'fallen by more than 0.10' -> GONE (order)", AM.anatomy_reading(0.34, 0.32, b) == "GONE")
    check("anatomy_reading: fall of 0.1001 above baseline -> PARTLY ANATOMY", AM.anatomy_reading(0.5919, 0.55, b) == "PARTLY ANATOMY")
    check("anatomy_reading: fall of 0.0999 -> HOLDS", AM.anatomy_reading(0.5921, 0.55, b) == "HOLDS")
    check("anatomy_reading: unchanged -> HOLDS", AM.anatomy_reading(0.692, 0.68, b) == "HOLDS")
    check("anatomy_reading: rise of 0.0999 -> HOLDS", AM.anatomy_reading(0.7919, 0.78, b) == "HOLDS")
    check("anatomy_reading: rise of 0.1001 -> HOLDS with the flag", AM.anatomy_reading(0.7921, 0.78, b).startswith("HOLDS (ROSE"))
    check("gain_reading: lower bound 0 -> NOT SHOWN", AM.gain_reading(0.0) == "GAIN OVER PREDECESSOR NOT SHOWN")
    check("gain_reading: lower bound above 0 -> HOLDS", AM.gain_reading(0.001) == "GAIN OVER PREDECESSOR HOLDS")
    check("gain_reading: interval below 0 -> NOT SHOWN", AM.gain_reading(-0.2) == "GAIN OVER PREDECESSOR NOT SHOWN")

    say("--- runs")
    planted, R = {}, {}
    for i, case in enumerate(CASES):
        planted[case] = make_case(case, sub, padded, keep_padded=(i == 0))
        rc, dt, so, se = run(case)
        say(f"RUN TIME anatomy_matched.py on {case}: {dt:.1f} s (exit code {rc}); planted zero-shot accuracy (all 577 subjects) {planted[case]}")
        if rc != 0:
            say(se[-2000:])
        ok = rc == 0 and os.path.exists(os.path.join(OUT, case, "run.log")) and os.path.exists(os.path.join(OUT, case, "results.csv"))
        check(f"{case}: exit code 0, run.log and results.csv written", ok)
        if ok:
            R[case] = Res(case)
    # case F: A without the predecessor
    f_dir = os.path.join(EMB, "F_no_predecessor")
    shutil.copytree(os.path.join(EMB, "A_holds_gain"), f_dir)
    os.remove(os.path.join(f_dir, "ixi_anatomy__medsiglip.npz"))
    rc, dt, so, se = run("F_no_predecessor")
    say(f"RUN TIME anatomy_matched.py on F_no_predecessor: {dt:.1f} s (exit code {rc})")
    check("F_no_predecessor: exit code 0, run.log and results.csv written", rc == 0 and os.path.exists(os.path.join(OUT, "F_no_predecessor", "results.csv")))
    if rc == 0:
        R["F_no_predecessor"] = Res("F_no_predecessor")

    say("--- checks per case")
    zs, fs = "zero-shot sequence", "few-shot sequence"
    for case, (p_egb, p_med, _, want, want_gain) in CASES.items():
        if case not in R:
            check(f"{case}: all checks", False, "no output")
            continue
        r = R[case]

        def c_header():
            check(f"{case}: follow-up rule sha256 printed and equal to the file's", f"FOLLOW-UP RULE SHA256: {rule_sha}" in r.log and "RULE SHA256: " + S.sha256_file(S.RULE_PATH) in r.log)
            check(f"{case}: log marked as synthetic code test", "SYNTHETIC CODE TEST, NOT A RESULT" in r.log)
            check(f"{case}: results.csv has the MRI literacy columns and experiment anatomy_matched", list(r.df.columns) == S.Out.COLS and set(r.df.experiment) == {"anatomy_matched"})
        safe(f"{case}: header", c_header)

        def c_subjects():
            n = r.get(zs, "egb", f"{SET};template=mean", "accuracy")[3]
            removed = "12 axial rows of 4 listed subjects removed" if case == "A_holds_gain" else "0 axial rows of 0 listed subjects removed"
            check(f"{case}: 573 subjects, 1719 images, padded subjects handled ({removed.split(' axial')[0]} rows removed)", n == "573" and removed in r.log and "Anatomy-matched: 1719 images of 573 subjects" in r.log and str(padded) in r.log)
            v = r.get(zs, "egb", SET, "majority_baseline_accuracy")[0]
            check(f"{case}: majority baseline 1/3", abs(v - 1 / 3) < 1e-9, f"{v:.4f}")
        safe(f"{case}: subjects", c_subjects)

        def c_acc():
            v, lo, hi, _ = r.get(zs, "egb", f"{SET};template=mean", "accuracy")
            exp = planted[case]["egb"] if p_egb is not None else 1 / 3
            check(f"{case}: egb zero-shot accuracy recovers the planted value", abs(v - exp) <= TOLP and lo <= v <= hi, f"planted {exp:.4f}, found {v:.4f} [{lo:.4f}, {hi:.4f}]")
            vm, lom, him, _ = r.get(zs, "medsiglip", f"{SET};template=mean", "accuracy")
            check(f"{case}: medsiglip zero-shot accuracy recovers the planted value (template mean)", abs(vm - planted[case]["medsiglip"]) <= TOLP, f"planted {planted[case]['medsiglip']:.4f}, found {vm:.4f} [{lom:.4f}, {him:.4f}]")
            check(f"{case}: anatomy-matched reading of egb = {want}", r.label("egb") == want, f"found {r.label('egb')}")
            ch = r.get(zs, "egb", f"{SET};template=mean", "change_vs_mri_literacy_value")[0]
            check(f"{case}: change against the MRI literacy value = accuracy - 0.692", abs(ch - (v - 0.692)) < 1e-9, f"{ch:+.4f}")
            d, dlo, dhi, n = r.get(zs, "egb-minus-medsiglip", f"{SET};template=mean", "accuracy_difference")
            check(f"{case}: paired difference = difference of the two template-mean accuracies, interval around it, n 573", abs(d - (v - vm)) < 1e-6 and dlo <= d <= dhi and n == "573", f"{d:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
            check(f"{case}: gain reading = {want_gain}", r.label("egb-minus-medsiglip") == want_gain and (dlo > 0) == (want_gain.endswith("HOLDS")), f"found {r.label('egb-minus-medsiglip')}")
            check(f"{case}: no anatomy-matched reading for any other model", set(r.df[(r.df.metric == "reading") & r.df.setting.str.endswith("rule=anatomy_matched")].model) == {"egb", "egb-minus-medsiglip"})
        safe(f"{case}: accuracy and readings", c_acc)

        def c_few():
            okk = all(len(r.rows(fs, m, f"{SET};k={k}", "accuracy")) == 1 for m in S.MODEL_ORDER for k in (1, 5, 20))
            check(f"{case}: few-shot accuracy for k = 1, 5, 20 and all 7 representations", okk)
            v20 = r.get(fs, "egb", f"{SET};k=20", "accuracy")[0]
            exp = p_egb if p_egb is not None else 1 / 3
            ok20 = abs(v20 - 1 / 3) <= 0.05 if p_egb is None else (1 / 3 + 0.10 < v20 <= exp + 0.02)
            check(f"{case}: egb few-shot k = 20 at chance without signal, otherwise well above chance and not above the carried fraction (a probe trained on 60 partly mislabelled images need not reach it)", ok20, f"carried {exp:.3f}, found {v20:.4f}")
            c20 = r.get(fs, "rawpix", f"{SET};k=20", "accuracy")[0]
            check(f"{case}: control without sequence signal stays at chance in few-shot k = 20", abs(c20 - 1 / 3) <= 0.05, f"{c20:.4f}")
            check(f"{case}: zero-shot NOT AVAILABLE reported for representations without text (untrained_vision, rawpix)",
                  all(f"zero-shot sequence | {m} | {SET} | NOT AVAILABLE" in r.log for m in ("untrained_vision", "rawpix")))
            check(f"{case}: no plane or modality task, no other dataset", set(r.df.task) == {zs, fs})
        safe(f"{case}: few-shot and controls", c_few)

    def c_f():
        r = R["F_no_predecessor"]
        check("F_no_predecessor: MISSING reported, egb reading still HOLDS, gain NOT AVAILABLE, no gain row",
              "MISSING: ixi_anatomy__medsiglip.npz" in r.log and r.label("egb") == "HOLDS" and "ANATOMY-MATCHED GAIN READING | NOT AVAILABLE" in r.log and r.label("egb-minus-medsiglip") == "<no reading>")
    safe("F_no_predecessor", c_f)

    def c_refuse():
        o = os.path.join(OUT, "A_holds_gain")
        h = (S.sha256_file(os.path.join(o, "run.log")), S.sha256_file(os.path.join(o, "results.csv")))
        rc, _, _, se = run("A_holds_gain")
        check("second run into the same output is refused and changes nothing", rc == 2 and "REFUSED" in se and h == (S.sha256_file(os.path.join(o, "run.log")), S.sha256_file(os.path.join(o, "results.csv"))), f"exit code {rc}")
    safe("refusal", c_refuse)

    def c_noindex():
        d = os.path.join(EMB, "G_empty_synthetic")
        os.makedirs(d)
        o = os.path.join(OUT, "G_empty_synthetic")
        p = subprocess.run([sys.executable, "-I", "-m", "embeddinggemma_mri.anatomy_matched", "--emb-dir", d, "--out", o, "--prepare-log", PLOG], capture_output=True, text=True)
        check("missing index is reported as MISSING, no reading printed", p.returncode == 0 and "MISSING: ixi_anatomy__index.csv" in p.stdout and "ANATOMY-MATCHED READING" not in p.stdout)
    safe("missing index", c_noindex)

    n_pass = sum(l.startswith("PASS") for l in lines)
    say(f"SUMMARY: {n_pass} PASS, {n_fail} FAIL")
    with open(LOG, "x") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
