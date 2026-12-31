"""Shared functions of the main analysis scripts (MRI literacy zero-shot and few-shot, linear probes,
processing sensitivity, truncation, cardiac).

Implements method/prereg_mri_audit_2026-12-19.md (locked 2026-12-19); the
blocks FILLED (F1-F6) and AT LOCKING (K1-K8) take precedence. Reads only the K6
file interface. CPU only. Places where the rule leaves a choice open are marked
"RULE AMBIGUITY" with the most literal reading implemented.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import csv
import datetime
import glob
import hashlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import scipy.stats as st
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from embeddinggemma_mri.paths import METHOD_DIR, OUT_DIR, REPO_DIR

ROOT = REPO_DIR
RULE_PATH = os.path.join(METHOD_DIR, "prereg_mri_audit_2026-12-19.md")
ADDENDUM_PATH = os.path.join(METHOD_DIR, "prereg_addendum1_2026-12-19.md")
ADDENDUM2_PATH = os.path.join(METHOD_DIR, "prereg_addendum2_2026-12-19.md")
ADDENDUM3_PATH = os.path.join(METHOD_DIR, "prereg_addendum3_2026-12-19.md")
N_CROP_EXCEPTIONS_EXPECTED = 4  # addendum C1
LOW_POWER_SETS = 60

BOOT_SEED = 20261219          # MRI literacy: "bootstrap over subjects, 2000 resamples, seed 20261219"
N_BOOT = 2000
FOLD_SEED = "egb-2026-12-19"  # SPLITS: seed string
N_FOLDS = 5
LR_C = 1.0
LR_MAX_ITER = 2000
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)  # addendum B1: chosen inside each training fold
N_INNER = 5
N_PERM = 200          # addendum B2
PERM_SEED = 20261219
# ADDENDUM A1: ridge features are standardised (as for the logistic probes).
RIDGE_STANDARDISE = True
MATCH_SEED = 20261219         # F3
SHORTCUT_SEED = 20261219      # Linear probes consequence test: "seed fixed" (value not given in the rule)
SHORTCUT_RATIO = 0.9

MODEL_ORDER = ["egb", "eg2", "medsiglip", "siglip2", "untrained_all", "untrained_vision", "rawpix"]
MODEL_LABEL = {
    "egb": "M1 EmbeddingGemma-Biomedicine", "eg2": "M2 EmbeddingGemma 2",
    "medsiglip": "M3 MedSigLIP-448", "siglip2": "M4 SigLIP 2 so400m-384",
    "untrained_all": "C1 untrained (all)", "untrained_vision": "C1v untrained (vision)",
    "rawpix": "C2 raw pixels 32x32",
}
CONTROL_C1 = "untrained_all"
CONTROL_C2 = "rawpix"
DATASETS = ["ixi", "sunnybrook", "mrart", "ixi_processing"]
INDEX_COLUMNS = ["dataset", "subject", "site", "sequence", "plane", "sex", "age", "group",
                 "phase", "level", "variant", "path"]

TEMPLATES = ["X", "an MRI image, X", "a brain MRI, X", "radiology image: X", "this is X"]
PHRASES = {
    "sequence": ["T1-weighted", "T2-weighted", "proton density-weighted"],
    "plane": ["axial plane", "coronal plane", "sagittal plane"],
    "modality": ["magnetic resonance imaging (MRI)", "computed tomography (CT)",
                 "X-ray radiograph", "ultrasound"],
    "phase": ["end-diastole", "end-systole"],
    "group": ["normal heart", "left ventricular hypertrophy", "heart failure",
              "heart failure with myocardial infarction"],
}
CLASSES = {
    "sequence": ["T1", "T2", "PD"],
    "plane": ["axial", "coronal", "sagittal"],
    "modality": ["MRI", "CT", "XRAY", "US"],
    "phase": ["ED", "ES"],
    "level": ["basal", "mid", "apical"],
    "group": ["N", "HYP", "HF", "HF-I"],
}
# RULE AMBIGUITY: F5(b) asks for a zero-shot slice-level task but fixes no class phrases.
# The text file is searched for phrases that contain these keywords (whatever the
# extraction used); if none exist the zero-shot level task is reported MISSING.
LEVEL_KEYWORDS = {"basal": ("basal", "base"), "mid": ("mid",), "apical": ("apical", "apex")}
ORIGINAL_VARIANT_NAMES = {"", "original", "orig", "as_stored", "as stored", "stored", "none",
                          "nan", "base", "reference", "ref"}


# ----------------------------------------------------------------------------- output
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_parser(experiment, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--emb-dir", default=os.path.join(OUT_DIR, "emb"))
    p.add_argument("--out", default=os.path.join(OUT_DIR, experiment))
    p.add_argument("--prepare-log", default=os.path.join(OUT_DIR, "prepare_ixi.log"),
                   help="image-preparation log with the lines 'CROP EXCEPTION <subject>_T1_axial' (addendum C1)")
    return p


class Out:
    """One log (run.log, mode "x") and one tidy CSV (results.csv) per run."""

    COLS = ["experiment", "task", "model", "setting", "metric", "value", "ci_low", "ci_high", "n"]

    def __init__(self, experiment, out_dir, emb_dir, script):
        self.experiment = experiment
        self.out_dir = out_dir
        self.rows = []
        self.t0 = time.time()
        self.n_conv_warn = 0
        log_path = os.path.join(out_dir, "run.log")
        csv_path = os.path.join(out_dir, "results.csv")
        if os.path.exists(log_path) or os.path.exists(csv_path):
            print(f"REFUSED: {log_path} or results.csv already exists; one run and one log per "
                  f"experiment, nothing is overwritten.", file=sys.stderr)
            sys.exit(2)
        os.makedirs(out_dir, exist_ok=True)
        try:
            self.f = open(log_path, "x")
        except FileExistsError:
            print(f"REFUSED: {log_path} already exists.", file=sys.stderr)
            sys.exit(2)
        self.csv_path = csv_path
        self.say(f"RULE FILE: {RULE_PATH}")
        self.say(f"RULE SHA256: {sha256_file(RULE_PATH)}")
        self.say(f"ADDENDUM FILE: {ADDENDUM_PATH}")
        self.say(f"ADDENDUM SHA256: {sha256_file(ADDENDUM_PATH)}")
        self.say(f"ADDENDUM 2 FILE: {ADDENDUM2_PATH}")
        self.say(f"ADDENDUM 2 SHA256: {sha256_file(ADDENDUM2_PATH)}")
        self.say(f"ADDENDUM 3 FILE: {ADDENDUM3_PATH}")
        self.say(f"ADDENDUM 3 SHA256: {sha256_file(ADDENDUM3_PATH)}")
        self.say(f"EXPERIMENT: {experiment}   SCRIPT: {os.path.abspath(script)} "
                 f"(sha256 {sha256_file(script)[:16]}; stats.py sha256 "
                 f"{sha256_file(os.path.abspath(__file__))[:16]})")
        self.say(f"EMB DIR: {os.path.abspath(emb_dir)}   OUT: {os.path.abspath(out_dir)}")
        self.say(f"STARTED: {datetime.datetime.now().isoformat(timespec='seconds')}   numpy "
                 f"{np.__version__} scipy {scipy.__version__} scikit-learn {sklearn.__version__} "
                 f"pandas {pd.__version__}")
        self.say(f"SETTINGS: bootstrap over subjects, {N_BOOT} resamples, seed {BOOT_SEED}, "
                 f"percentile 95 % intervals; folds = sha256('{FOLD_SEED}:' + subject) mod "
                 f"{N_FOLDS}; logistic regression L2 C={LR_C} standardised max_iter={LR_MAX_ITER}; "
                 f"ridge RIDGE_STANDARDISE={RIDGE_STANDARDISE} (addendum A1), alpha chosen inside each training "
                 f"fold by {N_INNER}-fold inner subject-level cross-validation from {list(RIDGE_ALPHAS)} (B1); "
                 f"matched-subset site probe: folds keep matched sets together (A2), empirical chance from "
                 f"{N_PERM} within-set label permutations, seed {PERM_SEED} (B2); truncation loses needs a minimum drop (A3)")
        self.say("WORDING: independent, research use, not a clinical evaluation.")
        if "synthetic" in os.path.abspath(emb_dir).lower():
            self.say("NOTE: emb-dir name contains 'synthetic': SYNTHETIC CODE TEST, NOT A RESULT.")

    def say(self, text=""):
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()

    def rec(self, task, model, setting, metric, value, lo=None, hi=None, n=None, note=""):
        self.rows.append([self.experiment, task, model, setting, metric, value, lo, hi, n])
        if isinstance(value, str):
            v = value
        elif value is None or (isinstance(value, float) and np.isnan(value)):
            v = "nan"
        else:
            v = f"{value:.4f}"
        ci = "" if lo is None else f" [{lo:.4f}, {hi:.4f}]"
        nn = "" if n is None else f" n={n}"
        self.say(f"{self.experiment} | {task} | {model} | {setting} | {metric} = {v}{ci}{nn}"
                 + (f"  ({note})" if note else ""))

    def reading(self, task, model, setting, label, note=""):
        self.rec(task, model, setting, "reading", label, note=note)

    def close(self):
        if self.n_conv_warn:
            self.say(f"WARNING: {self.n_conv_warn} logistic-regression fits hit max_iter "
                     f"without convergence (settings are fixed by the rule; reported, not changed).")
        self.say(f"FINISHED: {datetime.datetime.now().isoformat(timespec='seconds')}   run time "
                 f"{time.time() - self.t0:.1f} s   rows in results.csv: {len(self.rows)}")
        with open(self.csv_path, "x", newline="") as f:
            w = csv.writer(f)
            w.writerow(self.COLS)
            for r in self.rows:
                w.writerow(["" if x is None else x for x in r])
        self.f.close()


# ----------------------------------------------------------------------------- K6 loading
def _norm_sequence(v):
    s = str(v).upper()
    for k in ("T1", "T2", "PD"):
        if k in s:
            return k
    return np.nan if s in ("", "NAN", "NONE") else s


def _norm_plane(v):
    s = str(v).lower()
    for k in ("axial", "coronal", "sagittal"):
        if s.startswith(k[:3]):
            return k
    return np.nan if s in ("", "nan", "none") else s


def _norm_sex(v):
    s = str(v).strip().lower()
    if s in ("m", "male", "1", "1.0"):
        return "M"
    if s in ("f", "female", "2", "2.0"):
        return "F"
    return np.nan


def _norm_group(v):
    s = str(v).strip().lower()
    if s in ("", "nan", "none"):
        return np.nan
    if s in ("n", "sc-n", "hyp", "sc-hyp", "hf", "sc-hf-ni", "hf-ni", "hf-i", "sc-hf-i"):
        return {"n": "N", "sc-n": "N", "hyp": "HYP", "sc-hyp": "HYP", "hf": "HF",
                "sc-hf-ni": "HF", "hf-ni": "HF", "hf-i": "HF-I", "sc-hf-i": "HF-I"}[s]
    if "hypertrophy" in s or "hyp" in s:
        return "HYP"
    if "infarct" in s or "hf-i" in s or "hf_i" in s:
        if "without" in s or "no infarct" in s or "non" in s or "hf-ni" in s or "hf_ni" in s:
            return "HF"
        return "HF-I"
    if "failure" in s or s.startswith("hf"):
        return "HF"
    if "healthy" in s or "normal" in s:
        return "N"
    return str(v)


def _norm_phase(v):
    s = str(v).strip().upper()
    if s in ("", "NAN", "NONE"):
        return np.nan
    if "+" in s:
        return "ED+ES"
    if s.startswith("ED") or "DIAST" in s:
        return "ED"
    if s.startswith("ES") or "SYST" in s:
        return "ES"
    return s


def _norm_level(v):
    s = str(v).strip().lower()
    if s in ("", "nan", "none"):
        return np.nan
    for k in ("basal", "mid", "apical"):
        if s.startswith(k[:3]):
            return k
    if s.startswith("apex"):
        return "apical"
    if s.startswith("base"):
        return "basal"
    return s


def _norm_variant(v):
    s = str(v).strip()
    return "original" if s.lower() in ORIGINAL_VARIANT_NAMES else s


def load_index(emb_dir, dataset):
    """Returns the index (normalised columns, all strings except age) or None if MISSING."""
    path = os.path.join(emb_dir, f"{dataset}__index.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in INDEX_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df["subject"] = df["subject"].astype(str)
    df["site"] = df["site"].astype(str)
    df["sequence"] = df["sequence"].map(_norm_sequence)
    df["plane"] = df["plane"].map(_norm_plane)
    df["sex"] = df["sex"].map(_norm_sex)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["group"] = df["group"].map(_norm_group)
    df["phase"] = df["phase"].map(_norm_phase)
    df["level"] = df["level"].map(_norm_level)
    df["variant"] = df["variant"].map(_norm_variant)
    return df


def padded_t1_axial_subjects(prepare_log, out):
    """Addendum C1 (b): ids of the IXI subjects whose T1 axial slice was zero-padded, from the
    lines "CROP EXCEPTION <subject>_T1_axial" of the image-preparation log. Stops with an error
    if the log is missing or if the number of ids is not the 4 the addendum expects."""
    import re
    if not os.path.exists(prepare_log):
        out.say(f"ERROR: image-preparation log {prepare_log} is missing; the padded T1 axial subjects "
                f"(addendum C1) cannot be left out. Nothing analysed.")
        out.f.close()
        sys.exit(1)
    with open(prepare_log, errors="replace") as f:
        ids = sorted(set(re.findall(r"CROP EXCEPTION (\S+?)_T1_axial\b", f.read())))
    out.say(f"ADDENDUM C1: {len(ids)} subjects with a zero-padded T1 axial slice (from {prepare_log}, sha256 "
            f"{sha256_file(prepare_log)[:16]}), left out of all axial analyses: {ids}")
    if len(ids) != N_CROP_EXCEPTIONS_EXPECTED:
        out.say(f"ERROR: {N_CROP_EXCEPTIONS_EXPECTED} such subjects expected (addendum C1), {len(ids)} found. Nothing analysed.")
        out.f.close()
        sys.exit(1)
    return ids


def drop_padded_axial(index, ids, out, dataset):
    """Removes every AXIAL row of the listed subjects from an IXI index.
    RULE AMBIGUITY (C1): "left out of all axial analyses" is read as: no axial slice of these
    subjects (any sequence) enters any analysis, including their T1 axial slice in the plane
    task and in ixi_processing; their T1 coronal and sagittal slices stay in the plane task."""
    drop = index["subject"].isin(ids) & (index["plane"] == "axial")
    out.say(f"ADDENDUM C1: {dataset}: {int(drop.sum())} axial rows of {index.loc[drop, 'subject'].nunique()} listed subjects removed "
            f"({len(index) - int(drop.sum())} rows left)")
    return index[~drop].reset_index(drop=True)


def list_models(emb_dir, dataset):
    found = []
    for p in glob.glob(os.path.join(emb_dir, f"{dataset}__*.npz")):
        name = os.path.basename(p)[len(dataset) + 2:-4]
        if "__" not in name:  # e.g. sunnybrook__<model>__multiview.npz is not a model
            found.append(name)
    known = [m for m in MODEL_ORDER if m in found]
    return known + sorted(m for m in found if m not in MODEL_ORDER)


def models_with_missing(emb_dir, dataset, out, only=None):
    """Models present for a dataset; the expected ones that are absent are logged as MISSING."""
    present = list_models(emb_dir, dataset)
    expected = MODEL_ORDER if only is None else only
    if only is not None:
        present = [m for m in present if m in only]
    for m in expected:
        if m not in present:
            out.say(f"MISSING: {dataset}__{m}.npz ({MODEL_LABEL.get(m, m)}) - not analysed")
    return present


def _key_column(index, keys):
    # RULE AMBIGUITY: K6 says "one row per image key" but lists no key column. A column
    # named "key" is used if present; otherwise the listed column whose values are exactly
    # the npz keys ("path" is the only unique one). Alignment by row order is never assumed.
    kset = set(keys)
    for c in ["key", "image_key"] + ["path"] + [c for c in index.columns if c not in ("key", "image_key", "path")]:
        if c in index.columns and index[c].is_unique and len(kset & set(index[c])) > 0:
            return c
    return None


def load_emb(emb_dir, dataset, model, index):
    """Returns (df, X, extra) or (None, reason, None).

    df: index rows that have an embedding (index order, reset); X float32 [n, d] aligned;
    extra: dict key -> vector for npz keys that are not in the index (e.g. multi-view keys).
    """
    path = os.path.join(emb_dir, f"{dataset}__{model}.npz")
    if not os.path.exists(path):
        return None, "MISSING", None
    z = np.load(path, allow_pickle=False)
    if "emb" not in z.files or "key" not in z.files:
        return None, f"INTERFACE PROBLEM: {os.path.basename(path)} lacks arrays emb/key", None
    emb = np.asarray(z["emb"], dtype=np.float32)
    keys = [str(k) for k in z["key"]]
    if emb.ndim != 2 or len(keys) != emb.shape[0]:
        return None, f"INTERFACE PROBLEM: emb {emb.shape} against {len(keys)} keys", None
    if len(set(keys)) != len(keys):
        return None, "INTERFACE PROBLEM: image keys are not unique", None
    if not np.isfinite(emb).all():
        return None, "INTERFACE PROBLEM: non-finite values in emb", None
    col = _key_column(index, keys)
    if col is None:
        return None, "INTERFACE PROBLEM: no index column matches the npz keys", None
    pos = {k: i for i, k in enumerate(keys)}
    has = index[col].isin(pos)
    df = index[has].reset_index(drop=True)
    X = emb[[pos[k] for k in df[col]]]
    inidx = set(df[col])
    extra = {k: emb[i] for k, i in pos.items() if k not in inidx}
    df.attrs["key_col"] = col
    df.attrs["n_index_without_emb"] = int((~has).sum())
    return df, X, extra


def load_multiview(emb_dir, dataset, model):
    """Keys "<case>|ED+ES" -> vector from <dataset>__<model>__multiview.npz (the file the
    extraction writes); {} if the file is absent."""
    path = os.path.join(emb_dir, f"{dataset}__{model}__multiview.npz")
    if not os.path.exists(path):
        return {}
    z = np.load(path, allow_pickle=False)
    return {str(k): v for k, v in zip(z["key"], np.asarray(z["emb"], dtype=np.float32))}


def load_text(emb_dir, model):
    """dict (task, template index, phrase) -> vector, or None if text__<model>.npz is missing."""
    path = os.path.join(emb_dir, f"text__{model}.npz")
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=False)
    emb = np.asarray(z["emb"], dtype=np.float32)
    out = {}
    for k, v in zip(z["key"], emb):
        parts = str(k).split("|")
        if len(parts) < 3:
            continue
        task, ti, phrase = parts[0], parts[1], "|".join(parts[2:])
        out[(task.strip(), ti.strip(), phrase.strip())] = v
    return out


def text_matrix(text, task, dim=None):
    """[n_templates, n_classes, d] text embeddings of a task in the class order of CLASSES,
    template indices in sorted order; None if incomplete. Entries are found by class phrase
    (exact, case-insensitive), so the task name used in the key does not matter; for
    "level" by keyword (see LEVEL_KEYWORDS)."""
    if text is None:
        return None, "no text file"
    if task == "level":
        cand = {}
        for (tk, ti, ph), v in text.items():
            low = ph.lower()
            if any(low == p.lower() for ps in PHRASES.values() for p in ps):
                continue
            if tk.lower() not in ("level", "slice_level", "slice level", "slice", "sunnybrook_level"):
                continue
            for cls, kws in LEVEL_KEYWORDS.items():
                if any(kw in low for kw in kws):
                    cand[(ti, cls)] = v
                    break
        classes = CLASSES["level"]
    else:
        want = {p.lower(): c for p, c in zip(PHRASES[task], CLASSES[task])}
        cand = {}
        for (tk, ti, ph), v in text.items():
            if ph.lower() in want:
                # the same phrase under another task name would be the same text; the entry
                # whose task name equals the task wins
                if (ti, want[ph.lower()]) not in cand or tk.lower() == task:
                    cand[(ti, want[ph.lower()])] = v
        classes = CLASSES[task]
    tis = sorted({ti for ti, _ in cand}, key=lambda s: (len(s), s))
    tis = [ti for ti in tis if all((ti, c) in cand for c in classes)]
    if not tis:
        return None, "class phrases not found in the text file"
    T = np.stack([np.stack([cand[(ti, c)] for c in classes]) for ti in tis]).astype(np.float32)
    return unit(truncate(T, dim)), f"{len(tis)} templates"


def unit(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def truncate(X, dim):
    """Truncation: first `dim` dimensions, re-normalised. dim None = as stored."""
    if dim is None or dim == X.shape[-1]:
        return X  # full size: unchanged, so truncation at 768 is bit-identical to MRI literacy / linear probes
    if dim > X.shape[-1]:
        raise ValueError(f"dim {dim} larger than embedding {X.shape}")
    return unit(X[..., :dim])


# ----------------------------------------------------------------------------- splits
def fold_of(subject):
    # RULE AMBIGUITY: "split ONCE by hash of the subject id into 5 folds (seed string
    # 'egb-2026-12-19')" names neither the hash nor how seed and id are joined:
    # sha256 of "<seed string>:<subject id>", integer value modulo 5.
    h = hashlib.sha256(f"{FOLD_SEED}:{subject}".encode()).hexdigest()
    return int(h, 16) % N_FOLDS


def folds_of(subjects):
    cache = {s: fold_of(s) for s in pd.unique(np.asarray(subjects, dtype=object))}
    return np.array([cache[s] for s in subjects], dtype=int)


# ----------------------------------------------------------------------------- probes
def fit_predict_lr(Xtr, ytr, Xte, out=None):
    """Fixed classifier: standardised features, L2, C = 1.0, max_iter 2000."""
    ytr = np.asarray(ytr)
    cls = np.unique(ytr)
    if len(cls) < 2:
        return np.full(len(Xte), cls[0])
    sc = StandardScaler().fit(Xtr)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = LogisticRegression(C=LR_C, max_iter=LR_MAX_ITER).fit(sc.transform(Xtr), ytr)
    if out is not None:
        out.n_conv_warn += sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return m.predict(sc.transform(Xte))


def inner_fold_of(subject):
    # RULE AMBIGUITY (B1): "5-fold inner cross-validation (subject-level)" names no split:
    # inner fold = sha256("egb-2026-12-19:inner:" + subject id) mod 5.
    h = hashlib.sha256(f"{FOLD_SEED}:inner:{subject}".encode()).hexdigest()
    return int(h, 16) % N_INNER


def _ridge_path(Xtr, ytr, Xte, alphas):
    """Ridge predictions for every alpha (standardised features if RIDGE_STANDARDISE, intercept
    fitted), from one SVD. Returns [len(alphas), n_test]."""
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)
    mu = Xtr.mean(0)
    sd = Xtr.std(0) if RIDGE_STANDARDISE else np.ones(Xtr.shape[1])
    sd = np.where(sd > 0, sd, 1.0)
    A = (Xtr - mu) / sd
    ym = ytr.mean()
    U, sv, Vt = np.linalg.svd(A, full_matrices=False)
    uy = U.T @ (ytr - ym)
    P = ((Xte - mu) / sd) @ Vt.T
    return np.stack([P @ (sv / (sv ** 2 + a) * uy) + ym for a in alphas])


def fit_predict_ridge(Xtr, ytr, Xte, subj_tr):
    """Addendum B1: alpha chosen inside the training data by 5-fold inner subject-level
    cross-validation from RIDGE_ALPHAS (smallest pooled squared error; ties -> smaller alpha;
    RULE AMBIGUITY: the criterion is not named), then refit on all training data.
    Returns (predictions, chosen alpha)."""
    ytr = np.asarray(ytr, dtype=float)
    inner = np.array([inner_fold_of(s) for s in subj_tr])
    sse = np.zeros(len(RIDGE_ALPHAS))
    for f in np.unique(inner):
        te = inner == f
        if te.all() or (~te).sum() < 3:
            continue
        sse += ((_ridge_path(Xtr[~te], ytr[~te], Xtr[te], RIDGE_ALPHAS) - ytr[te][None, :]) ** 2).sum(1)
    alpha = RIDGE_ALPHAS[int(np.argmin(sse))]
    return _ridge_path(Xtr, ytr, Xte, [alpha])[0], alpha


def cv_predict(X, y, fold, kind="cls", out=None, subj=None):
    """Cross-validated predictions by subject fold; returns (pred, baseline_pred).
    baseline_pred (regression only) = mean of the training folds. Regression needs `subj`
    (inner folds); the alphas chosen per outer fold are left in cv_predict.last_alphas."""
    cv_predict.last_alphas = []
    y = np.asarray(y)
    pred = np.empty(len(y), dtype=y.dtype if kind == "cls" else float)
    base = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        if kind == "cls":
            pred[te] = fit_predict_lr(X[tr], y[tr], X[te], out)
        else:
            pred[te], a_ = fit_predict_ridge(X[tr], y[tr], X[te], np.asarray(subj)[tr])
            cv_predict.last_alphas.append(a_)
            base[te] = y[tr].mean()
    return pred, base


# ----------------------------------------------------------------------------- bootstrap
_W_CACHE = {}


def boot_weights(n):
    """[N_BOOT, n] resample counts of n subjects (seed 20261219; the same matrix for the same
    n, so two models evaluated on the same ordered subject list are resampled identically)."""
    if n not in _W_CACHE:
        rng = np.random.default_rng(BOOT_SEED)
        W = np.zeros((N_BOOT, n), dtype=np.float32)
        for b in range(N_BOOT):
            W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
        if len(_W_CACHE) > 12:
            _W_CACHE.clear()
        _W_CACHE[n] = W
    return _W_CACHE[n]


def ci95(a):
    a = np.asarray(a, dtype=float)
    if np.all(np.isnan(a)):
        return np.nan, np.nan
    lo, hi = np.nanpercentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def subject_codes(subj):
    """(sorted unique subjects, code per row)."""
    u, c = np.unique(np.asarray(subj, dtype=str), return_inverse=True)
    return u, c


def conf_by_subject(codes, n_subj, yt, yp, K):
    """Per-subject confusion counts [n_subj, K, K] (rows true, columns predicted)."""
    C = np.zeros((n_subj, K, K), dtype=np.float32)
    np.add.at(C, (codes, yt, yp), 1.0)
    return C


def metrics_from_conf(C):
    """C [..., K, K] -> accuracy, balanced accuracy, macro-F1, per-class recall.
    Balanced accuracy = mean recall over classes present; macro-F1 over classes that occur
    as truth or prediction (scikit-learn conventions)."""
    C = np.asarray(C, dtype=float)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    nt = C.sum(-1)
    npred = C.sum(-2)
    tot = nt.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = tp.sum(-1) / tot
        rec = np.where(nt > 0, tp / nt, np.nan)
        den = nt + npred
        f1 = np.where(den > 0, 2 * tp / den, np.nan)
        allnan_r = np.all(np.isnan(rec), axis=-1)
        bal = np.where(allnan_r, np.nan, np.nansum(rec, -1) / np.maximum((~np.isnan(rec)).sum(-1), 1))
        mf1 = np.nansum(f1, -1) / np.maximum((~np.isnan(f1)).sum(-1), 1)
    return {"accuracy": acc, "balanced_accuracy": bal, "macro_f1": mf1, "recall": rec}


def boot_conf(C_subj):
    """Bootstrap confusion matrices [N_BOOT, K, K] from per-subject counts."""
    W = boot_weights(C_subj.shape[0])
    return np.tensordot(W, C_subj, axes=(1, 0))


def eval_classification(y_true, y_pred, subj, classes):
    """Point values and subject-bootstrap intervals. y_* are class labels from `classes`.
    Returns dict metric -> (value, lo, hi); 'recall[c]' per class; '_boot' arrays; n subjects."""
    lut = {c: i for i, c in enumerate(classes)}
    yt = np.array([lut[v] for v in y_true])
    yp = np.array([lut[v] for v in y_pred])
    u, codes = subject_codes(subj)
    K = len(classes)
    Cs = conf_by_subject(codes, len(u), yt, yp, K)
    pt = metrics_from_conf(Cs.sum(0))
    bt = metrics_from_conf(boot_conf(Cs))
    res = {"_n": len(u), "_n_img": len(yt), "_subjects": u, "_C": Cs, "_boot": bt}
    for m in ("accuracy", "balanced_accuracy", "macro_f1"):
        res[m] = (float(pt[m]),) + ci95(bt[m])
    for i, c in enumerate(classes):
        res[f"recall[{c}]"] = (float(pt["recall"][i]),) + ci95(bt["recall"][:, i])
    return res


def paired_boot_diff(Ca, subj_a, Cb, subj_b, metric="balanced_accuracy"):
    """Bootstrap of metric(a) - metric(b) over the subjects common to both (paired)."""
    common = np.intersect1d(subj_a, subj_b)
    ia = np.searchsorted(subj_a, common)
    ib = np.searchsorted(subj_b, common)
    Ca, Cb = Ca[ia], Cb[ib]
    W = boot_weights(len(common))
    da = metrics_from_conf(np.tensordot(W, Ca, axes=(1, 0)))[metric]
    db = metrics_from_conf(np.tensordot(W, Cb, axes=(1, 0)))[metric]
    pt = float(metrics_from_conf(Ca.sum(0))[metric] - metrics_from_conf(Cb.sum(0))[metric])
    return (pt,) + ci95(da - db) + (len(common),)


def eval_regression(y, pred, subj, base=None):
    """MAE and R2 with subject-bootstrap intervals; baseline MAE if base is given."""
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    u, codes = subject_codes(subj)
    n = len(u)

    def agg(v):
        return np.bincount(codes, weights=v, minlength=n)

    S = np.stack([agg(np.ones_like(y)), agg(np.abs(y - pred)), agg((y - pred) ** 2), agg(y), agg(y ** 2)], 1)
    if base is not None:
        S = np.concatenate([S, agg(np.abs(y - base))[:, None]], 1)

    def stats(T):
        with np.errstate(invalid="ignore", divide="ignore"):
            mae = T[..., 1] / T[..., 0]
            sst = T[..., 4] - T[..., 3] ** 2 / T[..., 0]
            r2 = np.where(sst > 0, 1 - T[..., 2] / sst, np.nan)
            bm = T[..., 5] / T[..., 0] if T.shape[-1] > 5 else None
        return mae, r2, bm

    W = boot_weights(n).astype(np.float64)
    pm, pr, pb = stats(S.sum(0))
    bm_, br_, bb_ = stats(W @ S)
    res = {"_n": n, "mae": (float(pm),) + ci95(bm_), "r2": (float(pr),) + ci95(br_)}
    if base is not None:
        res["mae_baseline_train_mean"] = (float(pb),) + ci95(bb_)
    return res


def boot_mean_stat(values, subj, fn=None):
    """Bootstrap of a ratio-of-sums statistic: values [n, k] per row, summed per subject;
    fn maps summed [.., k] -> statistic (default: column 0 / column 1)."""
    values = np.asarray(values, float)
    u, codes = subject_codes(subj)
    S = np.zeros((len(u), values.shape[1]))
    np.add.at(S, codes, values)
    fn = fn or (lambda T: T[..., 0] / T[..., 1])
    W = boot_weights(len(u)).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(fn(S.sum(0))), ci95(fn(W @ S)), len(u)


# ----------------------------------------------------------------------------- small statistics
def majority_baseline(y):
    v, c = np.unique(np.asarray(y, dtype=str), return_counts=True)
    return float(c.max() / c.sum()), str(v[c.argmax()])


def eta_squared(values, groups):
    """One-way eta squared = SS_between / SS_total."""
    values = np.asarray(values, float)
    groups = np.asarray(groups, dtype=str)
    gm = values.mean()
    sst = ((values - gm) ** 2).sum()
    if sst <= 0:
        return np.nan
    ssb = sum((groups == g).sum() * (values[groups == g].mean() - gm) ** 2 for g in np.unique(groups))
    return float(ssb / sst)


def boot_eta_squared(values, groups, subj):
    """Eta squared with a subject bootstrap (one value per subject expected; if several, all
    rows of a drawn subject are taken)."""
    values = np.asarray(values, float)
    u, codes = subject_codes(subj)
    gl, gc = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    G = len(gl)
    # per-subject sufficient statistics per group: n, sum, sum of squares
    S = np.zeros((len(u), G, 3))
    np.add.at(S, (codes, gc), np.stack([np.ones_like(values), values, values ** 2], 1))
    W = boot_weights(len(u)).astype(np.float64)
    T = np.tensordot(W, S, axes=(1, 0))  # [B, G, 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        n = T[..., 0].sum(-1)
        gm = T[..., 1].sum(-1) / n
        sst = T[..., 2].sum(-1) - n * gm ** 2
        gmean = np.where(T[..., 0] > 0, T[..., 1] / T[..., 0], 0.0)
        ssb = (T[..., 0] * (gmean - gm[:, None]) ** 2).sum(-1)
        b = np.where(sst > 0, ssb / sst, np.nan)
    return (eta_squared(values, groups),) + ci95(b) + (len(u),)


def exact_binomial_ci(k, n, level=0.95):
    """Clopper-Pearson interval."""
    if n == 0:
        return np.nan, np.nan
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(st.beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(st.beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def sign_test(n_plus, n_minus):
    """Two-sided exact sign test (ties dropped). Returns p (1.0 if no untied pair)."""
    n = n_plus + n_minus
    if n == 0:
        return 1.0
    return float(st.binomtest(int(n_plus), int(n), 0.5, alternative="two-sided").pvalue)


def weighted_median_rows(sorted_w):
    """sorted_w [B, P]: weights of values already in ascending order. Index of the weighted
    (lower) median per row; -1 where the row has no weight."""
    cs = np.cumsum(sorted_w, axis=1)
    tot = cs[:, -1]
    idx = (cs >= tot[:, None] / 2).argmax(1)
    return np.where(tot > 0, idx, -1)


# ----------------------------------------------------------------------------- F3 matched subset
def age_decade(age):
    return (np.floor(np.asarray(age, float) / 10) * 10).astype(int)


def matched_subset(subj_df, sites, seed=MATCH_SEED):
    """F3: strata = sex x age decade; in each stratum the same number of subjects per site
    (the minimum over `sites`), drawn with seed 20261219.
    subj_df: one row per subject with columns subject, site, sex, age (all known).
    Returns (sorted list of chosen subjects, table DataFrame of counts per stratum,
    dict subject -> fold, dict subject -> matched-set id).
    ADDENDUM A2: the folds keep each matched set (one subject per site from the same
    stratum; the i-th drawn subject of every site) together; a set's fold =
    sha256("egb-2026-12-19:" + its sorted subject ids joined by "|") mod 5."""
    d = subj_df[subj_df["site"].isin(sites)].copy()
    d = d[d["sex"].notna() & d["age"].notna()]
    d["decade"] = age_decade(d["age"])
    rng = np.random.default_rng(seed)
    chosen, rows, set_fold, set_id = [], [], {}, {}
    for (sex, dec), g in sorted(d.groupby(["sex", "decade"]), key=lambda kv: kv[0]):
        avail = {s: sorted(g.loc[g["site"] == s, "subject"]) for s in sites}
        m = min(len(v) for v in avail.values())
        row = {"sex": sex, "decade": int(dec), "taken_per_site": m}
        drawn = {}
        for s in sites:
            row[f"available_{s}"] = len(avail[s])
            if m > 0:
                drawn[s] = [str(x) for x in rng.choice(avail[s], size=m, replace=False)]
                chosen += drawn[s]
        for i in range(m):
            members = sorted(drawn[s][i] for s in sites)
            h = hashlib.sha256(f"{FOLD_SEED}:{'|'.join(members)}".encode()).hexdigest()
            for x in members:
                set_fold[x] = int(h, 16) % N_FOLDS
                set_id[x] = h[:16]
        rows.append(row)
    return sorted(chosen), pd.DataFrame(rows), set_fold, set_id


# ----------------------------------------------------------------------------- Linear probes shortcut samples
def _cells(subj_df, site_a, site_b):
    return {(s, x): sorted(subj_df.loc[(subj_df["site"] == s) & (subj_df["sex"] == x), "subject"])
            for s in (site_a, site_b) for x in ("M", "F")}


def confounded_sample(subj_df, site_a, site_b, major_sex_a, rng, ratio=SHORTCUT_RATIO):
    """Site-confounded sample built by subsampling: site A `ratio` of `major_sex_a`, site B
    `ratio` of the other sex, the same number of subjects from both sites (so sex stays
    balanced overall). Largest such sample. Returns (subjects, counts dict)."""
    other = "F" if major_sex_a == "M" else "M"
    cells = _cells(subj_df, site_a, site_b)
    k = round(ratio / (1 - ratio))  # 9 majority subjects for each minority subject
    n_major = min(len(cells[(site_a, major_sex_a)]), len(cells[(site_b, other)]),
                  k * len(cells[(site_a, other)]), k * len(cells[(site_b, major_sex_a)]))
    n_minor = n_major // k  # exact 90:10: 9 majority subjects for every minority subject
    if n_minor < 1:
        return [], {}
    n_major = n_minor * k
    take = {(site_a, major_sex_a): n_major, (site_a, other): n_minor,
            (site_b, other): n_major, (site_b, major_sex_a): n_minor}
    chosen = []
    for key in sorted(take):
        chosen += list(rng.choice(cells[key], size=take[key], replace=False))
    return sorted(chosen), {f"{s}_{x}": n for (s, x), n in sorted(take.items())}


def balanced_sample(subj_df, site_a, site_b, n_per_site, rng):
    """Balanced comparison sample: each site half men, half women, `n_per_site` subjects per
    site (cut to what every cell can give). Returns (subjects, counts dict)."""
    cells = _cells(subj_df, site_a, site_b)
    n_cell = min([n_per_site // 2] + [len(v) for v in cells.values()])
    chosen = []
    for key in sorted(cells):
        if n_cell > 0:
            chosen += list(rng.choice(cells[key], size=n_cell, replace=False))
    return sorted(chosen), {f"{s}_{x}": n_cell for (s, x) in sorted(cells)}


def pick_two_sites(sites_counts):
    """F3 second version / shortcut test: "Guys against HH". Names are matched loosely; if
    they cannot be found, the two largest sites are used (and this is logged by the caller)."""
    a = [s for s in sites_counts if str(s).lower().startswith("guy")]
    b = [s for s in sites_counts if str(s).lower() in ("hh", "hammersmith") or str(s).lower().startswith("hammer")]
    if a and b:
        return a[0], b[0], "by name"
    top = sorted(sites_counts, key=lambda s: -sites_counts[s])[:2]
    if len(top) < 2:
        return None, None, "fewer than two sites"
    return top[0], top[1], "two largest sites (names Guys / HH not found)"


def fmt_setting(**kw):
    return ";".join(f"{k}={v}" for k, v in kw.items() if v is not None)


def permutation_chance(X, y, fold, set_ids, classes, out=None, n_perm=N_PERM, seed=PERM_SEED):
    """Addendum B2: empirical chance level of the matched-subset site probe. The site labels
    are permuted WITHIN matched sets (features and folds unchanged), the same cross-validated
    probe is run, balanced accuracy is taken; n_perm permutations, seed 20261219 (the same
    permutations for every model on the same subjects). Returns (mean, 2.5 %, 97.5 %)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    lut = {c: i for i, c in enumerate(classes)}
    groups = [np.where(np.asarray(set_ids) == g)[0] for g in sorted(set(set_ids))]
    vals = np.empty(n_perm)
    for b in range(n_perm):
        yp = y.copy()
        for ix in groups:
            yp[ix] = y[rng.permutation(ix)]
        pred, _ = cv_predict(X, yp, fold, "cls", out)
        C = np.zeros((len(classes), len(classes)))
        np.add.at(C, ([lut[v] for v in yp], [lut[v] for v in pred]), 1.0)
        vals[b] = metrics_from_conf(C)["balanced_accuracy"]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)
