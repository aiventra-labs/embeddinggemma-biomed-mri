"""SYNTHETIC embeddings for testing the analysis scripts (rule K7). NOT A RESULT.

Writes a complete emb-dir in the K6 layout (datasets ixi, sunnybrook, mrart, ixi_processing; the
seven model names; text files; multi-view files sunnybrook__<model>__multiview.npz with keys
"<case>|ED+ES", as extract.py writes them) made of random vectors with
PLANTED structure, and planted.json with the planted values that the analysis must recover.
No image, no model and no real embedding is read. Fixed seed.

Planted structure (fake models carry the real file names only so that the scripts find them):
  egb        sequence, plane, modality: zero-shot perfect (STRONG); T2 / PD separated only in
             dimensions 512-767 (truncation: T2 and PD "lose", T1 keeps); site strongly encoded
             (ENCODES SITE); sequence signal strength depends on site (eta squared large);
             sex weak next to site (SHORTCUT TAKEN); age encoded; processing sensitivity variant shifts of known
             size; cardiac multi-view carries the group for all cases, one phase is wrong for 6.
  eg2        no sequence information at all (zero-shot BELOW BASELINE, few-shot at chance);
             plane right for exactly 70 % of images; "MRI" for exactly 85 %; no site signal
             but age strongly encoded (site decodable only through age -> gone in the matched
             subset); multi-view = one phase (no advantage); processing sensitivity shifts all 0.05.
  medsiglip  sequence right for exactly 75 % of images with templates 0-3, template 4 has T2
             and PD exchanged; plane 95 %; site encoded about as weakly as in the controls (same
             strength after normalisation)
             (ONLY AS MUCH AS RAW PIXELS); sex strong; no age; constant sequence strength.
  siglip2    sequence in the image but every phrase points at the next class (zero-shot
             accuracy 0, BELOW BASELINE; few-shot
             high); no site signal, strong sex (shortcut NOT taken); no age; cardiac: end-systole
             embedding carries the group (concatenation beats one phase).
  untrained_all / untrained_vision / rawpix: weak site signal only (same strength as
             medsiglip); rawpix is 1024-d and z-scored per image; untrained_all has an
             unrelated text file, the other two have none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from embeddinggemma_mri.paths import OUT_DIR

SEED = 20261219
D = 768
MODELS = ["egb", "eg2", "medsiglip", "siglip2", "untrained_all", "untrained_vision", "rawpix"]
INDEX_COLUMNS = ["key", "dataset", "subject", "site", "sequence", "plane", "sex", "age", "group",
                 "phase", "level", "variant", "path"]
SEQS = ["T1", "T2", "PD"]
PLANES = ["axial", "coronal", "sagittal"]
MODS = ["MRI", "CT", "XRAY", "US"]
SITES = ["Guys", "HH", "IOP"]
SITE_N = {"Guys": 319, "HH": 185, "IOP": 73}
TEMPLATES = ["{}", "an MRI image, {}", "a brain MRI, {}", "radiology image: {}", "this is {}"]
PHRASES = {
    "sequence": ["T1-weighted", "T2-weighted", "proton density-weighted"],
    "plane": ["axial plane", "coronal plane", "sagittal plane"],
    "modality": ["magnetic resonance imaging (MRI)", "computed tomography (CT)", "X-ray radiograph", "ultrasound"],
    "phase": ["end-diastole", "end-systole"],
    "level": ["basal slice", "mid-ventricular slice", "apical slice"],
    "group": ["normal heart", "left ventricular hypertrophy", "heart failure",
              "heart failure with myocardial infarction"],
}
GROUPS = ["Normal", "Hypertrophy", "Heart failure without infarct", "Heart failure with infarct"]
GROUP_N = [9, 12, 12, 12]
GROUP_CODE = dict(zip(GROUPS, ["SC-N", "SC-HYP", "SC-HF-NI", "SC-HF-I"]))  # as in the real index
# variant names, keys and the axial-only processing sensitivity sets as written by prepare.py
VARIANTS = ["orig", "rigid_o1", "rigid_o3", "rigid_o5", "down2_bilinear", "down2_bicubic", "win_1_99",
            "win_5_95", "globalwin", "jpeg90", "jpeg50", "noise2"]
PROCESSING_PLANES = [0]  # axial only
BETA = 0.2  # Processing sensitivity: planted cosine distance between different subjects (same site, plane)

# Processing sensitivity planted shifts: variant -> (fraction of the between-subject distance, shared direction?)
PROCESSING_PLAN = {
    "egb": {"rigid_o1": (0.03, False), "rigid_o3": (0.02, False),
            "rigid_o5": (0.02, True), "down2_bilinear": (0.30, True),
            "down2_bicubic": (0.20, False), "win_1_99": (0.08, True),
            "win_5_95": (0.80, True), "globalwin": (0.70, False), "jpeg90": (0.05, False),
            "jpeg50": (0.30, True), "noise2": (1.20, False)},
    "eg2": {v: (0.05, False) for v in VARIANTS[1:]},
}
PROCESSING_DEFAULT = {v: (0.15, True) for v in VARIANTS[1:]}
PROCESSING_FLIP = {"egb": ("win_5_95", 0.25)}  # exactly 25 % of images change the carried plane

SPEC = {
    #            sequence   plane     modality  site  sex   age   seq amplitude by site
    "egb":       dict(p_seq=1.00, p_plane=1.00, p_mod=1.00, a_site=1.0, a_sex=0.10, a_age=0.30,
                      seq_amp={"Guys": 1.0, "HH": 0.8, "IOP": 0.6}, seq_jit=0.10, text="good"),
    "eg2":       dict(p_seq=None, p_plane=0.70, p_mod=0.85, a_site=0.0, a_sex=0.60, a_age=0.50,
                      seq_amp=None, seq_jit=0.0, text="good"),
    "medsiglip": dict(p_seq=0.75, p_plane=0.95, p_mod=1.00, a_site=0.055, a_sex=0.60, a_age=0.0,
                      seq_amp={"Guys": 1.0, "HH": 1.0, "IOP": 1.0}, seq_jit=0.0, text="good",
                      perm={("sequence", 4): [0, 2, 1]}),
    "siglip2":   dict(p_seq=1.00, p_plane=1.00, p_mod=1.00, a_site=0.0, a_sex=0.60, a_age=0.0,
                      seq_amp={"Guys": 1.0, "HH": 1.0, "IOP": 1.0}, seq_jit=0.0, text="shifted"),
    "untrained_all":    dict(p_seq=None, p_plane=None, p_mod=None, a_site=0.045, a_sex=0.0,
                             a_age=0.0, seq_amp=None, seq_jit=0.0, text="random"),
    "untrained_vision": dict(p_seq=None, p_plane=None, p_mod=None, a_site=0.045, a_sex=0.0,
                             a_age=0.0, seq_amp=None, seq_jit=0.0, text=None),
    "rawpix":           dict(p_seq=None, p_plane=None, p_mod=None, a_site=0.045, a_sex=0.0,
                             a_age=0.0, seq_amp=None, seq_jit=0.0, text=None),
}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def model_rng(model, tag):
    h = int(hashlib.sha256(f"{SEED}|{model}|{tag}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)


def ortho_dirs(n, d, rng, lo=0, hi=None):
    """n orthonormal directions supported on dimensions [lo, hi)."""
    hi = d if hi is None else hi
    q, _ = np.linalg.qr(rng.normal(size=(hi - lo, n)))
    out = np.zeros((n, d))
    out[:, lo:hi] = q.T
    return out


def carry(true, p, K, rng, strata):
    """Carried class per image: the true class for exactly round(p * n) images of every
    stratum, the cyclically next class for the others."""
    true = np.asarray(true)
    c = true.copy()
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        n_wrong = len(idx) - int(round(p * len(idx)))
        wrong = rng.choice(idx, size=n_wrong, replace=False)
        c[wrong] = (true[wrong] + 1) % K
    return c


def finish(model, V):
    V = unit(V)
    if model == "rawpix":  # raw pixels: z-scored per image
        V = (V - V.mean(1, keepdims=True)) / V.std(1, keepdims=True)
    return V.astype(np.float32)


def save_npz(out_dir, name, emb, keys):
    np.savez(os.path.join(out_dir, name), emb=np.asarray(emb, dtype=np.float32), key=np.asarray(keys, dtype=str))


class Dirs:
    """Signal directions of one fake model."""

    def __init__(self, model):
        d = 1024 if model == "rawpix" else D
        self.d = d
        r = model_rng(model, "dirs")
        if model == "egb":
            # everything in dimensions 0-255 except the T2 / PD difference (512-767)
            base = ortho_dirs(25, d, r, 0, 256)
            delta = ortho_dirs(1, d, r, 512, 768)[0]
            self.seq = np.stack([base[0], (base[1] + delta) / np.sqrt(2), (base[1] - delta) / np.sqrt(2)])
        else:
            base = ortho_dirs(25, d, r)
            self.seq = base[0:3]
        self.plane = base[3:6]
        self.mod = base[6:10]
        self.site = base[10:13]
        self.sex = base[13]
        self.age = base[14]
        self.common = base[15]
        self.phase = base[16:18]
        self.level = base[18:21]
        self.group = base[21:25]
        self.text_common = unit(r.normal(size=d))


def text_file(out_dir, model, dirs, spec, planted):
    if spec["text"] is None:
        return
    r = model_rng(model, "text")
    keys, vecs = [], []
    table = {"sequence": dirs.seq, "plane": dirs.plane, "modality": dirs.mod, "phase": dirs.phase,
             "level": dirs.level, "group": dirs.group}
    perm = spec.get("perm", {})
    for task, phrases in PHRASES.items():
        for ti in range(len(TEMPLATES)):
            pm = perm.get((task, ti), list(range(len(phrases))))
            for ci, ph in enumerate(phrases):
                if spec["text"] == "random" or (task == "sequence" and spec["p_seq"] is None and spec["seq_amp"] is None):
                    v = dirs.text_common + 1.0 * unit(r.normal(size=dirs.d))
                elif spec["text"] == "shifted":  # every phrase points at the next class: always wrong
                    v = dirs.text_common + table[task][(ci + 1) % len(phrases)] + 0.3 * unit(r.normal(size=dirs.d))
                else:
                    v = dirs.text_common + table[task][pm[ci]] + 0.3 * unit(r.normal(size=dirs.d))
                keys.append(f"{task}|{ti}|{ph}")
                vecs.append(unit(v))
    save_npz(out_dir, f"text__{model}.npz", np.stack(vecs), keys)


# --------------------------------------------------------------------------------- IXI
def make_ixi_subjects(rng):
    rows = []
    ids = rng.choice(np.arange(2, 663), size=577, replace=False)
    ids.sort()
    site = np.array(sum(([s] * n for s, n in SITE_N.items()), []))
    rng.shuffle(site)
    age_par = {"Guys": (55.0, 13.0), "HH": (50.0, 14.0), "IOP": (29.0, 5.0)}  # IOP younger (F1)
    for i, s in zip(ids, site):
        m, sd = age_par[s]
        rows.append({"subject": f"IXI{i:03d}", "site": s, "sex": "M" if rng.random() < 0.45 else "F",
                     "age": float(np.clip(rng.normal(m, sd), 20.0, 86.0))})
    sub = pd.DataFrame(rows)
    unknown = rng.choice(len(sub), size=17, replace=False)  # about 3 % without sex / age
    sub["known"] = True
    sub.loc[unknown, "known"] = False
    return sub


def make_ixi(out_dir, sub, planted):
    rows = []
    for _, s in sub.iterrows():
        for q in SEQS:
            for p in PLANES:
                key = f"{s.subject}_{q}_{p}"
                rows.append({"key": key, "dataset": "ixi", "subject": s.subject, "site": s.site,
                             "sequence": q, "plane": p, "sex": s.sex if s.known else "",
                             "age": f"{s.age:.2f}" if s.known else "", "group": "", "phase": "",
                             "level": "", "variant": "",
                             "path": f"SYNTHETIC/ixi/{s.subject}_{q}_{p}.png"})
    idx = pd.DataFrame(rows)[INDEX_COLUMNS]
    idx.to_csv(os.path.join(out_dir, "ixi__index.csv"), index=False)
    n = len(idx)
    subj_code = pd.Categorical(idx["subject"], categories=list(sub["subject"])).codes
    q = idx["sequence"].map({k: i for i, k in enumerate(SEQS)}).to_numpy()
    p = idx["plane"].map({k: i for i, k in enumerate(PLANES)}).to_numpy()
    site = idx["site"].map({k: i for i, k in enumerate(SITES)}).to_numpy()
    sexs = np.where(sub["sex"].to_numpy()[subj_code] == "M", 1.0, -1.0)
    zage = (sub["age"].to_numpy()[subj_code] - 48.0) / 15.0

    for model in MODELS:
        spec, dirs = SPEC[model], Dirs(model)
        r = model_rng(model, "ixi")
        d = dirs.d
        V = 1.5 * dirs.common[None, :] + 0.5 * unit(r.normal(size=(len(sub), d)))[subj_code]
        V += 0.5 * unit(r.normal(size=(n, d)))
        pl = planted.setdefault(model, {})
        # sequence
        if spec["seq_amp"] is not None:
            cq = carry(q, spec["p_seq"], 3, r, strata=p)
            amp = np.array([spec["seq_amp"][s] for s in SITES])[site] + spec["seq_jit"] * r.normal(size=n)
            V += amp[:, None] * dirs.seq[cq]
            perm = spec.get("perm", {})
            if spec["text"] == "good":
                for plane_i, plane in enumerate(PLANES):
                    m = p == plane_i
                    accs = []
                    for ti in range(5):
                        pm = perm.get(("sequence", ti), [0, 1, 2])
                        pred = np.array([pm.index(c) for c in cq[m]])
                        accs.append(float((pred == q[m]).mean()))
                    pl[f"zs_sequence_{plane}_acc_per_template"] = accs
                    pl[f"zs_sequence_{plane}_acc_mean"] = float(np.mean(accs))
        # plane
        if spec["p_plane"] is not None:
            cp = carry(p, spec["p_plane"], 3, r, strata=q)
            V += 1.0 * dirs.plane[cp]
            if spec["text"] == "good":
                pl["zs_plane_T1_acc_mean"] = float((cp[q == 0] == p[q == 0]).mean())
        # modality (true class always MRI = 0)
        if spec["p_mod"] is not None:
            cm = carry(np.zeros(n, int), spec["p_mod"], 4, r, strata=p)
            V += 1.0 * dirs.mod[cm]
            if spec["text"] == "good":
                for plane_i, plane in enumerate(PLANES):
                    pl[f"zs_modality_{plane}_frac_mri"] = float((cm[p == plane_i] == 0).mean())
        V += spec["a_site"] * dirs.site[site]
        V += spec["a_sex"] * sexs[:, None] * dirs.sex[None, :]
        V += spec["a_age"] * zage[:, None] * dirs.age[None, :]
        save_npz(out_dir, f"ixi__{model}.npz", finish(model, V), idx["key"])
        text_file(out_dir, model, dirs, spec, planted)
        del V


# --------------------------------------------------------------------------------- Processing sensitivity
def make_processing_set(out_dir, dataset, subjects, sites, planted):
    rows = []
    for s, site in zip(subjects, sites):
        for p in [PLANES[i] for i in PROCESSING_PLANES]:
            for v in VARIANTS:
                key = f"{s}_T1_{p}_{v}"
                rows.append({"key": key, "dataset": dataset, "subject": s, "site": site, "sequence": "T1",
                             "plane": p, "sex": "", "age": "", "group": "", "phase": "", "level": "",
                             "variant": v, "path": f"SYNTHETIC/{dataset}/{s}_T1_{p}_{v}.png"})
    idx = pd.DataFrame(rows)[INDEX_COLUMNS]
    idx.to_csv(os.path.join(out_dir, f"{dataset}__index.csv"), index=False)
    site_names = sorted(set(sites))
    n_img = len(subjects) * len(PROCESSING_PLANES)  # originals
    for model in MODELS:
        spec, dirs = SPEC[model], Dirs(model)
        r = model_rng(model, dataset)
        d = dirs.d
        a_site = 1.0 if model == "egb" else spec["a_site"]

        def g_vec(plane_i, site):
            g = 1.5 * dirs.common + dirs.mod[0] + a_site * dirs.site[site_names.index(site) % 3]
            if spec["p_plane"] is not None:
                g = g + dirs.plane[plane_i]
            if spec["seq_amp"] is not None:
                g = g + dirs.seq[0]
            return unit(g)

        plan = PROCESSING_PLAN.get(model, PROCESSING_DEFAULT)
        flip_variant, flip_frac = PROCESSING_FLIP.get(model, (None, 0.0))
        shared = {v: unit(r.normal(size=d)) for v in VARIANTS}
        emb = {}
        img = [(s, site, pi) for s, site in zip(subjects, sites) for pi in PROCESSING_PLANES]
        U = unit(r.normal(size=(n_img, d)))
        base = np.zeros((n_img, d))
        for j, (s, site, pi) in enumerate(img):
            g = g_vec(pi, site)
            u = unit(U[j] - (U[j] @ g) * g)
            U[j] = u
            base[j] = np.sqrt(1 - BETA) * g + np.sqrt(BETA) * u
            emb[(s, PLANES[pi], "orig")] = base[j]
        for v in VARIANTS[1:]:
            f, is_shared = plan[v]
            jit = np.exp(0.15 * np.linspace(-1, 1, n_img))
            r.shuffle(jit)
            flip = np.zeros(n_img, bool)
            if v == flip_variant:
                flip[r.choice(n_img, size=int(round(flip_frac * n_img)), replace=False)] = True
            for j, (s, site, pi) in enumerate(img):
                if flip[j]:  # the variant is read as the next plane: same subject part, other plane part
                    g2 = g_vec((pi + 1) % 3, site)
                    u2 = unit(U[j] - (U[j] @ g2) * g2)
                    emb[(s, PLANES[pi], v)] = np.sqrt(1 - BETA) * g2 + np.sqrt(BETA) * u2
                    continue
                b = base[j]
                w = shared[v] if is_shared else r.normal(size=d)
                w = unit(w - (w @ b) * b)
                cos = 1 - f * jit[j] * BETA
                emb[(s, PLANES[pi], v)] = cos * b + np.sqrt(1 - cos ** 2) * w
        V = np.stack([emb[(row.subject, row.plane, row.variant)] for row in idx.itertuples()])
        save_npz(out_dir, f"{dataset}__{model}.npz", finish(model, V), idx["key"])
        pl = planted.setdefault(model, {})
        if model in PROCESSING_PLAN:
            pl[f"processing_{dataset}_fraction"] = {v: plan[v][0] for v in VARIANTS[1:]}
            pl[f"processing_{dataset}_shared_direction"] = {v: plan[v][1] for v in VARIANTS[1:]}
        if model in PROCESSING_FLIP:
            pl[f"processing_{dataset}_plane_change"] = {flip_variant: int(round(flip_frac * n_img)) / n_img}


# --------------------------------------------------------------------------------- Sunnybrook
def make_sunnybrook(out_dir, planted):
    r0 = np.random.default_rng(SEED + 5)
    cases, groups = [], []
    k = 1
    for g, n in zip(GROUPS, GROUP_N):
        for _ in range(n):
            cases.append(f"SCD{k:05d}01")
            groups.append(g)
            k += 1
    order = r0.permutation(len(cases))
    groups = [groups[i] for i in order]  # case numbers are not sorted by group
    gcode = np.array([GROUPS.index(g) for g in groups])
    views = [("ED", "mid"), ("ES", "mid"), ("ED", "basal"), ("ED", "apical")]
    rows = []
    for c, g in zip(cases, groups):
        for ph, lv in views:
            rows.append({"key": f"{c}_{lv}_{ph}", "dataset": "sunnybrook", "subject": c, "site": "sunnybrook",
                         "sequence": "cine", "plane": "short-axis", "sex": "", "age": "", "group": GROUP_CODE[g],
                         "phase": ph, "level": lv, "variant": "", "path": f"SYNTHETIC/sunnybrook/{c}_{ph}_{lv}.png"})
    idx = pd.DataFrame(rows)[INDEX_COLUMNS]
    idx.to_csv(os.path.join(out_dir, "sunnybrook__index.csv"), index=False)
    # one-phase group signal is wrong for 3 HF and 3 HF-I cases (they carry the other one)
    carried = gcode.copy()
    swapped = []
    for a, b in ((2, 3), (3, 2)):
        pick = r0.choice(np.where(gcode == a)[0], size=3, replace=False)
        carried[pick] = b
        swapped += [cases[i] for i in pick]
    # the apical slice of exactly 9 cases carries "mid"
    lv_wrong = set(r0.choice(len(cases), size=9, replace=False).tolist())
    planted["sunnybrook"] = {"swapped_cases": sorted(swapped), "one_phase_group_acc": 39 / 45,
                             "multi_view_group_acc": 1.0, "sign_test_n_plus": 6, "sign_test_n_minus": 0,
                             "sign_test_p": 2 * 0.5 ** 6, "zs_level_acc": (135 - 9) / 135,
                             "zs_phase_acc": 1.0}
    mv_models = {"egb": "right", "eg2": "as_one_phase", "untrained_all": "none", "untrained_vision": "none"}
    for model in MODELS:
        dirs = Dirs(model)
        d = dirs.d
        r = model_rng(model, "sunnybrook")
        informative = model in ("egb", "eg2", "medsiglip", "siglip2")
        case_part = 0.4 * unit(r.normal(size=(len(cases), d)))
        keys, vecs, mkeys, mvecs = [], [], [], []
        for ci, c in enumerate(cases):
            for ph, lv in views:
                v = 1.5 * dirs.common + case_part[ci] + 0.5 * unit(r.normal(size=d))
                if informative:
                    v = v + dirs.phase[0 if ph == "ED" else 1]
                    lcode = ["basal", "mid", "apical"].index(lv)
                    if lv == "apical" and ci in lv_wrong:
                        lcode = 1
                    v = v + dirs.level[lcode]
                    if (ph, lv) == ("ED", "mid"):
                        v = v + 2.5 * dirs.group[carried[ci]]
                    if (ph, lv) == ("ES", "mid") and model == "siglip2":
                        v = v + 5.0 * dirs.group[gcode[ci]]
                keys.append(f"{c}_{lv}_{ph}")
                vecs.append(v)
            if model in mv_models:
                v = 1.5 * dirs.common + case_part[ci] + 0.5 * unit(r.normal(size=d))
                if mv_models[model] == "right":
                    v = v + 2.5 * dirs.group[gcode[ci]]
                elif mv_models[model] == "as_one_phase":
                    v = v + 2.5 * dirs.group[carried[ci]]
                mkeys.append(f"{c}|ED+ES")
                mvecs.append(v)
        save_npz(out_dir, f"sunnybrook__{model}.npz", finish(model, np.stack(vecs)), keys)
        if mkeys:  # as extract.py: sunnybrook__<model>__multiview.npz, keys "<case>|ED+ES"
            save_npz(out_dir, f"sunnybrook__{model}__multiview.npz", finish(model, np.stack(mvecs)), mkeys)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "synthetic_emb"))
    a = ap.parse_args()
    if "synthetic" not in os.path.basename(os.path.normpath(a.out)).lower():
        raise SystemExit("REFUSED: the output directory name must contain 'synthetic'.")
    os.makedirs(a.out, exist_ok=False)
    rng = np.random.default_rng(SEED)
    planted = {"_note": "SYNTHETIC code test, not a result. Planted values computed from the "
                        "planted class flags, never from the embeddings.", "_seed": SEED, "_beta": BETA}
    sub = make_ixi_subjects(rng)
    make_ixi(a.out, sub, planted)
    proc = sub.iloc[np.sort(rng.choice(len(sub), size=100, replace=False))]
    make_processing_set(a.out, "ixi_processing", list(proc["subject"]), list(proc["site"]), planted)
    mr = [f"sub-{i:06d}" for i in sorted(rng.choice(np.arange(100000, 999999), size=28, replace=False))]
    make_processing_set(a.out, "mrart", mr, ["mrart"] * 28, planted)
    make_sunnybrook(a.out, planted)
    with open(os.path.join(a.out, "planted.json"), "x") as f:
        json.dump(planted, f, indent=1)
    with open(os.path.join(a.out, "SYNTHETIC_README.txt"), "x") as f:
        f.write("SYNTHETIC embeddings written by tests/make_synthetic.py for testing the "
                "analysis scripts (rule K7). Random vectors with planted structure. NOT A RESULT.\n")
    print("written", a.out, "files:", len(os.listdir(a.out)))


if __name__ == "__main__":
    main()
