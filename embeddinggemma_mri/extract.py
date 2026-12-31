"""Embedding extraction (rule: method/prereg_mri_audit_2026-12-19.md, K1-K4, K6). No evaluation result is computed here.

usage: extract.py <ixi|sunnybrook|mrart|ixi_processing|text|all> <egb|eg2|medsiglip|siglip2|untrained_all|untrained_vision|rawpix>
  <dataset> <model> -> <out>/emb/<dataset>__<model>.npz   (emb [n, d] float32, key [n]); row order = <dataset>__index.csv
  sunnybrook with egb / eg2 / untrained_* also -> sunnybrook__<model>__multiview.npz (keys "<case>|ED+ES": mid slice ED then ES in one input)
  text <model>      -> <out>/emb/text__<model>.npz        (keys "<task>|<template index>|<class phrase>")
  all <model>       -> the four datasets, then text, with one model load
Each output has a side file <name>.meta.json (model weight sha256, code hash, dtype, counts, time, memory) and a log
<out>/extract_<dataset>__<model>.log (<out> = MRI_EVAL_OUT_DIR, paths.py). Resumable: a finished output is skipped; an interrupted image run continues from
<out>/emb/_partial/. float32 for every model (K1), batch size 16, one model in memory, images read from the prepared PNGs batch by batch.

Routes (K2, K3): egb = E.load_model("float32"); eg2 = E.load_embeddinggemma2("float32"); images raw (no prefix), label texts with
prompt_name "SearchQuery". medsiglip / siglip2 = their image and text towers (SiglipEmbedder), plain text. untrained_all =
load_untrained_control("all", seed 0), untrained_vision = load_untrained_control("vision", seed 0) (texts also with "SearchQuery"; for
untrained_vision the text side is the trained one). rawpix = 8-bit grey image reduced to 32 x 32 (PIL BILINEAR, which averages over the
reduction support), flattened to 1024 values, z-scored per feature across the dataset (population sd; a constant feature becomes 0).
"""
from __future__ import annotations
import sys, os, json, csv, time, hashlib, resource
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
from embeddinggemma_mri import common as E, paths
OUT = Path(paths.OUT_DIR); EMB = OUT / "emb"; PART = EMB / "_partial"
DATASETS = ("ixi", "sunnybrook", "mrart", "ixi_processing"); MODELS = ("egb", "eg2", "medsiglip", "siglip2", "untrained_all", "untrained_vision", "rawpix"); EG = ("egb", "eg2", "untrained_all", "untrained_vision")
WEIGHTS = {"egb": E.MODEL_DIR, "eg2": E.EG2_DIR, "medsiglip": E.MEDSIGLIP_DIR, "siglip2": E.SIGLIP2_DIR, "untrained_all": E.MODEL_DIR, "untrained_vision": E.MODEL_DIR}
BATCH = 16; CHUNK = 160
TEMPLATES = ["{}", "an MRI image, {}", "a brain MRI, {}", "radiology image: {}", "this is {}"]  # MRI-literacy rule; the same five for cardiac (F5: "five templates")
PHRASES = {"sequence": ["T1-weighted", "T2-weighted", "proton density-weighted"], "plane": ["axial plane", "coronal plane", "sagittal plane"],
           "modality": ["magnetic resonance imaging (MRI)", "computed tomography (CT)", "X-ray radiograph", "ultrasound"],
           "phase": ["end-diastole", "end-systole"],
           "level": ["basal slice", "mid-ventricular slice", "apical slice"],  # NOT given in the rule (F5 b names the task but no phrases): chosen here before any embedding, flagged in the report
           "group": ["normal heart", "left ventricular hypertrophy", "heart failure", "heart failure with myocardial infarction"]}
LOG = None
def P(*s):
    t = " ".join(str(x) for x in s); print(t, flush=True)
    if LOG: LOG.write(t + "\n"); LOG.flush()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
def sha_file(p, _c={}):
    p = str(p)
    if p not in _c:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
        _c[p] = h.hexdigest()
    return _c[p]
def code_hash(): return hashlib.sha256((HERE / "prepare.py").read_bytes() + (HERE / "common.py").read_bytes()).hexdigest()
def gpu_peak():
    import torch; return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
def index(ds):
    with open(EMB / f"{ds}__index.csv") as f: rows = list(csv.DictReader(f))
    keys = [r["key"] for r in rows]; assert len(set(keys)) == len(keys); return rows, keys
def load_img(r): return Image.open(OUT / r["path"]).convert("L")

class Model:
    def __init__(self, name):
        self.name = name; t0 = time.time()
        if name == "rawpix": self.m = None; self.wsha = "none (raw pixels)"; self.note = "32x32 PIL BILINEAR, z-scored per feature across the dataset"
        else:
            self.wsha = sha_file(Path(WEIGHTS[name]) / "model.safetensors")
            if name == "egb": self.m = E.load_model("float32", "cuda"); self.note = "E.load_model float32"
            elif name == "eg2": self.m = E.load_embeddinggemma2("float32", "cuda"); self.note = "E.load_embeddinggemma2 float32"
            elif name == "medsiglip": self.m = E.load_medsiglip("float32", "cuda"); self.note = "E.load_medsiglip float32"
            elif name == "siglip2": self.m = E.load_siglip2("float32", "cuda"); self.note = "E.load_siglip2 float32"
            elif name == "untrained_all": self.m = E.load_untrained_control("all", 0, "float32", "cuda"); self.note = "E.load_untrained_control(scope=all, seed=0) float32; weight hash = the checkpoint whose config and architecture are used"
            elif name == "untrained_vision": self.m = E.load_untrained_control("vision", 0, "float32", "cuda"); self.note = "E.load_untrained_control(scope=vision, seed=0) float32; weight hash = the checkpoint it starts from"
        self.load_s = time.time() - t0
    def images(self, ims): return E.embed_images(self.m, ims, batch_size=BATCH) if self.name in EG else self.m.embed_images(ims, batch_size=BATCH)
    def texts(self, tx): return E.embed_texts(self.m, tx, prompt_name="SearchQuery", batch_size=BATCH) if self.name in EG else self.m.embed_texts(tx, batch_size=BATCH)
    def multiview(self, studies): return E.embed_multiview(self.m, studies, batch_size=4)

def check_and_save(name, emb, keys, M, t0, extra, unit=True):
    emb = np.ascontiguousarray(emb, dtype=np.float32); keys = np.array(keys); assert emb.shape[0] == len(keys) == len(set(keys.tolist())); assert np.isfinite(emb).all(), "non-finite embedding"
    nrm = np.linalg.norm(emb.astype(np.float64), axis=1); dup = emb.shape[0] - len({hashlib.sha256(r.tobytes()).hexdigest() for r in emb})
    if unit: assert np.abs(nrm - 1).max() < 1e-4, f"norms not 1: {nrm.min()} to {nrm.max()}"
    tmp = EMB / f"{name}.tmp.npz"; np.savez(tmp, emb=emb, key=keys); os.replace(tmp, EMB / f"{name}.npz")
    meta = dict(file=f"{name}.npz", model=M.name, route=M.note, weight_file_sha256=M.wsha, code_sha256_prepare_plus_common=code_hash(), extract_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                dtype="float32", batch_size=BATCH, shape=list(emb.shape), norm_min=float(nrm.min()), norm_max=float(nrm.max()), identical_rows=int(dup), nan=0, seconds=round(time.time() - t0, 1), model_load_seconds=round(M.load_s, 1),
                peak_rss_mb=round(rss()), peak_gpu_allocated_mb=round(gpu_peak()) if M.m is not None else 0, time=time.strftime("%Y-%m-%d %H:%M:%S"), **extra)
    (EMB / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
    P(f"SAVED {name}.npz emb {emb.shape} float32; NaN 0; norms {nrm.min():.6f} to {nrm.max():.6f}; identical embedding rows {dup}; unique keys {len(keys)}; {meta['seconds']} s; peak RSS {meta['peak_rss_mb']} MB; peak GPU allocated {meta['peak_gpu_allocated_mb']} MiB")

def run_images(ds, M):
    name = f"{ds}__{M.name}"; rows, keys = index(ds); t0 = time.time()
    if (EMB / f"{name}.npz").exists() and np.load(EMB / f"{name}.npz")["key"].tolist() == keys: P(f"{name}.npz exists with the same keys: skipped")
    elif M.name == "rawpix":
        X = np.stack([np.asarray(load_img(r).resize((32, 32), Image.BILINEAR), np.float64).ravel() for r in rows]); sd = X.std(0); Z = np.where(sd > 0, (X - X.mean(0)) / np.where(sd > 0, sd, 1), 0.0)
        P(f"rawpix {ds}: {X.shape}, constant features {int((sd == 0).sum())}"); check_and_save(name, Z, keys, M, t0, dict(dataset=ds, n_images=len(keys), constant_features=int((sd == 0).sum())), unit=False)
    else:
        PART.mkdir(parents=True, exist_ok=True); pf = PART / f"{name}.npz"; done_k, done_e = [], []
        if pf.exists():
            z = np.load(pf); dk = z["key"].tolist()
            if dk == keys[:len(dk)] and str(z["code"]) == code_hash(): done_k, done_e = dk, [z["emb"]]; P(f"resuming {name} at {len(dk)} of {len(keys)}")
        last = time.time()
        for a in range(len(done_k), len(keys), CHUNK):
            ims = [load_img(r) for r in rows[a:a + CHUNK]]; done_e.append(M.images(ims)); done_k += keys[a:a + CHUNK]; del ims
            if time.time() - last > 60 and len(done_k) < len(keys):
                np.savez(PART / f"{name}.tmp.npz", emb=np.concatenate(done_e), key=np.array(done_k), code=code_hash()); os.replace(PART / f"{name}.tmp.npz", pf); last = time.time(); P(f"  {len(done_k)}/{len(keys)} {time.time() - t0:.0f} s peak RSS {rss():.0f} MB")
        check_and_save(name, np.concatenate(done_e), done_k, M, t0, dict(dataset=ds, n_images=len(keys)))
        if pf.exists(): pf.unlink()
    if ds == "sunnybrook" and M.name in EG:
        name = f"sunnybrook__{M.name}__multiview"; t0 = time.time(); by = {r["key"]: r for r in rows}; cases = sorted({r["subject"] for r in rows}); mk, st = [], []
        for c in cases:
            if f"{c}_mid_ED" in by and f"{c}_mid_ES" in by: mk.append(f"{c}|ED+ES"); st.append([load_img(by[f"{c}_mid_ED"]), load_img(by[f"{c}_mid_ES"])])
            else: P(f"  multi-view: {c} left out (a mid-slice image is missing)")
        if (EMB / f"{name}.npz").exists() and np.load(EMB / f"{name}.npz")["key"].tolist() == mk: P(f"{name}.npz exists with the same keys: skipped")
        else: check_and_save(name, M.multiview(st), mk, M, t0, dict(dataset="sunnybrook", n_studies=len(mk), views="mid slice end-diastole, then mid slice end-systole, one input '<|image|><|image|>' (E.embed_multiview)"))

def run_text(M):
    name = f"text__{M.name}"; t0 = time.time(); keys, texts = [], []
    for task, ph in PHRASES.items():
        for ti, tpl in enumerate(TEMPLATES):
            for p in ph: keys.append(f"{task}|{ti}|{p}"); texts.append(tpl.format(p))
    if (EMB / f"{name}.npz").exists() and np.load(EMB / f"{name}.npz")["key"].tolist() == keys: P(f"{name}.npz exists with the same keys: skipped"); return
    P(f"text {M.name}: {len(texts)} strings; route: " + ("prompt_name SearchQuery" if M.name in EG else "plain text, processor padding max_length 64")); emb = M.texts(texts)
    check_and_save(name, emb, keys, M, t0, dict(n_texts=len(texts), text_route="prompt_name SearchQuery" if M.name in EG else "plain text", texts=dict(zip(keys, texts))))

if __name__ == "__main__":
    what, mname = sys.argv[1], sys.argv[2]; assert mname in MODELS and what in DATASETS + ("text", "all"); todo = list(DATASETS) + ["text"] if what == "all" else [what]
    if mname == "rawpix": todo = [d for d in todo if d != "text"]
    M = None
    for d in todo:
        LOG = open(OUT / f"extract_{d}__{mname}.log", "a"); P(f"=== extract.py {d} {mname} {time.strftime('%Y-%m-%d %H:%M:%S')}; EXTRACTION ONLY, no result ===")
        if M is None: M = Model(mname)
        P(f"model {mname}: {M.note}; weight file sha256 {M.wsha}; code sha256 (prepare.py + common.py) {code_hash()}; load {M.load_s:.0f} s; peak RSS after load {rss():.0f} MB")
        run_text(M) if d == "text" else run_images(d, M); LOG.close(); LOG = None
