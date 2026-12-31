"""Anatomy-matched embedding extraction (rule: method/prereg_followup_2026-12-20.md, anatomy-matched section). EXTRACTION ONLY: no accuracy, no similarity to text,
no comparison between models.

usage: anatomy_matched_extract.py <egb|eg2|medsiglip|siglip2|untrained_all|untrained_vision|rawpix>

Thin wrapper around extract.py (imported, unchanged): the same Model loaders, float32, batch 16, chunk 160, the same run_images and
check_and_save, applied to the dataset "ixi_anatomy" (<out>/emb/ixi_anatomy__index.csv: new T1 + existing T2 + existing PD axial images).
extract.py's own command line does not know the dataset name, hence this wrapper. ALL images of the index are embedded in this run,
including the T2 / PD images that already have embeddings in ixi__<model>.npz: the existing code has no reuse by key, and raw pixels are
z-scored across the dataset, so they cannot be reused at all. As a sanity count only, the re-embedded T2 / PD rows are compared with the
stored rows of the SAME model and the same image (largest absolute difference; not for rawpix, whose z-scoring depends on the dataset).
Log: <out>/extract_ixi_anatomy.log (appended, one block per model). Output: <out>/emb/ixi_anatomy__<model>.npz and .meta.json (<out> = MRI_EVAL_OUT_DIR).
"""
from __future__ import annotations
import sys, time, hashlib
from pathlib import Path
import numpy as np

from embeddinggemma_mri import extract as X

DS = "ixi_anatomy"
if __name__ == "__main__":
    mname = sys.argv[1]; assert mname in X.MODELS
    X.LOG = open(X.OUT / "extract_ixi_anatomy.log", "a")
    X.P(f"=== anatomy_matched_extract.py {DS} {mname} {time.strftime('%Y-%m-%d %H:%M:%S')}; wrapper sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; extract.py sha256 {hashlib.sha256(Path(X.__file__).read_bytes()).hexdigest()}; EXTRACTION ONLY, no result ===")
    rows, keys = X.index(DS); n_new = sum(r["sequence"] == "T1" for r in rows)
    X.P(f"index {DS}: {len(keys)} images ({n_new} new T1, {len(keys) - n_new} existing T2 / PD images, re-embedded here)")
    M = X.Model(mname)
    X.P(f"model {mname}: {M.note}; weight file sha256 {M.wsha}; code sha256 (prepare.py + common.py) {X.code_hash()}; load {M.load_s:.0f} s; peak RSS after load {X.rss():.0f} MB")
    X.run_images(DS, M)
    z = np.load(X.EMB / f"{DS}__{mname}.npz"); emb, k = z["emb"], z["key"].tolist(); nrm = np.linalg.norm(emb.astype(np.float64), axis=1)
    X.P(f"SANITY {DS}__{mname}: shape {emb.shape} {emb.dtype}; NaN/inf {int((~np.isfinite(emb)).sum())}; norms {nrm.min():.6f} to {nrm.max():.6f}; keys {len(k)}, duplicate keys {len(k) - len(set(k))}; "
        f"keys equal to the index in order: {k == keys}; identical embedding rows {emb.shape[0] - len({hashlib.sha256(r.tobytes()).hexdigest() for r in emb})}")
    if mname != "rawpix":
        o = np.load(X.EMB / f"ixi__{mname}.npz"); pos = {kk: i for i, kk in enumerate(o["key"].tolist())}; both = [(i, pos[kk]) for i, kk in enumerate(k) if kk in pos]
        a = emb[[i for i, _ in both]]; b = o["emb"][[j for _, j in both]]
        X.P(f"SANITY same model, same image: {len(both)} T2 / PD rows re-embedded here against the stored rows of ixi__{mname}.npz: largest absolute difference {float(np.abs(a - b).max()):.3e}; rows bit-identical {int((a == b).all(1).sum())}; "
            f"new T1 keys also present in ixi__{mname}.npz (must be 0): {sum(kk in pos for kk, r in zip(k, rows) if r['sequence'] == 'T1')}")
    X.P(f"peak RSS {X.rss():.0f} MB; DONE {DS} {mname}")
