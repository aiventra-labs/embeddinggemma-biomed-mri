"""Anatomy-matched image preparation (rule: method/prereg_followup_2026-12-20.md, anatomy-matched section). PREPARATION ONLY: no model, no embedding, no result.

usage: anatomy_matched_prepare.py            (no arguments; refuses to run if <out>/prepare_ixi_anatomy.log exists)

For every IXI subject with T1, T2 and PD in <out>/emb/ixi__index.csv, except the four subjects whose T1 axial slice was zero padded
(addendum 3 C1, read from <out>/prepare_ixi.log), a NEW T1 axial image is made at the scanner (world, RAS+) z coordinate of that
subject's T2 central axial slice. Everything else is the code path of prepare.py (imported, not copied): nibabel as_closest_canonical,
the same cubic B-spline coefficients (Regrid), the same 1.0 mm grid about the centre of the T1 field of view, the same central
172 x 172 mm in-plane crop, the same 0.5 to 99.5 percentile window of the cropped slice, the same 8-bit PNG.

HOW THE z IS FOUND (fixed here before any image was made)
* T2 central slice of prepare.py = output grid index M // 2 on the S axis = 0.5 mm above the centre of the T2 field of view, i.e. the
  (fractional) canonical voxel index k2 = (n_S - 1) / 2 + 0.5 / voxel_S, at the in-plane centre ((n_R - 1) / 2, (n_A - 1) / 2).
  z = third world coordinate of that point under the affine of the canonical T2 image (the header's scanner coordinates).
* T1: the (fractional) canonical S voxel index k1 at the T1 in-plane centre with world z equal to that z, from the canonical T1 affine;
  position on the T1 output grid o_new = (k1 - (n_S - 1) / 2) * voxel_S + (M - 1) / 2. The slice is sampled AT o_new (fractional, not
  rounded to a grid index), with the same formula as Regrid.sample. "T1 slice index old" = M // 2; z shift = o_new - M // 2 in mm
  (positive = the new slice lies higher in the head than the MRI literacy slice).
* As in prepare.py a slight obliquity of either affine is NOT corrected (slices stay planes of the canonical voxel grid); the z is
  matched at the centre of the slice. The z range across the 172 mm slice that this leaves is logged per subject for both series.
* LEFT OUT and counted: z outside the T1 field of view (|distance from the FOV centre| > FOV_S / 2, the criterion of Regrid.sample), or an
  in-plane T1 FOV below 172 mm (the slice would need padding).
Self-checks per subject (preparation only): the sampling function used here, called at the integer index M // 2, must reproduce the
existing T2 axial PNG and the existing T1 axial PNG pixel for pixel.

Outputs: <out>/img/ixi_anatomy/<subject>_T1_axial.png; <out>/emb/ixi_anatomy__index.csv (key + K6 columns; per included subject the
new T1 row, key "<subject>_T1_axial_zT2", and the existing T2 and PD axial rows with their existing keys and image paths);
<out>/prepare_ixi_anatomy.log; <out>/img_check_ixi_anatomy.png (<out> = MRI_EVAL_OUT_DIR, paths.py) (12 random included subjects, seed 20261219: new T1 next to T2).
"""
from __future__ import annotations
import sys, os, re, csv, json, time, hashlib, resource
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from embeddinggemma_mri import prepare as PR  # Regrid, win, save_png, CROP, COLS: the MRI literacy code path

DATA = PR.DATA; OUT = PR.OUT; IMG = PR.IMG; EMB = PR.EMB; DS = "ixi_anatomy"; CROP = PR.CROP; SEED = 20261219
LOGP = OUT / f"prepare_{DS}.log"; LOG = None
def P(*s):
    t = " ".join(str(x) for x in s); print(t, flush=True)
    if LOG: LOG.write(t + "\n"); LOG.flush()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def load_canonical(path):
    """as prepare.load_canonical, plus the canonical affine"""
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(path))); assert nib.aff2axcodes(img.affine) == ("R", "A", "S")
    return np.asarray(img.dataobj, dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3]), np.array(img.affine, float)

def axial_at(g, o):
    """axial slice of Regrid g at output-grid position o on the S axis (may be fractional), central 172 x 172 crop; the formula of
    Regrid.sample for the block [c0 - 86, c0 + 86) x [c1 - 86, c1 + 86) x {o}. The caller guarantees that the block lies inside the FOV."""
    c = [int(g.M[k]) // 2 for k in (0, 1)]; start = np.array([c[0] - CROP // 2, c[1] - CROP // 2, o], float)
    off = (start - (g.M - 1) / 2) / g.vox + (g.n - 1) / 2 + g.NPAD
    out = ndi.affine_transform(g.coef, 1.0 / g.vox, offset=off, output_shape=(CROP, CROP, 1), order=3, mode="nearest", prefilter=False, output=np.float32)
    return out[:, :, 0]

def tilt(aff, vox):
    """range of world z across the 172 x 172 mm slice (0 for an axis-aligned affine), mm"""
    return float(CROP * (abs(aff[2, 0]) / vox[0] + abs(aff[2, 1]) / vox[1]))

def main():
    global LOG
    if LOGP.exists(): sys.exit(f"REFUSED: {LOGP} exists (one preparation run, one log)")
    (IMG / DS).mkdir(parents=True, exist_ok=True); LOG = open(LOGP, "x")
    P(f"=== anatomy_matched_prepare.py {time.strftime('%Y-%m-%d %H:%M:%S')}; sha256 of this script {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; prepare.py sha256 {hashlib.sha256(Path(PR.__file__).read_bytes()).hexdigest()}; PREPARATION ONLY, no result ===")
    rule = Path(PR.paths.METHOD_DIR) / "prereg_followup_2026-12-20.md"; P(f"rule {rule} sha256 {hashlib.sha256(rule.read_bytes()).hexdigest()}")
    with open(EMB / "ixi__index.csv") as f: old = list(csv.DictReader(f))
    by = {r["key"]: r for r in old}
    subs = sorted({r["subject"] for r in old if all(f"{r['subject']}_{q}_axial" in by for q in ("T1", "T2", "PD"))})
    padded = sorted(set(re.findall(r"CROP EXCEPTION (\S+?)_T1_axial\b", (OUT / "prepare_ixi.log").read_text(errors="replace")))); assert len(padded) == 4, padded
    P(f"subjects with T1, T2 and PD axial rows in ixi__index.csv: {len(subs)}; padded-T1 subjects of addendum 3 (from prepare_ixi.log), not used: {padded}")
    subs = [s for s in subs if s not in padded]; P(f"candidates: {len(subs)}")
    import pandas as pd
    t = pd.read_csv(OUT / "ixi_index.csv", dtype=str, keep_default_na=False).set_index("subject")
    P("per subject: z = world z (mm) of the T2 central slice centre; T1 grid index old (M // 2) -> new (fractional position on the same 1 mm grid); shift mm (+ = higher); z range across the slice from obliquity, T2 / T1 (mm)")
    rows = {}; left = []; info = []; same_t2 = same_t1 = 0; t0 = time.time()
    for i, s in enumerate(subs):
        r = t.loc[s]
        v2, vox2, a2 = load_canonical(DATA / r["T2_path"]); n2 = np.array(v2.shape)
        k2 = (n2[2] - 1) / 2 + 0.5 / vox2[2]; z = float((a2 @ np.array([(n2[0] - 1) / 2, (n2[1] - 1) / 2, k2, 1.0]))[2])
        g2 = PR.Regrid(v2, vox2); del v2
        ok2 = np.array_equal(PR.win(axial_at(g2, int(g2.M[2]) // 2), "axial"), np.asarray(Image.open(OUT / by[f"{s}_T2_axial"]["path"]))); same_t2 += ok2; del g2
        v1, vox1, a1 = load_canonical(DATA / r["T1_path"]); n1 = np.array(v1.shape); fov1 = n1 * np.array(vox1)
        M = np.maximum(2 * np.floor(fov1 / 2).astype(int), CROP)
        k1 = (z - a1[2, 3] - a1[2, 0] * (n1[0] - 1) / 2 - a1[2, 1] * (n1[1] - 1) / 2) / a1[2, 2]
        mm = float((k1 - (n1[2] - 1) / 2) * vox1[2]); o_new = mm + (M[2] - 1) / 2; o_old = int(M[2]) // 2; shift = o_new - o_old
        d = dict(subject=s, site=by[f"{s}_T1_axial"]["site"], z=z, old=o_old, new=float(o_new), shift=float(shift), tilt2=tilt(a2, vox2), tilt1=tilt(a1, vox1))
        why = []
        if abs(mm) > fov1[2] / 2: why.append(f"z outside the T1 field of view (z is {mm:.1f} mm from the T1 FOV centre, FOV_S {fov1[2]:.1f} mm)")
        if fov1[0] < CROP or fov1[1] < CROP: why.append(f"T1 in-plane FOV below 172 mm ({fov1[0]:.1f} x {fov1[1]:.1f} mm): the slice would need padding")
        if why:
            left.append((s, why)); P(f"  LEFT OUT {s} ({d['site']}): {'; '.join(why)}; z {z:.2f}"); del v1; continue
        g1 = PR.Regrid(v1, vox1); del v1; assert (g1.M == M).all()
        ok1 = np.array_equal(PR.win(axial_at(g1, o_old), "axial"), np.asarray(Image.open(OUT / by[f"{s}_T1_axial"]["path"]))); same_t1 += ok1
        u8 = PR.win(axial_at(g1, o_new), "axial"); del g1
        path = PR.save_png(DS, f"{s}_T1_axial", u8)
        m = by[f"{s}_T1_axial"]; key = f"{s}_T1_axial_zT2"
        rows[key] = {**{c: m[c] for c in PR.COLS}, "dataset": DS, "variant": "zT2", "path": path}
        for q in ("T2", "PD"): rows[f"{s}_{q}_axial"] = {**{c: by[f"{s}_{q}_axial"][c] for c in PR.COLS}, "dataset": DS}
        info.append(d)
        P(f"  {s} {d['site']}: z {z:9.2f}; T1 index {o_old} -> {o_new:8.2f}; shift {shift:+7.2f} mm; z range across slice T2 {d['tilt2']:.2f} / T1 {d['tilt1']:.2f} mm" + ("" if ok2 and ok1 else f"  SELF-CHECK FAILED (T2 identical {bool(ok2)}, T1 identical {bool(ok1)})"))
        if (i + 1) % 50 == 0: P(f"  -- {i + 1}/{len(subs)} candidates, {time.time() - t0:.0f} s, peak RSS {rss():.0f} MB")
    inc = [d["subject"] for d in info]
    keys = [k for s in inc for k in (f"{s}_T1_axial_zT2", f"{s}_T2_axial", f"{s}_PD_axial")]
    with open(EMB / f"{DS}__index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["key"] + PR.COLS)
        for k in keys: w.writerow([k] + [rows[k][c] for c in PR.COLS])
    P(f"COUNTS: candidates {len(subs)}; included {len(inc)}; left out {len(left)}" + (f": {[(s, w) for s, w in left]}" if left else ""))
    P(f"  left out because z outside the T1 FOV: {sum(any('outside' in x for x in w) for _, w in left)}; because of padding: {sum(any('padding' in x for x in w) for _, w in left)}")
    site = {}
    for d in info: site[d["site"]] = site.get(d["site"], 0) + 1
    P(f"  included by site: {site}; index rows {len(keys)} (= {len(inc)} x 3: T1 new + existing T2 + existing PD), unique keys {len(set(keys))}")
    P(f"SELF-CHECK (sampling function at the integer index M // 2 against the existing PNGs): T2 identical {same_t2} of {len(subs)}; T1 identical {same_t1} of {len(inc)}")
    def dist(name, v):
        v = np.asarray(v, float)
        if len(v) == 0: P(f"  {name}: none"); return
        q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100]); P(f"  {name}: n {len(v)}; mean {v.mean():+.2f}; sd {v.std():.2f}; min {q[0]:+.2f}; 5 % {q[1]:+.2f}; 25 % {q[2]:+.2f}; median {q[3]:+.2f}; 75 % {q[4]:+.2f}; 95 % {q[5]:+.2f}; max {q[6]:+.2f}")
    P("Z SHIFT in mm (new T1 slice minus MRI literacy T1 slice; + = higher in the head):"); sh = np.array([d["shift"] for d in info]); dist("all", sh)
    for st in sorted(site): dist(st, [d["shift"] for d in info if d["site"] == st])
    if len(sh):
        lo = 10 * np.floor(sh.min() / 10); edges = np.arange(lo, sh.max() + 10, 10); h, _ = np.histogram(sh, edges)
        P("  histogram (10 mm bins): " + "; ".join(f"[{a:+.0f}, {b:+.0f}) {n}" for a, b, n in zip(edges[:-1], edges[1:], h)))
        P(f"  |shift| below 1 mm: {int((np.abs(sh) < 1).sum())}; below 5 mm: {int((np.abs(sh) < 5).sum())}; shift negative (new slice lower): {int((sh < 0).sum())}")
    dist("z range across the slice from obliquity, T2 (mm)", [d["tilt2"] for d in info]); dist("z range across the slice from obliquity, T1 (mm)", [d["tilt1"] for d in info])
    # image checks, as prepare.finish
    hs = {}; shapes = {}; const = 0
    for s in inc:
        a = np.asarray(Image.open(IMG / DS / f"{s}_T1_axial.png")); assert a.dtype == np.uint8 and a.ndim == 2
        hs.setdefault(hashlib.sha256(a.tobytes()).hexdigest(), []).append(s); shapes[a.shape] = shapes.get(a.shape, 0) + 1; const += a.min() == a.max()
    dup = [v for v in hs.values() if len(v) > 1]; missing = [k for k in keys if not (OUT / rows[k]["path"]).exists()]
    P(f"CHECK {DS}: new T1 images {len(inc)}; sizes {shapes}; constant images {const}; groups of pixel-identical new images {len(dup)}; index paths that do not exist {len(missing)}")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(SEED); pick = sorted(rng.choice(len(inc), size=min(12, len(inc)), replace=False)); dd = {d["subject"]: d for d in info}
    fig, axs = plt.subplots(3, 8, figsize=(20, 8.4))
    for j, p in enumerate(pick):
        s = inc[p]; r_, c_ = divmod(j, 4)
        for ax, im, ttl in ((axs[r_, 2 * c_], IMG / DS / f"{s}_T1_axial.png", f"{s} T1 NEW (z {dd[s]['z']:.0f}, shift {dd[s]['shift']:+.0f} mm)"), (axs[r_, 2 * c_ + 1], OUT / by[f"{s}_T2_axial"]["path"], f"{s} T2 (MRI literacy image)")):
            ax.imshow(np.asarray(Image.open(im)), cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_title(ttl, fontsize=8); ax.axis("off")
    fig.suptitle("Anatomy-matched gate: NEW T1 axial slice at the world z of the T2 central slice (left of each pair) next to the T2 slice (right); 12 random subjects, seed 20261219; images only, no model output", fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f"img_check_{DS}.png", dpi=100); plt.close(fig)
    P(f"contact sheet: img_check_{DS}.png ({[inc[p] for p in pick]})"); P(f"{time.time() - t0:.0f} s; peak RSS {rss():.0f} MB; DONE {DS}")

if __name__ == "__main__":
    main()
