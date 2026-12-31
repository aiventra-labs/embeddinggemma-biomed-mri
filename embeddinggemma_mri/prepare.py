"""Image preparation (rule: method/prereg_mri_audit_2026-12-19.md, blocks F2, F5, F6, K4, K6, processing sensitivity).

usage: prepare.py <ixi|sunnybrook|mrart|ixi_processing|check>
Writes <out>/img/<dataset>/<key>.png (8-bit grey), <out>/emb/<dataset>__index.csv (K6 columns),
<out>/img_check_<dataset>.png (contact sheet) and <out>/prepare_<dataset>.log. Resumable (rows are appended to
<out>/img/<dataset>/_rows.jsonl; finished volumes are skipped). <out> = MRI_EVAL_OUT_DIR, raw data under MRI_EVAL_DATA_DIR (paths.py);
the path column of an index is relative to <out>, the image paths in ixi_index.csv are relative to MRI_EVAL_DATA_DIR. No model, no embedding, no evaluation result here.

FIXED CONVENTIONS
* Display orientation (common.slice_to_image, slice.T[::-1, ::-1] of an RAS+ array): axial = anterior up, patient right on image left;
  coronal = superior up, patient right on image left; sagittal = superior up, anterior on image left. Sunnybrook: as stored (row 0 on top).
* Window: 0.5 to 99.5 percentile of all pixels of the CROPPED slice (padding zeros included where a crop exception exists), 8-bit.
* IXI regridding: nibabel as_closest_canonical (axis permutation / flips only; a slight obliquity of the affine is not corrected), then a
  1.0 mm isotropic grid centred on the centre of the field of view (FOV), cubic B-spline (order 3, scipy.ndimage, edge-replicated input
  as scipy does for mode "nearest"), computed with affine_transform instead of ndimage.zoom so that the spacing is EXACTLY 1.0 mm for
  every voxel size (zoom rounds the output shape, which leaves 1.25 mm volumes at 1.003 mm). The grid has an even number M of samples per
  axis, at (o - (M - 1) / 2) mm from the FOV centre, M = max(2 * floor(FOV / 2), 172). Points outside the FOV are set to 0.
  Central slice of a plane = grid index M // 2 on the through-plane axis (0.5 mm beyond the FOV centre, the same "shape // 2" convention
  as the stored MR-ART volumes). Crop = grid indices M // 2 - 86 ... M // 2 + 85 on both in-plane axes = the central 172 x 172 mm.
  Only the three central slabs are evaluated for dataset ixi (same coefficients and code path as the full grid used for ixi_processing).
* Crop exception = an in-plane axis whose FOV (n voxels x voxel size) is below 172 mm: decided from the header numbers, zero padded, logged.
"""
from __future__ import annotations
import sys, os, json, csv, hashlib, io, zlib, re, time, resource
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
from embeddinggemma_mri import common as E, paths
DATA = Path(paths.DATA_DIR); OUT = Path(paths.OUT_DIR); IMG = OUT / "img"; EMB = OUT / "emb"
COLS = ["dataset", "subject", "site", "sequence", "plane", "sex", "age", "group", "phase", "level", "variant", "path"]
CROP = 172; PLANES = ("axial", "coronal", "sagittal"); AX = {"sagittal": 0, "coronal": 1, "axial": 2}
PROCESSING_SEED = "egb-2026-12-19-e3"; N_PROCESSING = 100; NOISE_SEED = 20261219  # PROCESSING_SEED is the fixed seed string from the pre-registration; must not change
VARIANTS = ["orig", "rigid_o1", "rigid_o3", "rigid_o5", "down2_bilinear", "down2_bicubic", "win_1_99", "win_5_95", "globalwin", "jpeg90", "jpeg50", "noise2"]
LOG = None
def P(*s):
    t = " ".join(str(x) for x in s); print(t, flush=True)
    if LOG: LOG.write(t + "\n"); LOG.flush()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

# ------------------------------------------------------------------ generic helpers
def to8_fixed(x, a, b):
    """same formula as common.slice_to_image, with a given window [a, b]"""
    x = np.asarray(x, np.float32)
    if b <= a: return np.zeros(x.shape, np.uint8)
    return np.rint(np.clip((x - a) / (b - a), 0.0, 1.0) * 255.0).astype(np.uint8)
def disp(u8): return np.ascontiguousarray(u8.T[::-1, ::-1])  # same display orientation as slice_to_image(plane=...)
def win(x, plane, lo=0.5, hi=99.5): return np.asarray(E.slice_to_image(x, lo=lo, hi=hi, plane=plane, rgb=False))
def centre_crop(x, size=CROP):
    """centre crop of a raw 2D slice to size x size around index shape // 2; zero padding if an axis is shorter (returns padded flag)"""
    out = np.zeros((size, size), np.float32); padded = False; src = []; dst = []
    for n in x.shape:
        a = n // 2 - size // 2; b = a + size; sa, sb = max(a, 0), min(b, n); padded |= (a < 0 or b > n); src.append(slice(sa, sb)); dst.append(slice(sa - a, sb - a))
    out[dst[0], dst[1]] = x[src[0], src[1]]; return out, padded
def save_png(ds, key, u8):
    assert u8.dtype == np.uint8 and u8.ndim == 2; p = IMG / ds / f"{key}.png"; Image.fromarray(u8, mode="L").save(p); return str(p.relative_to(OUT))
class Rows:
    def __init__(self, ds):
        self.ds = ds; (IMG / ds).mkdir(parents=True, exist_ok=True); EMB.mkdir(parents=True, exist_ok=True); self.f = IMG / ds / "_rows.jsonl"; self.rows = {}; self.units = set()
        if self.f.exists():
            for l in self.f.read_text().splitlines():
                d = json.loads(l)
                if "unit_done" in d: self.units.add(d["unit_done"])
                else: self.rows[d["key"]] = d
        self.fh = open(self.f, "a")
    def add(self, key, **kw):
        d = {"key": key, "dataset": self.ds, **{c: "" for c in COLS[1:]}, **kw}; self.rows[key] = d; self.fh.write(json.dumps(d) + "\n"); self.fh.flush()
    def done(self, unit): self.units.add(unit); self.fh.write(json.dumps({"unit_done": unit}) + "\n"); self.fh.flush()
    def write_csv(self, order_key=None):
        keys = sorted(self.rows) if order_key is None else sorted(self.rows, key=order_key)
        with open(EMB / f"{self.ds}__index.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["key"] + COLS)
            for k in keys: w.writerow([k] + [self.rows[k][c] for c in COLS])
        return keys

# ------------------------------------------------------------------ IXI regridding
class Regrid:
    """1.0 mm isotropic cubic B-spline regridding of an RAS+ volume about the FOV centre (see module docstring)."""
    NPAD = 12
    def __init__(self, vol, vox):
        self.n = np.array(vol.shape); self.vox = np.array(vox, float); self.fov = self.n * self.vox
        self.M = np.maximum(2 * np.floor(self.fov / 2).astype(int), CROP)
        self.coef = ndi.spline_filter(np.pad(np.asarray(vol, np.float64), self.NPAD, mode="edge"), order=3, mode="nearest", output=np.float64)
    def sample(self, sl=None):
        """sl: per axis a (start, stop) range of output grid indices; None = the full grid. Returns float32."""
        sl = sl or [(0, int(m)) for m in self.M]; start = np.array([s[0] for s in sl], float); shape = tuple(int(s[1] - s[0]) for s in sl)
        # output index o (within the block) -> input index (o + start - (M - 1) / 2) / vox + (n - 1) / 2 (+ NPAD for the padded coefficients)
        off = (start - (self.M - 1) / 2) / self.vox + (self.n - 1) / 2 + self.NPAD
        out = ndi.affine_transform(self.coef, 1.0 / self.vox, offset=off, output_shape=shape, order=3, mode="nearest", prefilter=False, output=np.float32)
        for a in range(3):  # zero outside the FOV
            mm = np.arange(sl[a][0], sl[a][1]) - (self.M[a] - 1) / 2; bad = np.abs(mm) > self.fov[a] / 2
            if bad.any(): idx = [slice(None)] * 3; idx[a] = bad; out[tuple(idx)] = 0.0
        return out
    def central_crop(self, plane):
        """raw (not display-oriented) central slice of a plane, cropped to 172 x 172 mm; in-plane FOV exceptions as text"""
        a = AX[plane]; sl = []; exc = []
        for k in range(3):
            c = int(self.M[k]) // 2
            if k == a: sl.append((c, c + 1))
            else:
                sl.append((c - CROP // 2, c + CROP // 2))
                if self.fov[k] < CROP: exc.append(f"{'RAS'[k]} axis FOV {self.fov[k]:.1f} mm")
        return np.squeeze(self.sample(sl), axis=a), exc
def load_canonical(path):
    import nibabel as nib
    img = nib.as_closest_canonical(nib.load(str(path))); assert nib.aff2axcodes(img.affine) == ("R", "A", "S")
    return np.asarray(img.dataobj, dtype=np.float32), tuple(float(z) for z in img.header.get_zooms()[:3])
def ixi_table():
    import pandas as pd
    t = pd.read_csv(OUT / "ixi_index.csv", dtype=str, keep_default_na=False); t = t[t.has_T1_T2_PD == "True"].sort_values("subject").reset_index(drop=True); return t
def ixi_meta(r):
    age = r["age"]; return dict(subject=r["subject"], site=r["site"], sex=r["sex"] if r["sex"] in ("M", "F") else "", age=(f"{float(age):.2f}" if age not in ("", "nan") else ""))

def prep_ixi():
    t = ixi_table(); rows = Rows("ixi"); P(f"ixi: {len(t)} subjects with T1, T2 and PD; by site {t.site.value_counts().to_dict()}"); exc_all = []; t0 = time.time()
    for i, r in t.iterrows():
        for seq in ("T1", "T2", "PD"):
            unit = f"{r['subject']}_{seq}"
            if unit in rows.units: continue
            vol, vox = load_canonical(DATA / r[f"{seq}_path"]); g = Regrid(vol, vox); del vol
            for plane in PLANES:
                x, exc = g.central_crop(plane); key = f"{unit}_{plane}"; path = save_png("ixi", key, win(x, plane))
                rows.add(key, **ixi_meta(r), sequence=seq, plane=plane, path=path)
                if exc: P(f"  CROP EXCEPTION {key}: {'; '.join(exc)} (voxels {tuple(int(n) for n in g.n)} x {tuple(round(v, 4) for v in g.vox)} mm) -> zero padded")
            del g; rows.done(unit)
        if (i + 1) % 25 == 0: P(f"  {i + 1}/{len(t)} subjects, {time.time() - t0:.0f} s, peak RSS {rss():.0f} MB")
    keys = rows.write_csv(); P(f"ixi: {len(keys)} images (expected {len(t)} x 9 = {len(t) * 9})"); assert len(keys) == len(t) * 9
    # exception summary from header numbers (independent of the run above, so that a resumed run lists them all)
    P("FOV check from header numbers (FOV = voxels x voxel size per RAS axis; exception = an in-plane axis below 172 mm):"); summ = {}
    import nibabel as nib
    for _, r in t.iterrows():
        for seq in ("T1", "T2", "PD"):
            im = nib.as_closest_canonical(nib.load(str(DATA / r[f"{seq}_path"]))); fov = np.array(im.shape[:3]) * np.array(im.header.get_zooms()[:3], float)
            for plane in PLANES:
                bad = [k for k in range(3) if k != AX[plane] and fov[k] < CROP]
                if bad: summ.setdefault((seq, plane, r["site"]), []).append((r["subject"], [round(float(fov[k]), 1) for k in bad]))
    for (seq, plane, site), v in sorted(summ.items()):
        fo = sorted({f for _, fs in v for f in fs}); P(f"  {seq} {plane} {site}: {len(v)} images padded; FOV values below 172 mm: {fo[0]} to {fo[-1]} mm" + (f"; subjects {[s for s, _ in v]}" if len(v) <= 6 else ""))
    P(f"  images with a padded border in total: {sum(len(v) for v in summ.values())} of {len(keys)}; by sequence and plane: " + json.dumps({f'{s} {p}': sum(len(v) for (s2, p2, _), v in summ.items() if (s2, p2) == (s, p)) for s in ('T1', 'T2', 'PD') for p in PLANES}))
    finish("ixi", keys)

# ------------------------------------------------------------------ Processing sensitivity variants
class RigidParams:
    """the small random rigid transform of the processing sensitivity resampling variants: seed 20261219 + transform index -> (rotations in degrees
    about array axes 0, 1, 2; shifts in mm along array axes 0, 1, 2), each uniform in +-2; rotations drawn first, then shifts"""
    SEED = 20261219; DEG = 2.0; MM = 2.0
    @staticmethod
    def control_params(pair_index):
        rng = np.random.default_rng(RigidParams.SEED + int(pair_index)); return rng.uniform(-RigidParams.DEG, RigidParams.DEG, 3), rng.uniform(-RigidParams.MM, RigidParams.MM, 3)
    @staticmethod
    def rot_matrix(deg):
        a, b, c = np.deg2rad(deg); ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
        return np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])  # about axis 0, then 1, then 2 (applied right to left)
def rigid(RP, v, rot, sh, order):
    """1 mm isotropic volume, rigid about the volume centre, outside = 0"""
    Rm = RP.rot_matrix(rot); c = (np.array(v.shape) - 1) / 2; A = Rm.T
    return ndi.affine_transform(np.asarray(v, np.float32), A, offset=c - A @ c - Rm.T @ np.asarray(sh, float), order=order, mode="constant", cval=0.0, output=np.float32)
def axial_crop(vol):
    x, padded = centre_crop(vol[:, :, vol.shape[2] // 2]); return x, padded
def pil_down_up(x, resample):
    im = Image.fromarray(np.asarray(x, np.float32), mode="F"); n = x.shape[0]; return np.asarray(im.resize((n // 2, n // 2), resample).resize((n, n), resample), np.float32)
def jpeg(u8, q):
    b = io.BytesIO(); Image.fromarray(u8, mode="L").save(b, format="JPEG", quality=q); b.seek(0); return np.asarray(Image.open(b).convert("L"))
def processing_variants(RP, vol, pair_index, subject):
    """vol: 1 mm isotropic RAS+ volume. Returns {variant: uint8 display image}, all axial central slice, 172 x 172 crop."""
    x, padded = axial_crop(vol); out = {"orig": win(x, "axial")}; rot, sh = RP.control_params(pair_index)
    for o in (1, 3, 5): out[f"rigid_o{o}"] = win(axial_crop(rigid(RP, vol, rot, sh, o))[0], "axial")
    out["down2_bilinear"] = win(pil_down_up(x, Image.BILINEAR), "axial"); out["down2_bicubic"] = win(pil_down_up(x, Image.BICUBIC), "axial")
    out["win_1_99"] = win(x, "axial", 1, 99); out["win_5_95"] = win(x, "axial", 5, 95)
    a, b = np.percentile(vol, [0.5, 99.5]); out["globalwin"] = disp(to8_fixed(x, a, b))
    out["jpeg90"] = jpeg(out["orig"], 90); out["jpeg50"] = jpeg(out["orig"], 50)
    rng = np.random.default_rng(NOISE_SEED + zlib.crc32(subject.encode())); sd = 0.02 * float(np.percentile(x, 99)); out["noise2"] = win(x + rng.normal(0.0, sd, x.shape).astype(np.float32), "axial")
    assert list(out) == VARIANTS; return out, padded, (rot, sh, sd, float(a), float(b))

def prep_mrart():
    import nibabel as nib
    RP = RigidParams; rows = Rows("mrart"); subs = []
    for l in Path(paths.MRART_SUBJECTS).read_text().splitlines():
        m = re.match(r"(sub-\d+)\s+(\d+)\s*$", l)
        if m: subs.append((int(m.group(2)), m.group(1)))
    P(f"mrart: {len(subs)} subjects from {paths.MRART_SUBJECTS} (pair index = transform index of the list): {[s for _, s in subs]}"); assert len(subs) == 28
    for i, s in subs:
        if s in rows.units: continue
        f = DATA / f"mrart/{s}/anat/{s}_acq-standard_T1w.nii.gz"; im = nib.load(str(f)); zo = tuple(float(z) for z in im.header.get_zooms()[:3])
        assert nib.aff2axcodes(im.affine) == ("R", "A", "S") and max(abs(z - 1) for z in zo) < 1e-3, (s, zo)
        vol = np.asanyarray(im.dataobj).astype(np.float32); out, padded, (rot, sh, sd, a, b) = processing_variants(RP, vol, i, s)
        for v, u8 in out.items(): rows.add(f"{s}_{v}", subject=s, site="mrart", sequence="T1", plane="axial", variant=v, path=save_png("mrart", f"{s}_{v}", u8))
        P(f"  {s} shape {vol.shape} pair index {i} rot deg {np.round(rot, 3).tolist()} shift mm {np.round(sh, 3).tolist()} noise sd {sd:.2f} global window {a:.1f} to {b:.1f}" + (" CROP EXCEPTION: padded" if padded else "")); rows.done(s)
    keys = rows.write_csv(); P(f"mrart: {len(keys)} images (expected 28 x {len(VARIANTS)} = {28 * len(VARIANTS)})"); assert len(keys) == 28 * len(VARIANTS); finish("mrart", keys)

def prep_ixi_processing():
    RP = RigidParams; t = ixi_table(); rows = Rows("ixi_processing")
    h = sorted(t.subject, key=lambda s: hashlib.sha256(f"{PROCESSING_SEED}:{s}".encode()).hexdigest()); sel = sorted(h[:N_PROCESSING]); t = t.set_index("subject")
    P(f"ixi_processing: {N_PROCESSING} of the {len(t)} complete subjects, the {N_PROCESSING} smallest sha256('{PROCESSING_SEED}:<subject>'); T1 only; by site {t.loc[sel].site.value_counts().to_dict()}")
    P("  the volume-resampling variants (rigid_o1/3/5) are applied AFTER the rule's 1 mm cubic regridding, as an ADDITIONAL resampling of the regridded full-FOV volume; pair index = rank of the subject in the sorted list of the 100; global window = 0.5 to 99.5 percentile of the regridded volume")
    for i, s in enumerate(sel):
        if s in rows.units: continue
        r = t.loc[s]; vol, vox = load_canonical(DATA / r["T1_path"]); g = Regrid(vol, vox); del vol; v1 = g.sample(); fov = g.fov.copy(); del g
        out, padded, (rot, sh, sd, a, b) = processing_variants(RP, v1, i, s); r2 = dict(r); r2["subject"] = s
        for v, u8 in out.items(): rows.add(f"{s}_T1_axial_{v}", **ixi_meta(r2), sequence="T1", plane="axial", variant=v, path=save_png("ixi_processing", f"{s}_T1_axial_{v}", u8))
        exc = [f"{'RAS'[k]} axis FOV {fov[k]:.1f} mm" for k in (0, 1) if fov[k] < CROP]
        P(f"  {i + 1}/{N_PROCESSING} {s} grid {v1.shape} pair index {i} rot deg {np.round(rot, 3).tolist()} shift mm {np.round(sh, 3).tolist()} noise sd {sd:.2f}" + (f" CROP EXCEPTION: {'; '.join(exc)} -> zero padded" if exc else "") + f" peak RSS {rss():.0f} MB"); rows.done(s)
    keys = rows.write_csv(); P(f"ixi_processing: {len(keys)} images (expected {N_PROCESSING} x {len(VARIANTS)} = {N_PROCESSING * len(VARIANTS)})"); assert len(keys) == N_PROCESSING * len(VARIANTS)
    # the originals must be the same pixels as the corresponding images of dataset ixi (same code path) if those exist
    same = [np.array_equal(np.asarray(Image.open(OUT / rows.rows[f'{s}_T1_axial_orig']['path'])), np.asarray(Image.open(IMG / 'ixi' / f'{s}_T1_axial.png'))) for s in sel if (IMG / 'ixi' / f'{s}_T1_axial.png').exists()]
    P(f"  originals identical to the ixi images of the same volume: {sum(same)} of {len(same)} compared"); finish("ixi_processing", keys)

# ------------------------------------------------------------------ Sunnybrook
def poly_area(f):
    p = np.loadtxt(f); x, y = p[:, 0], p[:, 1]; return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
def read_dicom(path):
    """pixel data plus only the tags needed to order slices and frames; no text tag is used"""
    import pydicom
    ds = pydicom.dcmread(str(path)); x = ds.pixel_array.astype(np.float32); sl = float(getattr(ds, "RescaleSlope", 1) or 1); ic = float(getattr(ds, "RescaleIntercept", 0) or 0); x = x * sl + ic
    return x, dict(rows=int(ds.Rows), cols=int(ds.Columns), ipp=tuple(round(float(v), 3) for v in ds.ImagePositionPatient), inst=int(ds.InstanceNumber), trig=float(getattr(ds, "TriggerTime", "nan")), ps=tuple(float(v) for v in ds.PixelSpacing), rescale=(sl, ic))
def sq_crop(x):
    n = min(x.shape); a, b = (x.shape[0] - n) // 2, (x.shape[1] - n) // 2; return x[a:a + n, b:b + n]
def prep_sunnybrook():
    import pandas as pd
    SB = DATA / "sunnybrook"; ix = pd.read_csv(OUT / "sunnybrook_index.csv", dtype=str, keep_default_na=False); cm = pd.read_csv(OUT / "sunnybrook_contour_map.csv"); rows = Rows("sunnybrook"); left = []; dirs = []
    P("sunnybrook: per case and slice, end-diastole (ED) = the image with an epicardial (o) contour, end-systole (ES) = the image of the same slice with an endocardial (i) contour only;")
    P("  contoured slices = slices with an o contour, ordered by position; basal end = the end whose extreme contoured slice has the LARGER ED endocardial area (from the contour files);")
    P("  mid = contoured slice number (n - 1) // 2 counted from the base (0-based; the more basal of the two middle slices if n is even); basal / apical = first / last contoured slice")
    for _, r in ix.iterrows():
        c = r["case_id"]; d = cm[cm.case_id == c]; o = d[d.contour_type == "o"]; i_ = d[d.contour_type == "i"]
        ed = {int(s): g.iloc[0] for s, g in o.groupby("slice_index_by_position")}; assert all(len(g) == 1 for _, g in o.groupby("slice_index_by_position")), c
        es = {}
        for s, g in i_.groupby("slice_index_by_position"):
            g = g[~g.image_number.isin(o.image_number)]
            if len(g) == 1: es[int(s)] = g.iloc[0]
        sl = sorted(ed); n = len(sl)
        if n < 3: left.append((c, f"only {n} contoured ED slices")); P(f"  {c}: LEFT OUT, only {n} contoured ED slices"); continue
        def ed_area(s):
            g = i_[(i_.slice_index_by_position == s) & (i_.image_number == ed[s].image_number)]; return poly_area(SB / g.iloc[0].contour_file) if len(g) else float("nan")
        a_lo, a_hi = ed_area(sl[0]), ed_area(sl[-1])
        if not (np.isfinite(a_lo) and np.isfinite(a_hi)) or a_lo == a_hi: left.append((c, "basal end undetermined")); P(f"  {c}: LEFT OUT, basal end cannot be determined (areas {a_lo}, {a_hi})"); continue
        base_first = a_lo > a_hi; order = sl if base_first else sl[::-1]; dirs.append(base_first); mid, bas, api = order[(n - 1) // 2], order[0], order[-1]
        want = {"mid_ED": (ed[mid], "ED", "mid"), "basal_ED": (ed[bas], "ED", "basal"), "apical_ED": (ed[api], "ED", "apical")}
        if mid in es: want["mid_ES"] = (es[mid], "ES", "mid")
        else:
            # F6: use the ES frame of the mid slice if it exists: same slice, the case's ES phase (most common phase of i-only contours), found by image number
            ph = i_[~i_.image_number.isin(o.image_number)].phase_index_by_trigger_time.mode(); cand = None
            if len(ph):
                num = int(ed[mid].image_number) - int(ed[mid].phase_index_by_trigger_time) + int(ph.iloc[0]); f0 = Path(ed[mid].dicom_file); m = re.match(r"(IM-\d+-)(\d+)\.dcm", f0.name)
                cand = f0.parent / f"{m.group(1)}{num:04d}.dcm"
            if cand is not None and (SB / cand).exists(): want["mid_ES"] = (pd.Series({"dicom_file": str(cand), "image_number": num, "phase_index_by_trigger_time": int(ph.iloc[0])}), "ES", "mid"); P(f"  {c}: mid slice has no ES contour; ES frame taken by image number {num} (phase {int(ph.iloc[0])})")
            else: P(f"  {c}: mid slice has no ES contour and no ES frame found: mid_ES LEFT OUT"); left.append((c, "mid_ES frame missing"))
        info = {}
        for name, (row, phase, level) in want.items():
            x, h = read_dicom(SB / row.dicom_file); info[name] = h; assert h["inst"] == int(row.image_number), (c, name, h["inst"], row.image_number)
            xs = sq_crop(x); key = f"{c}_{name}"; path = save_png("sunnybrook", key, np.asarray(E.slice_to_image(xs, rgb=False)))
            rows.add(key, subject=c, sequence="cine", plane="short-axis", sex={"Male": "M", "Female": "F"}.get(r["sex"], ""), age=r["age"], group=r["group_code"], phase=phase, level=level, path=path)
        if "mid_ES" in info:
            assert info["mid_ES"]["ipp"] == info["mid_ED"]["ipp"], (c, "ED and ES of the mid slice are not at the same position"); assert info["mid_ES"]["trig"] != info["mid_ED"]["trig"], c
        P(f"  {c}: {n} contoured slices {sl}, base at {'low' if base_first else 'high'} index (ED endo area {a_lo:.0f} / {a_hi:.0f} px2 at the two ends); mid {mid} basal {bas} apical {api}; ED image {int(ed[mid].image_number)} trigger {info['mid_ED']['trig']:.0f}"
          + (f", ES image {info['mid_ES']['inst']} trigger {info['mid_ES']['trig']:.0f}" if "mid_ES" in info else "") + f"; matrix {info['mid_ED']['rows']}x{info['mid_ED']['cols']}, spacing {info['mid_ED']['ps'][0]:.3f}, rescale {info['mid_ED']['rescale']}")
    order = {"mid_ED": 0, "mid_ES": 1, "basal_ED": 2, "apical_ED": 3}; keys = rows.write_csv(order_key=lambda k: (k.split("_")[0], order[k.split("_", 1)[1]]))
    P(f"sunnybrook: {len(keys)} images from {len({k.split('_')[0] for k in keys})} cases (expected 45 x 4 = 180); left out: {left if left else 'none'}; base at low slice index in {sum(dirs)} of {len(dirs)} cases"); finish("sunnybrook", keys)

# ------------------------------------------------------------------ checks (preparation only)
def finish(ds, keys):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    hs = {}; shapes = {}; nonsq = 0; const = 0
    for k in keys:
        a = np.asarray(Image.open(IMG / ds / f"{k}.png")); assert a.dtype == np.uint8 and a.ndim == 2; hs.setdefault(hashlib.sha256(a.tobytes()).hexdigest(), []).append(k); shapes[a.shape] = shapes.get(a.shape, 0) + 1; nonsq += a.shape[0] != a.shape[1]; const += a.min() == a.max()
    dup = [v for v in hs.values() if len(v) > 1]
    P(f"CHECK {ds}: {len(keys)} keys, unique {len(set(keys))}; image sizes {shapes}; not square {nonsq}; constant images {const}; groups of pixel-identical images {len(dup)}" + (f" (first: {dup[:5]})" if dup else ""))
    rng = np.random.default_rng(20261219); pick = sorted(rng.choice(len(keys), size=min(12, len(keys)), replace=False)); fig, axs = plt.subplots(3, 4, figsize=(12, 9.6))
    for ax, j in zip(axs.ravel(), pick): ax.imshow(np.asarray(Image.open(IMG / ds / f"{keys[j]}.png")), cmap="gray", vmin=0, vmax=255, interpolation="nearest"); ax.set_title(keys[j], fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(OUT / f"img_check_{ds}.png", dpi=100); plt.close(fig); P(f"contact sheet: img_check_{ds}.png ({[keys[j] for j in pick]})"); P(f"peak RSS {rss():.0f} MB; DONE {ds}")

if __name__ == "__main__":
    ds = sys.argv[1]; fn = {"ixi": prep_ixi, "sunnybrook": prep_sunnybrook, "mrart": prep_mrart, "ixi_processing": prep_ixi_processing}[ds]
    LOG = open(OUT / f"prepare_{ds}.log", "a"); P(f"=== prepare.py {ds} {time.strftime('%Y-%m-%d %H:%M:%S')}; sha256 of this script {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; PREPARATION ONLY, no result ===")
    fn()
