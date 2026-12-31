"""Anatomy-matched supplement to the preparation log: HEADER-ONLY description of how the T1 and T2 slice planes relate (no image, no model, no result).
anatomy_matched_prepare.py matches the world z at the slice centre and, like prepare.py, does not correct obliquity. This script logs, for the
573 subjects of <out>/emb/ixi_anatomy__index.csv: the angle between the T1 and the T2 axial slice planes (normals of the canonical S axes),
each plane's tilt against the scanner z axis, the in-plane offset of the T2 slice centre from the T1 slice centre, and the difference
between two readings of "the z of the T2 slice": (A, used) the T1 slice whose own centre has that world z; (B) the T1 slice plane that
passes through the T2 slice centre point. Output: <out>/prepare_ixi_anatomy_obliquity.log (refused if it exists; <out> = MRI_EVAL_OUT_DIR).
"""
import sys, os, csv, hashlib
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
from embeddinggemma_mri import paths
DATA = Path(paths.DATA_DIR); OUT = Path(paths.OUT_DIR); LOGP = OUT / "prepare_ixi_anatomy_obliquity.log"
if LOGP.exists(): sys.exit(f"REFUSED: {LOGP} exists")
L = open(LOGP, "x")
def P(t): print(t, flush=True); L.write(t + "\n")
P(f"=== anatomy_matched_tilt.py; sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}; HEADERS ONLY, no result ===")
with open(OUT / "emb/ixi_anatomy__index.csv") as f: subs = sorted({r["subject"] for r in csv.DictReader(f)})
t = pd.read_csv(OUT / "ixi_index.csv", dtype=str, keep_default_na=False).set_index("subject"); rows = []
for s in subs:
    r = t.loc[s]; i2 = nib.as_closest_canonical(nib.load(str(DATA / r.T2_path))); i1 = nib.as_closest_canonical(nib.load(str(DATA / r.T1_path)))
    a2, a1 = np.array(i2.affine, float), np.array(i1.affine, float); n2 = np.array(i2.shape[:3]); n1 = np.array(i1.shape[:3]); v2 = np.array(i2.header.get_zooms()[:3], float); v1 = np.array(i1.header.get_zooms()[:3], float)
    p2 = a2 @ np.array([(n2[0] - 1) / 2, (n2[1] - 1) / 2, (n2[2] - 1) / 2 + 0.5 / v2[2], 1.0])
    kA = (p2[2] - a1[2, 3] - a1[2, 0] * (n1[0] - 1) / 2 - a1[2, 1] * (n1[1] - 1) / 2) / a1[2, 2]; q = np.linalg.inv(a1) @ p2
    m2 = np.cross(a2[:3, 0], a2[:3, 1]); m2 /= np.linalg.norm(m2); m1 = np.cross(a1[:3, 0], a1[:3, 1]); m1 /= np.linalg.norm(m1)
    ang = float(np.degrees(np.arccos(np.clip(abs(m1 @ m2), 0, 1))))
    rows.append(dict(subject=s, site=r.site, angle=ang, tilt_T2=float(np.degrees(np.arccos(abs(m2[2])))), tilt_T1=float(np.degrees(np.arccos(abs(m1[2])))),
                     edge_mm=float(86 * np.tan(np.radians(ang))), dR=float((q[0] - (n1[0] - 1) / 2) * v1[0]), dA=float((q[1] - (n1[1] - 1) / 2) * v1[1]), A_minus_B=float((kA - q[2]) * v1[2])))
d = pd.DataFrame(rows); P(f"subjects {len(d)}")
names = {"angle": "angle between the T1 and T2 slice planes (degrees)", "tilt_T2": "tilt of the T2 slice plane against scanner z (degrees)", "tilt_T1": "tilt of the T1 slice plane against scanner z (degrees)",
         "edge_mm": "level difference between the two planes 86 mm from the slice centre, 86 * tan(angle) (mm)", "dR": "T2 slice centre minus T1 slice centre, along T1 R axis (mm)", "dA": "T2 slice centre minus T1 slice centre, along T1 A axis (mm)",
         "A_minus_B": "reading A (used) minus reading B, along T1 S axis (mm)"}
for c, nm in names.items():
    v = d[c].to_numpy(); q = np.percentile(v, [0, 5, 25, 50, 75, 95, 100])
    P(f"  {nm}: mean {v.mean():+.2f}; sd {v.std():.2f}; min {q[0]:+.2f}; 5 % {q[1]:+.2f}; 25 % {q[2]:+.2f}; median {q[3]:+.2f}; 75 % {q[4]:+.2f}; 95 % {q[5]:+.2f}; max {q[6]:+.2f}")
P(f"  angle between planes below 2 degrees: {int((d.angle < 2).sum())}; 2 to below 5: {int(((d.angle >= 2) & (d.angle < 5)).sum())}; 5 to below 10: {int(((d.angle >= 5) & (d.angle < 10)).sum())}; 10 or more: {int((d.angle >= 10).sum())}")
P("  median angle by site: " + str({k: round(float(v), 2) for k, v in d.groupby('site').angle.median().items()}))
P("  contact-sheet subjects: " + "; ".join(f"{r.subject} {r.angle:.1f} deg" for r in d[d.subject.isin(['IXI024', 'IXI046', 'IXI083', 'IXI142', 'IXI297', 'IXI317', 'IXI385', 'IXI439', 'IXI455', 'IXI491', 'IXI523', 'IXI630'])].itertuples()))
P("DONE")
