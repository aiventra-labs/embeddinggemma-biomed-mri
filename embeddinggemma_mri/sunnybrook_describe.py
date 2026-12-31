#!/usr/bin/env python3
"""Describe the Sunnybrook Cardiac Data (structure only, no pixel data viewed).

Standard library only (pydicom was not installed in the environment on 2026-12-19, and nothing
was installed): DICOM headers are read with the small parser below (explicit/implicit VR little
endian, stops at PixelData). Run with: python3 -I sunnybrook_describe.py <sunnybrook_dir> <out_dir>

Privacy rule: for patient-identifying field types only presence (YES/NO), file counts and the
number of distinct values are written, never the values themselves.
"""
import collections, csv, json, math, os, re, struct, sys

LONG_VR = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"OD", b"OL", b"UC", b"UR", b"OV", b"SV", b"UV"}
US_TAGS = {(0x28, 0x10), (0x28, 0x11), (0x28, 0x100), (0x28, 0x101), (0x28, 0x102), (0x28, 0x103), (0x28, 0x02)}


def _skip_seq(f, explicit, end):
    """Skip a sequence of undefined length (items may also be undefined length)."""
    while True:
        h = f.read(8)
        if len(h) < 8:
            return
        g, e, ln = struct.unpack("<HHI", h)
        if (g, e) == (0xFFFE, 0xE0DD):
            return
        if (g, e) == (0xFFFE, 0xE000):
            if ln == 0xFFFFFFFF:
                _read_elems(f, explicit, None, None, until_item_end=True)
            else:
                f.seek(ln, 1)
        else:
            return


def _read_elems(f, explicit, out, counts, until_item_end=False):
    while True:
        h = f.read(4)
        if len(h) < 4:
            return
        g, e = struct.unpack("<HH", h)
        if until_item_end and (g, e) == (0xFFFE, 0xE00D):
            f.read(4)
            return
        if explicit and g != 0xFFFE:
            vr = f.read(2)
            if vr in LONG_VR:
                f.read(2)
                ln = struct.unpack("<I", f.read(4))[0]
            else:
                ln = struct.unpack("<H", f.read(2))[0]
        else:
            vr = b""
            ln = struct.unpack("<I", f.read(4))[0]
        if (g, e) == (0x7FE0, 0x0010) and not until_item_end:
            if out is not None:
                out["_pixel_bytes"] = ln
            return
        if ln == 0xFFFFFFFF:
            _skip_seq(f, explicit, None)
            if out is not None and counts is not None and g % 2 == 1:
                counts["private"] += 1
            continue
        if out is not None:
            if g % 2 == 1:
                counts["private"] += 1
            if vr == b"SQ" or ln > 4096:
                f.seek(ln, 1)
                out.setdefault((g, e), b"<long>" if ln else b"")
            else:
                out[(g, e)] = f.read(ln)
        else:
            f.seek(ln, 1)


def read_header(path):
    with open(path, "rb") as f:
        pre = f.read(132)
        out, counts = {}, collections.Counter()
        explicit = True
        if pre[128:132] == b"DICM":
            ts = b""
            while True:  # group 0002, always explicit little endian
                pos = f.tell()
                h = f.read(8)
                if len(h) < 8:
                    break
                g, e = struct.unpack("<HH", h[:4])
                if g != 2:
                    f.seek(pos)
                    break
                vr = h[4:6]
                if vr in LONG_VR:
                    ln = struct.unpack("<I", f.read(4))[0]
                else:
                    ln = struct.unpack("<H", h[6:8])[0]
                v = f.read(ln)
                if e == 0x10:
                    ts = v.strip(b"\0 ")
            out["_ts"] = ts.decode("ascii", "replace")
            if ts == b"1.2.840.10008.1.2":
                explicit = False
            elif ts == b"1.2.840.10008.1.2.2":
                raise ValueError("big endian not supported")
        else:
            f.seek(0)
            head = f.read(8)
            f.seek(0)
            explicit = head[4:6].isalpha() and head[4:6].isupper()
            out["_ts"] = "no-preamble"
        _read_elems(f, explicit, out, counts)
        out["_private"] = counts["private"]
        return out


def s(h, g, e):
    v = h.get((g, e))
    if v is None:
        return None
    if (g, e) in US_TAGS:
        return str(struct.unpack("<H", v[:2])[0]) if len(v) >= 2 else ""
    return v.decode("latin-1", "replace").strip("\0 ").strip()


# field types checked for identifying text: (label, [(group, elem), ...])
PHI = [
    ("PatientName", [(0x10, 0x10)]),
    ("PatientID", [(0x10, 0x20)]),
    ("PatientBirthDate", [(0x10, 0x30)]),
    ("PatientSex", [(0x10, 0x40)]),
    ("PatientAge", [(0x10, 0x1010)]),
    ("PatientSize/Weight", [(0x10, 0x1020), (0x10, 0x1030)]),
    ("OtherPatientIDs/Names", [(0x10, 0x1000), (0x10, 0x1001)]),
    ("PatientAddress/Phone", [(0x10, 0x1040), (0x10, 0x2154)]),
    ("PatientComments/History", [(0x10, 0x4000), (0x10, 0x21B0)]),
    ("Study/Series/Acquisition/Content dates", [(0x8, 0x20), (0x8, 0x21), (0x8, 0x22), (0x8, 0x23), (0x8, 0x12)]),
    ("Study/Series/Acquisition/Content times", [(0x8, 0x30), (0x8, 0x31), (0x8, 0x32), (0x8, 0x33), (0x8, 0x13)]),
    ("AccessionNumber", [(0x8, 0x50)]),
    ("StudyID", [(0x20, 0x10)]),
    ("InstitutionName", [(0x8, 0x80)]),
    ("InstitutionAddress", [(0x8, 0x81)]),
    ("InstitutionalDepartmentName", [(0x8, 0x1040)]),
    ("StationName", [(0x8, 0x1010)]),
    ("ReferringPhysicianName", [(0x8, 0x90)]),
    ("Performing/Reading/RecordPhysician", [(0x8, 0x1050), (0x8, 0x1060), (0x8, 0x1048)]),
    ("OperatorsName", [(0x8, 0x1070)]),
    ("DeviceSerialNumber", [(0x18, 0x1000)]),
    ("ImageComments", [(0x20, 0x4000)]),
    ("StudyDescription", [(0x8, 0x1030)]),
]


def floats(x):
    try:
        return [float(t) for t in x.split("\\")]
    except Exception:
        return None


def main():
    root, outdir = sys.argv[1], sys.argv[2]
    ext = os.path.join(root, "extracted")
    pat = {}
    with open(os.path.join(root, "archives", "scd_patientdata.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            pat[r["PatientID"]] = r
    # ---- DICOM scan
    files, nondicom, errors = [], collections.Counter(), 0
    for d, _, fs in os.walk(ext):
        if "scd_dicom_batch" not in d:
            continue
        for fn in fs:
            p = os.path.join(d, fn)
            try:
                h = read_header(p)
                if (0x8, 0x60) not in h and (0x28, 0x10) not in h:
                    raise ValueError("no dicom tags")
                files.append((p, h))
            except Exception:
                errors += 1
                nondicom[os.path.splitext(fn)[1].lower() or fn] += 1
    print("dicom files", len(files), "unreadable/non-dicom", errors, dict(nondicom))
    phi = collections.OrderedDict((k, {"files": 0, "distinct": set(), "extra": ""}) for k, _ in PHI)
    name_eq_id = name_capid = 0
    glob = collections.defaultdict(collections.Counter)
    cases = collections.defaultdict(lambda: collections.defaultdict(list))
    priv = 0
    uid_per_dir = collections.defaultdict(set)
    for p, h in files:
        pid = s(h, 0x10, 0x20) or ""
        for k, tags in PHI:
            vals = [s(h, *t) for t in tags]
            vals = [v for v in vals if v]
            if vals:
                phi[k]["files"] += 1
                phi[k]["distinct"].update(vals)
        nm = s(h, 0x10, 0x10) or ""
        name_eq_id += nm == pid and nm != ""
        name_capid += bool(re.fullmatch(r"SCD\d{7}", nm))
        priv += h["_private"] > 0
        for lab, t in (("TransferSyntax", None), ("Modality", (0x8, 0x60)), ("Manufacturer", (0x8, 0x70)),
                       ("Model", (0x8, 0x1090)), ("FieldStrength", (0x18, 0x87)), ("SoftwareVersions", (0x18, 0x1020)),
                       ("Rows x Columns", None), ("PixelSpacing", (0x28, 0x30)), ("SliceThickness", (0x18, 0x50)),
                       ("SpacingBetweenSlices", (0x18, 0x88)), ("BitsAllocated", (0x28, 0x100)),
                       ("BitsStored", (0x28, 0x101)), ("Photometric", (0x28, 0x04)), ("SeriesDescription", (0x8, 0x103E)),
                       ("ProtocolName", (0x18, 0x1030)), ("SequenceName", (0x18, 0x24)), ("ScanningSequence", (0x18, 0x20)),
                       ("BurnedInAnnotation", (0x28, 0x301)), ("PatientIdentityRemoved", (0x12, 0x62)),
                       ("ImageType", (0x8, 0x08)), ("CardiacNumberOfImages", (0x18, 0x1090)), ("BodyPart", (0x18, 0x15))):
            if lab == "TransferSyntax":
                v = h["_ts"]
            elif lab == "Rows x Columns":
                v = "%sx%s" % (s(h, 0x28, 0x10), s(h, 0x28, 0x11))
            else:
                v = s(h, *t)
            glob[lab][v if v not in (None, "") else "<absent>"] += 1
        cases[pid][os.path.dirname(p)].append((p, h))  # one folder = one series (SeriesInstanceUID is not reliable here)
        uid_per_dir[os.path.dirname(p)].add(s(h, 0x20, 0x0E))
    # ---- contours
    cdir = None
    for d, ds, fs in os.walk(os.path.join(ext, "scd_manualcontours")):
        if "README.txt" in fs:
            cdir = d
    cont = {}
    if cdir:
        for c in sorted(os.listdir(cdir)):
            m = re.fullmatch(r"(SC-[A-Z-]+?)-0*(\d+)", c)
            if not m:
                continue
            key = "%s-%s" % (m.group(1), m.group(2))
            fl = []
            for d, _, fs in os.walk(os.path.join(cdir, c)):
                for fn in fs:
                    mm = re.fullmatch(r"IM-(\d+)-(\d+)-(\w+?)contour-manual\.txt", fn)
                    if mm:
                        fl.append((int(mm.group(1)), int(mm.group(2)), mm.group(3)))
            cont[key] = (os.path.relpath(os.path.join(cdir, c), root), fl)
    # ---- per case / series
    rows, series_rows, cmap = [], [], []
    for pid in sorted(cases):
        info = pat.get(pid, {})
        sers = []
        for suid, lst in cases[pid].items():
            h0 = lst[0][1]
            iop = floats(s(h0, 0x20, 0x37) or "")
            normal = None
            if iop and len(iop) == 6:
                a, b = iop[:3], iop[3:]
                normal = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
            pos = set()
            per_slice = collections.defaultdict(list)
            norms = set()
            for p, h in lst:
                ipp = floats(s(h, 0x20, 0x32) or "")
                i2 = floats(s(h, 0x20, 0x37) or "")
                if i2:
                    norms.add(tuple(round(x, 2) for x in i2))
                key = round(sum(x * y for x, y in zip(ipp, normal)), 1) if ipp and normal else s(h, 0x20, 0x1041)
                pos.add(key)
                per_slice[key].append((floats(s(h, 0x18, 0x1060) or "") or [0.0], int(s(h, 0x20, 0x13) or -1), p))
            tt = set(s(h, 0x18, 0x1060) for p, h in lst)
            inst = sorted(int(s(h, 0x20, 0x13) or -1) for p, h in lst)
            fnum = set(int(re.match(r"IM-(\d+)-(\d+)", os.path.basename(p)).group(2)) for p, h in lst)
            ityp = collections.Counter(s(h, 0x8, 0x08) for p, h in lst).most_common(1)[0][0]
            nsl = len(pos)
            nph_mode = collections.Counter(len(v) for v in per_slice.values()).most_common(1)[0][0]
            n_priv = sum(1 for p, h in lst if h["_private"] > 0)
            sp = sorted(x for x in pos if isinstance(x, float))
            gaps = sorted(set(round(b - a, 1) for a, b in zip(sp, sp[1:])))
            sers.append(dict(pid=pid, folder=os.path.basename(suid), n_series_uid=len(uid_per_dir[suid]), image_type=ityp, _inst=set(inst), _fnum=fnum, series_number=s(h0, 0x20, 0x11), desc=s(h0, 0x8, 0x103E),
                             protocol=s(h0, 0x18, 0x1030), seqname=s(h0, 0x18, 0x24), n_files=len(lst), n_slices=nsl, n_phases_mode=nph_mode, complete=len(lst) == nsl * nph_mode, n_files_with_private_tags=n_priv, _per_slice=per_slice,
                             n_orient=len(norms), n_phases=len(lst) / nsl if nsl else 0, n_trigger=len(tt),
                             card_n=s(h0, 0x18, 0x1090), inst_min=inst[0], inst_max=inst[-1],
                             matrix="%sx%s" % (s(h0, 0x28, 0x10), s(h0, 0x28, 0x11)), spacing=s(h0, 0x28, 0x30),
                             thick=s(h0, 0x18, 0x50), sbs=s(h0, 0x18, 0x88), slice_gaps="|".join(map(str, gaps[:4])),
                             bits="%s/%s" % (s(h0, 0x28, 0x100), s(h0, 0x28, 0x101)), manuf=s(h0, 0x8, 0x70),
                             model=s(h0, 0x8, 0x1090), field=s(h0, 0x18, 0x87), normal=normal,
                             dir=os.path.relpath(os.path.commonpath([p for p, _ in lst]) if len(lst) > 1 else os.path.dirname(lst[0][0]), root),
                             fname_example=os.path.basename(sorted(p for p, _ in lst)[0])))
        # the cine short-axis stack = the series with most files having >1 slice and >1 phase
        # cine short-axis stack: folder not labelled PERF/LGE/Localizers, single orientation, >=2 parallel slices,
        # >=2 frames per slice; then, if contours exist, file numbers IM-xxxx-NNNN contain all contour numbers;
        # then folder label CINESAX; then most files. The rule used is written to cine_sax_selected_by.
        cnum = set(x[1] for x in cont.get(info.get("OriginalID", ""), ("", []))[1])
        cine = [x for x in sers if not re.match(r"PERF|LGE|Localizers", x["folder"]) and x["n_orient"] == 1
                and x["n_slices"] > 1 and x["n_phases_mode"] > 1]
        how = "stack"
        if cnum and any(cnum <= x["_fnum"] for x in cine):
            cine = [x for x in cine if cnum <= x["_fnum"]]
            how += "+contour_numbers"
        if any(x["folder"].startswith("CINESAX") for x in cine):
            cine = [x for x in cine if x["folder"].startswith("CINESAX")]
            how += "+label"
        how += "+unique" if len(cine) == 1 else "+largest_of_%d" % len(cine)
        sax = max(cine, key=lambda x: x["n_files"]) if cine else None
        for x in sers:
            x["contour_numbers_in_filenames"] = bool(cnum) and cnum <= x.pop("_fnum")
            x["contour_numbers_in_instancenumbers"] = bool(cnum) and cnum <= x.pop("_inst")
        for x in sers:
            ang = None
            if sax and x["normal"] and sax["normal"]:
                c = abs(sum(a * b for a, b in zip(x["normal"], sax["normal"])))
                ang = round(math.degrees(math.acos(min(1.0, c))), 1)
            x["angle_to_sax_deg"] = ang
            x["is_main_cine_sax"] = x is sax
            x["view_guess"] = ("cine SAX stack" if x is sax else
                               "parallel to SAX" if ang is not None and ang < 20 else
                               "other orientation (long-axis/localiser)" if ang is not None else "unknown")
            series_rows.append(x)
        # contour file -> DICOM file -> (slice index, phase index) from headers of the selected stack
        if sax:
            lut = {}
            for si, key in enumerate(sorted(sax["_per_slice"], key=lambda k: (isinstance(k, str), k))):
                for pi, (tt, inst, p) in enumerate(sorted(sax["_per_slice"][key])):
                    lut[int(re.match(r"IM-(\d+)-(\d+)", os.path.basename(p)).group(2))] = (si + 1, pi + 1, p)
            cp, fl = cont.get(info.get("OriginalID", ""), ("", []))
            for a_, num, typ in sorted(fl, key=lambda t: (t[1], t[2])):
                si, pi, p = lut.get(num, ("", "", ""))
                cmap.append(dict(case_id=pid, original_id=info.get("OriginalID", ""), contour_type=typ, image_number=num,
                                 slice_index_by_position=si, phase_index_by_trigger_time=pi,
                                 contour_file=os.path.join(cp, "contours-manual", "IRCCI-expert", "IM-%04d-%04d-%scontour-manual.txt" % (a_, num, typ)),
                                 dicom_file=os.path.relpath(p, root) if p else ""))
        for x in sers:
            x.pop("normal"); x.pop("_per_slice")
        rows.append(dict(case_id=pid, original_id=info.get("OriginalID", ""), group=info.get("Pathology", ""),
                         group_code=re.sub(r"-\d+$", "", info.get("OriginalID", "")), sex=info.get("Gender", ""),
                         age=info.get("Age", ""), n_series=len(sers), n_dicom_files=sum(x["n_files"] for x in sers),
                         cine_sax_selected_by=how if sax else "none", cine_sax_series_number=sax["series_number"] if sax else "", cine_sax_desc=sax["desc"] if sax else "",
                         n_slices=sax["n_slices"] if sax else "", n_phases=sax["n_phases_mode"] if sax else "", cine_sax_complete=sax["complete"] if sax else "", cine_sax_n_files=sax["n_files"] if sax else "",
                         matrix=sax["matrix"] if sax else "", pixel_spacing_mm=sax["spacing"] if sax else "",
                         slice_thickness_mm=sax["thick"] if sax else "", spacing_between_slices_mm=sax["sbs"] if sax else "",
                         bits_allocated_stored=sax["bits"] if sax else "", manufacturer=sax["manuf"] if sax else "",
                         model=sax["model"] if sax else "", field_strength_T=sax["field"] if sax else "",
                         other_series_by_label="; ".join("%s:%d" % kv for kv in sorted(collections.Counter(x["folder"].rsplit("_", 1)[0] for x in sers if x is not sax).items())),
                         n_other_cine_like_non_sax_orientation=sum(1 for x in sers if x is not sax and x["n_phases_mode"] > 1 and x["view_guess"].startswith("other")),
                         cine_sax_path=sax["dir"] if sax else "", contour_path="", n_icontour="", n_ocontour="", contours_unmapped="",
                         contour_phases_i="", contour_phases_o=""))
    for r in rows:
        if r["original_id"] in cont:
            pth, fl = cont[r["original_id"]]
            r["contour_path"] = pth
            r["n_icontour"] = sum(1 for x in fl if x[2] == "i")
            r["n_ocontour"] = sum(1 for x in fl if x[2] == "o")
            mine = [c for c in cmap if c["case_id"] == r["case_id"]]
            ph = lambda t: sorted(set(c["phase_index_by_trigger_time"] for c in mine if c["contour_type"] == t and c["phase_index_by_trigger_time"] != ""))
            r["contour_phases_i"] = "|".join(map(str, ph("i")))
            r["contour_phases_o"] = "|".join(map(str, ph("o")))
            r["contours_unmapped"] = sum(1 for c in mine if c["dicom_file"] == "")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "sunnybrook_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, "sunnybrook_series.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(series_rows[0].keys()))
        w.writeheader(); w.writerows(series_rows)
    with open(os.path.join(outdir, "sunnybrook_contour_map.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cmap[0].keys()))
        w.writeheader(); w.writerows(cmap)
    summ = dict(n_dicom=len(files), n_unreadable=errors, nondicom=dict(nondicom), n_cases=len(cases),
                cases_not_in_csv=sorted(set(cases) - set(pat)), csv_not_in_dicom=sorted(set(pat) - set(cases)),
                files_with_private_tags=priv, patientname_equals_patientid=name_eq_id, patientname_is_cap_id=name_capid,
                phi={k: dict(present="YES" if v["files"] else "NO", files=v["files"], n_distinct=len(v["distinct"])) for k, v in phi.items()},
                header_values={k: dict(v.most_common(40)) for k, v in glob.items()},
                contour_cases=len(cont), contour_cases_unmatched=sorted(set(cont) - set(r["original_id"] for r in rows)))
    with open(os.path.join(outdir, "sunnybrook_describe_summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
