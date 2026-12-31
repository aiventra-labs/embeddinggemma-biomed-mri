#!/usr/bin/env python3
"""Sunnybrook Cardiac Data (SCD) download + extraction. Standard library only; run with python3 -I.

Source: https://www.cardiacatlas.org/sunnybrook-cardiac-data/ (page states CC0 1.0 Universal).
The links are the open public-share links printed on that page (no registration, no form,
no terms click-through); appending "&download" returns the file.
The server delivers about 20 KB/s per connection (measured 2026-12-19), so each archive is
fetched as byte-range segments over a small pool of connections. Resumable: finished segments
are kept, partial segments are continued. Generic client string, no cookies, no personal data.

Usage: python3 -I sunnybrook_download.py <dest_dir> [n_connections]
"""
import hashlib, os, sys, time, threading, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor

BASE = "https://www.cardiacatlas.org/share/download.php?id=%s&token=%s&download"
FILES = [
    ("scd_patientdata.csv", "66", "Y1D66ieUdbXFlqmZ4icHJheJy44MXUPY"),
    ("scd_manualcontours.zip", "61", "gFjv8psvCQu2vDYldUW9TYUIDic11fDt"),
    ("scd_lvmodels.zip", "63", "BMJOT3QHf9pRq5yZvEkF9ciTYq82Xc9g"),
    ("scd_dicom_batch1.zip", "98", "kUVtCTMzfjlHwunzFYST7yNGFnlUtV7W"),
    ("scd_dicom_batch2.zip", "99", "2euh4WH03DynHi9Y5elb2HSWJaJIeWER"),
    ("scd_dicom_batch3.zip", "100", "eT37AbXslu1JQp1GSZy2BmmWzWmXDdfx"),
    ("scd_dicom_batch4.zip", "101", "Qn0dY2lHTyTIBF5qNHRkbHdUSnWnS4Yy"),
    ("scd_dicom_batch5.zip", "102", "nYALJl6kS6cj5jgK9R8CKDpgQwZn1pm3"),
]
SEG = 16 * 1024 * 1024
UA = {"User-Agent": "curl/8"}
done_bytes = 0
lock = threading.Lock()


def log(*a):
    print(time.strftime("[%Y-%m-%dT%H:%M:%SZ]", time.gmtime()), *a, flush=True)


def req(url, start, end):
    h = dict(UA)
    h["Range"] = "bytes=%d-%d" % (start, end)
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def total_size(url):
    for t in range(8):
        try:
            with req(url, 0, 1) as r:  # "0-0" is answered with 200 by this server
                cr = r.headers.get("Content-Range")
                if r.status == 206 and cr:
                    return int(cr.split("/")[1])
                raise RuntimeError("no range support: status %s" % r.status)
        except Exception as e:
            log("size probe failed", repr(e)); time.sleep(20)
    raise SystemExit("cannot probe " + url)


def fetch_seg(url, path, start, end):
    global done_bytes
    need = end - start + 1
    for t in range(200):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have > need:
            os.remove(path); have = 0
        if have == need:
            return
        try:
            with req(url, start + have, end) as r, open(path, "ab") as f:
                if r.status != 206:
                    raise RuntimeError("status %s" % r.status)
                while True:
                    b = r.read(65536)
                    if not b:
                        break
                    f.write(b)
                    with lock:
                        done_bytes += len(b)
        except Exception as e:
            log("retry", os.path.basename(path), repr(e)); time.sleep(15)
    raise RuntimeError("segment failed " + path)


def main():
    dest = sys.argv[1]
    ncon = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    arch, parts, ext = (os.path.join(dest, d) for d in ("archives", "parts", "extracted"))
    for d in (arch, parts, ext):
        os.makedirs(d, exist_ok=True)
    jobs, sizes = [], {}
    for name, i, tok in FILES:
        out = os.path.join(arch, name)
        url = BASE % (i, tok)
        sizes[name] = total_size(url)
        log("size", name, sizes[name])
        if os.path.exists(out) and os.path.getsize(out) == sizes[name]:
            continue
        for k, s in enumerate(range(0, sizes[name], SEG)):
            jobs.append((url, os.path.join(parts, "%s.seg%04d" % (name, k)), s, min(s + SEG, sizes[name]) - 1))
    log("segments to fetch:", len(jobs), "connections:", ncon)
    stop = threading.Event()

    def progress():
        last = 0
        while not stop.wait(300):
            with lock:
                d = done_bytes
            log("progress: %.1f MB this run, %.0f KB/s" % (d / 1e6, (d - last) / 300 / 1024)); last = d
    threading.Thread(target=progress, daemon=True).start()
    with ThreadPoolExecutor(ncon) as ex:
        for f in [ex.submit(fetch_seg, *j) for j in jobs]:
            f.result()
    stop.set()
    for name, i, tok in FILES:
        out = os.path.join(arch, name)
        if not (os.path.exists(out) and os.path.getsize(out) == sizes[name]):
            segs = sorted(p for p in os.listdir(parts) if p.startswith(name + ".seg"))
            with open(out + ".tmp", "wb") as o:
                for p in segs:
                    with open(os.path.join(parts, p), "rb") as f:
                        while True:
                            b = f.read(1 << 20)
                            if not b:
                                break
                            o.write(b)
            assert os.path.getsize(out + ".tmp") == sizes[name], name
            os.replace(out + ".tmp", out)
            for p in segs:
                os.remove(os.path.join(parts, p))
        h = hashlib.sha256()
        with open(out, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        log("sha256", h.hexdigest(), name, sizes[name])
        with open(os.path.join(dest, "SHA256SUMS.txt"), "a") as s:
            s.write("%s  archives/%s\n" % (h.hexdigest(), name))
    for name, _, _ in FILES:
        if not name.endswith(".zip"):
            continue
        z = zipfile.ZipFile(os.path.join(arch, name))
        bad = z.testzip()
        tot = sum(m.file_size for m in z.infolist())
        unsafe = [m.filename for m in z.infolist()
                  if m.filename.startswith(("/", "\\")) or ".." in m.filename.replace("\\", "/").split("/")]
        log("zip", name, "members", len(z.infolist()), "uncompressed MB %.0f" % (tot / 1e6), "crc_bad", bad, "unsafe", len(unsafe))
        if bad or unsafe or tot > 30e9:
            log("NOT EXTRACTED", name); continue
        z.extractall(os.path.join(ext, name[:-4]))
    log("DONE")


if __name__ == "__main__":
    main()
