"""Describe the IXI download (headers, file names, demographics). Run with -I.

usage: python -I ixi_describe.py --root $MRI_EVAL_DATA_DIR/ixi --out $MRI_EVAL_OUT_DIR [--xlrd-path DIR]

Image paths in ixi_files.csv are written relative to the parent folder of --root (= MRI_EVAL_DATA_DIR).

Writes  <out>/ixi_index.csv, <out>/ixi_files.csv, <out>/ixi_describe_stats.txt
and CSV copies of every spreadsheet sheet to <root>/meta/ (so xlrd is only needed once).
No image intensities are interpreted; every .nii.gz is fully decompressed once to
check gzip integrity (CRC) and that the payload length matches the header.
"""
import argparse, csv, gzip, os, re, sys, zlib
from collections import Counter
from multiprocessing import Pool

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--xlrd-path', default=None)
ap.add_argument('--workers', type=int, default=8)
args = ap.parse_args()
ROOT = os.path.abspath(args.root)
OUT = os.path.abspath(args.out)

import numpy as np
import pandas as pd
import nibabel as nib

SEQS = ['T1', 'T2', 'PD', 'MRA']
SITE = {'Guys': ("Guy's Hospital", 'Philips', 1.5), 'HH': ('Hammersmith Hospital', 'Philips', 3.0),
        'IOP': ('Institute of Psychiatry', 'GE', 1.5)}
PAT = re.compile(r'^IXI(\d{3})-([A-Za-z]+)-(\d+)-([A-Za-z0-9]+)\.nii\.gz$')


def probe(path):
    r = dict(path=path, ok=True, err='')
    try:
        img = nib.load(path)
        h = img.header
        r['shape'] = 'x'.join(str(int(x)) for x in img.shape)
        r['zooms'] = 'x'.join('%.4g' % z for z in h.get_zooms())
        r['ornt'] = ''.join(nib.aff2axcodes(img.affine))
        r['dtype'] = str(h.get_data_dtype())
        r['qform_code'] = int(h['qform_code']); r['sform_code'] = int(h['sform_code'])
        r['slope'] = str(h['scl_slope']); r['inter'] = str(h['scl_inter'])
        r['descrip'] = bytes(h['descrip']).split(b'\0')[0].decode('latin1', 'replace')
        want = int(img.dataobj.offset) + int(np.prod(img.shape)) * h.get_data_dtype().itemsize
        n = 0
        with gzip.open(path, 'rb') as f:
            while True:
                b = f.read(1 << 22)
                if not b:
                    break
                n += len(b)
        r['bytes_gz'] = os.path.getsize(path)
        if n != want:
            r['ok'] = False; r['err'] = 'payload %d != header-implied %d' % (n, want)
    except (Exception, zlib.error, EOFError) as e:  # noqa
        r['ok'] = False; r['err'] = '%s: %s' % (type(e).__name__, e)
    return r


def main():
    lines = []
    def P(*a):
        s = ' '.join(str(x) for x in a); print(s); lines.append(s)

    # ---------- files
    recs, odd = [], []
    for seq in SEQS:
        d = os.path.join(ROOT, seq)
        if not os.path.isdir(d):
            continue
        for dp, _, fns in os.walk(d):
            for fn in sorted(fns):
                if fn.startswith('.'):
                    continue
                m = PAT.match(fn)
                if not m:
                    odd.append(os.path.join(dp, fn)); continue
                recs.append(dict(ixi_id=int(m.group(1)), site=m.group(2), scan_no=m.group(3),
                                 seq_dir=seq, seq_name=m.group(4), path=os.path.join(dp, fn)))
    P('files matching pattern:', len(recs), '| not matching:', len(odd), odd[:10])
    with Pool(args.workers) as pool:
        pr = pool.map(probe, [r['path'] for r in recs], chunksize=4)
    for r, p in zip(recs, pr):
        r.update(p)
    F = pd.DataFrame(recs)
    F['path'] = F['path'].map(lambda p: os.path.relpath(p, os.path.dirname(ROOT)))
    F.to_csv(os.path.join(OUT, 'ixi_files.csv'), index=False)
    P('seq_dir vs seq_name mismatch:', int((F.seq_dir != F.seq_name).sum()))
    P('unknown site codes:', sorted(set(F.site) - set(SITE)))
    bad = F[~F.ok]
    P('unreadable/corrupt files:', len(bad))
    for _, b in bad.iterrows():
        P('  BAD', b.path, b.err)
    P('\n== files per sequence x site'); P(pd.crosstab(F.seq_dir, F.site, margins=True).to_string())
    P('total gz bytes per sequence:', F.groupby('seq_dir').bytes_gz.sum().to_dict())
    dup = F[F.duplicated(['ixi_id', 'seq_dir'], keep=False)]
    P('\nsubjects with >1 file in a sequence:', dup.ixi_id.nunique())
    if len(dup): P(dup[['ixi_id', 'site', 'scan_no', 'seq_dir', 'path']].to_string())
    ms = F.groupby('ixi_id').site.nunique(); P('subjects with files from >1 site:', int((ms > 1).sum()))
    msn = F.groupby('ixi_id').scan_no.nunique(); P('subjects with >1 scan number across files:', int((msn > 1).sum()))
    G = F[F.ok]
    for col in ['shape', 'zooms', 'ornt', 'dtype']:
        P('\n== %s per sequence x site (count)' % col)
        P(G.groupby(['seq_dir', 'site'])[col].value_counts().to_string())
    P('\n== qform/sform codes'); P(G.groupby(['seq_dir', 'site'])[['qform_code', 'sform_code']].value_counts().to_string())
    P('\n== scl_slope/inter'); P(G.groupby(['seq_dir'])[['slope', 'inter']].value_counts().to_string())
    P('\n== descrip field (top 5 per seq)')
    for s, g in G.groupby('seq_dir'):
        P(s, g.descrip.value_counts().head(5).to_dict())

    # ---------- spreadsheet
    meta = os.path.join(ROOT, 'meta')
    tab_csv = os.path.join(meta, 'IXI_sheet_Table.csv')
    if not os.path.exists(tab_csv):
        if args.xlrd_path:
            sys.path.insert(0, args.xlrd_path)
        import xlrd
        wb = xlrd.open_workbook(os.path.join(meta, 'IXI.xls'))
        P('\nxls datemode:', wb.datemode)
        for sh in wb.sheets():
            with open(os.path.join(meta, 'IXI_sheet_%s.csv' % sh.name.replace(' ', '_')), 'w', newline='') as f:
                w = csv.writer(f)
                for r in range(sh.nrows):
                    w.writerow(sh.row_values(r))
    D = pd.read_csv(tab_csv)
    P('\n== spreadsheet sheet "Table": rows', len(D), 'columns', list(D.columns))
    sexcol = [c for c in D.columns if c.startswith('SEX')][0]
    P('sex column header (coding as stated):', repr(sexcol))
    P('missing (NaN/empty) per column:'); P(D.isna().sum().to_string())
    for c in [sexcol, 'ETHNIC_ID', 'MARITAL_ID', 'OCCUPATION_ID', 'QUALIFICATION_ID', 'DATE_AVAILABLE']:
        P(c, D[c].value_counts(dropna=False).sort_index().to_dict())
    for c in ['HEIGHT', 'WEIGHT', 'AGE']:
        P(c, 'zeros:', int((D[c] == 0).sum()), D[c].describe().round(2).to_dict())
    for sh in ['Ethnicity', 'Marital_Status', 'Occupation', 'Qualification']:
        p = os.path.join(meta, 'IXI_sheet_%s.csv' % sh)
        if os.path.exists(p):
            P(sh, 'codes:', pd.read_csv(p).values.tolist())
    dd = D[D.IXI_ID.duplicated(keep=False)].sort_values('IXI_ID')
    P('duplicated IXI_ID rows:', len(dd), 'ids:', dd.IXI_ID.nunique()); P(dd.to_string())
    # one row per id: identical-content duplicates collapse; conflicting -> sex/age set to missing if they disagree
    def collapse(g):
        r = g.iloc[0].copy()
        r['demo_rows'] = len(g)
        r['demo_conflict'] = bool(g[sexcol].nunique(dropna=True) > 1 or
                                  (g.AGE.dropna().round(2).nunique() > 1))
        if g[sexcol].nunique(dropna=True) > 1: r[sexcol] = np.nan
        ages = g.AGE.dropna()
        r['AGE'] = np.nan if ages.round(2).nunique() > 1 else (ages.iloc[0] if len(ages) else np.nan)
        return r
    U = pd.DataFrame([collapse(g) for _, g in D.groupby('IXI_ID')])
    P('unique ids in spreadsheet:', len(U), '| with conflicting sex/age duplicates (set to missing):', int(U.demo_conflict.sum()))

    # ---------- index
    rows = []
    for sid, g in F.groupby('ixi_id'):
        site = g.site.iloc[0]
        r = dict(ixi_id=sid, subject='IXI%03d' % sid, site=site, site_name=SITE.get(site, ('?',) * 3)[0],
                 vendor=SITE.get(site, ('?',) * 3)[1], field_T=SITE.get(site, ('?',) * 3)[2],
                 scan_no=g.scan_no.iloc[0], multi_site=g.site.nunique() > 1)
        for s in SEQS:
            h = g[g.seq_dir == s]
            r['n_' + s] = len(h)
            h = h.iloc[:1]
            for k in ['path', 'shape', 'zooms', 'ornt', 'dtype', 'ok']:
                r['%s_%s' % (s, k)] = h[k].iloc[0] if len(h) else ''
        rows.append(r)
    I = pd.DataFrame(rows)
    U2 = U.rename(columns={sexcol: 'sex_id', 'AGE': 'age'})
    I = I.merge(U2[['IXI_ID', 'sex_id', 'age', 'HEIGHT', 'WEIGHT', 'ETHNIC_ID', 'MARITAL_ID', 'OCCUPATION_ID',
                    'QUALIFICATION_ID', 'DOB', 'STUDY_DATE', 'DATE_AVAILABLE', 'demo_rows', 'demo_conflict']],
                left_on='ixi_id', right_on='IXI_ID', how='left')
    I['in_spreadsheet'] = I.IXI_ID.notna(); I = I.drop(columns='IXI_ID')
    I['sex'] = I.sex_id.map({1: 'M', 2: 'F'})
    I['has_T1_T2_PD'] = (I.n_T1 > 0) & (I.n_T2 > 0) & (I.n_PD > 0)
    I.to_csv(os.path.join(OUT, 'ixi_index.csv'), index=False)
    P('\n== subjects with images:', len(I), '| per site:', I.site.value_counts().to_dict())
    for s in SEQS:
        P('subjects with', s, ':', int((I['n_' + s] > 0).sum()), I[I['n_' + s] > 0].site.value_counts().to_dict())
    P('subjects with all of T1,T2,PD:', int(I.has_T1_T2_PD.sum()), I[I.has_T1_T2_PD].site.value_counts().to_dict())
    P('image subjects not in spreadsheet:', int((~I.in_spreadsheet).sum()), I[~I.in_spreadsheet].subject.tolist())
    P('spreadsheet ids without any image:', len(set(U.IXI_ID.astype(int)) - set(I.ixi_id)))
    P('image subjects: sex missing', int(I.sex.isna().sum()), '| age missing', int(I.age.isna().sum()),
      '| both present', int((I.sex.notna() & I.age.notna()).sum()))
    P('sex_id values outside {1,2} among image subjects:', I[~I.sex_id.isin([1, 2])].sex_id.value_counts(dropna=False).to_dict())
    for name, J in [('all image subjects', I), ('subjects with T1,T2,PD', I[I.has_T1_T2_PD])]:
        P('\n==== ' + name)
        P('site x sex (counts)'); P(pd.crosstab(J.site, J.sex.fillna('missing'), margins=True).to_string())
        P('site x sex (row fraction, known sex)'); P(pd.crosstab(J.site, J.sex, normalize='index').round(3).to_string())
        P('age by site'); P(J.groupby('site').age.describe().round(1).to_string())
        P('age by site x sex'); P(J.groupby(['site', 'sex']).age.describe().round(1).to_string())
        bins = [0, 30, 40, 50, 60, 70, 120]
        ab = pd.cut(J.age, bins, right=False)
        P('site x age bin (counts)'); P(pd.crosstab(J.site, ab, margins=True).to_string())
        P('site x age bin (row fraction)'); P(pd.crosstab(J.site, ab, normalize='index').round(3).to_string())
        P('vendor x field (counts)'); P(pd.crosstab(J.vendor, J.field_T).to_string())
        K = J.dropna(subset=['age', 'sex'])
        try:
            from scipy import stats
            P('Kruskal-Wallis age ~ site: H=%.2f p=%.3g' % stats.kruskal(*[g.age.values for _, g in K.groupby('site')]))
            c2 = stats.chi2_contingency(pd.crosstab(K.site, K.sex).values)
            P('chi2 site x sex: chi2=%.2f dof=%d p=%.3g' % (c2[0], c2[2], c2[1]))
        except ImportError:
            P('scipy missing: no tests')
        P('ethnicity x site'); P(pd.crosstab(J.site, J.ETHNIC_ID.fillna(-1)).to_string())
    with open(os.path.join(OUT, 'ixi_describe_stats.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
