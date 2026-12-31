"""TRUNCATION (M1 = egb and M2 = eg2 only; rule of 2026-12-19, with K6).

MRI literacy (zero-shot and few-shot) and the linear probes at 768, 512 and 256 dimensions (first dimensions of the 768-d files,
re-normalised; image and text side), per class and per target, not only the mean.
Reading: a class or target "loses" if its interval at 256 lies below its value at 768.
"""
from __future__ import annotations

from embeddinggemma_mri import stats as S  # first: sets the thread limits before numpy is loaded

import numpy as np

from embeddinggemma_mri import mri_literacy
from embeddinggemma_mri import linear_probes

DIMS = (768, 512, 256)
MODELS = ("egb", "eg2")
HIGHER_BETTER = ("accuracy", "macro_f1", "balanced_accuracy", "frac_called_mri", "r2")
LOWER_BETTER = ("mae",)
PROBE_CONFIGS = [("T1", "axial", "primary"), ("T2", "axial", "check_T2")]


def strip_dim(setting):
    return ";".join(t for t in str(setting).split(";") if not t.startswith("dim="))


def get_dim(setting):
    for t in str(setting).split(";"):
        if t.startswith("dim="):
            return int(t[4:])
    return None


MIN_DROP_ABS = 0.02   # addendum A3 (accuracy, balanced accuracy, macro-F1, R2)
MIN_DROP_REL_MAE = 0.05


def loses(metric, v768, v256, lo256, hi256):
    """Addendum A3: loses only if the interval at 256 lies below the value at 768 AND the drop
    is at least 0.02 absolute (accuracy, balanced accuracy, macro-F1, R2; per-class recall and
    the fraction called MRI are accuracies and treated the same) or at least 5 % relative for
    MAE (interval above, MAE higher). Returns None if the metric carries no reading."""
    if metric in HIGHER_BETTER or metric.startswith("recall["):
        return bool(hi256 < v768 and (v768 - v256) >= MIN_DROP_ABS)
    if metric in LOWER_BETTER:
        return bool(lo256 > v768 and v768 > 0 and (v256 - v768) / v768 >= MIN_DROP_REL_MAE)
    return None


def loses_readings(out):
    """A class or target "loses" if its interval at 256 lies below its value at 768.
    RULE AMBIGUITY: for the age error (MAE, lower is better) "below" is read as "worse":
    the interval at 256 lies above the value at 768."""
    table = {}
    for exp, task, model, setting, metric, value, lo, hi, n in list(out.rows):
        d = get_dim(setting)
        if d is None or isinstance(value, str):
            continue
        table.setdefault((task, model, strip_dim(setting), metric), {})[d] = (value, lo, hi)
    out.say("=== READINGS (addendum A3): LOSES if the interval at 256 lies below the value at 768 AND the drop is >= 0.02 absolute (MAE: interval above and >= 5 % relative) ===")
    n_loses = 0
    for (task, model, setting, metric), byd in table.items():
        if loses(metric, 1.0, 1.0, 1.0, 1.0) is None or 768 not in byd or 256 not in byd or byd[256][1] is None:
            continue
        v768 = byd[768][0]
        v256, lo, hi = byd[256]
        if any(x is None or (isinstance(x, float) and np.isnan(x)) for x in (v768, lo, hi)):
            continue
        lost = loses(metric, v768, v256, lo, hi)
        label = "LOSES" if lost else "NO LOSS SHOWN"
        n_loses += lost
        v512 = byd.get(512, (float("nan"),))[0]
        out.reading(task, model, f"{setting};compare=256_vs_768", f"{label} [{metric}]",
                    note=f"{metric}: 768 = {v768:.4f}, 512 = {v512:.4f}, 256 = {v256:.4f} [{lo:.4f}, {hi:.4f}]")
    out.say(f"number of LOSES readings: {n_loses}")


def main():
    a = S.make_parser("truncation", __doc__.split("\n")[0]).parse_args()
    out = S.Out("truncation", a.out, a.emb_dir, __file__)
    df_all = S.load_index(a.emb_dir, "ixi")
    if df_all is None:
        out.say("MISSING: ixi__index.csv - truncation not run")
        out.close()
        return
    df_all = S.drop_padded_axial(df_all, S.padded_t1_axial_subjects(a.prepare_log, out), out, "ixi")
    models = S.models_with_missing(a.emb_dir, "ixi", out, only=list(MODELS))
    ctxs = {}
    for seq, plane, role in PROBE_CONFIGS:
        if ((df_all["sequence"] == seq) & (df_all["plane"] == plane)).sum():
            ctxs[(seq, plane, role)] = linear_probes.config_context(out, df_all, seq, plane, S.fmt_setting(sequence=seq, slice=plane, role=role))
    for model in models:
        df, X, _ = S.load_emb(a.emb_dir, "ixi", model, df_all)
        if df is None:
            out.say(f"{X}: ixi__{model}.npz - not analysed")
            continue
        text = S.load_text(a.emb_dir, model)
        if text is None:
            out.say(f"MISSING: text__{model}.npz - zero-shot parts not available for {model}")
        for dim in DIMS:
            if dim > X.shape[1]:
                out.say(f"MISSING: {model} has {X.shape[1]} dimensions, {dim} not possible")
                continue
            Xd = S.truncate(S.unit(X), dim)
            out.say(f"--- {model} at {dim} dimensions (re-normalised): MRI literacy (zero-shot and few-shot), per class")
            mri_literacy.run_literacy_model(out, df, Xd, text, model, planes=("axial",), dim=dim, per_class=True)
            out.say(f"--- {model} at {dim} dimensions (re-normalised): linear probes, per target")
            T, _ = S.text_matrix(text, "sequence", dim)
            for (seq, plane, role), ctx in ctxs.items():
                linear_probes.run_probe_model(out, df, Xd, model, seq, plane,
                                    S.fmt_setting(dim=dim, sequence=seq, slice=plane, role=role), ctx, T, per_class=True)
    loses_readings(out)
    out.close()


if __name__ == "__main__":
    main()
