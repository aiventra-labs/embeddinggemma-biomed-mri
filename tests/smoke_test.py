"""SMOKE TEST of the EmbeddingGemma-for-Biomedicine setup. NOT a result.

Run:  python tests/smoke_test.py
Log:  <out>/smoke.log (<out> = MRI_EVAL_OUT_DIR, paths.py)
Uses only the MR-ART still scan sub-000103 acq-standard.
Pass rule (written before the run): model loads; embeddings are (n,768), finite,
unit norm; same input twice gives cosine >= 0.9999; float32 vs bfloat16 cosine
>= 0.99; multi-view call returns (1,768); untrained control with the same seed
built twice gives cosine >= 0.9999; each comparison model returns image and text
embeddings of its documented size. Zero-shot numbers are printed for
information only and have no pass/fail rule.
"""
import os
import sys
import time

import numpy as np
import torch

from embeddinggemma_mri import common as E

SEED = 0
PROMPTS_BIOMED = None
SCAN = os.path.join(E.DATA_DIR, "mrart/sub-000103/anat/sub-000103_acq-standard_T1w.nii.gz")
LOG = os.path.join(E.OUT_DIR, "smoke.log")
os.makedirs(os.path.dirname(LOG), exist_ok=True)
_fh = open(LOG, "w")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _fh.write(s + "\n")
    _fh.flush()


def rss():
    import resource
    return f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB"


def free_gpu():
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


SETS = {
    "modality": (["brain MRI", "chest X-ray", "abdominal CT", "cardiac MRI"],
                 {"A '{}'": "{}", "B 'a {} image'": "a {} image"}),
    "plane": (["sagittal", "axial", "coronal"],
              {"A '{}'": "{}", "B 'brain MRI, {} plane'": "brain MRI, {} plane"}),
}
PLANES = ["sagittal", "axial", "coronal"]


def zs_table(tag, score_fn):
    """score_fn(texts) -> (3, n_labels) cosine matrix for the three mid slices."""
    for sname, (labels, wordings) in SETS.items():
        for wname, tpl in wordings.items():
            s = score_fn([tpl.format(lab) for lab in labels])
            P(f"  [{tag}] set={sname} wording={wname} labels={labels}")
            for p, row in zip(PLANES, s):
                P(f"      {p:9s} {np.round(row, 4).tolist()} -> argmax '{labels[int(np.argmax(row))]}'")


def plane_cos(e):
    return (f"sag-ax {float(e[0]@e[1]):.4f} sag-cor {float(e[0]@e[2]):.4f} ax-cor {float(e[1]@e[2]):.4f}")


def cos_rows(a, b):
    return np.sum(a * b, axis=1)


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    import sentence_transformers
    import transformers

    P("=== SMOKE TEST (not a result) ===")
    P("time", time.strftime("%Y-%m-%d %H:%M:%S"), "seed", SEED)
    P("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
      "transformers", transformers.__version__, "sentence-transformers", sentence_transformers.__version__)
    P("gpu", torch.cuda.get_device_name(0), "bf16_supported", torch.cuda.is_bf16_supported())
    P("scan", SCAN)

    vol = E.load_ras_volume(SCAN)
    P("volume shape (RAS)", vol.shape, "min/max", float(vol.min()), float(vol.max()))
    planes = ["sagittal", "axial", "coronal"]
    mids = {p: E.slice_to_image(E.extract_slice(vol, p), plane=p) for p in planes}
    for p in planes:
        im = mids[p]
        im.save(os.path.join(E.OUT_DIR, f"smoke_mid_{p}.png"))
        P(f"mid {p}: PIL size (W,H) {im.size} mode {im.mode} mean {np.asarray(im).mean():.1f}")
    mid_list = [mids[p] for p in planes]

    # ---------------------------------------------------------------- load bf16 GPU
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    m = E.load_model("bfloat16", "cuda")
    P(f"\n[load] bfloat16 cuda: {time.time()-t0:.1f}s, GPU allocated after load "
      f"{torch.cuda.memory_allocated()/2**20:.0f} MiB")
    P("[load] modules:", [type(x).__name__ for x in m])
    P("[load] max_seq_length:", m.max_seq_length)
    P("[prompts] names in config:", sorted(E.prompt_names(m)))
    for k, v in sorted(E.prompt_names(m).items()):
        P(f"    {k!r}: {v!r}")
    global PROMPTS_BIOMED
    PROMPTS_BIOMED = E.prompt_names(m)
    P("[prompts] default_prompt_name:", m.default_prompt_name)
    try:
        ip = m[0].processor.image_processor
        P("[image processor]", type(ip).__name__, {k: getattr(ip, k, None) for k in
          ["do_resize", "do_rescale", "rescale_factor", "do_normalize", "image_mean", "image_std",
           "do_convert_rgb", "patch_size", "max_soft_tokens", "pooling_kernel_size", "resample"]})
        out = ip(images=[mids["sagittal"], mids["axial"]], return_tensors="pt")
        for k, v in out.items():
            if hasattr(v, "shape"):
                P(f"[image processor] output {k}: shape {tuple(v.shape)} dtype {v.dtype} "
                  f"min {float(v.float().min()):.3f} max {float(v.float().max()):.3f}")
            else:
                P(f"[image processor] output {k}: {v}")
    except Exception as e:  # report, do not hide
        P("[image processor] introspection failed:", repr(e))

    # --------------------------------------------------------------- shape and norm
    with torch.inference_mode():
        raw = m.encode([{"image": im} for im in mid_list], batch_size=4, convert_to_tensor=True)
    P(f"\n[shape] raw encode: shape {tuple(raw.shape)} dtype {raw.dtype}; raw norms "
      f"{[round(float(x), 5) for x in raw.float().norm(dim=1)]}")
    e_bf = E.embed_images(m, mid_list, batch_size=4)
    P(f"[shape] embed_images: shape {e_bf.shape} dtype {e_bf.dtype} norms "
      f"{np.linalg.norm(e_bf, axis=1).round(6).tolist()} finite {bool(np.isfinite(e_bf).all())}")
    ok_shape = e_bf.shape == (3, 768) and np.allclose(np.linalg.norm(e_bf, axis=1), 1, atol=1e-4)

    # ------------------------------------------------------------------ determinism
    e_bf2 = E.embed_images(m, mid_list, batch_size=4)
    c = cos_rows(e_bf, e_bf2)
    P(f"\n[determinism] same input twice (bf16, same batch): cosine {c.round(7).tolist()} "
      f"max|diff| {np.abs(e_bf - e_bf2).max():.2e}")
    ok_det = bool((c >= 0.9999).all())
    e_b1 = E.embed_images(m, mid_list, batch_size=1)
    P(f"[batch effect] batch 4 (mixed sizes, padded) vs batch 1: cosine "
      f"{cos_rows(e_bf, e_b1).round(6).tolist()}")
    arr = [np.asarray(im.convert('L')) for im in mid_list]
    e_arr = E.embed_images(m, arr, batch_size=1)
    P(f"[input type] uint8 (H,W) array vs RGB PIL, batch 1: cosine {cos_rows(e_arr, e_b1).round(7).tolist()}")
    P(f"[between planes] cosine sag-ax {float(e_b1[0]@e_b1[1]):.4f} sag-cor {float(e_b1[0]@e_b1[2]):.4f} "
      f"ax-cor {float(e_b1[1]@e_b1[2]):.4f}")

    # ------------------------------------------------------------------ throughput
    sag_idx = list(range(64, 128))
    imgs64 = [E.slice_to_image(E.extract_slice(vol, "sagittal", i), plane="sagittal") for i in sag_idx]
    E.embed_images(m, imgs64[:16], batch_size=16)  # warm-up
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    emb64 = E.embed_images(m, imgs64, batch_size=16)
    torch.cuda.synchronize()
    dt = time.time() - t0
    P(f"\n[throughput] GPU bf16, 64 sagittal slices {imgs64[0].size}, batch 16: {dt:.2f}s = "
      f"{64/dt:.1f} img/s (incl. preprocessing); peak GPU allocated "
      f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB, reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB")
    P(f"[throughput] neighbours: cosine slice i vs i+1 mean {np.mean(cos_rows(emb64[:-1], emb64[1:])):.4f}; "
      f"slice 64 vs 127 {float(emb64[0]@emb64[-1]):.4f}")

    # -------------------------------------------------------------------- zero-shot
    sets = SETS
    P("\n[zero-shot] SMOKE ONLY, 3 slices of one subject, no pass/fail rule. Scores = cosine(image, label text).")
    P("[zero-shot] rows = mid slice of plane; label prefix = SearchQuery unless stated.")
    for sname, (labels, wordings) in sets.items():
        for wname, tpl in wordings.items():
            texts = [tpl.format(lab) for lab in labels]
            for pn in ("SearchQuery", "Classification", None):
                if pn != "SearchQuery" and not wname.startswith("A"):
                    continue
                for dim in (None, 512, 256):
                    if dim is not None and pn != "SearchQuery":
                        continue
                    s = E.zero_shot_scores(m, e_b1, texts, prompt_name=pn, dim=dim)
                    P(f"  set={sname} wording={wname} prefix={pn} dim={dim or 768} labels={labels}")
                    for p, row in zip(planes, s):
                        P(f"      {p:9s} {np.round(row, 4).tolist()} -> argmax '{labels[int(np.argmax(row))]}'")

    # ------------------------------------------------------------------- truncation
    for d in (512, 256):
        t = E.truncate(e_b1, d)
        P(f"[truncate] dim {d}: shape {t.shape} norms {np.linalg.norm(t, axis=1).round(6).tolist()}; "
          f"norm before re-normalising {np.linalg.norm(e_b1[:, :d], axis=1).round(4).tolist()}")

    # ------------------------------------------------------------------- multi-view
    mv = E.embed_multiview(m, [mid_list], batch_size=1)
    P(f"\n[multiview] 3 slices in one input: shape {mv.shape} norm {float(np.linalg.norm(mv)):.6f}; "
      f"cosine to mean of single-view embeddings "
      f"{float(mv[0] @ (e_b1.mean(0) / np.linalg.norm(e_b1.mean(0)))):.4f}; to each view "
      f"{(e_b1 @ mv[0]).round(4).tolist()}")
    mv2 = E.embed_multiview(m, [mid_list[::-1]], batch_size=1)
    P(f"[multiview] view order reversed vs original: cosine {float(mv[0]@mv2[0]):.4f}")
    ok_mv = mv.shape == (1, 768)

    # text sanity
    tq = E.embed_texts(m, ["bilateral pleural effusion"], prompt_name="SearchQuery")
    tr = E.embed_texts(m, ["bilateral pleural effusion"])
    P(f"[text] shape {tq.shape}; cosine(SearchQuery-prefixed, raw) {float(tq[0]@tr[0]):.4f}")

    # ---------------------------------------------------------------- float32 (GPU)
    P("[mem]", rss())
    del m
    free_gpu()
    m32 = E.load_model("float32", "cuda")
    e_32 = E.embed_images(m32, mid_list, batch_size=1)
    c32 = cos_rows(e_32, e_b1)
    P(f"\n[dtype] float32 (GPU) vs bfloat16 (GPU), batch 1: cosine {c32.round(6).tolist()}")
    e_32b = E.embed_images(m32, mid_list, batch_size=1)
    P(f"[determinism] float32 same input twice: max|diff| {np.abs(e_32 - e_32b).max():.2e}")
    e_32_4 = E.embed_images(m32, mid_list, batch_size=4)
    P(f"[batch effect] float32 batch 4 vs batch 1: cosine {cos_rows(e_32_4, e_32).round(7).tolist()}")
    t0 = time.time()
    E.embed_images(m32, imgs64, batch_size=16)
    torch.cuda.synchronize()
    dt = time.time() - t0
    P(f"[throughput] GPU float32, 64 slices, batch 16: {64/dt:.1f} img/s; peak GPU allocated "
      f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    ok_dtype = bool((c32 >= 0.99).all())
    P("[mem]", rss())
    del m32
    free_gpu()

    # --------------------------------------------------------------------------- CPU
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    mc = E.load_model("float32", "cpu")
    E.embed_images(mc, imgs64[:1], batch_size=1)
    t0 = time.time()
    e_c = E.embed_images(mc, imgs64[:4], batch_size=4)
    dt = time.time() - t0
    P(f"\n[throughput] CPU float32, {torch.get_num_threads()} threads, 4 slices, batch 4: {4/dt:.2f} img/s")
    P(f"[device] CPU float32 vs GPU bf16 (batch 16) on the same 4 slices: cosine "
      f"{cos_rows(e_c, emb64[:4]).round(6).tolist()}")

    P("[mem]", rss())
    del mc
    free_gpu()

    # ------------------------------------------------------- untrained controls
    P("\n[untrained control] same architecture, random weights, seed 0 (see load_untrained_control)")
    ok_ctrl = True
    for scope in ("vision", "all"):
        c1 = E.load_untrained_control(scope, seed=0)
        ec = E.embed_images(c1, mid_list, batch_size=1)
        del c1
        free_gpu()
        c2 = E.load_untrained_control(scope, seed=0)
        ec2 = E.embed_images(c2, mid_list, batch_size=1)
        del c2
        free_gpu()
        c3 = E.load_untrained_control(scope, seed=1)
        ec3 = E.embed_images(c3, mid_list, batch_size=1)
        emb64c = E.embed_images(c3, imgs64[:16], batch_size=16)
        del c3
        free_gpu()
        same = cos_rows(ec, ec2)
        ok_ctrl = ok_ctrl and ec.shape == (3, 768) and bool((same >= 0.9999).all())
        P(f"  scope={scope}: shape {ec.shape}; seed 0 built twice: cosine {same.round(6).tolist()} "
          f"max|diff| {np.abs(ec-ec2).max():.2e}; seed 0 vs seed 1: cosine {cos_rows(ec, ec3).round(4).tolist()}")
        P(f"  scope={scope}: cosine to trained model {cos_rows(ec, e_b1).round(4).tolist()}; "
          f"between planes {plane_cos(ec)}; neighbouring sagittal slices (seed 1) mean cosine "
          f"{np.mean(cos_rows(emb64c[:-1], emb64c[1:])):.4f}")
    P("[mem]", rss())

    # ------------------------------------------------------- comparison models
    P("\n[comparison models] same three mid slices; SMOKE ONLY, no pass/fail on scores")
    ok_cmp = True
    # EmbeddingGemma 2 (same API as the biomed model)
    g = E.load_embeddinggemma2("bfloat16", "cuda")
    eg = E.embed_images(g, mid_list, batch_size=1)
    t0 = time.time()
    E.embed_images(g, imgs64, batch_size=16)
    torch.cuda.synchronize()
    dt = time.time() - t0
    P(f"  [embeddinggemma-2 bf16] image emb {eg.shape} norms {np.linalg.norm(eg, axis=1).round(5).tolist()}; "
      f"between planes {plane_cos(eg)}; cosine to biomed model {cos_rows(eg, e_b1).round(4).tolist()}; "
      f"{64/dt:.1f} img/s batch 16 (not warmed up); peak GPU {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
    tg = E.embed_texts(g, ["brain MRI"], prompt_name="SearchQuery")
    P(f"  [embeddinggemma-2 bf16] text emb {tg.shape}; prompt names identical to biomed: "
      f"{E.prompt_names(g) == PROMPTS_BIOMED}")
    zs_table("embeddinggemma-2, SearchQuery prefix", lambda tx: E.zero_shot_scores(g, eg, tx))
    ok_cmp = ok_cmp and eg.shape == (3, 768)
    del g
    free_gpu()
    for name, loader in (("medsiglip-448", E.load_medsiglip), ("siglip2-so400m-patch14-384", E.load_siglip2)):
        sm = loader("float32", "cuda")
        es = sm.embed_images(mid_list, batch_size=4)
        es2 = sm.embed_images(mid_list, batch_size=1)
        ts = sm.embed_texts(["brain MRI", "chest X-ray"])
        px = sm.processor(images=[mid_list[0]], return_tensors="pt")["pixel_values"]
        P(f"  [{name} f32] image emb {es.shape} norms {np.linalg.norm(es, axis=1).round(5).tolist()}; text emb {ts.shape}; "
          f"pixel_values {tuple(px.shape)} range [{float(px.min()):.2f},{float(px.max()):.2f}]; "
          f"batch 4 vs batch 1 cosine {cos_rows(es, es2).round(7).tolist()}; between planes {plane_cos(es)}")
        P(f"  [{name} f32] logit_scale.exp() {float(sm.model.logit_scale.exp()):.2f} logit_bias {float(sm.model.logit_bias):.2f}")
        sm.embed_images(imgs64[:16], batch_size=16)
        torch.cuda.synchronize()
        t0 = time.time()
        sm.embed_images(imgs64, batch_size=16)
        torch.cuda.synchronize()
        dt = time.time() - t0
        P(f"  [{name} f32] {64/dt:.1f} img/s batch 16; peak GPU {torch.cuda.max_memory_allocated()/2**20:.0f} MiB; {rss()}")
        zs_table(name, lambda tx: sm.zero_shot_scores(es, tx))
        ok_cmp = ok_cmp and es.shape == (3, 1152) and ts.shape == (2, 1152)
        del sm
        free_gpu()

    P(f"\n[pass rule] shape/norm {ok_shape}; determinism {ok_det}; f32-vs-bf16 {ok_dtype}; multiview {ok_mv}; "
      f"untrained control reproducible {ok_ctrl}; comparison models embed {ok_cmp}")
    P("[mem] whole run:", rss())
    P("SMOKE", "PASS" if (ok_shape and ok_det and ok_dtype and ok_mv and ok_ctrl and ok_cmp) else "FAIL")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        P("SMOKE FAIL (exception)\n" + traceback.format_exc())
        raise
