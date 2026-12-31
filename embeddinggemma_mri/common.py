"""Helpers for Google's "EmbeddingGemma for Biomedicine" (local weights, no download).

Weights:     <MRI_EVAL_MODELS_DIR>/embeddinggemma-biomed (paths: see paths.py)

Conventions fixed here (do not change silently; evaluation scripts rely on them):

* Model is loaded text+vision only (config_kwargs={"audio_config": None}).
* dtype is bfloat16 (GPU default) or float32. float16 is refused (model card: NaNs).
* Every embed_* function returns a float32 numpy array of shape (n, 768) that is
  L2-re-normalised in float32 (the model's own Normalize layer runs in the model
  dtype, so bfloat16 norms are only approximately 1 before this step).
* Standalone images get NO text prefix. Texts get a prompt (prefix) by name or
  as a literal string.
* Images are passed at their native size; the model's image processor resizes
  (aspect ratio kept) and rescales by 1/255, with no mean/std normalisation.
* slice_to_image: see its docstring for the exact intensity window and orientation.
"""
from __future__ import annotations

import os
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image

from embeddinggemma_mri.paths import DATA_DIR, MODELS_DIR, OUT_DIR  # noqa: F401  (DATA_DIR, OUT_DIR re-exported)

MODEL_DIR = os.path.join(MODELS_DIR, "embeddinggemma-biomed")
EMB_DIM = 768
MRL_DIMS = (768, 512, 256)  # dims that were in the Matryoshka training loss
IMAGE_PLACEHOLDER = "<|image|>"
# Default prompt for class-label texts in image zero-shot (see zero_shot_scores).
ZERO_SHOT_PROMPT_NAME = "SearchQuery"

# Never reach out to the Hub: weights are local and there is no token.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


# --------------------------------------------------------------------------- model
def load_model(dtype="bfloat16", device: str | None = None, model_dir: str = MODEL_DIR):
    """Load the text+vision model with sentence-transformers.

    dtype  : "bfloat16" | "float32" (or the torch dtypes). float16 raises.
    device : "cuda" | "cpu" | None (None = cuda if available).
    Returns a SentenceTransformer in eval mode. Audio encoder is not loaded.
    """
    from sentence_transformers import SentenceTransformer

    if isinstance(dtype, str):
        if dtype not in ("bfloat16", "float32"):
            raise ValueError(f"dtype must be bfloat16 or float32, got {dtype!r}")
        dtype = getattr(torch, dtype)
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Only bfloat16 or float32 are allowed (float16 gives NaNs).")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        model_dir,
        device=device,
        model_kwargs={"dtype": dtype},
        config_kwargs={"audio_config": None},
        local_files_only=True,
    )
    model.eval()
    return model


def prompt_names(model) -> dict:
    """Prompt names registered in the model config -> literal prefix string."""
    return dict(model.prompts)


def _finish(emb) -> np.ndarray:
    """To float32 numpy, check finite, L2-re-normalise in float32."""
    if isinstance(emb, torch.Tensor):
        emb = emb.detach().to(torch.float32).cpu().numpy()
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb[None]
    if not np.isfinite(emb).all():
        raise FloatingPointError("Non-finite values in embeddings.")
    return emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-12)


def _encode(model, inputs, batch_size, **kw) -> np.ndarray:
    with torch.inference_mode():
        emb = model.encode(
            inputs,
            batch_size=batch_size,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            **kw,
        )
    return _finish(emb)


# ---------------------------------------------------------------------------- text
def embed_texts(model, texts: Sequence[str], prompt_name: str | None = None,
                prompt: str | None = None, batch_size: int = 16) -> np.ndarray:
    """Embed texts. Give EITHER prompt_name (a key of prompt_names(model), e.g.
    "SearchQuery", "Classification", "Document") OR prompt (literal prefix, e.g.
    "task: search result | query: "), or neither (raw text, no prefix; the model
    config has default_prompt_name = null, so nothing is added implicitly).
    Titled documents: format yourself as "title: {title} | text: {content}" and
    pass with no prompt. Returns (n, 768) float32, unit norm.
    """
    if prompt_name is not None and prompt is not None:
        raise ValueError("Give prompt_name or prompt, not both.")
    if prompt_name is not None and prompt_name not in model.prompts:
        raise KeyError(f"Unknown prompt_name {prompt_name!r}; have {sorted(model.prompts)}")
    kw = {}
    if prompt_name is not None:
        kw["prompt_name"] = prompt_name
    if prompt is not None:
        kw["prompt"] = prompt
    return _encode(model, list(texts), batch_size, **kw)


# -------------------------------------------------------------------------- images
def to_pil(img) -> Image.Image:
    """PIL image or uint8 array (H,W) / (H,W,3) -> RGB PIL image.
    Grayscale is replicated to 3 channels (the processor has do_convert_rgb=true
    and would do the same). Non-uint8 arrays are refused: window them explicitly
    with slice_to_image first.
    """
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    a = np.asarray(img)
    if a.dtype != np.uint8:
        raise TypeError(f"Expected uint8 array, got {a.dtype}; use slice_to_image().")
    if a.ndim == 2:
        return Image.fromarray(a, mode="L").convert("RGB")
    if a.ndim == 3 and a.shape[2] == 3:
        return Image.fromarray(a, mode="RGB")
    raise ValueError(f"Unsupported image array shape {a.shape}")


def embed_images(model, images: Iterable, batch_size: int = 16) -> np.ndarray:
    """One embedding per image, no text prefix. images: PIL images or uint8 arrays.
    Returns (n, 768) float32, unit norm."""
    inputs = [{"image": to_pil(im)} for im in images]
    return _encode(model, inputs, batch_size)


def embed_multiview(model, studies: Sequence[Sequence], batch_size: int = 4) -> np.ndarray:
    """One embedding per study; each study is a list of images (views) fused in a
    single input sequence, as in the model card: text = "<|image|>" repeated once
    per view, no per-view labels, views in the order given. The card validated up
    to 4 views; each view costs 280 tokens of the 8192-token context.
    Returns (n_studies, 768) float32, unit norm."""
    inputs = []
    for views in studies:
        views = [to_pil(v) for v in views]
        if len(views) == 0:
            raise ValueError("Empty study.")
        inputs.append({"text": IMAGE_PLACEHOLDER * len(views), "image": views})
    return _encode(model, inputs, batch_size)


# ---------------------------------------------------------------------- truncation
def truncate(emb: np.ndarray, dim: int) -> np.ndarray:
    """Matryoshka truncation: keep the first `dim` components and L2-re-normalise
    in float32. Trained dims: 768, 512, 256 (128 works but was not trained)."""
    emb = np.asarray(emb, dtype=np.float32)
    if not 1 <= dim <= emb.shape[-1]:
        raise ValueError(f"dim {dim} out of range for {emb.shape}")
    s = emb[..., :dim]
    return s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------- MRI -> image
def load_ras_volume(path: str) -> np.ndarray:
    """Load a NIfTI as float32 in closest-canonical RAS+ voxel order
    (axis 0 = left->right, 1 = posterior->anterior, 2 = inferior->superior)."""
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(path))
    return np.asarray(img.dataobj, dtype=np.float32)


def extract_slice(vol_ras: np.ndarray, plane: str, index: int | None = None) -> np.ndarray:
    """Raw 2D slice from an RAS+ volume, NOT yet display-oriented.
    plane "sagittal": vol[i,:,:] (axes A,S); "coronal": vol[:,j,:] (axes R,S);
    "axial": vol[:,:,k] (axes R,A). index None = middle voxel index (shape//2)."""
    ax = {"sagittal": 0, "coronal": 1, "axial": 2}[plane]
    if index is None:
        index = vol_ras.shape[ax] // 2
    return np.take(vol_ras, index, axis=ax)


def slice_to_image(volume_slice: np.ndarray, lo: float = 0.5, hi: float = 99.5,
                   plane: str | None = None, rgb: bool = True) -> Image.Image:
    """2D float MRI slice -> 8-bit PIL image, in one fixed way:

    1. Intensity: a = lo-th and b = hi-th percentile of ALL finite pixels of this
       slice (background included; default 0.5 and 99.5). out = clip((x-a)/(b-a),
       0, 1) * 255, rounded to nearest, uint8. If b <= a (constant slice) the
       output is all zeros. Non-finite pixels are set to a (-> 0).
    2. Orientation: if `plane` is None the array is used as is (row 0 = top).
       If plane is "sagittal" | "coronal" | "axial", the input must be the raw
       slice from extract_slice() of an RAS+ volume, and it is displayed as
       slice.T[::-1, ::-1], which gives:
         axial    : anterior up,  patient RIGHT on image LEFT (radiological)
         coronal  : superior up,  patient RIGHT on image LEFT (radiological)
         sagittal : superior up,  anterior on image LEFT
    3. No resizing, cropping or padding here (pixel grid kept; the model's
       processor resizes with aspect ratio kept). Anisotropic voxels are NOT
       corrected; resample to isotropic before calling if needed.
    4. rgb=True: the grey channel is replicated to 3 channels (mode "RGB").
    """
    x = np.asarray(volume_slice, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D slice, got shape {x.shape}")
    finite = np.isfinite(x)
    if not finite.any():
        out = np.zeros(x.shape, np.uint8)
    else:
        a, b = np.percentile(x[finite], [lo, hi])
        x = np.where(finite, x, a)
        if b <= a:
            out = np.zeros(x.shape, np.uint8)
        else:
            out = np.rint(np.clip((x - a) / (b - a), 0.0, 1.0) * 255.0).astype(np.uint8)
    if plane is not None:
        if plane not in ("sagittal", "coronal", "axial"):
            raise ValueError(f"Unknown plane {plane!r}")
        out = np.ascontiguousarray(out.T[::-1, ::-1])
    im = Image.fromarray(out, mode="L")
    return im.convert("RGB") if rgb else im


# ----------------------------------------------------------------------- zero-shot
def zero_shot_scores(model, image_emb: np.ndarray, label_texts: Sequence[str],
                     prompt_name: str | None = ZERO_SHOT_PROMPT_NAME,
                     prompt: str | None = None, dim: int | None = None,
                     return_text_emb: bool = False):
    """Image zero-shot classification as cross-modal retrieval.

    The model card gives no dedicated zero-shot recipe or template; its prefix
    table lists image<->text matching under prompt name "SearchQuery"
    ("task: search result | query: {finding description}", image passed raw),
    and its Quick Start scores an image against a text encoded with
    prompt_name="SearchQuery" by cosine similarity. That is what is done here:
    each label text is embedded with the SearchQuery prefix (override with
    prompt_name / prompt; pass prompt_name=None and prompt=None for raw text),
    and the score is the cosine similarity with the image embedding.
    ("Classification" in the config is the symmetric prefix for classifying
    TEXT; it can be passed here as an alternative but is not the documented
    image-text route.) The model has no learned temperature/logit scale, so
    scores are raw cosines: use argmax or rank-based metrics (AUROC), not
    calibrated probabilities.

    image_emb : (n, 768) from embed_images / embed_multiview.
    dim       : if given (512/256), both sides are truncated and re-normalised.
    Returns (n, n_labels) float32 cosine matrix (and the text embeddings if asked).
    """
    if prompt is not None:
        prompt_name = None
    t = embed_texts(model, list(label_texts), prompt_name=prompt_name, prompt=prompt)
    v = np.asarray(image_emb, dtype=np.float32)
    if v.ndim == 1:
        v = v[None]
    if dim is not None:
        v, tt = truncate(v, dim), truncate(t, dim)
    else:
        tt = t
    scores = v @ tt.T
    return (scores, t) if return_text_emb else scores


# ================================================================ comparison models
# All under MODELS_DIR (paths.py). Same return convention as above:
# float32 numpy, L2-re-normalised in float32.
MODELS_ROOT = MODELS_DIR
EG2_DIR = f"{MODELS_ROOT}/embeddinggemma-2"            # general-domain parent of the biomed model
MEDSIGLIP_DIR = f"{MODELS_ROOT}/medsiglip-448"         # SigLIP dual encoder, 448x448, 1152-d
SIGLIP2_DIR = f"{MODELS_ROOT}/siglip2-so400m-patch14-384"  # SigLIP 2 dual encoder, 384x384, 1152-d


def load_embeddinggemma2(dtype="bfloat16", device: str | None = None):
    """EmbeddingGemma 2 (general domain; same architecture, processor and prompt
    names as the biomed model). Use with the SAME functions: embed_texts,
    embed_images, embed_multiview, truncate, zero_shot_scores."""
    return load_model(dtype=dtype, device=device, model_dir=EG2_DIR)


class SiglipEmbedder:
    """Dual-encoder SigLIP-family model (MedSigLIP-448, SigLIP2 so400m/14-384)
    loaded with transformers AutoModel + AutoProcessor from a local folder.

    Documented usage followed here:
    * images: processor(images=...) -> model.get_image_features; the processor
      resizes to a fixed SQUARE (448 or 384; aspect ratio is NOT kept, no padding),
      rescales by 1/255 and normalises with mean 0.5 / std 0.5 (range -1..1).
      MedSigLIP's card says its own evals resized with tf.image.resize (bilinear,
      no antialias); we use the processor's built-in PIL resize, which the card
      allows but which is not identical to the published evaluation pipeline.
    * texts: processor(text=..., padding="max_length", max_length=64,
      truncation=True) -> model.get_text_features. padding="max_length" is in the
      MedSigLIP card's example and is how SigLIP was trained (64 tokens). Texts
      are lower-cased by the tokenizer. No task prefix; the card examples use
      plain captions such as "a photo of ...".
    * float32 by default (checkpoint dtype); bfloat16 allowed, float16 refused.
    * zero-shot: cosine of normalised image and text embeddings; the model also
      has a learned logit_scale and logit_bias (sigmoid(scale*cos+bias) gives the
      card's per-pair probabilities) - see zero_shot_scores(..., logits=True).
    """

    def __init__(self, model_dir: str, dtype="float32", device: str | None = None):
        from transformers import AutoModel, AutoProcessor

        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Only bfloat16 or float32.")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.model_dir = model_dir
        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, dtype=dtype, local_files_only=True)
        self.model.to(self.device).eval()
        self.max_text_len = 64

    @staticmethod
    def _feat(out):
        # transformers 5 may return a ModelOutput instead of a tensor
        return out if isinstance(out, torch.Tensor) else out.pooler_output

    def embed_images(self, images: Iterable, batch_size: int = 16) -> np.ndarray:
        """(n, 1152) float32, unit norm. images: PIL or uint8 arrays."""
        images = [to_pil(im) for im in images]
        outs = []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                inp = self.processor(images=images[i:i + batch_size], return_tensors="pt")
                px = inp["pixel_values"].to(self.device, self.dtype)
                outs.append(self._feat(self.model.get_image_features(pixel_values=px)).float().cpu())
        return _finish(torch.cat(outs))

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """(n, 1152) float32, unit norm. Texts over 64 tokens are truncated."""
        texts = list(texts)
        outs = []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                inp = self.processor(text=texts[i:i + batch_size], padding="max_length",
                                     max_length=self.max_text_len, truncation=True,
                                     return_tensors="pt")
                ids = inp["input_ids"].to(self.device)
                outs.append(self._feat(self.model.get_text_features(input_ids=ids)).float().cpu())
        return _finish(torch.cat(outs))

    def zero_shot_scores(self, image_emb: np.ndarray, label_texts: Sequence[str],
                         logits: bool = False) -> np.ndarray:
        """(n, n_labels) cosine matrix; logits=True returns
        cos * exp(logit_scale) + logit_bias (apply sigmoid for SigLIP probabilities)."""
        t = self.embed_texts(label_texts)
        v = np.asarray(image_emb, dtype=np.float32)
        s = (v[None] if v.ndim == 1 else v) @ t.T
        if logits:
            s = s * float(self.model.logit_scale.exp()) + float(self.model.logit_bias)
        return s


def load_medsiglip(dtype="float32", device: str | None = None) -> SiglipEmbedder:
    """MedSigLIP-448 (medical SigLIP; 448x448 images; 64-token text)."""
    return SiglipEmbedder(MEDSIGLIP_DIR, dtype, device)


def load_siglip2(dtype="float32", device: str | None = None) -> SiglipEmbedder:
    """SigLIP 2 so400m patch14 384 (general domain; 384x384 images; 64-token text)."""
    return SiglipEmbedder(SIGLIP2_DIR, dtype, device)


# ============================================================== untrained control
def load_untrained_control(scope: str = "vision", seed: int = 0, dtype="bfloat16",
                           device: str | None = None, model_dir: str = MODEL_DIR):
    """Same architecture, random weights, fixed seed - a control for "what does
    the architecture + preprocessing alone give".

    An image goes: image processor -> vision_tower (Gemma4VisionModel, 167M) ->
    embed_vision (norm + linear to 512-d, 0.4M) -> language_model (the shared
    24-layer bidirectional encoder + 512->768 projection, 271M incl. token
    embeddings) -> mean pooling -> L2 norm. So there are two meaningful controls:

    scope="vision": vision_tower and embed_vision are re-initialised; the shared
        encoder (language_model) keeps its TRAINED weights. Text embeddings are
        unchanged, image embeddings are not aligned with text any more.
    scope="all":    every weight (vision_tower, embed_vision, language_model) is
        re-initialised. Fully untrained image path; text side is random too.

    How: torch.manual_seed(seed); a fresh model of the same class is built on CPU
    from the checkpoint's config (audio removed) with transformers' own default
    initialisation (_init_weights, as used for training from scratch); the chosen
    sub-modules' state dicts are copied into the normally loaded model. Same seed
    -> identical weights (checked in smoke_test.py). Returns a SentenceTransformer
    usable with embed_images / embed_multiview / embed_texts as usual.
    """
    if scope not in ("vision", "all"):
        raise ValueError("scope must be 'vision' or 'all'")
    model = load_model(dtype=dtype, device=device, model_dir=model_dir)
    am = model[0].auto_model if hasattr(model[0], "auto_model") else model[0].model
    torch.manual_seed(seed)
    fresh = type(am)(am.config)  # random init on CPU, float32
    parts = ["vision_tower", "embed_vision"] + (["language_model"] if scope == "all" else [])
    for name in parts:
        dst, src = getattr(am, name), getattr(fresh, name)
        missing, unexpected = dst.load_state_dict(src.state_dict(), strict=True)
        assert not missing and not unexpected
    del fresh
    model.eval()
    return model
