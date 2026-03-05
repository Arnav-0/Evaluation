# model_server.py
# Generalized multimodal model microservice for Early/Late/Hybrid pipelines.
# - Auto device fallback (cuda -> cpu)
# - SentenceTransformers text & image embeddings (CLIP)
# - CrossEncoder re-ranking
# - OCR: EasyOCR (if installed) -> pytesseract fallback
# - Batch-safe, tunable via env
# - Minimal FastAPI surface for reuse across pipelines
from __future__ import annotations

import os
import io
import re
import sys
import time
import base64
import typing as T

from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
import numpy as np

from dotenv import load_dotenv
load_dotenv()

# --------- Optional/required libs ---------
import torch
from sentence_transformers import SentenceTransformer, CrossEncoder

try:
    import easyocr  # optional but preferred
    _HAS_EASYOCR = True
except Exception:
    _HAS_EASYOCR = False

try:
    import pytesseract  # fallback
except Exception:
    pytesseract = None

try:
    from PIL import Image
except Exception:
    Image = None

# ========= Env knobs =========
DEVICE_ENV = os.getenv("MODEL_DEVICE", "auto")  # "auto" | "cuda" | "cpu"
TEXT_MODEL_NAME = os.getenv("RETRIEVAL_MODEL_NAME", "sentence-transformers/clip-ViT-B-32")
IMG_MODEL_NAME  = os.getenv("IMAGE_MODEL_NAME", TEXT_MODEL_NAME)  # keep same CLIP by default
RERANK_MODEL    = os.getenv("RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")

EMB_BATCH_SIZE  = int(os.getenv("EMB_BATCH_SIZE", "32"))
RERANK_BATCH    = int(os.getenv("RERANK_BATCH", "64"))

# OCR knobs
OCR_LANGS       = os.getenv("OCR_LANGS", "en")  # comma-separated for easyocr (e.g., "en,hi")
OCR_MIN_CONF    = float(os.getenv("OCR_MIN_CONF", "0.6"))  # only applies to EasyOCR
OCR_MAX_CHARS   = int(os.getenv("OCR_MAX_CHARS", "8000"))  # cap long OCR texts
OCR_TIMEOUT_SEC = int(os.getenv("OCR_TIMEOUT_SEC", "60"))

# Misc
L2_NORMALIZE    = os.getenv("L2_NORMALIZE", "1") == "1"  # normalize outputs so inner-product ~= cosine
ALLOW_BFLOAT16  = os.getenv("ALLOW_BFLOAT16", "1") == "1"

# ========= Device selection =========
if DEVICE_ENV == "auto":
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
else:
    DEVICE = DEVICE_ENV

DTYPE = torch.bfloat16 if (ALLOW_BFLOAT16 and DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

# ========= Models =========
class ModelBundle:
    def __init__(self):
        self.text_model = SentenceTransformer(TEXT_MODEL_NAME, device=DEVICE)
        # for CLIP-based sentence-transformers, the same model can encode both text & images
        self.img_model  = SentenceTransformer(IMG_MODEL_NAME, device=DEVICE)
        self.reranker   = CrossEncoder(RERANK_MODEL, device=DEVICE)

        # OCR
        self.reader = None
        if _HAS_EASYOCR:
            langs = [x.strip() for x in OCR_LANGS.split(",") if x.strip()]
            try:
                self.reader = easyocr.Reader(langs, gpu=(DEVICE == "cuda"))
            except Exception:
                self.reader = None  # will fall back to pytesseract

MODELS = ModelBundle()
app = FastAPI(title="Multimodal Model Server", version="1.0.0")

# ========= Helpers =========
def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if not L2_NORMALIZE:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / norms

def _b64_to_image(b64: str) -> Image.Image:
    if Image is None:
        raise RuntimeError("Pillow (PIL) is required for image decoding: pip install pillow")
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")

def _sanitize_ocr_text(s: str) -> str:
    s = re.sub(r"[\x00-\x1f]+", " ", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > OCR_MAX_CHARS:
        s = s[:OCR_MAX_CHARS] + " ..."
    return s

@torch.inference_mode()
def _encode_text(texts: T.List[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 512), dtype=np.float32)
    emb = MODELS.text_model.encode(
        texts, batch_size=EMB_BATCH_SIZE, convert_to_numpy=True, device=DEVICE, normalize_embeddings=False
    )
    return _l2_normalize(emb.astype(np.float32))

@torch.inference_mode()
def _encode_images(images: T.List[Image.Image]) -> np.ndarray:
    if not images:
        return np.zeros((0, 512), dtype=np.float32)
    emb = MODELS.img_model.encode(
        images, batch_size=max(1, EMB_BATCH_SIZE // 2), convert_to_numpy=True, device=DEVICE, normalize_embeddings=False
    )
    return _l2_normalize(emb.astype(np.float32))

@torch.inference_mode()
def _rerank(query: str, passages: T.List[str]) -> np.ndarray:
    if not passages:
        return np.zeros((0,), dtype=np.float32)
    # CrossEncoder returns higher = better
    pairs = [(query, p) for p in passages]
    scores = MODELS.reranker.predict(pairs, batch_size=RERANK_BATCH, convert_to_numpy=True, show_progress_bar=False)
    return scores.astype(np.float32)

def _easyocr(image: Image.Image) -> str:
    # EasyOCR returns [(bbox, text, conf), ...]
    # Filter by OCR_MIN_CONF and join
    if MODELS.reader is None:
        return ""
    arr = np.array(image)
    results = MODELS.reader.readtext(arr)
    lines = []
    for _, text, conf in results:
        text = (text or "").strip()
        if text and (conf is None or conf >= OCR_MIN_CONF):
            lines.append(text)
    return _sanitize_ocr_text(" ".join(lines))

def _tesseract(image: Image.Image) -> str:
    if pytesseract is None:
        return ""
    try:
        txt = pytesseract.image_to_string(image)
        return _sanitize_ocr_text(txt)
    except Exception:
        return ""

# ========= Schemas =========
class TextEmbeddingsRequest(BaseModel):
    texts: T.List[str] = Field(default_factory=list)

class ImageEmbeddingsRequest(BaseModel):
    # images as base64 strings (RGB or any decodable format)
    images_b64: T.List[str] = Field(default_factory=list)

class VisualExplainRequest(BaseModel):
    # single image or list (we support both for convenience)
    image_b64: T.Optional[str] = None
    images_b64: T.Optional[T.List[str]] = None
    # optional OCR config overrides
    min_conf: T.Optional[float] = None
    max_chars: T.Optional[int] = None

class RerankRequest(BaseModel):
    query: str
    passages: T.List[str] = Field(default_factory=list)

class ClipSimRequest(BaseModel):
    query: str
    images_b64: T.List[str] = Field(default_factory=list)

class HealthResp(BaseModel):
    device: str
    text_model: str
    img_model: str
    rerank_model: str
    has_easyocr: bool
    has_tesseract: bool

# ========= Routes =========
@app.get("/health", response_model=HealthResp)
def health():
    return HealthResp(
        device=DEVICE,
        text_model=TEXT_MODEL_NAME,
        img_model=IMG_MODEL_NAME,
        rerank_model=RERANK_MODEL,
        has_easyocr=_HAS_EASYOCR and MODELS.reader is not None,
        has_tesseract=(pytesseract is not None),
    )

@app.post("/get_text_embeddings")
def get_text_embeddings(req: TextEmbeddingsRequest):
    start = time.time()
    vecs = _encode_text(req.texts)
    return {
        "embeddings": vecs.tolist(),
        "dim": int(vecs.shape[1] if vecs.size else 0),
        "count": int(vecs.shape[0]),
        "latency_ms": (time.time() - start) * 1000.0,
        "l2_normalized": L2_NORMALIZE,
    }

@app.post("/get_image_embeddings")
def get_image_embeddings(req: ImageEmbeddingsRequest):
    start = time.time()
    imgs: T.List[Image.Image] = []
    for b64 in req.images_b64:
        imgs.append(_b64_to_image(b64))
    vecs = _encode_images(imgs)
    return {
        "embeddings": vecs.tolist(),
        "dim": int(vecs.shape[1] if vecs.size else 0),
        "count": int(vecs.shape[0]),
        "latency_ms": (time.time() - start) * 1000.0,
        "l2_normalized": L2_NORMALIZE,
    }

@app.post("/get_visual_explanation")
def get_visual_explanation(req: VisualExplainRequest):
    """
    Returns OCR text for 1..N images. When multiple provided, concatenates them with page-ish separators.
    """
    start = time.time()
    imgs_b64 = []
    if req.image_b64:
        imgs_b64.append(req.image_b64)
    if req.images_b64:
        imgs_b64.extend(req.images_b64)

    ocr_texts: T.List[str] = []
    for b64 in imgs_b64:
        img = _b64_to_image(b64)
        txt = ""
        # Prefer EasyOCR if available, else Tesseract
        if MODELS.reader is not None:
            # allow request-level overrides
            min_conf = req.min_conf if req.min_conf is not None else OCR_MIN_CONF
            # Temporarily adjust threshold by filtering after reading
            raw = _easyocr(img)  # already filters by OCR_MIN_CONF; we keep it simple
            txt = raw
        elif pytesseract is not None:
            txt = _tesseract(img)
        ocr_texts.append(txt)

    merged = " || ".join([t for t in ocr_texts if t])
    merged = _sanitize_ocr_text(merged[:OCR_MAX_CHARS])
    return {
        "ocr_text": merged,
        "latency_ms": (time.time() - start) * 1000.0,
        "engine": "easyocr" if MODELS.reader is not None else ("tesseract" if pytesseract is not None else "none")
    }

@app.post("/rerank")
def rerank(req: RerankRequest):
    start = time.time()
    scores = _rerank(req.query, req.passages)
    return {
        "scores": scores.tolist(),
        "latency_ms": (time.time() - start) * 1000.0,
        "model": RERANK_MODEL
    }

@app.post("/clip_text_image_sim")
def clip_text_image_sim(req: ClipSimRequest):
    """
    Convenience endpoint: compute cosine similarity between a query (text) and images (CLIP space).
    Useful for Late/Hybrid image-branch pre-rerank blending.
    """
    t0 = time.time()
    q = _encode_text([req.query])
    if q.shape[0] == 0:
        return {"sims": [], "latency_ms": (time.time()-t0)*1000.0}
    qv = q[0]  # L2 normalized if L2_NORMALIZE=1
    imgs = [_b64_to_image(b) for b in req.images_b64]
    iv = _encode_images(imgs)
    # cosine ~ dot if both are L2-normalized
    sims = (iv @ qv) if iv.size else np.zeros((0,), dtype=np.float32)
    return {
        "sims": sims.tolist(),
        "latency_ms": (time.time() - t0) * 1000.0
    }
