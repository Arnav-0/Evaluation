# fusion_eval/early/main_earlyfusion.py
# Early Fusion server (generalized, multi-document)
# - Loads 1..N docs (URL or path)
# - Optional OCR enrichment per page (append OCR_TEXT)
# - Embeddings: text chunks + page image vectors
# - Early fusion: [α·text || β·image], cosine via L2-normalized IP (FAISS)
# - Query concat fix: [q || β_q·q] (non-zero image half)
# - Cross-encoder rerank via common model_server
# - Confidence blending (FAISS + rerank), evidence & candidates with doc/page
# - Generation: Cohere (if COHERE_API_KEY set) else robust extractive fallback

from dotenv import load_dotenv
load_dotenv()

import os, sys, re, json, time, base64, typing as T
from dataclasses import dataclass

import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel

# ---- import shared utils ----
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import (
    load_document, sanitize_text, sanitize_ocr, promote_tabley_lines,
    detect_numeric_question, chunk_text_by_page_texts, extract_numeric_from_context
)

# ------------------ Config (env knobs) ------------------
MODEL_SERVER = os.getenv("MODEL_SERVER_URL", "http://localhost:9000")
# fusion weights
ALPHA_TXT  = float(os.getenv("EFUSION_ALPHA_TXT", "1.0"))
BETA_IMG   = float(os.getenv("EFUSION_BETA_IMG",  "0.7"))
BETA_Q     = float(os.getenv("EFUSION_BETA_Q",    "0.5"))  # query image-half weight
# retrieval sizes
K_FAISS    = int(os.getenv("EFUSION_K_FAISS", "48"))       # candidates from FAISS
TOP_CTX    = int(os.getenv("EFUSION_TOP_CTX", "5"))        # contexts to keep for gen
# OCR enrichment (default OFF to avoid noise on text PDFs; set to "1" to enable)
ENRICH_WITH_OCR = os.getenv("EFUSION_ENRICH_OCR", "0") == "1"
# chunking
CHUNK_WORDS   = int(os.getenv("CHUNK_WORDS", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))
# generation
COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_MODEL   = os.getenv("COHERE_MODEL", "command-r-plus")
COHERE_URL     = os.getenv("COHERE_URL", "https://api.cohere.ai/v1/generate")
MAX_ANSWER_TOK = int(os.getenv("MAX_ANSWER_TOK", "256"))

# ------------------ HTTP helpers ------------------
import urllib.request, urllib.error

def http_post_json(url: str, body: dict, timeout: float = 120.0, headers: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8")
    hdrs = {"Content-Type": "application/json"}
    if headers: hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def b64_of_bytes(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")

def l2_normalize(mat: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / n

def minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = np.min(x), np.max(x)
    return (x - lo) / (hi - lo + 1e-9)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

# ------------------ Models: client calls to common model_server ------------------
def embed_text(texts: list[str]) -> np.ndarray:
    if not texts: return np.zeros((0, 512), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/get_text_embeddings", {"texts": texts})
    return np.asarray(resp["embeddings"], dtype=np.float32)

def embed_images_b64(images_b64: list[str]) -> np.ndarray:
    if not images_b64: return np.zeros((0, 512), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/get_image_embeddings", {"images_b64": images_b64})
    return np.asarray(resp["embeddings"], dtype=np.float32)

def ocr_images_b64(images_b64: list[str]) -> str:
    if not images_b64: return ""
    # Accept list via images_b64; server will concatenate and return sanitized OCR
    resp = http_post_json(f"{MODEL_SERVER}/get_visual_explanation", {"images_b64": images_b64})
    return resp.get("ocr_text", "") or ""

def rerank_crossencoder(query: str, passages: list[str]) -> np.ndarray:
    if not passages: return np.zeros((0,), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/rerank", {"query": query, "passages": passages})
    return np.asarray(resp["scores"], dtype=np.float32)

# ------------------ Early Fusion Core ------------------
@dataclass
class CorpusEntry:
    doc_idx: int
    doc_name: str
    page: int
    chunk_text: str

class EarlyFusionIndex:
    def __init__(self):
        self.index = None  # FAISS index
        self.dim = 0
        self.doc_names: list[str] = []
        self.entries: list[CorpusEntry] = []
        self.faiss_vecs: np.ndarray | None = None
        self.faiss_scores_last: np.ndarray | None = None  # store last faiss scores for confidence calc

    def build(self, documents: list[str]) -> None:
        """
        Load docs, optionally enrich with OCR_TEXT per page, chunk, embed, fuse, and build FAISS.
        """
        # 1) load documents
        loaded_docs = [load_document(d) for d in documents]
        self.doc_names = []
        for i, ld in enumerate(loaded_docs):
            src = ld.meta.get("source", ld.path)
            name = os.path.basename(src) if src else os.path.basename(ld.path)
            self.doc_names.append(name or f"doc_{i}")

        # 2) optional OCR enrichment per page
        for di, ld in enumerate(loaded_docs):
            if ENRICH_WITH_OCR and ld.images:
                # group images by page
                page_to_imgs: dict[int, list[str]] = {}
                for img in ld.images:
                    page_to_imgs.setdefault(img.page_number, []).append(b64_of_bytes(img.bytes))
                # run OCR per page and append to page_texts
                for p, imgs_b64 in page_to_imgs.items():
                    ocr_text = sanitize_ocr(ocr_images_b64(imgs_b64))
                    if ocr_text:
                        old = ld.page_texts[p-1] if 0 <= p-1 < len(ld.page_texts) else ""
                        ld.page_texts[p-1] = (old or "") + f"\nOCR_TEXT: {ocr_text}"

        # 3) chunk page texts (keep page mapping)
        chunks: list[str] = []
        chunk_pages: list[int] = []
        chunk_docids: list[int] = []
        for di, ld in enumerate(loaded_docs):
            c, p = chunk_text_by_page_texts(ld.page_texts, CHUNK_WORDS, CHUNK_OVERLAP)
            chunks.extend(c)
            chunk_pages.extend(p)
            chunk_docids.extend([di] * len(c))

        # 4) text embeddings for chunks
        txt_mat = embed_text(chunks)  # (N_chunks, d)
        # guard
        if txt_mat.size == 0:
            self.dim = 0
            self.index = None
            self.entries = []
            self.faiss_vecs = None
            return

        # 5) page-level image embeddings (mean pool per page)
        # Build a dict (doc_idx, page) -> image vector (pooled) or zeros if none
        img_dim = txt_mat.shape[1]  # same CLIP space
        page_img_vec: dict[tuple[int,int], np.ndarray] = {}
        for di, ld in enumerate(loaded_docs):
            # collect per-page base64s
            pages = set(range(1, len(ld.page_texts)+1))
            # First gather actual images we have
            p_to_b64: dict[int, list[str]] = {p: [] for p in pages}
            for im in (ld.images or []):
                p_to_b64.setdefault(im.page_number, []).append(b64_of_bytes(im.bytes))
            for p in pages:
                b64s = p_to_b64.get(p, [])
                if b64s:
                    embs = embed_images_b64(b64s)  # (k, d)
                    vec = embs.mean(axis=0) if embs.size else np.zeros((img_dim,), dtype=np.float32)
                else:
                    vec = np.zeros((img_dim,), dtype=np.float32)
                page_img_vec[(di, p)] = vec.astype(np.float32)

        # 6) early fusion: [α·text || β·image], then L2-normalize
        fused_dim = txt_mat.shape[1] * 2
        fused = np.zeros((txt_mat.shape[0], fused_dim), dtype=np.float32)
        for i in range(txt_mat.shape[0]):
            di = chunk_docids[i]
            pg = chunk_pages[i]
            tvec = txt_mat[i]
            ivec = page_img_vec.get((di, pg), np.zeros((img_dim,), dtype=np.float32))
            fused[i] = np.concatenate([ALPHA_TXT * tvec, BETA_IMG * ivec], axis=0)
        fused = l2_normalize(fused)

        # 7) build FAISS cosine index (IP on normalized vectors)
        self.index = faiss.IndexFlatIP(fused_dim)
        self.index.add(fused)
        self.dim = fused_dim
        self.faiss_vecs = fused

        # 8) entries metadata
        self.entries = [
            CorpusEntry(doc_idx=chunk_docids[i], doc_name=self.doc_names[chunk_docids[i]],
                        page=chunk_pages[i], chunk_text=chunks[i])
            for i in range(len(chunks))
        ]

    def search(self, question: str, k: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Encode question, build fused query [q || β_q·q], normalize, faiss search.
        Returns scores (ip/cosine) and indices.
        """
        if self.index is None or self.faiss_vecs is None:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int64)
        q_vec = embed_text([question])[0]  # (d,)
        q_concat = np.concatenate([q_vec, BETA_Q * q_vec], axis=0).astype(np.float32)
        q_concat = q_concat / (np.linalg.norm(q_concat) + 1e-9)
        scores, idxs = self.index.search(q_concat[None, :], k)
        self.faiss_scores_last = scores[0]
        return scores[0], idxs[0]

# ------------------ Confidence ------------------
def confidence_from(faiss_scores: np.ndarray, rerank_scores: np.ndarray, top: int = 5) -> float:
    if faiss_scores.size == 0:
        return 0.0
    order = np.argsort(-faiss_scores)
    top = min(top, len(order))
    rr = float(np.mean(sigmoid(rerank_scores[:top]))) if rerank_scores.size else 0.0
    fs = float(np.mean(minmax(faiss_scores[order[:top]])))
    return 0.5 * rr + 0.5 * fs

# ------------------ Answering ------------------
def build_context(entries: list[CorpusEntry], top_ctx: int) -> tuple[str, list[dict]]:
    snippets = []
    evidence = []
    for e in entries[:top_ctx]:
        # promote numbery lines to top for numeric questions
        txt = promote_tabley_lines(e.chunk_text)
        snippets.append(txt)
        evidence.append({
            "doc": e.doc_name,
            "page": int(e.page),
            "text": sanitize_text(txt)[:280],
            "score": None
        })
    context = "\n\n---\n\n".join(snippets)
    return context, evidence

def generate_answer(question: str, context: str) -> str:
    # Cohere path
    if COHERE_API_KEY:
        try:
            prompt = (
                "Answer the user's question using only the evidence below. "
                "If unsure, say you cannot find it. Cite doc name and page when relevant.\n\n"
                f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:"
            )
            body = {
                "model": COHERE_MODEL,
                "prompt": prompt,
                "max_tokens": MAX_ANSWER_TOK,
                "temperature": 0.2,
                "k": 0,
                "stop_sequences": ["\n\n"],
                "return_likelihoods": "NONE"
            }
            resp = http_post_json(COHERE_URL, body, headers={"Authorization": f"Bearer {COHERE_API_KEY}"})
            if "generations" in resp and resp["generations"]:
                txt = resp["generations"][0].get("text", "")
                if txt:
                    return txt.strip()
        except Exception:
            pass

    # Robust extractive fallback (numeric & percent aware)
    q_lc = question.lower()
    wants_numeric = any(k in q_lc for k in ["revenue","orders","aov","amount","percent","%","rate","turnover","sales","delivered","cancel"])
    if wants_numeric or detect_numeric_question(question):
        val = extract_numeric_from_context(question, context)
        if val:
            return val
        return "I couldn’t find a reliable numeric value for this in the provided document."

    # Text fallback: first decent sentence
    parts = re.split(r"(?<=[\.\!\?])\s+", context.strip())
    return parts[0][:300] if parts and parts[0] else ""

# ------------------ FastAPI ------------------
app = FastAPI(title="Early Fusion Server", version="1.0.2")

class AskRequest(BaseModel):
    question: str
    documents: list[str] | None = None  # preferred
    doc_path: str | None = None         # backward-compat
    return_candidates: bool = True

@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.time()
    # normalize inputs
    docs = req.documents or ([req.doc_path] if req.doc_path else [])
    if not docs:
        return {"error": "No documents provided."}

    # Fix document paths - convert relative paths to absolute
    resolved_docs = []
    for doc in docs:
        if os.path.isabs(doc):
            resolved_docs.append(doc)
        else:
            # Try relative to current directory
            abs_path = os.path.abspath(doc)
            if os.path.exists(abs_path):
                resolved_docs.append(abs_path)
            else:
                # Try relative to project root
                project_root = os.path.dirname(os.path.dirname(__file__))
                alt_path = os.path.join(project_root, doc.lstrip('./'))
                if os.path.exists(alt_path):
                    resolved_docs.append(alt_path)
                else:
                    return {"error": f"Document not found: {doc}"}

    # build (or rebuild) the index per request (you can cache by corpus signature if desired)
    try:
        idx = EarlyFusionIndex()
        idx.build(resolved_docs)
    except Exception as e:
        return {"error": f"Failed to load documents: {str(e)}"}

    # retrieve
    faiss_scores, faiss_idxs = idx.search(req.question, K_FAISS)
    if faiss_idxs.size == 0:
        latency = (time.time() - t0) * 1000.0
        return {
            "answer": "I couldn't find a reliable answer in the provided documents.",
            "confidence": 0.0,
            "evidence": [],
            "candidates": [],
            "latency_ms": latency
        }

    # collect top passages for rerank
    top_entries = [idx.entries[i] for i in faiss_idxs]
    passages = [e.chunk_text for e in top_entries]
    rr_scores = rerank_crossencoder(req.question, passages)

    # order by rerank
    order = np.argsort(-rr_scores) if rr_scores.size else np.arange(len(top_entries))
    ranked_entries = [top_entries[i] for i in order]
    ranked_rr = rr_scores[order] if rr_scores.size else np.zeros((len(order),), dtype=np.float32)
    ranked_faiss = faiss_scores[order] if faiss_scores.size else np.zeros((len(order),), dtype=np.float32)

    # (optional) light keyword boost to favor relevant chunks
    kw = [
        "revenue","total revenue","turnover","sales","orders","delivered","aov",
        "percentage","percent","cancellation","cancelled","rate"
    ]
    boost = []
    for e in ranked_entries:
        txt = e.chunk_text.lower()
        boost.append(1.0 + 0.15 * sum(1 for k in kw if k in txt))
    boost = np.array(boost, dtype=np.float32)
    base_score = (sigmoid(ranked_rr) if ranked_rr.size else minmax(ranked_faiss))
    reranked_order = np.argsort(-(base_score * boost))
    ranked_entries = [ranked_entries[i] for i in reranked_order]
    ranked_rr      = ranked_rr[reranked_order] if ranked_rr.size else ranked_rr
    ranked_faiss   = ranked_faiss[reranked_order]

    # build context & evidence
    context, evidence = build_context(ranked_entries, TOP_CTX)
    # set evidence scores (use rerank where available)
    for i, ev in enumerate(evidence):
        ev["score"] = float(ranked_rr[i]) if i < ranked_rr.size else float(ranked_faiss[i])

    # generate answer
    answer = generate_answer(req.question, context)

    # confidence
    conf = confidence_from(ranked_faiss, ranked_rr, top=min(5, len(ranked_entries)))

    # candidates list (for eval retrieval metrics)
    candidates = []
    if req.return_candidates:
        for i in range(min(len(ranked_entries), 20)):
            e = ranked_entries[i]
            candidates.append({
                "doc": e.doc_name,
                "page": int(e.page),
                "text": sanitize_text(e.chunk_text)[:280],
                "score": float(ranked_rr[i]) if i < ranked_rr.size else float(ranked_faiss[i])
            })

    # Optional safeguard: numeric question but no digits in answer
    if any(k in req.question.lower() for k in ["revenue","orders","aov","percent","cancel","rate","sales"]) and not re.search(r"\d", answer or ""):
        answer = "I couldn’t find a reliable numeric value for this in the provided document."

    latency = (time.time() - t0) * 1000.0
    return {
        "answer": answer,
        "confidence": round(float(conf), 4),
        "evidence": evidence,
        "candidates": candidates,
        "latency_ms": latency
    }

@app.get("/health")
def health():
    try:
        ms = http_post_json(f"{MODEL_SERVER}/health", {})
    except Exception as e:
        ms = {"error": str(e)}
    return {
        "status": "ok",
        "model_server": ms,
        "fusion": {
            "alpha_txt": ALPHA_TXT,
            "beta_img": BETA_IMG,
            "beta_q": BETA_Q,
            "k_faiss": K_FAISS,
            "top_ctx": TOP_CTX,
            "enrich_ocr": ENRICH_WITH_OCR
        }
    }
