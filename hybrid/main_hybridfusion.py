# fusion_eval/hybrid/main_hybridfusion.py
# Hybrid Fusion server (generalized, multi-document)
# - Builds both: Early-style fused matrix and Late-style separate matrices
# - Scores:
#     * Early:  S_e = < [q || β_q·q],  [α·t || β·i] >
#     * Late:   S_l = w_text * <q, t> + w_image * <q, i>
#   Final: S = (1-λ)*S_e + λ*S_l
# - Cross-encoder rerank
# - Confidence blending
# - Evidence & candidates
# - Cohere → numeric → text fallback

from dotenv import load_dotenv
load_dotenv()

import os, sys, re, json, time, base64
from dataclasses import dataclass
import typing as T

import numpy as np
import faiss
from fastapi import FastAPI
from pydantic import BaseModel

# ---- utils ----
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "common"))
from utils import (
    load_document, sanitize_text, promote_tabley_lines,
    detect_numeric_question, chunk_text_by_page_texts, extract_numeric_from_context
)

# ------------------ Config ------------------
MODEL_SERVER = os.getenv("MODEL_SERVER_URL", "http://localhost:9000")

# Early-style weights
ALPHA_TXT  = float(os.getenv("HFUSION_ALPHA_TXT", "1.0"))
BETA_IMG   = float(os.getenv("HFUSION_BETA_IMG",  "0.7"))
BETA_Q     = float(os.getenv("HFUSION_BETA_Q",    "0.5"))

# Late-style weights
W_TEXT  = float(os.getenv("HFUSION_W_TEXT", "0.7"))
W_IMAGE = float(os.getenv("HFUSION_W_IMAGE", "0.3"))

# Hybrid blend
LAMBDA   = float(os.getenv("HFUSION_LAMBDA", "0.5"))  # 0=early only, 1=late only

K_RET   = int(os.getenv("HFUSION_K_RET", "64"))
TOP_CTX = int(os.getenv("HFUSION_TOP_CTX", "5"))

CHUNK_WORDS   = int(os.getenv("CHUNK_WORDS", "300"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_MODEL   = os.getenv("COHERE_MODEL", "command-r-plus")
COHERE_URL     = os.getenv("COHERE_URL", "https://api.cohere.ai/v1/generate")
MAX_ANSWER_TOK = int(os.getenv("MAX_ANSWER_TOK", "256"))

# ------------------ HTTP/model helpers ------------------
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

def embed_text(texts: list[str]) -> np.ndarray:
    if not texts: return np.zeros((0, 512), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/get_text_embeddings", {"texts": texts})
    return np.asarray(resp["embeddings"], dtype=np.float32)

def embed_images_b64(images_b64: list[str]) -> np.ndarray:
    if not images_b64: return np.zeros((0, 512), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/get_image_embeddings", {"images_b64": images_b64})
    return np.asarray(resp["embeddings"], dtype=np.float32)

def rerank_crossencoder(query: str, passages: list[str]) -> np.ndarray:
    if not passages: return np.zeros((0,), dtype=np.float32)
    resp = http_post_json(f"{MODEL_SERVER}/rerank", {"query": query, "passages": passages})
    return np.asarray(resp["scores"], dtype=np.float32)

# ------------------ Data ------------------
@dataclass
class CorpusEntry:
    doc_idx: int
    doc_name: str
    page: int
    chunk_text: str

# ------------------ Hybrid Index ------------------
class HybridIndex:
    def __init__(self):
        self.doc_names: list[str] = []
        self.entries: list[CorpusEntry] = []
        self.txt_norm: np.ndarray | None = None     # (N,d)
        self.img_norm: np.ndarray | None = None     # (N,d)
        self.early_norm: np.ndarray | None = None   # (N,2d)
        self.scores_last: dict[str, np.ndarray] = {}

    def build(self, documents: list[str]) -> None:
        loaded_docs = [load_document(d) for d in documents]
        self.doc_names = []
        for i, ld in enumerate(loaded_docs):
            src = ld.meta.get("source", ld.path)
            name = os.path.basename(src) if src else os.path.basename(ld.path)
            self.doc_names.append(name or f"doc_{i}")

        # chunk texts
        chunks: list[str] = []
        chunk_pages: list[int] = []
        chunk_docids: list[int] = []
        for di, ld in enumerate(loaded_docs):
            c, p = chunk_text_by_page_texts(ld.page_texts, CHUNK_WORDS, CHUNK_OVERLAP)
            chunks.extend(c)
            chunk_pages.extend(p)
            chunk_docids.extend([di] * len(c))

        # text embeddings
        txt = embed_text(chunks)
        if txt.size == 0:
            self.txt_norm = self.img_norm = self.early_norm = None
            self.entries = []
            return

        # per-page image vectors
        img_dim = txt.shape[1]
        page_img_vec: dict[tuple[int,int], np.ndarray] = {}
        for di, ld in enumerate(loaded_docs):
            pages = set(range(1, len(ld.page_texts)+1))
            p_to_b64: dict[int, list[str]] = {p: [] for p in pages}
            for im in (ld.images or []):
                p_to_b64.setdefault(im.page_number, []).append(b64_of_bytes(im.bytes))
            for p in pages:
                b64s = p_to_b64.get(p, [])
                if b64s:
                    embs = embed_images_b64(b64s)
                    vec = embs.mean(axis=0) if embs.size else np.zeros((img_dim,), dtype=np.float32)
                else:
                    vec = np.zeros((img_dim,), dtype=np.float32)
                page_img_vec[(di, p)] = vec.astype(np.float32)

        img = np.zeros_like(txt)
        for i in range(txt.shape[0]):
            di = chunk_docids[i]; pg = chunk_pages[i]
            img[i] = page_img_vec.get((di, pg), np.zeros((img_dim,), dtype=np.float32))

        # normalized mats
        self.txt_norm = l2_normalize(txt)
        self.img_norm = l2_normalize(img)

        # early-style fused matrix
        early = np.zeros((txt.shape[0], txt.shape[1]*2), dtype=np.float32)
        for i in range(txt.shape[0]):
            early[i] = np.concatenate([ALPHA_TXT*txt[i], BETA_IMG*img[i]], axis=0)
        self.early_norm = l2_normalize(early)

        # entries
        self.entries = [
            CorpusEntry(doc_idx=chunk_docids[i], doc_name=self.doc_names[chunk_docids[i]],
                        page=chunk_pages[i], chunk_text=chunks[i])
            for i in range(len(chunks))
        ]

    def search(self, question: str, k: int):
        if self.txt_norm is None or self.img_norm is None or self.early_norm is None:
            return (np.zeros((0,),dtype=np.float32), np.zeros((0,),dtype=np.int64),
                    np.zeros((0,),dtype=np.float32), np.zeros((0,),dtype=np.float32),
                    np.zeros((0,),dtype=np.float32))

        q = embed_text([question])[0].astype(np.float32)
        q = q / (np.linalg.norm(q) + 1e-9)
        q_concat = np.concatenate([q, BETA_Q*q], axis=0).astype(np.float32)
        q_concat = q_concat / (np.linalg.norm(q_concat) + 1e-9)

        s_text  = (self.txt_norm @ q)
        s_image = (self.img_norm @ q)
        s_late  = W_TEXT*s_text + W_IMAGE*s_image
        s_early = (self.early_norm @ q_concat)

        s_final = (1.0 - LAMBDA)*s_early + LAMBDA*s_late
        order   = np.argsort(-s_final)[:k]

        # store
        self.scores_last = {"text": s_text[order], "image": s_image[order],
                            "late": s_late[order], "early": s_early[order], "final": s_final[order]}
        return s_final[order], order, s_text[order], s_image[order], s_early[order]

# ------------------ Confidence ------------------
def confidence_from(text_top, image_top, early_top, rerank_scores, top=5) -> float:
    if text_top.size == 0: return 0.0
    t = min(top, text_top.size)
    comp = 0.33*float(np.mean(minmax(text_top[:t]))) + 0.33*float(np.mean(minmax(image_top[:t]))) + 0.34*float(np.mean(minmax(early_top[:t])))
    rr = float(np.mean(sigmoid(rerank_scores[:t]))) if rerank_scores.size else 0.0
    return 0.5*rr + 0.5*comp

# ------------------ Answering ------------------
def build_context(entries, top_ctx):
    snippets=[]; evidence=[]
    for e in entries[:top_ctx]:
        txt = promote_tabley_lines(e.chunk_text)
        snippets.append(txt)
        evidence.append({"doc": e.doc_name, "page": int(e.page), "text": sanitize_text(txt)[:280], "score": None})
    return "\n\n---\n\n".join(snippets), evidence

def generate_answer(question, context):
    if COHERE_API_KEY:
        try:
            body={"model":COHERE_MODEL,
                  "prompt":f"Answer using only the evidence below. If unsure, say you cannot find it.\nQ: {question}\n\nEvidence:\n{context}\n\nAnswer:",
                  "max_tokens":MAX_ANSWER_TOK,"temperature":0.2,"k":0,"stop_sequences":["\n\n"],"return_likelihoods":"NONE"}
            resp=http_post_json(COHERE_URL, body, headers={"Authorization":f"Bearer {COHERE_API_KEY}"})
            if "generations" in resp and resp["generations"]:
                txt=resp["generations"][0].get("text","")
                if txt: return txt.strip()
        except Exception:
            pass
    if detect_numeric_question(question):
        v=extract_numeric_from_context(question, context)
        if v: return v
        return "I couldn’t find a reliable numeric value for this in the provided document."
    parts=re.split(r"(?<=[\.\!\?])\s+", context.strip())
    return parts[0][:300] if parts and parts[0] else ""

# ------------------ FastAPI ------------------
app = FastAPI(title="Hybrid Fusion Server", version="1.0.0")

class AskRequest(BaseModel):
    question: str
    documents: list[str] | None = None
    doc_path: str | None = None
    return_candidates: bool = True

@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.time()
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

    try:
        idx = HybridIndex()
        idx.build(resolved_docs)
    except Exception as e:
        return {"error": f"Failed to load documents: {str(e)}"}

    final_scores, idxs, s_text, s_image, s_early = idx.search(req.question, K_RET)
    if idxs.size == 0:
        latency = (time.time() - t0) * 1000.0
        return {"answer": "I couldn't find a reliable answer in the provided documents.",
                "confidence": 0.0, "evidence": [], "candidates": [], "latency_ms": latency}

    top_entries = [idx.entries[i] for i in idxs]
    passages = [e.chunk_text for e in top_entries]
    rr_scores = rerank_crossencoder(req.question, passages)

    if rr_scores.size:
        order = np.argsort(-rr_scores)
    else:
        order = np.arange(len(top_entries))
    ranked_entries = [top_entries[i] for i in order]
    ranked_rr = rr_scores[order] if rr_scores.size else np.zeros((len(order),), dtype=np.float32)
    ranked_final = final_scores[order]
    ranked_text  = s_text[order]
    ranked_image = s_image[order]
    ranked_early = s_early[order]

    # keyword boost
    kw = ["revenue","total revenue","turnover","sales","orders","delivered","aov","percentage","percent","cancellation","cancelled","rate"]
    boost = np.array([1.0 + 0.15 * sum(1 for k in kw if k in e.chunk_text.lower()) for e in ranked_entries], dtype=np.float32)
    base = (sigmoid(ranked_rr) if rr_scores.size else minmax(ranked_final))
    reranked = np.argsort(-(base * boost))
    ranked_entries = [ranked_entries[i] for i in reranked]
    ranked_rr      = ranked_rr[reranked]
    ranked_text    = ranked_text[reranked]
    ranked_image   = ranked_image[reranked]
    ranked_early   = ranked_early[reranked]
    ranked_final   = ranked_final[reranked]

    context, evidence = build_context(ranked_entries, TOP_CTX)
    for i, ev in enumerate(evidence):
        ev["score"] = float(ranked_rr[i]) if i < ranked_rr.size else float(ranked_final[i])

    answer = generate_answer(req.question, context)
    conf = confidence_from(ranked_text, ranked_image, ranked_early, ranked_rr, top=min(5, len(ranked_entries)))

    candidates = []
    if req.return_candidates:
        for i in range(min(len(ranked_entries), 20)):
            e = ranked_entries[i]
            candidates.append({
                "doc": e.doc_name, "page": int(e.page),
                "text": sanitize_text(e.chunk_text)[:280],
                "score": float(ranked_rr[i]) if i < ranked_rr.size else float(ranked_final[i])
            })

    if any(k in req.question.lower() for k in ["revenue","orders","aov","percent","cancel","rate","sales"]) and not re.search(r"\d", answer or ""):
        answer = "I couldn’t find a reliable numeric value for this in the provided document."

    latency = (time.time() - t0) * 1000.0
    return {"answer": answer, "confidence": round(float(conf), 4),
            "evidence": evidence, "candidates": candidates, "latency_ms": latency}

@app.get("/health")
def health():
    return {"status": "ok", "model_server": MODEL_SERVER,
            "fusion": {"alpha_txt": ALPHA_TXT, "beta_img": BETA_IMG, "beta_q": BETA_Q,
                       "w_text": W_TEXT, "w_image": W_IMAGE, "lambda": LAMBDA,
                       "k_ret": K_RET, "top_ctx": TOP_CTX}}
