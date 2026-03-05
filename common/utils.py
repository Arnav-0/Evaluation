# utils.py
# Generalized utilities for multimodal document QA:
# - Safe URL/file loading with size/time caps
# - PDF (page texts + images), DOCX, TXT loaders (graceful fallbacks)
# - OCR sanitation (cap & clean), table/number line promotion
# - Page-aware chunking, multi-document corpus builder
# - Simple corpus key (hash) + tiny LRU cache helper
# - Lightweight numeric & question-type helpers
#
# Optional deps (PyMuPDF, python-docx) are used if present.

from __future__ import annotations

import os
import re
import math
import time
import json
import base64
import typing as T
import hashlib
from dataclasses import dataclass, field
from urllib.parse import urlparse
from urllib.request import Request, urlopen

# ---------- optional deps (fail gracefully) ----------
try:
    import fitz  # PyMuPDF
except Exception:
    fitz = None  # type: ignore

try:
    import docx  # python-docx
except Exception:
    docx = None  # type: ignore


# ---------- env-tunable knobs (sane defaults) ----------
MAX_DOWNLOAD_BYTES = int(os.getenv("MAX_DOWNLOAD_BYTES", str(100 * 1024 * 1024)))  # 100MB
HTTP_TIMEOUT_SEC   = int(os.getenv("HTTP_TIMEOUT_SEC", "60"))
PDF_RENDER_DPI     = int(os.getenv("PDF_RENDER_DPI", "180"))

DEFAULT_CHUNK_WORDS   = int(os.getenv("DEFAULT_CHUNK_WORDS", "300"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "50"))

OCR_MAX_TOKENS   = int(os.getenv("OCR_MAX_TOKENS", "500"))
OCR_MIN_CONF     = float(os.getenv("OCR_MIN_CONF", "0.0"))  # if confidences available upstream


# ---------- data models ----------
@dataclass
class PageImage:
    page_number: int            # 1-based
    bytes: bytes
    width: int
    height: int
    ext: str = "png"            # hint for downstream

@dataclass
class LoadedDocument:
    path: str                   # local path (downloaded or original)
    filetype: str               # "pdf" | "docx" | "txt" | "unknown"
    page_texts: T.List[str]     # len==pages for pdf; one item for docx/txt
    images: T.List[PageImage]   # page-aware images (pdf); may be empty
    meta: T.Dict[str, T.Any] = field(default_factory=dict)

@dataclass
class Corpus:
    # unified, page-aware text chunks across documents
    chunks: T.List[str]
    chunk_pages: T.List[int]         # 1-based page for each chunk
    chunk_doc_ids: T.List[int]       # which document each chunk came from
    doc_names: T.List[str]           # basename or URL tail for display
    # optional OCR text per page (doc_id->page->text)
    page_ocr: T.Dict[int, T.Dict[int, str]] = field(default_factory=dict)
    # raw store if needed downstream (page texts & images)
    docs: T.List[LoadedDocument] = field(default_factory=list)


# ---------- tiny LRU helper (for corpus-level caching) ----------
class SimpleLRU:
    def __init__(self, capacity: int = 8):
        from collections import OrderedDict
        self._store = OrderedDict()
        self.capacity = capacity

    def get(self, key):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key, val):
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = val
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)


# ---------- path / url helpers ----------
def is_url(s: str) -> bool:
    try:
        p = urlparse(s)
        return p.scheme in ("http", "https")
    except Exception:
        return False

def _http_download(url: str, dst_path: str) -> str:
    os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
    req = Request(url, headers={"User-Agent": "fusion-eval/1.0"})
    total = 0
    with urlopen(req, timeout=HTTP_TIMEOUT_SEC) as r, open(dst_path, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)  # 1MB
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError(f"Download too large (> {MAX_DOWNLOAD_BYTES} bytes)")
            f.write(chunk)
    return dst_path

def _ensure_local(path_or_url: str, workdir: str = ".cache_downloads") -> str:
    if is_url(path_or_url):
        name = os.path.basename(urlparse(path_or_url).path) or "downloaded_file"
        return _http_download(path_or_url, os.path.join(workdir, name))
    return path_or_url

def guess_filetype(path: str) -> str:
    lower = path.lower()
    if lower.endswith(".pdf"): return "pdf"
    if lower.endswith(".docx"): return "docx"
    if lower.endswith(".txt") or lower.endswith(".text"): return "txt"
    return "unknown"


# ---------- basic loaders (txt/docx) ----------
def load_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def load_docx_text(path: str) -> str:
    if docx is None:
        raise ImportError("python-docx is required: pip install python-docx")
    d = docx.Document(path)
    paras = [(p.text or "").strip() for p in d.paragraphs]
    return "\n".join(p for p in paras if p)


# ---------- pdf helpers ----------
def _pdf_page_texts(doc: "fitz.Document") -> T.List[str]:
    texts: T.List[str] = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        texts.append(page.get_text() or "")
    return texts

def _pdf_page_images(doc: "fitz.Document") -> T.List[PageImage]:
    imgs: T.List[PageImage] = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix_images = page.get_images(full=True)
        if pix_images:
            # Extract embedded images
            for img in pix_images:
                xref = img[0]
                base = doc.extract_image(xref)
                img_bytes = base.get("image", b"")
                ext = (base.get("ext", "png") or "png").lower()
                imgs.append(PageImage(page_number=i+1, bytes=img_bytes, width=-1, height=-1, ext=ext))
        else:
            # Rasterize page if no embedded image (helps scans/charts)
            mat = fitz.Matrix(PDF_RENDER_DPI/72, PDF_RENDER_DPI/72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            imgs.append(PageImage(page_number=i+1, bytes=pix.tobytes("png"),
                                  width=pix.width, height=pix.height, ext="png"))
    return imgs

def load_pdf_pages(path: str) -> tuple[list[str], list[PageImage]]:
    if fitz is None:
        raise ImportError("PyMuPDF required: pip install pymupdf")
    with fitz.open(path) as doc:
        texts = _pdf_page_texts(doc)
        images = _pdf_page_images(doc)
    return texts, images


# ---------- unified loader ----------
def load_document(path_or_url: str) -> LoadedDocument:
    """
    Downloads if URL, detects filetype, loads page-aware texts & images.
    DOCX/TXT -> returned as single 'page' in page_texts for uniformity.
    """
    local = _ensure_local(path_or_url)
    ftype = guess_filetype(local)
    meta: dict = {"source": path_or_url, "local_path": local}

    if ftype == "pdf":
        ptexts, imgs = load_pdf_pages(local)
        return LoadedDocument(local, "pdf", ptexts, imgs, meta)
    if ftype == "docx":
        text = load_docx_text(local)
        return LoadedDocument(local, "docx", [text], [], meta)
    if ftype == "txt":
        text = load_txt(local)
        return LoadedDocument(local, "txt", [text], [], meta)

    # unknown => best-effort as text
    try:
        text = load_txt(local)
        return LoadedDocument(local, "txt", [text], [], meta)
    except Exception:
        return LoadedDocument(local, "unknown", [], [], meta)


# ---------- sanitation & helpers ----------
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\x00-\x1f]+")

def sanitize_text(s: str) -> str:
    s = _CTRL.sub(" ", s or "")
    s = _WS.sub(" ", s).strip()
    return s

def sanitize_ocr(ocr_text: str, max_tokens: int = OCR_MAX_TOKENS) -> str:
    """
    Clean OCR and cap length so it doesn't swamp chunks. If your OCR tool
    supplies confidences, filter BEFORE calling this (e.g., only keep lines
    with conf >= OCR_MIN_CONF).
    """
    t = sanitize_text(ocr_text or "")
    toks = t.split()
    if len(toks) > max_tokens:
        toks = toks[:max_tokens]
    return " ".join(toks)

_NUMERY_HINTS = re.compile(r"[\d%|,₹$€¥\-]")

def promote_tabley_lines(text: str) -> str:
    """
    Heuristic: bring numbery/caption lines to the top of a context block.
    Improves numeric QA and chart/table answers.
    """
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    def score(s: str) -> int:
        sc = 0
        if _NUMERY_HINTS.search(s): sc += 1
        if "|" in s: sc += 1
        if re.search(r"^(table|figure|chart|graph)\b", s.lower()): sc += 1
        return sc
    lines.sort(key=score, reverse=True)
    return "\n".join(lines)

def detect_numeric_question(q: str) -> bool:
    ql = (q or "").lower()
    return any(k in ql for k in (
        "how many", "how much", "total", "revenue", "orders", "count",
        "percentage", "percent", "%", "avg", "average", "mean", "sum",
        "value", "aov", "growth", "increase", "decrease"
    ))


# ---------- chunking ----------
def _split_words(text: str) -> list[str]:
    return [w for w in re.split(r"\s+", (text or "").strip()) if w]

def chunk_text_by_page_texts(
    page_texts: list[str],
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[str], list[int]]:
    """
    Overlapping word windows per page. Returns:
      chunks, chunk_pages (1-based page index per chunk)
    """
    chunks, pages = [], []
    for i, page_text in enumerate(page_texts):
        words = _split_words(page_text)
        if not words:  # empty page
            continue
        start = 0
        n = len(words)
        while start < n:
            end = min(n, start + chunk_words)
            piece = " ".join(words[start:end])
            if piece:
                chunks.append(piece)
                pages.append(i + 1)
            if end == n:
                break
            start = max(0, end - overlap_words)
    if not chunks:
        chunks.append("")
        pages.append(1)
    return chunks, pages


# ---------- context builder ----------
def make_context(
    text_snippets: list[str],
    ocr_snippet: str | None = None,
    promote_tables: bool = True,
    max_chars: int = 6000,
) -> str:
    parts: list[str] = []
    for t in text_snippets:
        t = sanitize_text(t)
        if t:
            parts.append(t)
    if ocr_snippet:
        oc = sanitize_ocr(ocr_snippet)
        if oc:
            parts.append(f"OCR_TEXT: {oc}")
    ctx = "\n".join(parts)
    ctx = ctx[:max_chars] if len(ctx) > max_chars else ctx
    return promote_tabley_lines(ctx) if promote_tables else ctx


# ---------- simple numeric helpers ----------
_NUM_RE = re.compile(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[-+]?\d+\.\d+|[-+]?\d+")

def extract_first_number(s: str) -> T.Optional[float]:
    if not s:
        return None
    m = _NUM_RE.search(s.replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None

def within_rel_tol(a: float, b: float, rel: float = 0.02, abs_tol: float = 1e-6) -> bool:
    try:
        return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)
    except Exception:
        return False

def minmax(arr: T.Sequence[float]) -> list[float]:
    import numpy as np
    x = np.asarray(arr, dtype=float)
    lo, hi = np.nanmin(x), np.nanmax(x)
    return list((x - lo) / (hi - lo + 1e-9))


# ---------- corpus builder (multi-document, generalized) ----------
def build_corpus(
    documents: list[str],
    do_ocr_map: dict[int, str] | None = None,
    chunk_words: int = DEFAULT_CHUNK_WORDS,
    overlap_words: int = DEFAULT_CHUNK_OVERLAP,
) -> Corpus:
    """
    Load multiple paths/URLs into one unified Corpus.
    - documents: list of paths/URLs
    - do_ocr_map: optional {doc_idx: "..."} (rare; you can leave None)
    Returns a Corpus with unified chunks + (doc_id, page) mapping.
    """
    loaded: list[LoadedDocument] = []
    doc_names: list[str] = []
    for i, d in enumerate(documents):
        ld = load_document(d)
        loaded.append(ld)
        # pretty name
        src = ld.meta.get("source", ld.path)
        name = os.path.basename(urlparse(src).path) or os.path.basename(ld.path) or f"doc_{i}"
        doc_names.append(name)

    # build chunks + page mapping across docs
    all_chunks: list[str] = []
    all_pages: list[int] = []
    all_docids: list[int] = []
    page_ocr: dict[int, dict[int, str]] = {}

    for di, ld in enumerate(loaded):
        page_ocr[di] = page_ocr.get(di, {})
        chunks, pages = chunk_text_by_page_texts(ld.page_texts, chunk_words, overlap_words)
        all_chunks.extend(chunks)
        all_pages.extend(pages)
        all_docids.extend([di] * len(chunks))

    return Corpus(
        chunks=all_chunks,
        chunk_pages=all_pages,
        chunk_doc_ids=all_docids,
        doc_names=doc_names,
        page_ocr=page_ocr,
        docs=loaded,
    )


# ---------- corpus key (for caching unified indices) ----------
def corpus_signature(documents: list[str]) -> str:
    """
    Create a stable signature for a set of documents (URLs or paths).
    We hash (url_or_path, size_bytes if local or 0, filename tail).
    """
    parts: list[str] = []
    for d in documents:
        if is_url(d):
            tail = os.path.basename(urlparse(d).path)
            parts.append(f"url::{tail}")
        else:
            try:
                st = os.stat(d)
                parts.append(f"file::{os.path.basename(d)}::{st.st_size}")
            except Exception:
                parts.append(f"file::{os.path.basename(d)}::unknown")
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return h


# ---------- misc ----------
def clamp_len(s: str, max_chars: int = 5000) -> str:
    if s is None:
        return ""
    return s if len(s) <= max_chars else s[:max_chars] + " ..."

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ---------- robust numeric extraction (for answers) ----------
_NUMBER_RE = re.compile(r"[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?")
_MONEY_RE  = re.compile(r"(?:₹|rs\.?|inr|\$|usd)\s*[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:k|m|mn|b|bn)?", re.I)
_PCT_RE    = re.compile(r"[-+]?\d{1,3}(?:\.\d+)?\s*%")
_KMB_RE    = re.compile(r"(?P<num>[-+]?\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s*(?P<suf>k|m|mn|b|bn)\b", re.I)

def _to_float(s: str) -> T.Optional[float]:
    if not s: return None
    s2 = s.lower().replace(",", "").strip()
    mult = 1.0
    m = re.search(r"(k|m|mn|b|bn)\b", s2)
    if m:
        suf = m.group(1)
        if suf == "k":   mult = 1e3
        elif suf in ("m","mn"): mult = 1e6
        elif suf in ("b","bn"): mult = 1e9
    s2 = re.sub(r"(₹|rs\.?|inr|\$|usd)", "", s2, flags=re.I).strip()
    s2 = re.sub(r"(k|m|mn|b|bn)\b", "", s2, flags=re.I).strip()
    m2 = re.search(r"[-+]?\d*\.?\d+", s2)
    if not m2: return None
    try: return float(m2.group(0)) * mult
    except: return None

def _has_any(text: str, keys: T.List[str]) -> int:
    t = text.lower()
    return sum(1 for k in keys if k in t)

def _is_reasonable_number(val: float, expect_pct: bool) -> bool:
    if val is None: return False
    if val < 0 and abs(val) < 5: return False
    if not expect_pct and val == 0: return False
    if expect_pct and not (0 <= val <= 100): return False
    return True

def _score_candidate(text_line: str, raw: str, qkeys: T.List[str], expect_money: bool, expect_pct: bool, line_idx: int):
    val = None
    if expect_money:
        m = _MONEY_RE.search(raw)
        if m: val = _to_float(m.group(0))
        if val is None:
            m = _KMB_RE.search(raw)
            if m: val = _to_float(m.group(0))
    if val is None:
        val = _to_float(raw)
    if expect_pct:
        m = _PCT_RE.search(raw)
        if m:
            v = _to_float(m.group(0))
            if v is not None: val = v
    if val is None or not _is_reasonable_number(val, expect_pct):
        return (-1.0, float("-inf"), raw)

    score = 0.0
    score += 2.0 * _has_any(text_line, qkeys)
    if re.search(r"(₹|rs\.?|inr|\$|usd)", raw.lower()): score += 1.5
    if "%" in raw: score += 1.2
    if re.search(r"\b(order|orders|delivered|revenue|sales|turnover|aov|avg|average|cancel)\b", text_line, re.I):
        score += 0.8
    if not expect_pct:
        if val >= 1e6: score += 1.2
        elif val >= 1e3: score += 0.6
    else:
        if 5 <= val <= 95: score += 0.6
    score += max(0.0, 0.6 - 0.02*line_idx)
    return (score, float(val), raw)

def extract_numeric_from_context(question: str, context: str) -> T.Optional[str]:
    """
    Robust numeric extraction:
    - prefers lines with question keywords
    - ranks money/percent/number candidates
    - rejects tiny/junk negatives
    - returns best formatted string or None
    """
    q = question.lower()
    expect_pct   = any(k in q for k in ["percent","%","rate","ratio"])
    expect_money = any(k in q for k in ["revenue","sales","turnover","aov","price","cost","amount","rs","₹","usd","$"])
    qkeys: T.List[str] = []
    if "revenue" in q: qkeys += ["revenue","sales","turnover"]
    if "order" in q: qkeys += ["order","orders","delivered"]
    if "aov" in q: qkeys += ["aov","average order value"]
    if "cancel" in q: qkeys += ["cancel","cancellation","rate","%"]

    lines = [ln for ln in re.split(r"[\r\n]+", context) if ln.strip()]
    cands: T.List[tuple[float,float,str]] = []

    for i, line in enumerate(lines):
        for m in _MONEY_RE.finditer(line):
            score, val, raw = _score_candidate(line, m.group(0), qkeys, True, expect_pct, i)
            if score > 0: cands.append((score, val, raw))
        for m in _PCT_RE.finditer(line):
            score, val, raw = _score_candidate(line, m.group(0), qkeys, False, True, i)
            if score > 0: cands.append((score, val, raw))
        if _has_any(line, qkeys) or not cands:
            for m in _NUMBER_RE.finditer(line):
                raw = m.group(0)
                if re.fullmatch(r"-?0?\d", raw): 
                    continue
                score, val, raw = _score_candidate(line, raw, qkeys, expect_money, expect_pct, i)
                if score > 0: cands.append((score, val, raw))

    if not cands:
        return None

    # rank: by score then value
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    _, val, raw = cands[0]

    # pretty print
    if "%" in raw:
        return f"{val:.2f}%".rstrip("0").rstrip(".") + "%"
    if any(sym in raw.lower() for sym in ["₹","rs","inr","$","usd"]):
        return raw
    if val >= 1000:
        return f"{int(round(val)):,}"
    return f"{val:.2f}".rstrip("0").rstrip(".")
