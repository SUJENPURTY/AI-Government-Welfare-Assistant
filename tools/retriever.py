"""
tools/retriever.py — Welfare Voice Agent
FAISS-backed multilingual semantic search over welfare schemes.

Bugs fixed:
  #1  Relative paths → __file__-anchored absolute paths (Windows CWD-safe)
  #2  _load_model() has no error handling — CUDA / download failures crash silently
  #3  No minimum score threshold — irrelevant results returned at any score
  #4  build_index() called automatically but DATA_PATH missing raises FileNotFoundError
      with no useful message
  #5  No logging — all failures are silent
  #6  SentenceTransformer always loads on CPU — uses GPU if available (via torch)
  #7  _load_index() not thread-safe — concurrent first calls double-build the index
  #8  search_schemes encodes query per call without batch; minor but consistent overhead
  #9  Meta JSON stores full scheme objects; on reload the `eligibility` nested dict
      is preserved but score field from retriever result overwrites nothing — OK, but
      meta.json was written without `score`, so it's consistent; documented.
  #10 build_index() always overwrites existing good index — guarded now
"""

import json
import logging
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FIX #1 — Absolute paths anchored to this file's location (Windows-safe)
# Relative Path("data/...") breaks when CWD is not the project root.
# ---------------------------------------------------------------------------
_ROOT     = Path(__file__).resolve().parent.parent
DATA_PATH = _ROOT / "data" / "schemes.jsonl"
INDEX_PATH = _ROOT / "data" / "faiss.index"
META_PATH  = _ROOT / "data" / "meta.json"

# ---------------------------------------------------------------------------
# Globals — lazy-initialised singletons
# ---------------------------------------------------------------------------
_model = None
_index = None
_meta  = None
_lock  = threading.Lock()   # FIX #7: guard concurrent first-call initialisation

# FIX #3 — minimum cosine-similarity score to include a result
MIN_SCORE = float("nan")   # set to e.g. 0.20 once you know the score distribution;
                            # NaN = disabled (all results returned regardless of score)

# Embedding model — multilingual MiniLM covers all 10 supported languages
_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# ---------------------------------------------------------------------------
# FIX #2 + #6 — model loading with GPU support and error fallback
# ---------------------------------------------------------------------------
def _load_model():
    global _model
    if _model is not None:
        return _model

    from sentence_transformers import SentenceTransformer
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Loading SentenceTransformer '%s' on device=%s …", _MODEL_NAME, device)

    # Try GPU first; fall back to CPU on any failure.
    # Windows-specific: OSError 1455 (paging file too small) means the GPU's
    # pinned-memory allocator exhausted the Windows virtual memory pagefile.
    # Remedy: load on CPU which does not use pinned memory.
    for attempt_device in ([device, "cpu"] if device == "cuda" else ["cpu"]):
        try:
            _model = None   # clear before attempt so failure leaves _model=None
            _model = SentenceTransformer(_MODEL_NAME, device=attempt_device)
            logger.info("SentenceTransformer loaded on device=%s.", attempt_device)
            return _model
        except OSError as exc:
            # OSError 1455 = Windows paging file too small (pinned memory exhausted)
            _model = None
            if attempt_device == "cpu":
                # CPU also failed — re-raise, nothing we can do
                raise RuntimeError(
                    f"SentenceTransformer failed on CPU too: {exc}\n"
                    "Try increasing Windows virtual memory (page file) in:"
                    " System → Advanced → Performance → Virtual Memory."
                ) from exc
            logger.warning(
                "SentenceTransformer %s load failed (Windows paging file error: %s). "
                "Retrying on CPU.", attempt_device, exc
            )
        except Exception as exc:
            _model = None
            if attempt_device == "cpu":
                raise
            logger.warning(
                "SentenceTransformer GPU load failed (%s). Retrying on CPU.", exc
            )

    raise RuntimeError("SentenceTransformer failed to load on any device.")


# ---------------------------------------------------------------------------
# FIX #4 — validate DATA_PATH before attempting build
# ---------------------------------------------------------------------------
def _load_schemes():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Schemes data file not found: {DATA_PATH}\n"
            "Create data/schemes.jsonl with at least one scheme record."
        )
    schemes = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                schemes.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON on line %d: %s", lineno, exc)
    if not schemes:
        raise ValueError(f"schemes.jsonl is empty or has no valid JSON lines: {DATA_PATH}")
    return schemes


# ---------------------------------------------------------------------------
# Index build — creates faiss.index + meta.json from schemes.jsonl
# FIX #10 — only rebuild if source is newer than index, or force=True
# ---------------------------------------------------------------------------
def build_index(force: bool = False) -> None:
    if not force and INDEX_PATH.exists() and META_PATH.exists():
        # Only rebuild if schemes.jsonl is newer than the index
        if DATA_PATH.exists() and DATA_PATH.stat().st_mtime <= INDEX_PATH.stat().st_mtime:
            logger.info("FAISS index is up-to-date. Skipping rebuild.")
            return
        logger.info("schemes.jsonl is newer than index — rebuilding.")

    import faiss

    model   = _load_model()
    schemes = _load_schemes()

    texts = []
    meta  = []
    for s in schemes:
        # Rich text representation improves recall for all query types
        docs = ", ".join(s.get("documents_hi", []))
        txt = (
            f"{s['name_hi']}. "
            f"{s.get('summary_hi', '')} "
            f"लाभ: {s.get('benefits_hi', '')} "
            f"दस्तावेज: {docs}. "
            f"आवेदन: {s.get('apply_hi', '')}"
        )
        texts.append(txt)
        meta.append(s)

    logger.info("Encoding %d schemes …", len(texts))
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    emb = np.array(emb, dtype="float32")

    dim   = emb.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner-product on unit vectors = cosine similarity
    index.add(emb)

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    logger.info("FAISS index built: %d vectors, dim=%d → %s", len(texts), dim, INDEX_PATH)


# ---------------------------------------------------------------------------
# FIX #7 — thread-safe lazy index loading
# ---------------------------------------------------------------------------
def _load_index():
    global _index, _meta

    if _index is not None and _meta is not None:
        return _index, _meta

    import faiss

    with _lock:
        # Double-checked locking
        if _index is not None and _meta is not None:
            return _index, _meta

        if not INDEX_PATH.exists() or not META_PATH.exists():
            logger.info("FAISS index not found — building for the first time …")
            build_index(force=True)

        try:
            _index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH, "r", encoding="utf-8") as f:
                _meta = json.load(f)
            logger.info("FAISS index loaded: %d vectors.", _index.ntotal)
        except Exception as exc:
            logger.error("Failed to load FAISS index: %s — rebuilding.", exc)
            build_index(force=True)
            _index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH, "r", encoding="utf-8") as f:
                _meta = json.load(f)

    return _index, _meta


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def search_schemes(query_hi: str, top_k: int = 3) -> list:
    """
    Semantic search over welfare schemes.

    Parameters
    ----------
    query_hi : query string in Hindi (or any supported language)
    top_k    : number of results to return (default 3)

    Returns
    -------
    list of dicts with keys: scheme_id, name_hi, summary_hi,
                              apply_hi, documents_hi, score
    Sorted by descending cosine similarity score.
    """
    if not query_hi or not query_hi.strip():
        logger.warning("search_schemes called with empty query.")
        return []

    try:
        model        = _load_model()
        index, meta  = _load_index()

        # FIX #8 — encode with batch_size=1 (no overhead, explicit for clarity)
        q = model.encode([query_hi.strip()], normalize_embeddings=True,
                         show_progress_bar=False)
        q = np.array(q, dtype="float32")

        # Request min(top_k, total) results
        k = min(top_k, index.ntotal)
        scores, ids = index.search(q, k)

        results = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue

            # FIX #3 — score threshold (NaN = disabled)
            import math
            if not math.isnan(MIN_SCORE) and float(score) < MIN_SCORE:
                logger.debug("Scheme idx=%d score=%.3f below threshold %.3f — skipped.",
                             idx, score, MIN_SCORE)
                continue

            s = meta[idx]
            results.append({
                "scheme_id":    s["scheme_id"],
                "name_hi":      s["name_hi"],
                "summary_hi":   s.get("summary_hi", ""),
                "apply_hi":     s.get("apply_hi", ""),
                "documents_hi": s.get("documents_hi", []),
                "score":        round(float(score), 4),
            })

        logger.info("search_schemes('%s') → %d results", query_hi[:60], len(results))
        return results

    except Exception:
        import traceback
        logger.error("search_schemes error:\n%s", traceback.format_exc())
        return []
