"""
vectorstore/store.py
────────────────────
Hybrid retrieval: dense FAISS  +  sparse BM25
Results fused with Reciprocal Rank Fusion (RRF).

This replaces your original FAISS-only search and gives significantly
better recall — especially for keyword-heavy queries.
"""

from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

from embeddings.embedder import (
    embed_query,
    embed_texts,
    rerank_with_indices,
)
from vectorstore.tokenizer import BM25_TOKENIZER_VERSION, tokenize


STORE_DIR   = Path("vectorstore/index")
FAISS_PATH  = STORE_DIR / "faiss.index"
META_PATH   = STORE_DIR / "metadata.pkl"
BM25_PATH   = STORE_DIR / "bm25.pkl"

EMBED_DIM   = 1024   # BAAI/bge-m3 output dimension
TOP_K_FETCH = 20     # fetch more, rerank down to fewer
TOP_K_FINAL = 5      # chunks returned to the LLM
RRF_K       = 60     # standard RRF constant
BM25_ANCHOR_SCORE = float(os.getenv("BM25_ANCHOR_SCORE", "2.0"))
BM25_ANCHOR_RATIO = float(os.getenv("BM25_ANCHOR_RATIO", "1.25"))
BM25_ANCHOR_MARGIN = float(os.getenv("BM25_ANCHOR_MARGIN", "0.25"))
SCOPE_TERMS = ("一期", "二期", "三期")


def _flag(name: str, default: str = "1") -> bool:
    """Read a boolean env switch; anything other than 0/false/no/off means on."""
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off", "")


# A chunk that both retrievers rank near the top is endorsed by two independent
# signals. The English cross-encoder is unreliable on Chinese text, so it is not
# allowed to push such a chunk out of the final window on its own.
CONSENSUS_PROTECT = _flag("CONSENSUS_PROTECT")
CONSENSUS_TOP_N = int(os.getenv("CONSENSUS_TOP_N", "2"))

# The anchor rule used to compare the top BM25 hit against the runner-up. When
# the answer spans two adjacent chunks, that runner-up is the twin of the anchor
# itself, so the ratio test can never pass. Compare against the best candidate
# that is NOT an adjacent chunk of the same document instead.
ANCHOR_SKIP_ADJACENT = _flag("ANCHOR_SKIP_ADJACENT")
ANCHOR_NEIGHBOR_PAGES = int(os.getenv("ANCHOR_NEIGHBOR_PAGES", "1"))

# How deep in either retriever's ranking a chunk must appear to count as
# "endorsed". grade_documents uses this flag instead of trusting the raw
# cross-encoder score, which is uninformative on Chinese text.
GATE_ENDORSE_TOP_N = int(os.getenv("GATE_ENDORSE_TOP_N", "5"))


def _is_adjacent(a_id: int, b_id: int, metadatas: List[Dict[str, Any]]) -> bool:
    """True when two chunks are neighbours in the same document."""
    if a_id == b_id:
        return False
    ma, mb = metadatas[a_id], metadatas[b_id]
    if ma.get("source") != mb.get("source"):
        return False
    try:
        return abs(int(ma.get("page", 0)) - int(mb.get("page", 0))) <= ANCHOR_NEIGHBOR_PAGES
    except (TypeError, ValueError):
        return False


# ── Build / persist ──────────────────────────────────────────────────────────

def build_index(chunks: List[str], metadatas: List[Dict[str, Any]]) -> None:
    """
    Embed chunks, build FAISS + BM25 indexes, save to disk.
    metadatas: list of dicts like {"source": "file.pdf", "page": 3}
    """
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    if len(chunks) != len(metadatas):
        raise ValueError("chunks and metadatas must have the same length")
    if not chunks:
        raise ValueError("Cannot build an index without document chunks")

    logger.info(f"Building index for {len(chunks)} chunks …")
    vectors = np.array(embed_texts(chunks), dtype="float32")

    # FAISS flat L2 index (exact, no approximation — fine up to ~100k chunks)
    index = faiss.IndexFlatL2(EMBED_DIM)
    index.add(vectors)
    faiss.write_index(index, str(FAISS_PATH))

    # BM25 sparse index — the same tokenizer must also be used for queries.
    tokenised = [tokenize(chunk) for chunk in chunks]
    bm25 = BM25Okapi(tokenised)

    with open(META_PATH, "wb") as f:
        pickle.dump(
            {
                "chunks": chunks,
                "metadatas": metadatas,
                "bm25_tokenizer_version": BM25_TOKENIZER_VERSION,
            },
            f,
        )
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    _invalidate_index_cache()
    logger.success(f"Index saved → {STORE_DIR}")


def _dedup_key(text: str) -> str:
    """用于判断 chunk 是否已入库：忽略空白差异。"""
    return "".join(text.split())


def add_to_index(
    chunks: List[str],
    metadatas: List[Dict[str, Any]],
) -> Dict[str, int]:
    """
    Incrementally append new chunks to the existing index.

    Only the new chunks are embedded — documents already in the index are not
    re-encoded. BM25 is rebuilt over the full chunk list, which is cheap
    (tokenisation only, no model inference).

    Returns {"added", "skipped", "total"}.
    Falls back to a full rebuild when no index exists yet or when the stored
    index was built with an incompatible tokenizer.
    """
    if len(chunks) != len(metadatas):
        raise ValueError("chunks and metadatas must have the same length")
    if not chunks:
        raise ValueError("Cannot index an empty chunk list")

    if not (FAISS_PATH.exists() and META_PATH.exists() and BM25_PATH.exists()):
        logger.info("No existing index — performing a full build.")
        build_index(chunks, metadatas)
        return {"added": len(chunks), "skipped": 0, "total": len(chunks)}

    try:
        index, old_chunks, old_metas, _ = _load_index()
    except RuntimeError as exc:
        logger.warning(f"{exc} — performing a full rebuild.")
        build_index(chunks, metadatas)
        return {"added": len(chunks), "skipped": 0, "total": len(chunks)}

    seen = {_dedup_key(chunk) for chunk in old_chunks}
    fresh_chunks: List[str] = []
    fresh_metas: List[Dict[str, Any]] = []
    for chunk, meta in zip(chunks, metadatas):
        key = _dedup_key(chunk)
        if key in seen:
            continue
        seen.add(key)
        fresh_chunks.append(chunk)
        fresh_metas.append(meta)

    skipped = len(chunks) - len(fresh_chunks)
    if not fresh_chunks:
        logger.info(
            f"All {len(chunks)} chunk(s) already present in the index — nothing to do."
        )
        return {"added": 0, "skipped": skipped, "total": len(old_chunks)}

    logger.info(
        f"Appending {len(fresh_chunks)} new chunk(s) to {len(old_chunks)} existing …"
    )
    vectors = np.array(embed_texts(fresh_chunks), dtype="float32")
    index.add(vectors)
    faiss.write_index(index, str(FAISS_PATH))

    all_chunks = old_chunks + fresh_chunks
    all_metas = old_metas + fresh_metas
    bm25 = BM25Okapi([tokenize(chunk) for chunk in all_chunks])

    with open(META_PATH, "wb") as f:
        pickle.dump(
            {
                "chunks": all_chunks,
                "metadatas": all_metas,
                "bm25_tokenizer_version": BM25_TOKENIZER_VERSION,
            },
            f,
        )
    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    _invalidate_index_cache()
    logger.success(
        f"Index updated → {STORE_DIR} (total {len(all_chunks)} chunks, "
        f"{skipped} duplicate(s) skipped)"
    )
    return {"added": len(fresh_chunks), "skipped": skipped, "total": len(all_chunks)}


# ── Load ─────────────────────────────────────────────────────────────────────

# Loading the FAISS index plus the pickled chunk/BM25 payloads costs a few
# hundred milliseconds once the corpus grows, and hybrid_search used to pay it
# on every single query. Keep the bundle in memory and drop it whenever any of
# the three index files changes on disk — a fresh ingestion is still picked up
# without restarting the API.
_INDEX_CACHE: Dict[str, Any] = {"sig": None, "bundle": None}


def _index_signature():
    """Cheap change detector for the three index files, or None if missing."""
    try:
        return tuple(
            (path.stat().st_mtime_ns, path.stat().st_size)
            for path in (FAISS_PATH, META_PATH, BM25_PATH)
        )
    except OSError:
        return None


def _invalidate_index_cache() -> None:
    _INDEX_CACHE["sig"] = None
    _INDEX_CACHE["bundle"] = None


def _load_index():
    if not FAISS_PATH.exists():
        raise FileNotFoundError("No FAISS index found. Run ingestion first.")

    signature = _index_signature()
    if (
        signature is not None
        and _INDEX_CACHE["sig"] == signature
        and _INDEX_CACHE["bundle"] is not None
    ):
        return _INDEX_CACHE["bundle"]

    index = faiss.read_index(str(FAISS_PATH))
    with open(META_PATH, "rb") as f:
        store = pickle.load(f)
    if store.get("bm25_tokenizer_version") != BM25_TOKENIZER_VERSION:
        _invalidate_index_cache()
        raise RuntimeError(
            "BM25 index was built with an incompatible tokenizer. "
            "Rebuild it with: python -m ingestion.ingest"
        )
    with open(BM25_PATH, "rb") as f:
        bm25 = pickle.load(f)

    bundle = (index, store["chunks"], store["metadatas"], bm25)
    if signature is not None:
        _INDEX_CACHE["sig"] = signature
        _INDEX_CACHE["bundle"] = bundle
    return bundle


# ── Hybrid search ────────────────────────────────────────────────────────────

def hybrid_search(query: str, top_k: int = TOP_K_FINAL) -> List[Dict[str, Any]]:
    """
    1. Dense FAISS search     → ranked list A
    2. Sparse BM25 search     → ranked list B
    3. Reciprocal Rank Fusion → merged list
    4. Cross-encoder rerank   → final top_k
    Returns list of {"text": ..., "source": ..., "page": ..., "score": ...}
    """
    index, chunks, metadatas, bm25 = _load_index()

    # ── Dense retrieval ──────────────────────────────────────
    q_vec   = np.array([embed_query(query)], dtype="float32")
    _, idxs = index.search(q_vec, TOP_K_FETCH)
    # FAISS pads missing neighbours with -1 when the index has fewer than K docs.
    dense_ids = [doc_id for doc_id in idxs[0].tolist() if doc_id >= 0]

    # ── Sparse BM25 retrieval ────────────────────────────────
    query_tokens = tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)
    sparse_ids  = np.argsort(bm25_scores)[::-1][:TOP_K_FETCH].tolist()

    # When the query names a project phase, do not let generic terms such as
    # "建设" or "投资" pull in chunks from another phase.
    scope_terms = [term for term in SCOPE_TERMS if term in query]
    if scope_terms:
        scoped_ids = {
            doc_id
            for doc_id, chunk in enumerate(chunks)
            if any(term in chunk for term in scope_terms)
        }
        scoped_dense = [doc_id for doc_id in dense_ids if doc_id in scoped_ids]
        scoped_sparse = [doc_id for doc_id in sparse_ids if doc_id in scoped_ids]
        if scoped_dense or scoped_sparse:
            dense_ids = scoped_dense
            sparse_ids = scoped_sparse
            logger.info(
                f"[hybrid_search] scoped to {scope_terms}: "
                f"{len(scoped_ids)} document chunk(s)"
            )

    # ── RRF fusion ───────────────────────────────────────────
    rrf: Dict[int, float] = {}
    for rank, doc_id in enumerate(dense_ids):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)
    for rank, doc_id in enumerate(sparse_ids):
        rrf[doc_id] = rrf.get(doc_id, 0) + 1.0 / (RRF_K + rank + 1)

    fused_ids = sorted(rrf, key=rrf.get, reverse=True)[:TOP_K_FETCH]

    # ── Collect candidate chunks ─────────────────────────────
    candidate_chunks = [chunks[i]     for i in fused_ids]
    candidate_metas  = [metadatas[i]  for i in fused_ids]

    # ── Cross-encoder rerank ─────────────────────────────────
    reranked = rerank_with_indices(
        query,
        candidate_chunks,
        top_n=len(candidate_chunks),
    )

    ranked_results = []
    for idx, text, score in reranked:
        doc_id = fused_ids[idx]
        meta = candidate_metas[idx]
        ranked_results.append({
            "text":       text,
            "source":     meta.get("source", "unknown"),
            "page":       meta.get("page", 0),
            "score":      round(score, 6),
            "bm25_score": round(float(bm25_scores[doc_id]), 6),
            "_doc_id":    doc_id,
        })

    results = ranked_results[:top_k]

    # Chunks that both retrievers rank in their top N. This set is computed up
    # front because it outranks the BM25 anchor below.
    endorsed_set: set = set()
    if CONSENSUS_PROTECT:
        endorsed_set = set(dense_ids[:CONSENSUS_TOP_N]) & set(sparse_ids[:CONSENSUS_TOP_N])

    # Exact Chinese keyword matches are often ranked more reliably by BM25 than
    # by an English cross-encoder. Keep the strongest BM25 hit in the final set
    # instead of allowing the reranker to discard it.
    anchor_id = None
    anchor_score = 0.0
    if sparse_ids:
        candidate_anchor = sparse_ids[0]
        candidate_score = float(bm25_scores[candidate_anchor])
        # The runner-up may be the adjacent half of the very same answer. Skip
        # neighbours so the ratio test measures a real rival, not the twin.
        rivals = [
            doc_id
            for doc_id in sparse_ids[1:]
            if not (ANCHOR_SKIP_ADJACENT and _is_adjacent(candidate_anchor, doc_id, metadatas))
        ]
        second_score = float(bm25_scores[rivals[0]]) if rivals else 0.0
        skipped_neighbours = len(sparse_ids) - 1 - len(rivals)
        clear_lead = (
            second_score <= 0
            or candidate_score >= second_score * BM25_ANCHOR_RATIO
        )
        clear_margin = candidate_score - second_score >= BM25_ANCHOR_MARGIN
        if (
            candidate_anchor in fused_ids
            and candidate_score >= BM25_ANCHOR_SCORE
            and clear_lead
            and clear_margin
        ):
            anchor_id = candidate_anchor
            anchor_score = candidate_score
            if skipped_neighbours:
                logger.info(
                    f"[hybrid_search] anchor doc={candidate_anchor} accepted after "
                    f"skipping {skipped_neighbours} adjacent-chunk rival(s); "
                    f"rival={second_score:.4f}"
                )
        elif candidate_score >= BM25_ANCHOR_SCORE:
            logger.info(
                f"[hybrid_search] ignored weak BM25 anchor doc={candidate_anchor}, "
                f"score={candidate_score:.4f}, second={second_score:.4f}, "
                f"skipped_neighbours={skipped_neighbours}"
            )

    if anchor_id is not None:
        anchor = next(
            (item for item in ranked_results if item["_doc_id"] == anchor_id),
            None,
        )
        if anchor is not None:
            results = [anchor] + [
                item for item in results if item["_doc_id"] != anchor_id
            ]
            results = results[:top_k]
            logger.info(
                f"[hybrid_search] kept BM25 anchor doc={anchor_id}, "
                f"page={anchor['page']}, bm25={anchor_score:.4f}"
            )

    # ── Dual-retriever consensus protection ──────────────────
    # Dense and BM25 are independent signals. A chunk both of them rank in the
    # top N is endorsed twice; the cross-encoder may reorder it but may not
    # vote it out of the window on its own.
    #
    # The BM25 anchor outranks this rule. `must` is drawn from ranked_results
    # (the raw cross-encoder order), so rebuilding the list from it used to
    # undo the anchor promotion above — the anchor went back to wherever the
    # reranker had put it. Consensus now only fills the seats behind the
    # pinned anchor. Measured cost of the old ordering on three corpora:
    # −10pp / −6pp / +6pp Hit@1 versus anchor-only, i.e. the two rules were
    # fighting for the same slot instead of complementing each other.
    if endorsed_set:
        endorsed = [doc_id for doc_id in endorsed_set if doc_id in fused_ids]
        if endorsed:
            keep = set(endorsed)
            pinned = (
                results[0]
                if anchor_id is not None
                and results
                and results[0]["_doc_id"] == anchor_id
                else None
            )
            pinned_id = pinned["_doc_id"] if pinned is not None else None
            if pinned_id is not None:
                keep.discard(pinned_id)
                budget = max(top_k - 1, 0)
            else:
                budget = top_k
            must = [
                item for item in ranked_results
                if item["_doc_id"] in keep and item["_doc_id"] != pinned_id
            ]
            rest = [
                item for item in results
                if item["_doc_id"] not in keep and item["_doc_id"] != pinned_id
            ]
            promoted = (must + rest)[:budget]
            if pinned is not None:
                promoted = [pinned] + promoted
            if [item["_doc_id"] for item in promoted] != [
                item["_doc_id"] for item in results
            ]:
                logger.info(
                    f"[hybrid_search] consensus protection pulled doc(s) "
                    f"{sorted(keep)} forward (pages {[i['page'] for i in must]})"
                    + (f" behind anchor doc={pinned_id}" if pinned_id is not None else "")
                )
            results = promoted

    # A strong reranker score means nothing on its own — this cross-encoder is
    # English-only and scores Chinese chunks in a narrow, noisy band. Record
    # whether either retriever actually ranked each chunk near the top, so the
    # grading gate can require a second opinion.
    endorse_set = set(dense_ids[:GATE_ENDORSE_TOP_N]) | set(sparse_ids[:GATE_ENDORSE_TOP_N])
    for item in results:
        item["endorsed"] = item["_doc_id"] in endorse_set
        item.pop("_doc_id", None)

    logger.debug(
        f"Hybrid search returned {len(results)} chunks for: '{query[:60]}'"
    )

    for i, item in enumerate(results, start=1):
        logger.info(
            f"[hybrid_search][result {i}] "
            f"source={item['source']}, "
            f"page={item['page']}, "
            f"rerank={item['score']:.4f}, "
            f"bm25={item['bm25_score']:.4f}, "
            f"text={item['text'][:1000]!r}"
        )

    return results
