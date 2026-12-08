"""
embeddings/embedder.py
──────────────────────
Upgrade from all-MiniLM-L6-v2  →  BAAI/bge-m3
  - State-of-the-art multilingual embedding model (2024/25)
  - Supports dense, sparse, and multi-vector retrieval
  - Ships a cross-encoder reranker for 2-stage retrieval

离线优先加载
────────────
SentenceTransformer / CrossEncoder 用模型 ID（如 "BAAI/bge-m3"）构造时会访问
huggingface.co 核对模型信息（/api/models/...、modules.json、README.md 等）。
网络受限时每个请求等 10s、重试 5 次，一个模型光探测就要 2–4 分钟，于是出现
「上传 PDF 后前端 120s 超时」这种看不出原因的 httpx.ReadTimeout。

对策：模型已完整缓存时，直接把仓库 ID 解析成快照目录，并在 import
sentence_transformers 之前打开离线开关。注意 huggingface_hub 是在 import
时读取 HF_HUB_OFFLINE 的，所以环境变量必须在这一行之前设置好。
"""

from __future__ import annotations
import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

_WEIGHT_FILES = ("pytorch_model.bin", "model.safetensors")


def _hub_cache_dir() -> Path:
    """与 huggingface_hub 默认规则保持一致，避免为了读常量而提前 import。"""
    if os.getenv("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.getenv("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    if os.name == "nt" and os.getenv("USERPROFILE"):
        return Path(os.environ["USERPROFILE"]) / ".cache" / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _local_snapshot(repo_id: str) -> Optional[Path]:
    """
    Return the local snapshot directory for repo_id, or None.

    只认同时含 config.json 与权重文件的快照 —— HF 缓存里常常残留只下载了
    model.safetensors 而不含 config.json 的半成品快照，拿去加载会失败。
    """
    repo_dir = _hub_cache_dir() / ("models--" + repo_id.replace("/", "--"))
    if not repo_dir.is_dir():
        return None
    candidates = [
        snap
        for snap in repo_dir.glob("snapshots/*")
        if snap.is_dir()
        and (snap / "config.json").is_file()
        and any((snap / name).is_file() for name in _WEIGHT_FILES)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "32"))
_ALLOW_DOWNLOAD = os.getenv("EMBED_ALLOW_DOWNLOAD", "0").lower() in ("1", "true", "yes")

_LOCAL_SNAPSHOTS = {
    name: _local_snapshot(name) for name in (EMBED_MODEL, RERANK_MODEL)
}

if not _ALLOW_DOWNLOAD and all(_LOCAL_SNAPSHOTS.values()):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from loguru import logger  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402


def _load(cls, repo_id: str, label: str):
    """优先用本地快照目录加载；无缓存时才回退到联网下载。"""
    snapshot = _LOCAL_SNAPSHOTS.get(repo_id)

    if snapshot is not None and not _ALLOW_DOWNLOAD:
        logger.info(f"Loading {label} from local snapshot: {snapshot}")
        return cls(str(snapshot), local_files_only=True)

    logger.warning(
        f"{label} 本地无完整缓存，将从 Hugging Face 下载：{repo_id}。"
        f"首次较慢（bge-m3 约 2.2 GB），下载完成后即可离线运行。"
    )
    return cls(repo_id)


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Singleton: loads once, reused across all requests."""
    return _load(SentenceTransformer, EMBED_MODEL, "embedding model")


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Singleton cross-encoder reranker."""
    return _load(CrossEncoder, RERANK_MODEL, "reranker")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of strings → list of float vectors."""
    model = get_embedder()
    vectors = model.encode(
        texts,
        batch_size=_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]


def rerank_with_indices(
    query: str,
    chunks: List[str],
    top_n: int = 5,
) -> List[Tuple[int, str, float]]:
    """
    Rerank and return ``(original_index, chunk, score)``.

    The index is carried through so callers never have to recover a chunk's
    position with ``list.index(text)`` — that lookup silently returns the first
    match when two chunks happen to have identical text, which misaligns ids.
    """
    reranker = get_reranker()
    pairs    = [(query, chunk) for chunk in chunks]
    scores   = reranker.predict(pairs)

    ranked = sorted(
        (
            (idx, chunk, float(score))
            for idx, (chunk, score) in enumerate(zip(chunks, scores))
        ),
        key=lambda item: item[2],
        reverse=True,
    )[:top_n]
    logger.debug(
        f"Reranker scores: {[round(score, 3) for _, _, score in ranked]}"
    )
    return ranked


def rerank_with_scores(
    query: str,
    chunks: List[str],
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """Return reranked chunks together with their cross-encoder scores."""
    return [
        (chunk, score)
        for _idx, chunk, score in rerank_with_indices(query, chunks, top_n=top_n)
    ]


def rerank(query: str, chunks: List[str], top_n: int = 5) -> List[str]:
    """Return reranked chunks sorted by relevance, highest first."""
    return [
        chunk
        for _idx, chunk, _score in rerank_with_indices(query, chunks, top_n=top_n)
    ]
