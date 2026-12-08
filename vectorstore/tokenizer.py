"""Shared Chinese/English tokenizer for BM25 indexing and querying."""

from __future__ import annotations

import logging
import os
import threading
import unicodedata
from pathlib import Path

import jieba
from loguru import logger


# Increment this whenever tokenization semantics change. Persisted BM25 indexes
# carrying another version must be rebuilt so documents and queries use the same
# vocabulary.
BM25_TOKENIZER_VERSION = "jieba-search-v3-stopwords"

_initialized = False
_init_lock = threading.Lock()

# Generic function words and high-frequency labels add noise to BM25. Keep
# domain-bearing terms such as "停车", "泊位", "收费", "违规" and "应急".
_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "有", "为", "由",
    "对", "将", "把", "被", "这", "那", "哪", "哪个", "哪些", "什么",
    "怎么", "如何", "多少", "谁", "进行", "可以", "相关",
    "项目", "单位", "本单位", "系统", "平台",
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "and",
    "or", "for", "in", "on", "at", "by", "with", "what", "who",
    "which", "when", "where", "how", "does", "do", "did",
}


def _initialize_jieba() -> None:
    """Initialize jieba once and optionally load a domain dictionary."""
    global _initialized

    if _initialized:
        return

    with _init_lock:
        if _initialized:
            return

        jieba.setLogLevel(logging.WARNING)

        user_dict = os.getenv("JIEBA_USER_DICT", "").strip()
        if user_dict:
            dict_path = Path(user_dict)
            if dict_path.is_file():
                jieba.load_userdict(str(dict_path))
                logger.info(f"Loaded jieba user dictionary: {dict_path}")
            else:
                logger.warning(
                    f"JIEBA_USER_DICT does not exist or is not a file: {dict_path}"
                )

        _initialized = True


def _is_meaningful_token(token: str) -> bool:
    """Keep words and numbers, while dropping whitespace and punctuation."""
    token = token.strip()
    return bool(token) and any(char.isalnum() for char in token)


def tokenize(text: str) -> list[str]:
    """
    Tokenize Chinese and English text for BM25.

    - NFKC normalization converts full-width characters to their common form.
    - casefold() makes English matching case-insensitive.
    - ``lcut_for_search`` emits both full words and useful sub-words, improving
      recall for compound Chinese terms such as "停车管理系统".
    """
    if not text or not text.strip():
        return []

    _initialize_jieba()
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = jieba.lcut_for_search(normalized, HMM=True)
    return [
        token.strip()
        for token in tokens
        if _is_meaningful_token(token) and token.strip() not in _STOPWORDS
    ]