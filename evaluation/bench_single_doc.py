"""
evaluation/bench_single_doc.py
──────────────────────────────
单文档隔离评测：只把一份 PDF 建成临时索引，跑这份文档自己的题库。

为什么要隔离
    `bench_retrieval.py` 判定命中时只比较页码（不比文档名）。多文档混在一个
    索引里，p12 可能同时存在于三份报告，命中判断就会串。单文档索引保证
    题库里的金标页码与召回块一一对应。

    索引写在 working/_idx/<stem>/，不碰 vectorstore/index/，主索引不受影响。

用法
    python evaluation/bench_single_doc.py \
        --pdf data/corpus/信通院-中国数字经济发展研究报告2025.pdf \
        --qa  evaluation/qa_digital2025.json \
        --label digital2025

    --rebuild   强制重建临时索引
    --top-k     覆盖 top_k（默认 3，与线上一致）

切块参数与 ingestion/ingest.py 完全一致（800 / 150 / 丢弃 <30 字），
所以块边界与生产索引同构。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_community.document_loaders import PyPDFLoader      # noqa: E402
from langchain.text_splitter import RecursiveCharacterTextSplitter  # noqa: E402
from loguru import logger                                          # noqa: E402

import vectorstore.store as store                                  # noqa: E402

CHUNK_SIZE = 800          # keep in sync with ingestion/ingest.py
CHUNK_OVERLAP = 150
MIN_CHUNK = 30


def redirect_store(idx_dir: Path) -> None:
    """把 store 模块的索引路径指到临时目录（只影响本进程）。"""
    idx_dir.mkdir(parents=True, exist_ok=True)
    store.STORE_DIR = idx_dir
    store.FAISS_PATH = idx_dir / "faiss.index"
    store.META_PATH = idx_dir / "metadata.pkl"
    store.BM25_PATH = idx_dir / "bm25.pkl"
    store._invalidate_index_cache()


def load_one_pdf(pdf: Path, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """按 ingestion/ingest.py 的同一套参数切块（尺寸可覆盖，用于粒度实验）。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = PyPDFLoader(str(pdf)).load()
    chunks, metas = [], []
    for doc in docs:
        page = doc.metadata.get("page", 0) + 1
        for chunk in splitter.split_text(doc.page_content):
            if len(chunk.strip()) < MIN_CHUNK:
                continue
            chunks.append(chunk)
            metas.append({"source": pdf.name, "page": page})
    return chunks, metas


def load_bench_module():
    """按文件路径导入 bench_retrieval，保证指标定义完全一致。"""
    path = ROOT / "evaluation" / "bench_retrieval.py"
    spec = importlib.util.spec_from_file_location("_bench_retrieval", path)
    mod = importlib.util.module_from_spec(spec)          # type: ignore[arg-type]
    spec.loader.exec_module(mod)                         # type: ignore[union-attr]
    return mod


def print_report(rep: dict) -> None:
    print("=" * 66)
    print(f"单文档检索评测  [{rep['label']}]   top_k={rep['config']['top_k']}")
    print("=" * 66)
    print(f"  CONSENSUS_PROTECT    = {rep['config']['CONSENSUS_PROTECT']}")
    print(f"  CONSENSUS_TOP_N      = {rep['config']['CONSENSUS_TOP_N']}")
    print(f"  ANCHOR_SKIP_ADJACENT = {rep['config']['ANCHOR_SKIP_ADJACENT']}")
    print(f"  BM25_ANCHOR_SCORE    = {rep['config'].get('BM25_ANCHOR_SCORE', '(default 2.0)')}")
    print("-" * 66)
    print(f"  Hit@1 = {rep['hit_at_1']:>2}/{rep['n']} = {rep['hit_at_1_rate']:.1%}")
    print(f"  Hit@2 = {rep['hit_at_2']:>2}/{rep['n']} = {rep['hit_at_2_rate']:.1%}  ← 门限只保留 2 块")
    print(f"  Hit@3 = {rep['hit_at_3']:>2}/{rep['n']} = {rep['hit_at_3_rate']:.1%}")
    print(f"  MRR   = {rep['mrr']:.4f}")
    print(f"  门限命中(跳过 LLM 打分) = {rep['gate_on']}/{rep['n']} = {rep['gate_on_rate']:.0%}")
    print(f"  用时  = {rep['elapsed_s']}s")
    st = rep["score_stats"]
    print(
        f"  top1 分数: min={st['top_min']} 中位={st['top_median']}  |  "
        f"top1-top2 间隔: min={st['margin_min']} 中位={st['margin_median']} max={st['margin_max']}"
    )
    print("-" * 66)
    for t, total in rep["total_by_type"].items():
        bad = rep["failures_by_type"].get(t, 0)
        print(f"  {t}: 错 {bad}/{total}")
    if rep["failures"]:
        print("-" * 66)
        for f in rep["failures"]:
            print(f"  {f['id']:<4} 金标页={f['gold_pages']} 返回={f['returned_pages']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--qa", required=True)
    ap.add_argument("--label", default="single")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--index-slug", default="")
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pdf = Path(args.pdf)
    qa = Path(args.qa)
    if not pdf.exists():
        raise SystemExit(f"PDF 不存在：{pdf}")
    if not qa.exists():
        raise SystemExit(f"题库不存在：{qa}")

    # faiss 的 FileIOWriter 走 C 层 fopen，Windows 下打不开含中文的路径，
    # 所以临时索引目录用 ASCII 名。slug 只取决于 PDF 本身（与 label 无关），
    # 同一份文档的不同实验共用一个索引，省掉重复 embedding。
    slug = args.index_slug or hashlib.md5(
        f"{pdf.name}|{args.chunk_size}|{args.overlap}".encode("utf-8")
    ).hexdigest()[:8]
    idx_dir = ROOT / "working" / "_idx" / slug
    redirect_store(idx_dir)

    if args.rebuild or not store.FAISS_PATH.exists():
        logger.info(f"[single-doc] 构建临时索引 → {idx_dir}")
        chunks, metas = load_one_pdf(pdf, args.chunk_size, args.overlap)
        logger.info(f"[single-doc] {len(chunks)} 块 / {len(set(m['page'] for m in metas))} 页")
        store.build_index(chunks, metas)
    else:
        logger.info(f"[single-doc] 复用临时索引 → {idx_dir}")

    bench = load_bench_module()
    bench.QA_PATH = qa
    rep = bench.run(args.label, args.top_k)
    rep["config"]["pdf"] = pdf.name
    rep["config"]["qa"] = qa.name
    rep["config"]["BM25_ANCHOR_SCORE"] = __import__("os").getenv("BM25_ANCHOR_SCORE", "2.0")
    rep["index"] = {"chunks": len(store._load_index()[1]), "dir": str(idx_dir)}

    print_report(rep)

    out = Path(args.out) if args.out else ROOT / "evaluation" / f"bench_{args.label.replace('+', '_')}.json"
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 → {out}")


if __name__ == "__main__":
    main()
