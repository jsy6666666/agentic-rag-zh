"""
evaluation/bench_retrieval.py
─────────────────────────────
Retrieval benchmark over evaluation/qa_scene2026.json.

Mirrors exactly what app.agent.retrieve does (top_k=3 for non-overview
questions), so the numbers here match what the user actually experiences.

Usage
─────
    python evaluation/bench_retrieval.py                    # current config
    python evaluation/bench_retrieval.py --label A+B+C      # tag the run
    CONSENSUS_PROTECT=0 python evaluation/bench_retrieval.py --label baseline

Metrics: Hit@1, Hit@3, MRR. A hit means the gold PDF page appears among the
returned chunks. Multi-page items need any one of their evidence pages.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vectorstore.store import hybrid_search          # noqa: E402

QA_PATH = ROOT / "evaluation" / "qa_scene2026.json"
PROD_TOP_K = 3          # keep in sync with app.agent.retrieve


def gold_pages(item: dict) -> set:
    pages = item.get("evidence_pages") or [item["pdf_page"]]
    return set(pages)


def run(label: str, top_k: int = PROD_TOP_K) -> dict:
    data = json.load(open(QA_PATH, encoding="utf-8"))
    items = data["items"]

    hit1 = hit2 = hit3 = 0
    rr_sum = 0.0
    failures = []
    per_type = Counter()
    per_type_total = Counter()
    tops = []
    margins = []
    gate_on = 0
    t0 = time.time()

    for item in items:
        gold = gold_pages(item)
        results = hybrid_search(item["question"], top_k=top_k)
        pages = [r["page"] for r in results]

        scores = sorted((r["score"] for r in results), reverse=True)
        if scores:
            tops.append(scores[0])
        if len(scores) > 1:
            margins.append(round(scores[0] - scores[1], 4))
        if results:
            gate_on += bool(results[0].get("endorsed", True))

        per_type_total[item["type"]] += 1

        rank = next((i for i, p in enumerate(pages, 1) if p in gold), None)
        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= 2:
            hit2 += 1
        if rank is not None and rank <= 3:
            hit3 += 1
        if rank is not None:
            rr_sum += 1.0 / rank
        else:
            per_type[item["type"]] += 1
            failures.append(
                {
                    "id": item["id"],
                    "type": item["type"],
                    "gold_pages": sorted(gold),
                    "returned_pages": pages,
                }
            )

    n = len(items)
    elapsed = time.time() - t0
    margins_sorted = sorted(margins)
    report = {
        "label": label,
        "config": {
            "top_k": top_k,
            "CONSENSUS_PROTECT": os.getenv("CONSENSUS_PROTECT", "1"),
            "CONSENSUS_TOP_N": os.getenv("CONSENSUS_TOP_N", "2"),
            "ANCHOR_SKIP_ADJACENT": os.getenv("ANCHOR_SKIP_ADJACENT", "1"),
            "RERANK_CONFIDENT_SCORE": os.getenv("RERANK_CONFIDENT_SCORE", "2.0"),
            "RERANK_CONFIDENT_MARGIN": os.getenv("RERANK_CONFIDENT_MARGIN", ""),
        },
        "n": n,
        "hit_at_1": hit1,
        "hit_at_1_rate": round(hit1 / n, 4),
        "hit_at_2": hit2,
        "hit_at_2_rate": round(hit2 / n, 4),
        "hit_at_3": hit3,
        "hit_at_3_rate": round(hit3 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "gate_on": gate_on,
        "gate_on_rate": round(gate_on / n, 4),
        "elapsed_s": round(elapsed, 1),
        "failures_by_type": dict(per_type),
        "total_by_type": dict(per_type_total),
        "score_stats": {
            "top_min": round(min(tops), 4) if tops else None,
            "top_median": round(sorted(tops)[len(tops) // 2], 4) if tops else None,
            "margin_min": margins_sorted[0] if margins_sorted else None,
            "margin_p25": margins_sorted[len(margins_sorted) // 4] if margins_sorted else None,
            "margin_median": margins_sorted[len(margins_sorted) // 2] if margins_sorted else None,
            "margin_p75": margins_sorted[3 * len(margins_sorted) // 4] if margins_sorted else None,
            "margin_max": margins_sorted[-1] if margins_sorted else None,
        },
        "failures": failures,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--top-k", type=int, default=PROD_TOP_K)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rep = run(args.label, args.top_k)

    print("=" * 62)
    print(f"检索评测  [{rep['label']}]   top_k={rep['config']['top_k']}")
    print("=" * 62)
    print(f"  CONSENSUS_PROTECT    = {rep['config']['CONSENSUS_PROTECT']}")
    print(f"  ANCHOR_SKIP_ADJACENT = {rep['config']['ANCHOR_SKIP_ADJACENT']}")
    print(f"  CONFIDENT_MARGIN     = {rep['config']['RERANK_CONFIDENT_MARGIN'] or '(未启用)'}")
    print("-" * 62)
    print(f"  Hit@1 = {rep['hit_at_1']:>2}/{rep['n']} = {rep['hit_at_1_rate']:.1%}")
    print(f"  Hit@2 = {rep['hit_at_2']:>2}/{rep['n']} = {rep['hit_at_2_rate']:.1%}  ← 门限只保留 2 块")
    print(f"  Hit@3 = {rep['hit_at_3']:>2}/{rep['n']} = {rep['hit_at_3_rate']:.1%}")
    print(f"  MRR   = {rep['mrr']:.4f}")
    print(f"  门限命中(跳过 LLM 打分) = {rep['gate_on']}/{rep['n']} = {rep['gate_on_rate']:.0%}")
    print(f"  用时  = {rep['elapsed_s']}s")
    st = rep["score_stats"]
    print(
        f"  top1 分数: min={st['top_min']} 中位={st['top_median']}  |  "
        f"top1-top2 间隔: min={st['margin_min']} p25={st['margin_p25']} "
        f"中位={st['margin_median']} p75={st['margin_p75']} max={st['margin_max']}"
    )
    print("-" * 62)
    for t, total in rep["total_by_type"].items():
        bad = rep["failures_by_type"].get(t, 0)
        print(f"  {t}: 错 {bad}/{total}")
    if rep["failures"]:
        print("-" * 62)
        for f in rep["failures"]:
            print(f"  {f['id']:<4} 金标页={f['gold_pages']} 返回={f['returned_pages']}")

    out = args.out or str(ROOT / "evaluation" / f"bench_{args.label.replace('+', '_')}.json")
    Path(out).write_text(
        json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n已保存 → {out}")


if __name__ == "__main__":
    main()
