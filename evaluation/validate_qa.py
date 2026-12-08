# -*- coding: utf-8 -*-
"""题库质量校验：evidence 逐字落页 + 答案数字可查 + 编号/分布检查。

用法：
    python evaluation/validate_qa.py                 # 校验全部题库
    python evaluation/validate_qa.py qa_digital2025  # 只校验一份
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_OF = {
    "qa_scene2026": "evaluation/_scene2026_raw.txt",
    "qa_digital2025": "evaluation/_digital2025_raw.txt",
    "qa_v2x2025": "evaluation/_v2x2025_raw.txt",
}
OFFSET = {"qa_scene2026": 6, "qa_digital2025": 6, "qa_v2x2025": 5}
PREFIX = {"实体类": "E", "数值类": "N", "概览类": "O", "阶段类": "S"}
ORDER = ["实体类", "数值类", "概览类", "阶段类"]


def load_pages(raw):
    blocks = {}
    txt = (ROOT.parent / raw).read_text(encoding="utf-8")
    for m in re.finditer(r"===== PAGE (\d+) =====(.*?)(?====== PAGE |\Z)", txt, re.S):
        blocks[int(m.group(1))] = re.sub(r"\s+", "", m.group(2))
    return blocks


def check(name):
    doc = json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))
    blocks = load_pages(RAW_OF[name])
    items = doc["items"]
    off = OFFSET[name]
    issues = []

    for rec in items:
        pid = rec["id"]
        page = rec["pdf_page"]
        pages = set(rec.get("evidence_pages") or [page])

        # 1) evidence 逐字落页
        norm = re.sub(r"\s+", "", rec["evidence"])
        if not any(norm in blocks.get(p, "") for p in pages):
            hit = [p for p, v in blocks.items() if norm in v]
            issues.append((pid, "evidence 不在标注页", f"标注{pages} 实际{hit}"))

        # 2) 答案中的数字须在标注页可查
        merged = "".join(blocks.get(p, "") for p in pages)
        nums = re.findall(r"\d+(?:\.\d+)?", rec["answer"])
        missing = [n for n in nums if n not in merged]
        if missing:
            issues.append((pid, "答案数字不在标注页", f"缺失{missing}"))

        # 3) 印刷页码一致性
        expect = page - off if page > off else None
        if rec.get("printed_page") != expect:
            issues.append(
                (pid, "printed_page 不符", f"记录{rec.get('printed_page')} 应为{expect}")
            )

    # 4) 编号与前缀一致性
    seq = {}
    for rec in items:
        pre = PREFIX.get(rec["type"])
        seq[pre] = seq.get(pre, 0) + 1
        want = "%s%02d" % (pre, seq[pre])
        if rec["id"] != want:
            issues.append((rec["id"], "编号与类型前缀不符", want))

    dist = {t: sum(1 for i in items if i["type"] == t) for t in ORDER}
    print(f"\n{'=' * 62}")
    print(f"{name}  |  {len(items)} 题  |  {dist}")
    print("=" * 62)
    if not issues:
        print("  全部通过：evidence 落页、答案数字可查、印刷页码、编号规则")
    else:
        for pid, kind, detail in issues:
            print(f"  [{pid}] {kind}: {detail}")
    return len(issues)


def main():
    targets = sys.argv[1:] or list(RAW_OF.keys())
    total = 0
    for t in targets:
        total += check(t)
    print(f"\n合计问题数：{total}")


if __name__ == "__main__":
    main()
