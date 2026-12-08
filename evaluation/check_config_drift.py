"""
evaluation/check_config_drift.py
────────────────────────────────
配置漂移检查：代码里读的开关，`docker-compose.yml` 有没有真的传进去。

为什么需要
    容器部署时，代码用 `os.getenv("X", default)` 读开关；如果 compose 的
    `environment` 没写这项，容器里 `export X=...` 不会生效，调参静默失效，
    而日志看起来一切正常。这类问题排查成本极高，适合交给 CI 自动发现。

检查三个方向
    1. 代码里存在、compose 必须传的算法开关 → 缺失即失败
    2. 代码里存在、可选的模型/运维开关 → 缺失只提示
    3. compose 传了、代码里没人读 → 提示可能是改名残留

零依赖：只解析 `ast` 与文本，不 import 项目模块，CI 里不需要装 faiss/torch。

用法
    python evaluation/check_config_drift.py
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ROOT / "docker-compose.yml"
SCAN_DIRS = ("app", "embeddings", "ingestion", "vectorstore", "evaluation")

# 影响检索/生成结果、部署时真的可能要调的参数。缺一个就意味着容器里调它无效。
REQUIRED = {
    "BM25_ANCHOR_SCORE",
    "BM25_ANCHOR_RATIO",
    "BM25_ANCHOR_MARGIN",
    "CONSENSUS_PROTECT",
    "CONSENSUS_TOP_N",
    "ANCHOR_SKIP_ADJACENT",
    "ANCHOR_NEIGHBOR_PAGES",
    "GATE_ENDORSE_TOP_N",
    "RERANK_CONFIDENT_SCORE",
    "RERANK_CONFIDENT_MARGIN",
}

# 有合理默认值、不传也安全（模型名、批大小、可选外部服务）。
OPTIONAL = {
    "EMBED_MODEL",
    "RERANK_MODEL",
    "EMBED_BATCH_SIZE",
    "EMBED_ALLOW_DOWNLOAD",
    "JIEBA_USER_DICT",
    "WARMUP_ON_START",
    "INGEST_TIMEOUT",
    "OLLAMA_MODEL",
    "OLLAMA_BASE_URL",
    "TAVILY_API_KEY",
    "API_BASE",
}

# 进程环境自带或由运行时注入，不属于项目配置。
IGNORED = {
    "HF_HUB_CACHE",
    "HF_HOME",
    "USERPROFILE",
    "HOME",
    "PATH",
}


def code_environment() -> dict:
    """扫描源码，返回 {开关名: 出现位置} 与 {开关名: 默认值}。

    除了直接调用 `os.getenv("X")`，也识别项目自己的 `_flag("X")` 布尔包装
    （store.py 用它读 CONSENSUS_PROTECT 这类开关），否则位置会错标到评测脚本上。
    """
    names: dict[str, str] = {}
    defaults: dict[str, str] = {}
    for folder in SCAN_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError) as exc:
                print(f"  跳过无法解析的文件 {path}: {exc}")
                continue
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_getenv = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "getenv"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "os"
                )
                is_flag = isinstance(func, ast.Name) and func.id == "_flag"
                if not (is_getenv or is_flag):
                    continue
                if not node.args or not isinstance(node.args[0], ast.Constant):
                    continue
                key = str(node.args[0].value)
                location = str(path.relative_to(ROOT))
                # 同一开关可能在多个文件出现，优先保留非 evaluation/ 的位置，
                # 那才是运行时真正生效的那处。
                if key not in names or (
                    names[key].startswith("evaluation")
                    and not location.startswith("evaluation")
                ):
                    names[key] = location
                if len(node.args) > 1 and key not in defaults:
                    arg = node.args[1]
                    if isinstance(arg, ast.Constant):
                        defaults[key] = repr(arg.value)
    return names, defaults


def compose_environment(service: str = "api") -> set:
    """从 compose 文本里取某个 service 的 environment 键（不依赖 pyyaml）。

    只匹配 `- KEY=value` 这种列表写法；ports / volumes 的条目不带 `KEY=`，
    因此不会被误收。
    """
    if not COMPOSE.exists():
        raise SystemExit(f"找不到 {COMPOSE}")
    keys: set[str] = set()
    current = None
    for line in COMPOSE.read_text(encoding="utf-8").splitlines():
        header = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if header:
            current = header.group(1)
            continue
        item = re.match(r"^\s+-\s*([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
        if item and current == service:
            keys.add(item.group(1))
    return keys


def main() -> int:
    names, defaults = code_environment()
    passed = compose_environment("api")

    print("=" * 68)
    print("配置漂移检查  docker-compose.yml → api 服务")
    print("=" * 68)
    print(f"  代码中读取的开关 : {len(names)} 项")
    print(f"  compose 已传递   : {len(passed)} 项")
    print("-" * 68)

    failures: list[str] = []

    missing_required = sorted(k for k in REQUIRED if k in names and k not in passed)
    stale_required = sorted(k for k in REQUIRED if k not in names and k not in IGNORED)

    if missing_required:
        for key in missing_required:
            where = names[key]
            default = defaults.get(key, "(无默认值)")
            print(f"  [缺失] {key:<24} 读取于 {where}，默认 {default}")
            failures.append(key)
    else:
        print("  [通过] 算法开关全部已由 compose 传递")

    for key in sorted(OPTIONAL):
        if key in names and key not in passed:
            print(f"  [可选] {key:<24} 未传，使用代码默认 {defaults.get(key, '(无)')}")

    if stale_required:
        for key in stale_required:
            print(f"  [过期] {key:<24} 检查清单里有，代码中已无人读取")

    unused = sorted(k for k in passed if k not in names and k not in IGNORED)
    if unused:
        for key in unused:
            print(f"  [冗余] {key:<24} compose 传了，但代码里没有 os.getenv 读取")
        print("         ↑ 可能是改名残留，建议核对")

    print("-" * 68)
    if failures:
        print(f"FAIL：{len(failures)} 个必需开关未传入容器 → {', '.join(failures)}")
        return 1
    print("PASS：配置无漂移")
    return 0


if __name__ == "__main__":
    sys.exit(main())
