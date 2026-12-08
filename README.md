# 面向中文长文档的 Agentic RAG 问答系统

> 一个能自己判断"该不该查文档、查到的够不够用、不够用怎么办"的检索增强问答系统。
> 针对中文长报告的检索做了三处专门的仲裁设计，并用 150 道中文基准题量化验证。

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4-FF6B35?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![FAISS](https://img.shields.io/badge/FAISS-1.9-4267B2?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)

---

## 这个项目在解决什么

把 PDF 丢给向量库再做问答，在中文长报告上会遇到三个具体问题：

**一、语义检索捞不到精确术语。** 用户问"泊位周转率的计算口径"，向量检索返回的是"停车场运营效率"这类语义相近的段落，而真正写着定义的那一段因为措辞平实、没有语义特征，排名靠后。中文报告的术语密度高，这类漏检很常见。

**二、英文重排器对中文打分失真。** `ms-marco-MiniLM` 是在英文语料上训练的，对中文段落只能给出很窄的分数带（实测 4 到 8 之间挤着几十个块），排序噪声大。它会把 BM25 明确命中的块排到后面，而自己给出的分数并不能说明它更好。

**三、多数 RAG 系统不知道自己没查到。** 检索永远返回 top_k 个块，哪怕全是噪声；生成阶段也无从判断这些材料够不够。结果是模型拿着不相关的上下文硬编答案。

这个项目针对这三点分别做了处理，见下文「三个仲裁机制」。

---

## 实测效果

三份中文行业报告，各 50 道人工出题（含实体、数值、概览、分期四类），单文档隔离评测，`top_k=3`：

| 语料 | 块数 | Hit@1 | Hit@2 | Hit@3 | MRR | 门限命中率 |
|---|---|---|---|---|---|---|
| 城市数字新场景研究报告 2026 | 57 | 80% | 84% | 84% | 0.820 | 94% |
| 中国数字经济发展研究报告 2025 | 59 | 78% | 82% | 82% | 0.800 | 96% |
| 智能网联汽车车联网蓝皮书 2025 | 45 | 84% | 86% | 88% | 0.857 | 96% |

复现方式见「评测」一节。表中数字来自 `evaluation/bench_fix2_*.json`。

> 关于 RAGAs：仓库里保留了 `evaluation/evaluate.py`（英文指标），但它对中文语料的分数参考价值有限，
> 因此不作为质量基线。项目的检索质量以 Hit@k / MRR 为准。

---

## 架构

```
                        ┌──────────────┐
  用户提问 ────────────▶│ route_query  │  这个问题的答案在文档里吗？
                        └──────┬───────┘
                     documents │      │ chitchat / 常识
                    ┌──────────┘      └──────────┐
                    ▼                            │
             ┌─────────────┐                     │
             │  retrieve   │  混合检索 + 三机制   │
             └──────┬──────┘                     │
                    ▼                            │
             ┌─────────────┐                     │
             │grade_docs   │  这些块真的相关吗？ │
             └──────┬──────┘                     │
        ┌───────────┼──────────────┐             │
        │ 相关      │ 不相关        │ 不相关且已重写 │
        ▼           ▼              ▼             │
   ┌─────────┐ ┌──────────┐  ┌──────────┐        │
   │generate │ │ rewrite  │  │web_search│        │
   └────┬────┘ └────┬─────┘  └────┬─────┘        │
        │           │             │              │
        │           └──────┬──────┘              │
        │                  ▼                     │
        │            ┌─────────┐                 │
        └───────────▶│generate │◀────────────────┘
                     └────┬────┘
                          ▼
                 答案 + 来源页码
```

四个节点、三条条件边。两处会**跳过 LLM 调用**：路由判定不需要查文档时直接生成；评分阶段精排分数足够高时跳过逐条判定。这两处是延迟和准确率的取舍点。

---

## 三个仲裁机制

这三段代码在 `vectorstore/store.py`，是本项目区别于通用 RAG 模板的部分。

### 1. BM25 锚点仲裁

双路召回融合、交叉编码器重排之后，再检查一次：BM25 排名第一的块，得分是否 **≥ 2.0**、是否 **领先第二名 1.25 倍**、是否 **拉开 0.25 以上**。三个条件同时满足，就把这块钉在第一位。

这么做的理由是：中文关键词的精确命中，BM25 比英文交叉编码器可靠。当锚点条件满足时，是精排错了，不是 BM25 错了。

还有个细节：答案跨块时，BM25 的第二名往往是锚点自己的相邻块（同一段话被切开的两半），拿它当"竞争对手"会让比值检验永远不通过。所以 `ANCHOR_SKIP_ADJACENT` 会跳过同文档相邻页的候选，去找真正的对手。

### 2. 双检索器共识保护

一个块如果同时出现在向量检索和 BM25 的 Top-N 里，说明两路独立信号都认可它，那么交叉编码器可以调整它的位置，但不能把它挤出最终窗口。

这里有个容易写错的地方：共识保护需要从精排的**原始顺序**重建列表，才能把被挤出 top_k 的块捞回来；而锚点刚刚被提到了第一位。两者直接叠加，锚点会被推回原位，等于白做。

现在的实现是让锚点先钉住，共识保护只在它身后分配剩余席位（`budget = top_k - 1`）。修之前，三份语料的 Hit@1 分别是 78/62/74；修之后是 80/78/84。

### 3. 置信门

每个块会被标记 `endorsed`：它是否进入了任一路检索的前 5 名。评分节点先用精排分数做一次判断——如果最高分够高、且领先第二名够多，就直接跳过 LLM 逐条打分。

跳过的依据不是"模型说它好"，而是"两路检索都把它排得很前，且精排也给出了明显优势"。这样在明显能答的问题上省掉一次 LLM 往返，在把握不足时才请模型逐条判断。

---

## 技术栈

| 层 | 选型 | 说明 |
|---|---|---|
| 流程编排 | LangGraph 0.4 | TypedDict 状态 + 条件边 |
| 向量模型 | BAAI/bge-m3 | 1024 维，中文表现稳定 |
| 稠密检索 | FAISS IndexFlatL2 | 精确检索，10 万块以内够用 |
| 稀疏检索 | BM25Okapi + jieba | 自定义词典 + 停用词过滤 |
| 融合 | RRF（k=60） | 只比名次，不比分数，避免两路分数量纲不可比 |
| 精排 | cross-encoder/ms-marco-MiniLM-L-6-v2 | 20 候选 → 3 块 |
| 生成 | Ollama / llama3.2 | 本地推理，可换任意 LangChain 兼容模型 |
| 联网兜底 | Tavily | 文档失败且重写用尽时启用 |
| 服务 | FastAPI + Streamlit | 界面与逻辑分离，算法层可独立部署 |
| 部署 | Docker Compose | API + UI 两个服务 |

---

## 目录结构

```
.
├── app/
│   ├── agent.py            # LangGraph 状态机：路由、评分、重写、生成
│   ├── api.py              # FastAPI 接口层
│   └── main.py             # Streamlit 界面
├── embeddings/
│   └── embedder.py         # bge-m3 加载与交叉编码器精排
├── ingestion/
│   └── ingest.py           # PDF 解析、切块、写入索引
├── vectorstore/
│   ├── store.py            # 索引构建 + 混合检索 + 三个仲裁机制
│   ├── tokenizer.py        # 中文分词与停用词
│   └── index/              # 持久化索引（自动生成，不入库）
├── evaluation/
│   ├── bench_retrieval.py      # 检索指标（Hit@k / MRR）
│   ├── bench_single_doc.py     # 单文档隔离评测
│   ├── build_qa_*.py           # 题库构建（三份语料）
│   ├── validate_qa.py          # 题库自检
│   ├── check_config_drift.py   # 配置漂移检查（CI 用）
│   └── qa_*.json               # 题库，共 150 题
├── data/                   # PDF 语料（不入库）
├── .github/workflows/
│   ├── ci.yml              # 每次 push：语法、compose、配置漂移、题库结构
│   └── evaluate.yml        # 手动触发：建索引 + RAGAs
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 快速开始

**前置**：Python 3.11+、本地运行的 [Ollama](https://ollama.com)、（可选）[Tavily](https://tavily.com) key。

```bash
# 1. 依赖
pip install -r requirements.txt

# 2. 配置
cp .env.example .env        # 填入 TAVILY_API_KEY

# 3. 模型
ollama pull llama3.2

# 4. 放 PDF 后建索引
python -m ingestion.ingest

# 5. 起服务
uvicorn app.api:app --port 8000 --reload     # 终端 1
streamlit run app/main.py                    # 终端 2
```

打开 http://localhost:8501 。

首次运行会加载 bge-m3（约 2.3GB）。默认只从本地缓存读取，需要联网下载时设 `EMBED_ALLOW_DOWNLOAD=1`。

---

## 配置项

所有开关都通过环境变量控制，`docker-compose.yml` 已全部透传（CI 会检查代码与 compose 是否一致）。

| 变量 | 默认 | 作用 |
|---|---|---|
| `BM25_ANCHOR_SCORE` | 2.0 | 锚点最低 BM25 分数，低于此不算锚点 |
| `BM25_ANCHOR_RATIO` | 1.25 | 锚点相对第二名的倍数要求 |
| `BM25_ANCHOR_MARGIN` | 0.25 | 锚点相对第二名的绝对分差要求 |
| `ANCHOR_SKIP_ADJACENT` | 1 | 跳过相邻块后再选对手 |
| `ANCHOR_NEIGHBOR_PAGES` | 1 | 判定"相邻"的页距 |
| `CONSENSUS_PROTECT` | 1 | 是否启用共识保护 |
| `CONSENSUS_TOP_N` | 2 | 共识保护的 Top-N 范围 |
| `GATE_ENDORSE_TOP_N` | 5 | 判定 endorsed 的排名深度 |
| `RERANK_CONFIDENT_SCORE` | 2.0 | 跳过 LLM 打分的分数下限 |
| `RERANK_CONFIDENT_MARGIN` | 0.0 | 跳过 LLM 打分的领先优势下限 |
| `OLLAMA_MODEL` | llama3.2 | 生成模型 |
| `EMBED_MODEL` | BAAI/bge-m3 | 向量模型 |
| `RERANK_MODEL` | ms-marco-MiniLM-L-6-v2 | 精排模型 |

关掉某个机制做对照实验，直接把对应开关设为 `0` 或极端值即可。

---

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 存活探针 |
| POST | `/ingest` | 上传 PDF 并建索引 |
| POST | `/query` | 提问 |
| GET | `/metrics` | 最近一次 RAGAs 分数 |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "二期覆盖哪些区域？"}'
```

```json
{
  "answer": "二期计划覆盖江南市近郊 3 个区县。",
  "sources": [{"text": "...", "source": "白皮书.pdf", "page": 4}],
  "rewrite_count": 0,
  "used_web": false,
  "latency_ms": 1180
}
```

多轮对话把历史放进 `history` 字段，格式 `[{"role": "user", "content": "..."}]`。

交互式文档在 http://localhost:8000/docs 。

---

## 评测

**单文档隔离**是评测的前提。命中判定只比较页码，多份文档混在一个索引里，`p12` 可能同时存在于三份报告，判定就会串。所以每份文档建独立临时索引：

```bash
python evaluation/bench_single_doc.py \
  --pdf "data/corpus/信通院-中国数字经济发展研究报告2025.pdf" \
  --qa  evaluation/qa_digital2025.json \
  --label digital2025
```

结果写入 `evaluation/bench_<label>.json`。加 `--chunk-size 400` 可以做切块粒度对照，不同粒度用不同索引目录，互不覆盖。

**指标含义**：Hit@1 是金标页排在首位，直接决定答案质量；Hit@3 只要求进前三，衡量"捞到没有"；MRR 兼顾两者。

**改任何阈值都应该三份语料一起跑**。这三份文档的块数和结构不同，单份提升可能意味着另两份退化——本项目就踩过一次：锚点与共识保护的优先级冲突，两份语料各掉 10 和 6 个百分点。

`evaluation/validate_qa.py` 会对题库做四道自检：依据原文逐字可查、答案数字可追溯、页码偏移一致、编号与题型对应。

---

## CI

`ci.yml` 在每次 push/PR 跑，5 分钟内出结果，不依赖语料：

1. `compileall` 全量语法检查
2. `docker compose config` 校验
3. `check_config_drift.py` —— 比对代码里的 `os.getenv` 与 compose 的 `environment`，捕获"容器里调参无效"这类静默故障
4. 题库结构完整性

`evaluate.yml` 需要 PDF 和模型，改成了手动触发；检测不到语料会明确跳过而不是报错。

---

## 已知限制

- **切块粒度是效果上限**。当前 `chunk_size=800` 对"一页一块"的报告偏粗，压到 400 后两份语料的 Hit@1 各涨 6–8 个百分点，但块数翻倍。默认值仍是 800，因为它在三类文档上更稳。
- **精排模型是英文的**。三机制本质是在给它打补丁。换成中文重排模型（如 bge-reranker）后，锚点和共识保护的价值需要重新评估。
- **概览类问题偏弱**。"整体情况如何"这类需要跨页汇总的题目，命中率明显低于实体和数值类，根因是单块上下文不足，需要多块聚合而不是更好的排序。
- **仅支持 PDF**。DOCX、网页、表格都没做。
- **Ollama 本地推理**，生成速度取决于机器，首次加载模型有数十秒延迟。

---

## 后续

- [ ] 换中文重排模型，重新评估三个机制的必要性
- [ ] 概览类问题走多块聚合路径
- [ ] 扩充语料到 5 份以上，题库到 500 题
- [ ] 流式输出（SSE）
- [ ] DOCX / 网页入库

---

## 许可

本仓库目前未附许可证文件。如需开源使用，请先补充 `LICENSE`。
