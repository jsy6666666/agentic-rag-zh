"""
app/agent.py
────────────
Corrective RAG Agent built with LangGraph 0.4+

Graph nodes
───────────
  route_query      → decides: use documents OR answer from LLM knowledge
  retrieve         → hybrid FAISS+BM25 search + cross-encoder rerank
  grade_documents  → LLM judges if retrieved chunks are relevant
  rewrite_query    → rewrites query if grading failed (Corrective RAG loop)
  generate         → produces final answer with citations
  web_search       → Tavily fallback when docs fail after rewrite

State machine
─────────────
  route_query
      ├─→ "documents"  → retrieve → grade_documents
      │                     ├─→ "generate"     → generate → END
      │                     └─→ "rewrite"      → rewrite_query → retrieve (loop, max 2x)
      │                           └─→ "web_search" (after 2 rewrites) → generate → END
      └─→ "llm_only"   → generate → END
"""

from __future__ import annotations
import os
import re
from typing import Any, Dict, List, Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from loguru import logger
import time

from vectorstore.store import hybrid_search

load_dotenv()

# ── LLM (local Ollama — swap to any LangChain-compatible model) ───────────────

LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

llm = ChatOllama(
    model=LLM_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=0.1,
    client_kwargs={"trust_env": False},
)


# ── Web search fallback (free Tavily key at tavily.com) ──────────────────────
web_search_tool = TavilySearchResults(
    max_results=3,
    tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
)

MAX_REWRITES = 2   # prevent infinite loops
RERANK_CONFIDENT_SCORE = float(os.getenv("RERANK_CONFIDENT_SCORE", "2.0"))
# The reranker emits unnormalised logits. A secondary margin guard: the top
# chunk must lead the runner-up by this much. Default 0 disables it — measured
# on the 50-question set it does not separate correct from incorrect retrieval,
# so endorsement (see below) is what actually gates grading.
RERANK_CONFIDENT_MARGIN = float(os.getenv("RERANK_CONFIDENT_MARGIN", "0.0"))
RERANK_FALLBACK_TOP_N = 2
ENTITY_QUESTION_MARKERS = (
    "谁", "哪个单位", "哪家单位", "什么单位", "由谁", "牵头单位",
)


# ── Agent state ──────────────────────────────────────────────────────────────

class _AgentStateRequired(TypedDict):
    messages:      Annotated[List[BaseMessage], add_messages]   # full conversation history
    query:         str
    rewrite_count: int
    context:       List[Dict[str, Any]]   # retrieved chunk dicts from hybrid_search
    web_results:   List[str]
    answer:        str

class AgentState(_AgentStateRequired, total=False):
    """LangGraph state — _route and _grade are injected by nodes, not part of initial state."""
    _route: str   # 'documents' | 'llm_only'
    _grade: str   # 'generate' | 'rewrite'


# ── Node helpers ─────────────────────────────────────────────────────────────

def _last_human_query(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return state.get("query") or ""  # type: ignore[union-attr]


# ── Nodes ────────────────────────────────────────────────────────────────────

def route_query(state: AgentState) -> AgentState:
    """
    Ask LLM whether the question needs document retrieval.
    Returns updated state; routing decision is in 'query' metadata.
    """
    query = _last_human_query(state)
    prompt = (
        "You are a routing assistant. Given the user question below, decide:\n"
        "- Reply 'documents' if the answer likely requires looking up specific documents.\n"
        "- Reply 'llm_only' if it's general knowledge you can answer without documents.\n\n"
        f"Question: {query}\n\nReply with exactly one word: documents OR llm_only"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    decision = response.content.strip().lower()
    if "documents" not in decision:
        decision = "llm_only"
    logger.info(f"[route_query] decision='{decision}' for query='{query[:60]}'")
    return {**state, "query": query, "_route": decision}



def retrieve(state: AgentState) -> AgentState:
    """Hybrid search → cross-encoder rerank → store chunks in state."""
    query = state["query"]

    # Broad overview questions need more chunks for better topic coverage.
    overview_keywords = [
        "主要讨论", "主要内容", "主要讲什么", "概括一下",
        "总结一下", "文件讲什么", "文档讲什么",
        "总体介绍", "整体介绍", "介绍一下这个文件",
    ]

    is_overview = any(keyword in query for keyword in overview_keywords)
    top_k = 10 if is_overview else 3

    logger.info(
        f"[retrieve] overview={is_overview}, requested top_k={top_k}"
    )

    results = hybrid_search(query, top_k=top_k)

    logger.info(f"[retrieve] got {len(results)} chunks")
    return {**state, "context": results}

def _chunk_score(chunk: Dict[str, Any]) -> float:
    """Read a reranker score without letting malformed metadata break grading."""
    try:
        return float(chunk.get("score", float("-inf")))
    except (TypeError, ValueError):
        return float("-inf")


def grade_documents(state: AgentState) -> AgentState:
    """
    Grade retrieved chunks for direct relevance to the query.
    Only retain chunks that provide evidence needed to answer the question.
    """

    query = state["query"]
    context = state.get("context") or []

    # Broad questions need coverage of the document's main topics.
    overview_keywords = [
        "主要讨论", "主要内容", "主要讲什么", "概括一下",
        "总结一下", "文件讲什么", "文档讲什么",
        "总体介绍", "整体介绍", "介绍一下这个文件",
    ]

    if any(keyword in query for keyword in overview_keywords):
        logger.info(
            f"[grade_documents] overview question detected; "
            f"keeping {len(context)} retrieved chunks"
        )
        return {
            **state,
            "context": context,
            "_grade": "generate",
        }

    # A strong reranker score is a deterministic signal that the retrieved
    # document is relevant. Do not let a small judge model discard the correct
    # top result and route the question to web search.
    scored_context = [
        chunk for chunk in context if _chunk_score(chunk) > float("-inf")
    ]
    ranked_scores = sorted(
        (_chunk_score(chunk) for chunk in scored_context), reverse=True
    )
    top_score = ranked_scores[0] if ranked_scores else float("-inf")
    # How far the best chunk leads the runner-up. Kept as an optional extra
    # guard; on the current corpus it does not separate right from wrong.
    margin = (
        top_score - ranked_scores[1] if len(ranked_scores) > 1 else float("inf")
    )
    # The chunk we are about to lead with. hybrid_search marks it `endorsed`
    # when either retriever actually ranked it near the top. An unendorsed lead
    # is usually an attractor chunk (a summary page that merely shares the
    # question's vocabulary), so its reranker score must not silence grading.
    lead = context[0] if context else None
    lead_endorsed = bool(lead.get("endorsed", True)) if lead else False
    if (
        top_score >= RERANK_CONFIDENT_SCORE
        and margin >= RERANK_CONFIDENT_MARGIN
        and lead_endorsed
    ):
        keep_n = (
            1
            if any(marker in query for marker in ENTITY_QUESTION_MARKERS)
            else RERANK_FALLBACK_TOP_N
        )
        eligible = [
            chunk
            for chunk in context
            if _chunk_score(chunk) >= RERANK_CONFIDENT_SCORE
        ]
        # The lead chunk keeps its slot: it is the one the anchor rule or the
        # consensus guard pulled forward, so two independent signals already
        # vouch for it. The follower has to earn its slot the same way — its
        # order comes from the cross-encoder alone, and on Chinese text that
        # ordering is noise (score/length correlation r=0.003). No backfill:
        # if the runner-up is unendorsed, keep one chunk rather than reaching
        # further down the list for a worse one.
        confident_context = eligible[:1]
        for chunk in eligible[1:keep_n]:
            if chunk.get("endorsed", True):
                confident_context.append(chunk)
        logger.warning(
            f"[grade_documents] high reranker confidence "
            f"(top_score={top_score:.4f}, margin={margin:.4f}, "
            f"endorsed={lead_endorsed}); skipping LLM grading and keeping "
            f"{len(confident_context)} chunk(s)"
        )
        return {
            **state,
            "context": confident_context,
            "_grade": "generate",
        }

    logger.info(
        f"[grade_documents] gate open (top_score={top_score:.4f}, "
        f"margin={margin:.4f}, endorsed={lead_endorsed}); "
        f"running per-chunk LLM grading"
    )

    relevant = []

    for chunk in context:
        prompt = (
            "You are a document relevance evaluator for a Chinese knowledge base.\n"
            "Determine whether the document is useful for answering the question.\n"
            "Answer yes if the document contains relevant facts, explanations, "
            "examples, or background information that helps answer the question.\n"
            "For broad questions such as 'What is this document mainly about?', "
            "answer yes if the document describes the topic, purpose, architecture, "
            "functions, rules, or operation of the subject.\n"
            "Answer no only if the document is clearly unrelated to the question "
            "or provides no useful information.\n"
            "The question and document may be in Chinese or English.\n"
            "Return exactly one word: yes or no.\n\n"
            f"Question:\n{query}\n\n"
            f"Document:\n{chunk['text']}"
        )

        resp = llm.invoke([HumanMessage(content=prompt)])
        decision = str(resp.content).strip().lower().rstrip(".")

        logger.info(
            f"[grade_documents] decision={decision!r}, "
            f"query={query!r}"
        )

        if decision == "yes":
            relevant.append(chunk)

    logger.info(
        f"[grade_documents] {len(relevant)}/{len(context)} chunks relevant"
    )

    if relevant:
        return {
            **state,
            "context": relevant,
            "_grade": "generate",
        }

    return {
        **state,
        "context": [],
        "_grade": "rewrite",
    }



def rewrite_query(state: AgentState) -> AgentState:
    """Corrective RAG: rewrite the query to improve retrieval."""
    query = state["query"]
    prompt = (
        f"The following question didn't retrieve useful documents:\n{query}\n\n"
        "Rewrite it to be more specific and likely to match technical documentation. "
        "Return only the rewritten question, nothing else."
    )
    response      = llm.invoke([HumanMessage(content=prompt)])
    new_query     = str(response.content).strip()
    rewrite_count = int(state.get("rewrite_count") or 0) + 1  # type: ignore[union-attr]
    logger.info(f"[rewrite_query] attempt {rewrite_count}: '{new_query[:80]}'")
    return {**state, "query": new_query, "rewrite_count": rewrite_count}


def web_search(state: AgentState) -> AgentState:
    """Tavily web search as last-resort fallback."""
    query   = state["query"]
    results = web_search_tool.invoke(query)
    snippets = [r["content"] for r in results if "content" in r]
    logger.info(f"[web_search] got {len(snippets)} web results")
    return {**state, "web_results": snippets}


def generate(state: AgentState) -> AgentState:
    """
    Final generation node — synthesises answer from context + conversation history.
    Adds citations (source + page) when using document context.
    """
    query:       str                    = state["query"]
    context:     List[Dict[str, Any]]  = state.get("context") or []       # type: ignore[assignment]
    web_results: List[str]             = state.get("web_results") or []    # type: ignore[assignment]
    history:     List[BaseMessage]     = state.get("messages") or []       # type: ignore[assignment]

    # Build context block
    if context:
        ctx_block = "\n\n".join(
            f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}"
            for c in context
        )
        source_note = (
            "Do not include source citations or page numbers in the answer. "
            "The API and UI display verified sources separately."
        )
    elif web_results:
        ctx_block   = "\n\n".join(web_results)
        source_note = (
            "These results come from a live web search, not from the uploaded "
            "documents. State clearly that the answer is based on web search."
        )
    else:
        ctx_block   = ""
        source_note = (
            "No document or web evidence was retrieved. Do not guess; say that "
            "the available materials do not contain enough information."
        )

    # Conversation history (last 6 turns for context window efficiency)
    history_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in history[-6:]
    )

    system = (
        "You are a precise, helpful Chinese document assistant. "
        "Answer in Chinese when the user's question is in Chinese. "
        "Use only the provided context when document context is available. "
        "Never invent facts that are not supported by the context. "
        "When the question asks for a person, organization, department, or unit, "
        "copy the complete name exactly as it appears in the context. Do not "
        "combine names, paraphrase organization names, or create a new unit name. "
        "Distinguish the lead unit from jointly constructed units: when asked for "
        "the 联合建设单位, answer only the unit introduced by 联合, not the 牵头单位. "
        "When asked for the 牵头单位, answer only the lead unit. "
        "If the exact entity is absent from the context, say it is not found. "
        "Answer the user's exact question directly. Do not list unrelated "
        "modules, architecture, background, or other sections merely because "
        "they appear in the retrieved context. Keep factual answers concise "
        "unless the user asks for a detailed explanation. "
        "For broad questions asking what a document is mainly about, "
        "summarize the main subject and the major topics covered by the "
        "provided context, rather than mentioning only one narrow topic. "
        "If the provided context is insufficient for a complete answer, "
        "state clearly what is missing. "
        "Do not include source citations, source labels, or page numbers in "
        "the answer; the system appends verified references. "
        f"{source_note}"
    )

    user_prompt = (
        f"Conversation so far:\n{history_text}\n\n"
        f"Context:\n{ctx_block}\n\n"
        f"Question: {query}"
    )

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user_prompt),
    ])
    answer = str(response.content).strip()

    if context:
        # Never trust model-generated page numbers. Strip any citation it added;
        # verified sources are returned separately through the API response.
        answer = re.sub(
            r"\[Source:[^\]]*\]",
            "",
            answer,
            flags=re.IGNORECASE,
        )
        answer = re.sub(
            r"(?im)^\s*\[(?:参考|來源|来源|Sources?)\]\s*$",
            "",
            answer,
        )
        answer = re.sub(
            r"[\(（]\s*(?:来源|來源|source)\s*[:：][^\)）]*[\)）]",
            "",
            answer,
            flags=re.IGNORECASE,
        ).strip()

        if any(marker in query for marker in ENTITY_QUESTION_MARKERS):
            # Normalise a leading "联合建设单位：X" down to the unit name.
            # Entity naming itself is enforced by the prompt, not by rewriting
            # the answer here — a pattern-based patch only fits the sentence it
            # was written for and can corrupt an answer that was already right.
            answer = re.sub(r"^\s*联合\s*", "", answer)

    logger.info(f"[generate] answer length={len(answer)} chars")
    return {
        **state,
        "answer":   answer,
        "messages": state["messages"] + [AIMessage(content=answer)],
    }


# ── Conditional edges ─────────────────────────────────────────────────────────

def route_after_routing(state: AgentState) -> Literal["retrieve", "generate"]:
    return "retrieve" if state.get("_route") == "documents" else "generate"  # type: ignore[union-attr]


def route_after_grading(state: AgentState) -> Literal["generate", "rewrite_query", "web_search"]:
    grade = state.get("_grade") or "generate"                               # type: ignore[union-attr]
    if grade == "generate":
        return "generate"
    # After MAX_REWRITES failed attempts, fall through to web search
    if int(state.get("rewrite_count") or 0) >= MAX_REWRITES:               # type: ignore[union-attr]
        return "web_search"
    return "rewrite_query"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("route_query",     route_query)
    g.add_node("retrieve",        retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("rewrite_query",   rewrite_query)
    g.add_node("web_search",      web_search)
    g.add_node("generate",        generate)

    g.set_entry_point("route_query")

    g.add_conditional_edges("route_query",     route_after_routing,
                            {"retrieve": "retrieve", "generate": "generate"})
    g.add_edge("retrieve",         "grade_documents")
    g.add_conditional_edges("grade_documents", route_after_grading,
                            {"generate": "generate",
                             "rewrite_query": "rewrite_query",
                             "web_search": "web_search"})
    g.add_edge("rewrite_query",    "retrieve")
    g.add_edge("web_search",       "generate")
    g.add_edge("generate",         END)

    return g.compile()


# Singleton compiled graph
rag_agent = build_graph()


# ── Public interface ──────────────────────────────────────────────────────────

def ask(query: str, history: Optional[List[BaseMessage]] = None) -> Dict[str, Any]:
    """
    Main entry point. Call from FastAPI or Streamlit.
    Returns {"answer": str, "sources": list, "rewrite_count": int}
    """
    messages = (history or []) + [HumanMessage(content=query)]
    initial_state: AgentState = {
        "messages":      messages,
        "query":         query,
        "rewrite_count": 0,
        "context":       [],
        "web_results":   [],
        "answer":        "",
    }
    final_state: Dict[str, Any] = rag_agent.invoke(initial_state)
    return {
        "answer":        final_state.get("answer", ""),
        "sources":       final_state.get("context", []),
        "rewrite_count": final_state.get("rewrite_count", 0),
        "used_web":      bool(final_state.get("web_results")),
    }
