"""
app/main.py
───────────
Streamlit UI — calls the FastAPI backend at localhost:8000.
Run separately:  streamlit run app/main.py
(Start the API first: uvicorn app.api:app --port 8000)
"""

import os
import time

import httpx
import streamlit as st

# When running via docker-compose the UI container sets API_BASE=http://api:8000
API_BASE = os.getenv("API_BASE", "http://localhost:8000")

# Indexing a document means embedding every chunk on CPU (~0.7 s/chunk).
# The first call also loads bge-m3 (~25 s). 120 s was not enough.
INGEST_TIMEOUT = float(os.getenv("INGEST_TIMEOUT", "600"))

st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Agentic RAG Document Assistant")
st.caption("Hybrid retrieval · Cross-encoder reranking · Corrective RAG · Web fallback")

# ── Sidebar — upload ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload Documents")
    uploaded = st.file_uploader("Choose a PDF", type="pdf")
    if uploaded and st.button("Index Document"):
        t0 = time.time()
        resp = None
        with st.spinner("Ingesting and indexing …"):
            try:
                resp = httpx.post(
                    f"{API_BASE}/ingest",
                    files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
                    timeout=INGEST_TIMEOUT,
                    trust_env=False,
                )
            except httpx.ConnectError:
                st.error("Cannot reach API. Start it with: uvicorn app.api:app --port 8000")
            except httpx.TimeoutException:
                st.error(
                    f"请求超过 {INGEST_TIMEOUT:.0f} 秒仍未返回。服务端可能仍在后台处理，"
                    "稍后可直接提问；若反复超时请查看 API 日志。"
                )
        if resp is not None:
            if resp.status_code == 200:
                data = resp.json()
                added = data.get("added", data.get("chunks", 0))
                st.success(
                    f"新增 {added} 个分块，索引共 {data['chunks']} 个分块"
                    f"（{time.time() - t0:.0f} 秒）· {data['filename']}"
                )
            else:
                try:
                    body = resp.json()
                    err = body.get("detail", body)
                except ValueError:
                    err = resp.text.strip() or "(API 返回了空响应)"
                st.error(f"Error (HTTP {resp.status_code}): {err}")

    st.divider()
    st.header("RAGAs Scores")
    if st.button("Load Latest Scores"):
        resp = httpx.get(f"{API_BASE}/metrics", timeout=10)
        scores = resp.json()
        if "detail" not in scores:
            for k, v in scores.items():
                st.metric(k.replace("_", " ").title(), f"{v:.3f}")
        else:
            st.info(scores["detail"])

# ── Chat history ──────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['source']}** — Page {s['page']}")
        if msg.get("meta"):
            m = msg["meta"]
            cols = st.columns(3)
            cols[0].metric("Latency", f"{m['latency_ms']} ms")
            cols[1].metric("Rewrites", m['rewrite_count'])
            cols[2].metric("Web used", "Yes" if m['used_web'] else "No")

# ── Input ─────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents …"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking …"):
            try:
                resp = httpx.post(
                    f"{API_BASE}/query",
                    json={
                        "question": prompt,
                        "history": [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state.messages[:-1]
                        ],
                    },
                    timeout=120,
                    trust_env=False,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.markdown(data["answer"])

                    if data["sources"]:
                        with st.expander("📚 Sources"):
                            for s in data["sources"]:
                                st.markdown(f"- **{s['source']}** — Page {s['page']}")

                    cols = st.columns(3)
                    cols[0].metric("Latency",   f"{data['latency_ms']} ms")
                    cols[1].metric("Rewrites",  data["rewrite_count"])
                    cols[2].metric("Web used",  "Yes" if data["used_web"] else "No")

                    st.session_state.messages.append({
                        "role":    "assistant",
                        "content": data["answer"],
                        "sources": data["sources"],
                        "meta":    {
                            "latency_ms":    data["latency_ms"],
                            "rewrite_count": data["rewrite_count"],
                            "used_web":      data["used_web"],
                        },
                    })
                else:
                    try:
                        body = resp.json()
                        err = body.get("detail", body)
                    except ValueError:
                        err = resp.text.strip() or "(API 返回了空响应)"

                    st.error(f"API error (HTTP {resp.status_code}): {err}")
            except httpx.ConnectError:
                st.error("Cannot reach API. Start it with: uvicorn app.api:app --port 8000")
