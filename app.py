"""Streamlit front-end for the pandas RAG chatbot.

Run with:
    streamlit run app.py

This is a thin UI layer: all retrieval and generation logic lives in
``src/chatbot.py`` (``OllamaChatbot``).  The app streams the LLM response
token-by-token and renders retrieval-mode badges, source citations and a
sidebar with project info and live statistics.  All inference runs locally
through Ollama — no API key required.
"""
import os
import socket
import sys

import streamlit as st
import pandas as pd

# ── Page config (must be the first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="Pandas RAG Chatbot",
    page_icon="🐼",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, os.path.dirname(__file__))

from config import OLLAMA_BASE_URL, OLLAMA_QA_MODEL, EMBEDDING_MODEL, MAX_HISTORY_TURNS
from src.chatbot import OllamaChatbot, extract_source_url
from src.language import choose_language, t, translate_notices


# ── Ollama availability check ─────────────────────────────────────────────────
def _ollama_running() -> bool:
    """Return True if Ollama is reachable on its configured host/port."""
    try:
        netloc = OLLAMA_BASE_URL.split("//", 1)[-1]
        host = netloc.split(":")[0]
        port = int(netloc.rsplit(":", 1)[-1]) if ":" in netloc else 11434
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


# ── Cached resource loader ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading chatbot (embedding model + vector stores + LLM)...")
def load_chatbot() -> OllamaChatbot:
    return OllamaChatbot()


# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "memory" not in st.session_state:
    st.session_state.memory = []


# ── With Ollama the model writes the answer, without it the app shows retrieval only ──
LLM_AVAILABLE = _ollama_running()


# ── Load resources (cached after first run) ───────────────────────────────────
bot = load_chatbot()
stats = bot.get_stats()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    choose_language()
    st.title("🐼 Pandas RAG Chatbot")
    st.caption(f"Local LLM · Ollama {OLLAMA_QA_MODEL} · Hybrid RAG" if LLM_AVAILABLE else t("Retrieval demo · no language model"))
    st.divider()

    st.markdown(t("**Website:**"))
    st.markdown("[pandas User Guide ↗](https://pandas.pydata.org/docs/user_guide/index.html)")
    st.divider()

    st.markdown(t("**Ollama Status**"))
    if LLM_AVAILABLE:
        st.success(t("Connected · {model}", model=OLLAMA_QA_MODEL))
    else:
        st.info(t("Not connected. The demo shows what the retrieval finds."))
    st.divider()

    # Live statistics
    st.markdown(t("**📊 Statistics**"))
    c1, c2 = st.columns(2)
    c1.metric(t("Pages scraped"), stats["pages_scraped"])
    c2.metric(t("Q&A pairs"), stats["qa_pairs"])
    c3, c4 = st.columns(2)
    c3.metric(t("Doc chunks"), stats["doc_chunks"])
    c4.metric(t("Memory turns"), len(st.session_state.memory) // 2)
    st.divider()

    # Sample questions
    st.markdown(t("**💡 Sample Questions**"))
    sample_questions = [
        "How do I create a DataFrame from a dictionary?",
        "What is the difference between merge and join?",
        "How do I handle missing values in pandas?",
        "How does groupby work in pandas?",
        "How do I filter rows based on a condition?",
        "What is a MultiIndex?",
        "How do I sort a DataFrame?",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True, key=f"s_{q[:20]}"):
            st.session_state.pending_input = q

    st.divider()

    # Dataset sample viewer
    qa_path = "data/processed/qa_dataset_ollama.csv"
    if os.path.exists(qa_path):
        with st.expander(t("📄 View Sample Q&A Pairs")):
            try:
                df = pd.read_csv(qa_path)
                for _, row in df.sample(min(5, len(df))).reset_index(drop=True).iterrows():
                    st.markdown(f"**Q:** {row['question']}")
                    a = str(row["answer"])
                    st.caption(f"A: {a[:200]}{'...' if len(a) > 200 else ''}")
                    st.divider()
            except Exception as e:
                st.error(t("Could not load Q&A file: {error}", error=e))

    st.divider()

    with st.expander(t("ℹ️ About")):
        st.markdown(t("""
**Hybrid Retrieval:**
1. Searches the Q&A store first (semantic relevance score).
2. Falls back to full document search if no confident match is found.
3. The LLM synthesises the final answer from the retrieved context.

**Models:**
- LLM: Ollama {model}
- Embeddings: {embeddings}

**Vector DB:** ChromaDB (2 collections: pandas_qa, pandas_docs)
        """, model=OLLAMA_QA_MODEL, embeddings=EMBEDDING_MODEL))

    st.divider()
    if st.button(t("🗑️ Clear Chat"), use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.session_state.memory = []
        st.rerun()


# ── Main chat area ────────────────────────────────────────────────────────────
st.title(t("🐼 Ask me anything about pandas"))
if LLM_AVAILABLE:
    st.caption(f"Powered by RAG · Hybrid Q&A + Document Retrieval · Ollama {OLLAMA_QA_MODEL}")
else:
    st.warning(t(
        "**Retrieval demo.** The full version writes its answers with a local language model. "
        "Here you see the step before that: the stored answer or the passages that were found, "
        "with source and score. The stored answers were generated by a model and can contain mistakes."
    ))

if not st.session_state.messages:
    st.info(t(
        "👋 Hi! I can answer questions about the **pandas library** based on the official User Guide. "
        "No API key needed.\n\n"
        "Try asking: *How do I read a CSV file?* or *What is a DataFrame?*"
    ))


def _render_meta(meta: dict) -> None:
    """Render the retrieval-mode badge, source citation and matched-question expander."""
    cols = st.columns([1, 1, 2])
    if meta.get("mode") == "qa_match":
        cols[0].success(t("✅ Q&A Match ({score:.0%})", score=meta["confidence"]))
    else:
        cols[0].info(t("🔍 Doc Search ({score:.0%})", score=meta["confidence"]))
    if meta.get("sources"):
        cols[1].caption(t("Source: ") + " ".join(f"[↗]({s})" for s in meta["sources"]))
    if meta.get("matched_question"):
        with st.expander(t("🔗 Matched Q&A")):
            st.caption(t("**Matched question:** {question}", question=meta["matched_question"]))


# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            _render_meta(msg["meta"])

# Handle sample-question button clicks
pending = st.session_state.pop("pending_input", None)
user_input = st.chat_input(t("Ask about pandas...")) or pending

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    # Pre-save user message so follow-up context is available on the next turn.
    st.session_state.memory.append({"role": "user", "content": user_input})

    # Prepare retrieval using prior turns only (exclude the just-added message).
    if LLM_AVAILABLE:
        messages, meta = bot.prepare(user_input, st.session_state.memory[:-1])

    with st.chat_message("assistant"):
        if not LLM_AVAILABLE:
            # Without a model there is no conversation, so every question stands alone.
            answer, meta = bot.answer_without_llm(user_input)
            answer = translate_notices(answer)
            st.markdown(answer)
        elif messages is None:
            answer = t("I don't have enough information about that in the pandas documentation.")
            st.markdown(answer)
        else:
            try:
                answer = st.write_stream(chunk.content for chunk in bot.llm.stream(messages))
                extracted = extract_source_url(answer)
                if extracted:
                    meta["sources"] = extracted
            except Exception as exc:
                answer = f"Ollama error: {exc}"
                st.error(answer)
        _render_meta(meta)

    # Save assistant response and trim memory.
    st.session_state.memory.append({"role": "assistant", "content": answer})
    if len(st.session_state.memory) > MAX_HISTORY_TURNS * 2:
        del st.session_state.memory[:2]

    # Save to history for replay on next rerun.
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.session_state.messages.append({"role": "assistant", "content": answer, "meta": meta})
    st.rerun()
