"""Lab 05 demo app: ask questions about the university documents and see where each answer comes from.

Answers come from the local Llama 3.2 (via Ollama), grounded in the chunks retrieved from the
ChromaDB store built by ingest.py. Every answer shows its sources (PDF, rerank score and chunk
text), and the sidebar switches reranking on/off and sets top-k, so the effect of each RAG
setting can be seen live.

Usage (from this folder, with Ollama running and ingest.py already run):
    python -m streamlit run rag_demo_app.py
"""
from pathlib import Path

import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from rag_core import OLLAMA_LLM_MODEL, PROMPT, _format_docs, build_retriever, get_vectorstore

HERE = Path(__file__).resolve().parent
EXAMPLES = [
    "What attendance do I need to sit the final exam?",
    "How many books can an undergraduate borrow?",
    "What is the penalty for not declaring GenAI usage?",
    "What research topics can I choose for my capstone project?",
    "What is the deadline to submit an academic appeal?",
    "Who is the Vice Chancellor of the university?",  # not in the documents -> should say "I don't know"
]


@st.cache_resource(show_spinner="Loading the vector store...")
def load_vectorstore():
    return get_vectorstore(str(HERE / "chroma_db"))


@st.cache_resource
def load_llm():
    return ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0)


st.set_page_config(page_title="University RAG", page_icon="📚")
vectorstore = load_vectorstore()
answer_chain = PROMPT | load_llm() | StrOutputParser()

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "sources"}

# --- Sidebar ----------------------------------------------------------------

with st.sidebar:
    st.header("RAG settings")
    rerank = st.toggle("Cross-encoder reranking", value=True,
                       help="Fetch 20 chunks by vector search, re-score them with a cross-encoder, keep the best.")
    top_k = st.slider("Chunks given to the LLM (top-k)", 1, 6, 4)
    st.caption(f"Knowledge base: {vectorstore._collection.count()} chunks from "
               f"{len(list((HERE / 'documents').glob('*.pdf')))} PDFs")

    st.header("Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Chat -------------------------------------------------------------------

st.title("📚 University RAG")
st.caption(f"Answers from the university documents only, generated locally by `{OLLAMA_LLM_MODEL}`.")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📄 Sources ({len(sources)} chunks)"):
        for i, (source, page, score, text) in enumerate(sources, 1):
            score_text = f" · rerank score {score:.2f}" if score is not None else ""
            st.markdown(f"**{i}. {source}** (page {page + 1}){score_text}")
            st.caption(text[:600] + ("…" if len(text) > 600 else ""))


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask about exams, the library, the GenAI policy, the capstone...") \
    or st.session_state.pop("pending", None)

if question:
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the documents..."):
                docs = build_retriever(vectorstore, k=top_k, rerank=rerank).invoke(question)
            # Stream the answer token by token from the local model.
            answer = st.write_stream(answer_chain.stream({"context": _format_docs(docs), "question": question}))
        except Exception as error:  # e.g. Ollama not running
            docs, answer = [], f"⚠️ Couldn't reach the local model: {error}. Is Ollama running?"
            st.markdown(answer)
        sources = [
            (d.metadata.get("source", "unknown"), d.metadata.get("page", 0),
             d.metadata.get("rerank_score") if rerank else None, " ".join(d.page_content.split()))
            for d in docs
        ]
        show_sources(sources)

    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
