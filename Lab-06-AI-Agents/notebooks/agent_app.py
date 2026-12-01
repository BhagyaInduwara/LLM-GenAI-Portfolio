"""Lab 06 demo app: a university assistant agent running on a local LLM.

A Streamlit chat interface around the agent built in the notebooks. Every request
goes to llama3.2:3b through Ollama (nothing leaves the laptop), and every tool the
agent calls is shown under its answer, so the reason -> act -> observe loop is
visible during the demo.

Usage (from this folder, with Ollama running):
    python -m streamlit run agent_app.py
"""
import platform
import re
import sys
from datetime import datetime
from pathlib import Path

import psutil
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agent_core import (
    LLM_MODEL, Memory, calculator, get_llm, is_worth_remembering, make_memory_search_tool, run_agent,
)

HERE = Path(__file__).resolve().parent
RAG_APP_DIR = (HERE / "../../Lab-05-RAG-Pipeline/notebooks/rag_app").resolve()
NOTES_DIR = HERE / "agent_notes"  # the only folder the note tools can read or write
HISTORY_TURNS = 4  # recent messages sent with each request (short-term memory)

SYSTEM_PROMPT = (
    "You are a helpful university assistant running locally. Use rag_search for anything about the university "
    "and answer only from its results, naming the source; if they don't contain the answer, say so. "
    "Use memory_search when the user asks about themselves. Use calculator for arithmetic, "
    "get_current_datetime for dates and times, get_system_info for computer specs, and save_note / search_notes "
    "for notes. If the user just tells you something about themselves, don't call a tool: reply warmly in one "
    "sentence, e.g. 'Nice to meet you, Alex!'. After using a tool, give the answer directly in one or two "
    "sentences, without mentioning the tool."
)


def is_about_user(message):
    """Only statements about the user go into long-term memory ("My name is...", "I'm a..."),
    not commands like "Show my computer specifications"."""
    return is_worth_remembering(message) and re.match(r"(i|i'm|im|i am|my)\b", message.strip().lower()) is not None


# --- Tools ------------------------------------------------------------------

@tool
def get_current_datetime() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %H:%M")


@tool
def get_system_info() -> str:
    """Get this computer's specifications: operating system, processor, CPU cores and memory."""
    memory = psutil.virtual_memory()
    return (
        f"OS: {platform.system()} {platform.release()}; Processor: {platform.processor()}; "
        f"CPU cores: {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical; "
        f"Memory: {memory.total / 1024**3:.1f} GB total, {memory.available / 1024**3:.1f} GB available"
    )


@tool
def save_note(title: str, content: str) -> str:
    """Save a note (e.g. a reminder or to-do list) with a short title and its content."""
    # Build the file name from letters/digits only, so a title like "../x" can't escape NOTES_DIR.
    safe_title = re.sub(r"[^\w\- ]", "", title).strip().replace(" ", "_")[:50] or "note"
    NOTES_DIR.mkdir(exist_ok=True)
    path = NOTES_DIR / f"{safe_title}.txt"
    path.write_text(content, encoding="utf-8")
    return f"Saved note '{safe_title}'."


@tool
def search_notes(query: str = "") -> str:
    """List saved notes whose title or content contains the query (an empty query lists all notes)."""
    notes = sorted(NOTES_DIR.glob("*.txt")) if NOTES_DIR.exists() else []
    matches = [
        f"- {p.stem}: {p.read_text(encoding='utf-8')[:200]}"
        for p in notes
        if query.lower() in (p.stem + p.read_text(encoding="utf-8")).lower()
    ]
    return "\n".join(matches) if matches else "No matching notes."


@st.cache_resource(show_spinner="Loading the university knowledge base...")
def get_retriever():
    """Lab 05's retriever (vector search + cross-encoder rerank), top 2 chunks. None if unavailable."""
    try:
        sys.path.insert(0, str(RAG_APP_DIR))
        from rag_core import build_retriever, get_vectorstore

        return build_retriever(get_vectorstore(str(RAG_APP_DIR / "chroma_db")), k=2)
    except Exception:
        return None


@tool
def rag_search(query: str) -> str:
    """Search the official university documents: exam rules, attendance, library borrowing and
    overdue fines, GenAI policy, capstone project, BSc syllabus. Use for every university question."""
    retriever = get_retriever()
    if retriever is None:
        return "The university knowledge base is not available (run ingest.py in Lab 05's rag_app first)."
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {' '.join(d.page_content.split())}" for d in docs)


# --- App state --------------------------------------------------------------

@st.cache_resource
def get_shared():
    memory = Memory(HERE / "agent_app_memory.db")
    return get_llm(), memory, make_memory_search_tool(memory)


llm, memory, memory_search = get_shared()
ALL_TOOLS = {
    "University documents (RAG)": rag_search,
    "Long-term memory (SQLite)": memory_search,
    "Calculator": calculator,
    "Date & time": get_current_datetime,
    "System info": get_system_info,
    "Save note": save_note,
    "Search notes": search_notes,
}
# Single-step tasks that llama3.2:3b handles reliably. Multi-step chains such as "look up the library
# fine rate, then calculate a total" are not reliable with a 3B model (see the Lab 06 README).
EXAMPLES = [
    "What attendance do I need to sit the final exam?",
    "How many books can an undergraduate borrow, and for how long?",
    "My name is Alex and I'm a final year student.",
    "What is my name?",
    "What is 15% of 1500?",
    "Save a note called exam prep: revise RAG and agents on Friday",
    "What notes do I have?",
    "What's the date today?",
    "Show my computer specifications",
]

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role", "content", "steps"}

st.set_page_config(page_title="Campus Agent", page_icon="🤖")

# --- Sidebar ----------------------------------------------------------------

with st.sidebar:
    st.header("Tools")
    enabled = [tool_ for name, tool_ in ALL_TOOLS.items() if st.checkbox(name, value=True)]

    st.header("Try an example")
    for example in EXAMPLES:
        if st.button(example, use_container_width=True):
            st.session_state.pending = example

    st.header("Long-term memory")
    stored = memory.search("", limit=20)
    if stored:
        for created_at, content in stored:
            st.caption(f"{created_at[11:16]} · {content}")
    else:
        st.caption("Empty: tell the agent something about yourself.")

    col1, col2 = st.columns(2)
    if col1.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    if col2.button("Clear memory", use_container_width=True):
        memory.clear()
        st.rerun()

# --- Chat -------------------------------------------------------------------

st.title("🤖 Campus Agent")
st.caption(f"A tool-using AI agent on a local LLM (`{LLM_MODEL}` via Ollama): nothing leaves this laptop.")


def show_steps(steps):
    if steps:
        with st.expander(f"🔧 Agent steps ({len(steps)} tool call{'s' if len(steps) > 1 else ''})"):
            for name, args, result in steps:
                st.markdown(f"**{name}**(`{args}`)")
                st.code(result[:1500], language=None)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_steps(message.get("steps"))

prompt = st.chat_input("Ask the agent...") or st.session_state.pop("pending", None)

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"])
        for m in st.session_state.messages[-HISTORY_TURNS:]
    ]
    steps = []
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = run_agent(
                    llm, enabled, prompt, SYSTEM_PROMPT, history=history, verbose=False,
                    on_tool_call=lambda name, args, result: steps.append((name, args, result)),
                )
            except Exception as error:  # e.g. Ollama not running
                answer = f"⚠️ Couldn't reach the local model: {error}. Is Ollama running?"
        st.markdown(answer)
        show_steps(steps)

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer, "steps": steps})
    if is_about_user(prompt):
        memory.save(prompt)
        st.rerun()  # refresh the sidebar's memory list
