# Week 5 — RAG Architecture

**Module:** PUSL3205 — Large Language Models and Generative AI
**Topic:** Retrieval-Augmented Generation (RAG) — building a document-grounded Q&A app

## Key concepts covered

- **RAG (Retrieval-Augmented Generation)** — instead of relying only on what an LLM learned during training, retrieve relevant chunks from your own documents and feed them to the LLM as context before it answers.
- **RAG workflow** — document loader → text splitter (chunking) → embeddings → vector store → retrieve similar chunks for a query → prompt template (query + retrieved context) → LLM → response.
- **LangChain** — an open-source framework for wiring LLMs together with external data sources, embedding models, vector databases, retrievers, and other tools.
- **Local model stack** — Llama 3.2 3B as the LLM and Qwen3 Embedding 0.6B as the embedding model, both served locally through Ollama (no API keys/cloud calls needed).
- **ChromaDB** — the vector database used to store and retrieve document embeddings.
- **Ingestion vs. querying as two separate stages** — `ingest.py` loads and embeds documents into the vector store once; `rag_pipeline.py` handles the actual question-answering loop against what's already stored.
- **Limitations of "naive" RAG** — fixed-size chunking, plain dense-vector top-k similarity search struggle with complex queries, long documents, exact terminology, and information spread across multiple sources (this is what the group activity below asks us to improve on).

## Resources (from lecturer)

- [Week 5.pdf](../Course-Notes/week-05-rag-architecture/resources/Week%205.pdf) — Lesson 5 slides, "Grounding LLMs with External Knowledge": why LLMs need external knowledge, the RAG pipeline (indexing, retrieval, augmentation, generation), chunking and embedding-based search, and retrieval trade-offs.
- [Lab sheet 5.pdf](../Course-Notes/week-05-rag-architecture/resources/Lab%20sheet%205.pdf) — Lab sheet: set up a local RAG stack (LangChain + Ollama + ChromaDB + Streamlit) and extend it; plus a group activity on advanced RAG architectures.

## What the Week 5 lab involves

**Individual part — build a basic RAG app:**
1. Set up a Python virtual environment (`rag_env`) and install LangChain, ChromaDB, Streamlit, PyMuPDF, python-docx, sentence-transformers, python-dotenv.
2. Pull a local LLM (`llama3.2:3b`) and an embedding model (`qwen3-embedding:0.6b`) via Ollama.
3. Build `ingest.py` to load a PDF (e.g. a university handbook), chunk it, embed it, and store it in ChromaDB.
4. Build `rag_pipeline.py`: take a user question, retrieve the most similar chunks, and generate an answer grounded in them.
5. Wrap it in a small Streamlit chat window.
6. **Task:** extend the app to read multiple PDFs, and let users upload their own PDF to ask questions against.

**Group activity — "From Naive RAG to Intelligent University Knowledge Retrieval":** pick (or get assigned) one limitation of the basic RAG system above and build an advanced architecture that addresses it. Five group options are listed in the lab sheet:

| Group | Focus |
|---|---|
| 1 | Hybrid retrieval (BM25 + vector) and reranking |
| 2 | Context-aware / hierarchical chunking (fixed-size vs. section-based vs. parent-child) |
| 3 | Corrective / evidence-verified RAG (retrieval-quality checker + retry) |
| 4 | Knowledge Graph RAG (entities, prerequisites, multi-hop questions) |
| 5 | Multilingual RAG (English, Sinhala, Tamil) |

Expected deliverables: a working enhanced RAG app, an architecture diagram, source code + setup instructions, an evaluation dataset (questions + reference answers + supporting documents), experimental results comparing baseline vs. the improved approach, a short technical report, and a live demo.

## Explaining my code: `notebooks/rag_app/`

The lab sheet's steps 3–6 are a real local app, not a notebook, so this is plain Python files instead of a `.ipynb`:

- **`rag_core.py`** — the shared logic every other file reuses:
  - `load_and_split_pdfs()` reads PDF(s) with `PyMuPDFLoader` and splits them into overlapping ~1000-character chunks with `RecursiveCharacterTextSplitter` (overlap keeps a sentence that straddles a chunk boundary from losing context).
  - `get_embeddings()` / `get_vectorstore()` wrap the Qwen3 embedding model and the Chroma vector store — this is the "embed → store" half of the RAG workflow from the slides.
  - `build_rag_chain()` wires together a retriever (top-k similarity search over Chroma), a prompt template that inserts the retrieved chunks as `{context}`, the local Llama 3.2 3B model via `ChatOllama`, and a parser that turns the model's reply into plain text — this is the "retrieve → prompt → LLM → response" half.
  - `build_retriever()` adds **reranking** (on by default, `RERANK` in `.env`): vector search fetches 20 candidates, then a cross-encoder (`ms-marco-MiniLM-L-6-v2` via `sentence-transformers`) scores each (question, chunk) pair together and keeps the best 4. Embeddings encode the question and chunk separately; a cross-encoder reads them jointly, so it's more accurate but too slow to run over every chunk, which is why it only re-scores the shortlist.
  - The prompt explicitly tells the model to answer **only** from the given context and say "I don't know" otherwise — this is what makes it RAG rather than just chatting with the base model.
- **`ingest.py`** — Lab sheet step "Build ingestion and run `ingest.py`": reads every PDF in a `documents/` folder, chunks and embeds them, and persists them into the Chroma store on disk.
- **`rag_pipeline.py`** — Lab sheet step "Build rag pipeline and run `rag_pipeline.py`": the terminal chat loop from the lab sheet's screenshot (`Ask a university question (or exit):`), answering from whatever `ingest.py` already stored.
- **`app.py`** — the lab sheet's **Task**: a Streamlit version (`streamlit run app.py`) where a user uploads one or more of their *own* PDFs through the browser, the app indexes them on the spot into a fresh in-memory Chroma store (so one user's uploads never leak into another's session), and then answers questions through the same chat chain — directly satisfying "read more pdfs" and "users can upload their own pdfs."
- **`compare_rerank.py`** — prints the chunks retrieved for a question with and without reranking, side by side, to show what the reranker changes. Before/after results on 6 test questions are in [notebooks/rag_app/README.md](notebooks/rag_app/README.md#before-vs-after-results). In short: same answers on 4 questions, better answers on 2 (most clearly the capstone-topics question, where reranking found the second half of a list that vector search missed).
- **`.env.example`** — all the tunable settings (model names, chunk size, folder paths) read via `python-dotenv`, so nothing is hard-coded.

## How to run it locally

See **[notebooks/rag_app/README.md](notebooks/rag_app/README.md)** for full instructions. If everything is already installed, it's just:

```
cd notebooks/rag_app
python rag_pipeline.py   # terminal chat over documents/, or:
python -m streamlit run app.py   # browser chat with your own PDF uploads
```

## My work

- [notes.md](../Course-Notes/week-05-rag-architecture/notes.md) — my notes
- [notebooks/rag_app/](notebooks/rag_app/) — my completed version of the individual lab: `rag_core.py`, `ingest.py`, `rag_pipeline.py`, and `app.py` (the multi-PDF/upload task). See "How to run it locally" above.
- [notebooks/multilingual_rag/](notebooks/multilingual_rag/) — group activity (Group 5, Multilingual RAG): English, Sinhala and Tamil questions evaluated across three embedding models, comparing cross-lingual retrieval with translated queries.
- [reflection.md](../Course-Notes/week-05-rag-architecture/reflection.md) — my reflection
