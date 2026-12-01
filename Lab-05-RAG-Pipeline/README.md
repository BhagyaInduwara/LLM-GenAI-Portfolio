# Lab 05 — RAG Pipeline

## Laboratory session

**Lab 05:** Retrieval-Augmented Generation (RAG) with a local LLM · **Module:** PUSL3205 — Large Language Models and Generative AI · **Week 5:** Grounding LLMs with External Knowledge

## Objective

Build a question-answering system that answers from **our own documents** instead of the LLM's training data:
load university PDFs, chunk and embed them into a vector database, retrieve the most relevant chunks for each
question, and have a local LLM answer only from those chunks. Then extend it (multiple PDFs, user uploads), improve
retrieval with reranking, and, for the group activity (Group 5), evaluate it in English, Sinhala and Tamil.

## Tasks and implementation

**Stack:** LangChain · Ollama (`llama3.2:3b` LLM, `qwen3-embedding:0.6b` embeddings) · ChromaDB · Streamlit · PyMuPDF. Everything runs locally, with no API keys.

```
INDEXING (ingest.py, once)      PDFs → PyMuPDF → chunks (1000 chars, 150 overlap) → Qwen3 embeddings → ChromaDB
QUERYING (every question)       question → embed → top-20 similar chunks → cross-encoder rerank → top-4
                                → prompt ("answer ONLY from this context, else say I don't know") → Llama 3.2 → answer
```

| Lab sheet step | File | What it does |
|---|---|---|
| Shared logic | [rag_core.py](notebooks/rag_app/rag_core.py) | `load_and_split_pdfs()`, embeddings, Chroma store, `build_retriever()` (with reranking), `build_rag_chain()` |
| Build ingestion | [ingest.py](notebooks/rag_app/ingest.py) | Chunks and embeds every PDF in `documents/` (5 university PDFs → 12 chunks) and saves them to ChromaDB |
| Build RAG pipeline | [rag_pipeline.py](notebooks/rag_app/rag_pipeline.py) | Terminal chat: `Ask a university question (or exit):` |
| **Task:** more PDFs + user uploads | [app.py](notebooks/rag_app/app.py) | Streamlit app. Users upload their own PDFs, which are indexed into a separate in-memory store per session, so one user's files never mix with another's. |
| Extension: reranking | [compare_rerank.py](notebooks/rag_app/compare_rerank.py) | A cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores the 20 vector-search candidates by reading each (question, chunk) pair together |
| Demo app | [rag_demo_app.py](notebooks/rag_app/rag_demo_app.py) | Streamlit chat over the university documents. Each answer shows its **sources** (PDF, page, rerank score, chunk text), and the sidebar switches reranking on/off and sets top-k live. Answers stream from the local Llama 3.2. |
| Group activity (Group 5) | [multilingual_rag/](notebooks/multilingual_rag/) | Multilingual RAG: 12 questions × English/Sinhala/Tamil, 3 embedding models, cross-lingual vs translated queries |

All settings (models, chunk size, top-k, reranking on/off) are in `.env` (template: [.env.example](notebooks/rag_app/.env.example)).
Full run instructions: [notebooks/rag_app/README.md](notebooks/rag_app/README.md).

## Results and evidence

**1. The RAG pipeline answering from the documents** (real terminal output from `rag_pipeline.py`):

```
Ask a university question (or exit): How many books can an undergraduate borrow?
Answer: An undergraduate student can borrow a maximum of 5 physical books for a period of 14 days.

Ask a university question (or exit): What is the penalty for not declaring GenAI usage?
Answer: The penalty for not declaring GenAI usage constitutes Academic Misconduct under Regulation 14, and ranges
from zero marks for the submission to permanent expulsion from the degree programme.

Ask a university question (or exit): Who is the Vice Chancellor of the university?
Answer: I don't know.
```

Both answers match the source PDFs. The third question isn't covered by the documents, so the model says
"I don't know" instead of inventing a name: the grounding prompt is working.

**Demo app** (`python -m streamlit run rag_demo_app.py` in `notebooks/rag_app`). Tested with Streamlit's `AppTest`
against the real local model:

| Question | Answer | Top source (rerank score) |
|---|---|---|
| What attendance do I need to sit the final exam? | 80% in lectures, practicals and tutorials ✅ | Examination Regulations (6.00) |
| How many books can an undergraduate borrow? | 5 books for 14 days ✅ | Library Regulations (5.61) |
| What is the penalty for not declaring GenAI usage? | Academic misconduct; zero marks to expulsion ✅ | GenAI Policy (8.67) |
| What research topics can I choose for my capstone? | All 3 research areas ✅ | Capstone Guidelines (4.08) |
| What is the deadline to submit an academic appeal? | Within 14 working days ✅ | Examination Regulations (2.23) |
| Who is the Vice Chancellor? | "I don't know." ✅ | Every chunk scored about −11, so nothing relevant |

Switching reranking **off** in the sidebar and asking the capstone question again gives only 1 of the 3 research
areas. The reranking result in section 2 below can be reproduced live in the app.

<!-- Add a screenshot of the demo app (with a "Sources" box expanded) to screenshots/rag_demo_app.png. -->

**2. Reranking: before vs after** (6 questions; full table in [rag_app/README.md](notebooks/rag_app/README.md#before-vs-after-results))
- Same correct answer on 4 questions, **better answer on 2**.
- Clearest case: "What topics can I choose for my capstone project?". The topic list is split across two chunks, and
  vector search found only the first, so the answer listed 1 of the 3 research areas. Reranking moved the second
  chunk to #2, and the answer listed all 3.

**3. Group activity: multilingual RAG** (MRR, 1.00 = always ranked first; full results in [multilingual_rag/README.md](notebooks/multilingual_rag/README.md))

| Embedding model | Strategy | English | Sinhala | Tamil |
|---|---|---|---|---|
| all-MiniLM-L6-v2 (English-only) | direct | 0.87 | 0.40 | 0.44 |
| multilingual-e5-small | direct (cross-lingual) | **0.93** | **0.79** | 0.78 |
| multilingual-e5-small | translated query | **0.93** | 0.36 | **0.93** |
| qwen3-embedding:0.6b | direct (cross-lingual) | 0.89 | 0.39 | 0.51 |

![Retrieval MRR by language and setup](screenshots/multilingual_mrr.png)

<!-- Add a screenshot of the Streamlit upload app (python -m streamlit run app.py) to screenshots/. -->

## Observations

1. **Grounding works.** With the "answer only from the context" prompt, the model refused to answer the question
   the documents didn't cover, instead of hallucinating.
2. **Fixed-size chunking splits related information.** A list cut across two chunks was the main cause of incomplete
   answers. Reranking helped, but smarter chunking (Group 2's topic) would fix the cause.
3. **Reranking is not automatically better.** It improved 2 of 6 answers but also pushed a relevant "penalties"
   chunk out of the top 4 for one question, so it has to be measured, not assumed.
4. **An English-only embedding model fails on Sinhala and Tamil** (MRR 0.40/0.44, close to random), while a small
   multilingual model makes cross-lingual retrieval work without translation (0.79/0.78).
5. **Translating the query works only if the LLM can translate.** Llama 3.2 3B translates Tamil well (best Tamil
   result, 0.93) but invents unrelated Sinhala questions ("What is the earliest date of the death of Ashoka?"), which
   makes translation the *worst* Sinhala strategy. "Multilingual" on a model card has to be tested per language.
6. **Practical issues:** re-running `ingest.py` adds duplicate chunks (delete `chroma_db/` first), and on Windows
   `streamlit` may not be on PATH (`python -m streamlit run app.py` works).

## Learning outcomes

- The four RAG stages from the lecture (indexing, retrieval, augmentation, generation) and how to build each with LangChain.
- How chunk size, overlap and top-k affect what the LLM sees, and why ingestion is separate from querying.
- Bi-encoder (embedding) search vs cross-encoder reranking, and the speed/accuracy trade-off between them.
- How to evaluate retrieval with Hit@k and MRR on a labelled question set, rather than judging by eye.
- The limits of naive RAG (chunking, exact terms, multilingual queries) that advanced RAG architectures address.

## Resources (from lecturer)

- [Week 5.pdf](../Course-Notes/week-05-rag-architecture/resources/Week%205.pdf) — Lesson 5 slides, "Grounding LLMs with External Knowledge": why LLMs need external knowledge, the RAG pipeline (indexing, retrieval, augmentation, generation), chunking and embedding-based search, and retrieval trade-offs.
- [Lab sheet 5.pdf](../Course-Notes/week-05-rag-architecture/resources/Lab%20sheet%205.pdf) — Lab sheet: local RAG stack (LangChain + Ollama + ChromaDB + Streamlit), the multi-PDF/upload task, and the group activity on advanced RAG architectures (Groups 1–5).

## Notes and reflection

- [notes.md](../Course-Notes/week-05-rag-architecture/notes.md) · [reflection.md](../Course-Notes/week-05-rag-architecture/reflection.md)
