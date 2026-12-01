# Week 5 Notes

## Key terms

- **Why LLMs need external knowledge** — knowledge cutoff (no recent events), no access to private data, hallucination (confident but wrong facts), and no citations.
- **RAG (Retrieval-Augmented Generation)** — instead of relying only on what's stored in the model's weights (*parametric knowledge*), retrieve relevant documents at inference time and give them to the LLM as context.
- **The four RAG steps** — **indexing** (done once: parse → chunk → encode → store), then for every query: **retrieval** → **augmentation** → **generation**.
- **Chunking strategies**
  - **Fixed-size:** simple, but can cut mid-sentence. Overlap reduces this.
  - **Sentence/paragraph:** split on natural boundaries.
  - **Recursive:** try large splits first and fall back to smaller ones. This is LangChain's default, and what my app uses.
  - **Semantic:** use embeddings to detect topic shifts. The most coherent option, but slower.
- **Embeddings** — dense vectors that capture meaning, so similar texts sit close together in vector space. This allows "fuzzy" search beyond exact keywords. Examples: all-MiniLM-L6-v2, BGE, Qwen3 Embedding.
- **Vector databases** — Chroma (local prototyping, used in the lab), FAISS (in-memory), Pinecone (managed cloud), Weaviate, Qdrant, pgvector (inside PostgreSQL).
- **Retrieval methods**
  - **Sparse (BM25):** keyword-based. Good for exact terms, weak on paraphrases.
  - **Dense:** embedding similarity. Captures meaning.
  - **Hybrid:** combines both, e.g. with Reciprocal Rank Fusion. Used in production systems.
- **Augmentation** — more than pasting chunks: add instructions and constraints ("answer only from the context"), and source names and pages for citations.
- **Advanced RAG**
  - **Reranking:** a cross-encoder re-scores the retrieved chunks.
  - **Query expansion / HyDE:** search with alternative versions of the question, or with a hypothetical answer.
  - **Multi-hop retrieval:** retrieve iteratively for complex questions.
  - **Contextual compression:** keep only the relevant sentences.

## Important formulas / code

- Cosine similarity: `cos(q, d) = (q · d) / (‖q‖ ‖d‖)`. For unit-normalised vectors this is just the dot product, which is how my multilingual evaluation ranks chunks.
- Retrieval metrics I used: **Hit@k** (is the answer chunk in the top k?) and **MRR** = mean of `1 / rank` of the first relevant chunk.
- LangChain RAG chain:
  ```python
  {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
  ```
- My app's settings: chunk size 1000 characters, overlap 150, fetch 20 → rerank → keep top 4.

## Open questions

- When does hybrid retrieval (BM25 + dense) beat dense retrieval plus reranking? Exact identifiers like module codes ("CS306.3") seem like the case where BM25 would help most.
- How should a RAG system be evaluated end to end, beyond retrieval metrics? Answer faithfulness and citation accuracy need a reference answer or an LLM judge.
