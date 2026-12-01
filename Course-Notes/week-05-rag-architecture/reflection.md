# Week 5 Reflection

## What I learned

RAG turns the LLM from "the source of the answer" into "the writer of the answer". The facts come from retrieved
documents, and the prompt's "answer only from the context" instruction is what stops the model from filling gaps
with invented facts. Building it end to end showed that most of the quality is decided *before* the LLM is called:
by how documents are chunked and which chunks are retrieved.

## What was challenging

Measuring quality instead of eyeballing it. Writing an evaluation set (questions, reference answers, answer keywords)
and computing Hit@k and MRR took more effort than the pipeline itself, but it turned up things I wouldn't have
noticed. Reranking improved 2 answers but pushed a relevant chunk out on another. And Llama 3.2 translated Tamil well
but made up completely unrelated Sinhala questions, so "translate first" was the best strategy for one language and
the worst for the other.

## How it connects to earlier weeks

It uses the embeddings from Week 1 (meaning as vectors) and the Transformer encoders from Weeks 2–3. Week 4 changed the
model's weights to add knowledge; RAG adds knowledge *without* training, which is cheaper, easy to update (re-run
ingestion), and can cite sources.

## Questions I still have

How far can a small model like Llama 3.2 3B be trusted to stay grounded? It did say "I don't know" for questions outside
the documents in my tests, but I only tried a handful.

## What I'd try next

Fix the root cause of the incomplete answers, a list split across two chunks, with section-based or parent-child
chunking. And add BM25 hybrid retrieval for exact terms such as module codes.
