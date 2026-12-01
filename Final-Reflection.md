# Final Reflection

**Module:** PUSL3205 — Large Language Models and Generative AI

## Overview

The labs followed the path of the module itself: from counting words (Lab 01), through building and training a
Transformer from scratch (Lab 03), adapting a pre-trained model (Lab 04), grounding it in documents (Lab 05), to
letting it act through tools (Lab 06). At the start, I thought of an LLM as the whole system. By the end, I saw it as
one component: most of the work, and most of the failures, were in the data, retrieval, prompts and code around it.

## Lab by lab

| Lab | What I built | Key result | Weekly reflection |
|-----|--------------|------------|-------------------|
| 01 | Bag-of-Words + Logistic Regression sentiment classifier | 81% accuracy; fails on negation ("not bad") | [Week 1](Course-Notes/week-01-nlp-foundations/reflection.md) |
| 02 | PackWise product concept, with an LLM as design partner (group) | Slides, app flow, prototype | [Week 2](Course-Notes/week-02-transformers-and-attention/reflection.md) |
| 03 | Character-level Transformer trained from scratch on TinyStories | 80k parameters, validation perplexity 4.90; story-shaped but mostly invented words | [Week 3](Course-Notes/week-03-llm-internals-and-pretraining/reflection.md) |
| 04 | LoRA fine-tuning of Qwen2.5-0.5B on 30 shop Q&A pairs | Trained 0.88% of the weights on a CPU; learned the shop's style but invented facts (chargers, parking); BLEU still rose from 1.83 to 9.99 | [Week 4](Course-Notes/week-04-fine-tuning-lora-qlora/reflection.md) |
| 05 | Local RAG app (Ollama + ChromaDB), reranking, multilingual evaluation | Grounded answers; reranking improved 2 of 6; Sinhala/Tamil results depend on the embedding model | [Week 5](Course-Notes/week-05-rag-architecture/reflection.md) |
| 06 | Tool-using agents with SQLite memory, RAG and Google Calendar | All 6 tool tests passed; needed several fixes to make a 3B model reliable | [Week 6](Course-Notes/week-06-ai-agents/reflection.md) |

## Key skills gained

- **Technical:** text preprocessing and classical ML (scikit-learn); building and training a Transformer in PyTorch;
  parameter-efficient fine-tuning with LoRA (PEFT, TRL); RAG with LangChain, Ollama, ChromaDB and cross-encoder
  reranking; tool-calling agents with SQLite memory and the Google Calendar API.
- **Evaluation:** precision/recall/F1, perplexity, BLEU, and retrieval metrics (Hit@k, MRR) on a labelled question set.
- **Working practice:** running everything locally on a CPU-only laptop, version control with Git, documenting results
  honestly (including failures), and working as part of a group in Lab 02.

## Biggest challenges

- **Making small local models reliable.** Llama 3.2 3B ignored tool results, invented answers, and wrote tool calls as
  broken JSON. Each needed a specific engineering fix rather than a better prompt alone.
- **Evaluating instead of guessing.** Reranking and translation looked like obvious improvements, but measuring them
  showed they helped in some cases and hurt in others.
- **Limited hardware.** No GPU, so fine-tuning had to fit on a CPU, and I had to work around a 7 GB dataset download.

## Most important insight

**"It should work" is not the same as "it works": every claim has to be tested.** A model labelled multilingual
(Qwen3 embeddings) did poorly on Sinhala. Llama 3.2 translated Tamil well but invented unrelated Sinhala questions.
Storing *more* memory made the agent *worse* at recalling a name. None of these showed up until I measured them.

## Next steps

- Try a larger model (7–8B) to see how much of the agents' fragility is caused by model size.
- Build the n8n Intelligent University Assistant, with a human-approval step before any irreversible action.
- Improve RAG at the root: section-based chunking and hybrid BM25 + dense retrieval.

## AI use declaration

Code and documentation in this portfolio were written with help from Claude (Anthropic), an AI assistant. This is
declared in the Generative AI Declaration submitted with the portfolio.
