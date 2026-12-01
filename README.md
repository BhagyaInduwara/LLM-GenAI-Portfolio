# LLM Practical Portfolio — Bhagya Induwara

Module: PUSL3205 — Large Language Models and Generative AI · NSBM Green University

## About

This is my individual practical portfolio for PUSL3205 (student number 10965236). It documents the six laboratory
sessions of the module, from a classical machine-learning baseline to building, fine-tuning, grounding (RAG) and
extending (agents) language models. Each lab has its code, notebooks with saved outputs, results, observations and
learning outcomes. All models in Labs 05 and 06 run locally on a laptop CPU through Ollama.

## Labs

| Lab | Topic | What's in it | Status |
|-----|-------|--------------|--------|
| 01 | [Machine Learning](Lab-01-Machine-Learning/README.md) | Sentiment analysis with traditional ML ([notebook](Lab-01-Machine-Learning/notebook/)) | ✅ Done |
| 02 | [LLMs in Everyday Life](Lab-02-LLM-Everyday-Life/README.md) | Group activity: PackWise app concept ([group activity](Lab-02-LLM-Everyday-Life/group-activity/)) | ⏳ Group material to add |
| 03 | [Tiny Transformer](Lab-03-Tiny-Transformer/README.md) | Build and train a tiny Transformer LLM ([notebooks](Lab-03-Tiny-Transformer/notebooks/)) | ✅ Done |
| 04 | [Fine-Tuning](Lab-04-Fine-Tune/README.md) | Fine-tuning with LoRA/QLoRA ([notebooks](Lab-04-Fine-Tune/notebooks/)) | ✅ Done |
| 05 | [RAG Pipeline](Lab-05-RAG-Pipeline/README.md) | Local RAG app with reranking + multilingual RAG evaluation ([code](Lab-05-RAG-Pipeline/notebooks/)) | ✅ Done |
| 06 | [AI Agents](Lab-06-AI-Agents/README.md) | Tool-using agents with memory, RAG and Google Calendar ([notebooks](Lab-06-AI-Agents/notebooks/)) | ⏳ Parts A–D done (D with a local calendar file); E (n8n) to do |

Overall reflection: [Final-Reflection.md](Final-Reflection.md)

## Course notes

Weekly lecture notes, reflections, lecturer resources, the daily log and the reading list are in [Course-Notes/](Course-Notes/README.md).

## Weekly Log

<!-- LOG-START -->
- **Week 1 — NLP Foundations:** built a sentiment classifier with Bag-of-Words and Logistic Regression ([Lab 01](Lab-01-Machine-Learning/README.md))
- **Week 2 — Transformers and Attention:** group activity designing PackWise with an LLM as a product-development partner ([Lab 02](Lab-02-LLM-Everyday-Life/README.md))
- **Week 3 — LLM Internals and Pre-training:** built and trained a tiny Transformer language model from scratch ([Lab 03](Lab-03-Tiny-Transformer/README.md))
- **Week 4 — Fine-Tuning:** fine-tuned Qwen2.5-0.5B with LoRA on a custom Q&A dataset ([Lab 04](Lab-04-Fine-Tune/README.md))
- **Week 5 — RAG:** built a local RAG pipeline with reranking, plus the multilingual RAG group activity ([Lab 05](Lab-05-RAG-Pipeline/README.md))
- **Week 6 — AI Agents:** built tool-using agents with memory, RAG and calendar tools on a local LLM ([Lab 06](Lab-06-AI-Agents/README.md))
<!-- LOG-END -->

## Skills & Tools

- Python
- NLTK, scikit-learn
- Pandas, NumPy, Matplotlib, Seaborn
- PyTorch
- Hugging Face Datasets, Transformers, PEFT (LoRA/QLoRA), TRL
- Gradio, Streamlit
- LangChain, Ollama, ChromaDB, sentence-transformers (embeddings and cross-encoder reranking)
- Tool-calling agents, SQLite memory, pyautogui
- Jupyter, Git and GitHub
