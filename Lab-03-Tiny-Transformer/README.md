# Lab 03 — Tiny Transformer

## Laboratory session

**Lab 03:** Build, train and evaluate a tiny Transformer language model from scratch · **Module:** PUSL3205 — Large Language Models and Generative AI · **Week 3:** LLM Internals and Pre-training

## Objective

Build a working GPT-style language model end to end, to see the inside of an LLM rather than use one: tokenise text,
build a Transformer with a causal mask, pre-train it on next-character prediction, track its loss, measure perplexity,
generate stories from a prompt, and experiment with model size.

## Tasks and implementation

Notebook: [notebooks/tiny_transformer_llm_complete.ipynb](notebooks/tiny_transformer_llm_complete.ipynb), built on the
lecturer's reference notebook.

| Lab sheet step | Implementation |
|---|---|
| 1. Load data | First 1,000 stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories): 900 train / 100 validation |
| 2. Tokenise | Character-level tokenizer: each of the 75 distinct characters is one token (`stoi` / `itos`) |
| 3. Model | `TinyTransformer`: token + position embeddings (64-dim) → 2 × `TransformerEncoderLayer` (2 heads, FFN 128) with a **causal mask** → `lm_head`. 80,715 parameters. |
| 4. Batches | Random 64-character windows; the target `y` is the input `x` shifted one character to the right (next-token prediction) |
| 5–6. Train + loss curve | 15 epochs × 100 steps, AdamW (lr 0.001), cross-entropy; train and validation loss logged every epoch |
| 7. Evaluate | Validation loss and **perplexity** = exp(loss) |
| 8. Generate | `generate()`: autoregressive sampling, one character at a time |
| 9. Save | Weights + vocabulary + config saved to `tiny_transformer.pt` |
| 10. Experiment | Four configurations trained the same way and compared (see results) |
| Optional | Gradio chat interface around `generate()` |

**My changes to the lecturer's notebook:**
- **Added `generate()`.** The reference notebook's Gradio chat cell called `generate()`, but it was never defined, so the demo crashed.
- **Made the model size configurable.** `TinyTransformer` now takes `num_layers`, `nhead` and `dim_feedforward` as arguments, so Step 10 can compare sizes.
- **Made Step 10 a real experiment.** It now trains each configuration and compares validation loss, instead of only printing parameter counts.
- **Fixed a 7 GB download.** `load_dataset(..., split="train[:1000]")` downloaded the whole dataset (about 7 GB) and stalled. It now loads only the first data file (about 250 MB), which contains the same first 1,000 stories.

## Results and evidence

**Training** (all outputs are saved in the notebook)

| Epoch | 1 | 3 | 6 | 9 | 12 | 15 |
|---|---|---|---|---|---|---|
| Train loss | 2.888 | 2.306 | 1.993 | 1.777 | 1.658 | 1.585 |
| Validation loss | 2.526 | 2.252 | 1.937 | 1.750 | 1.660 | 1.563 |

![Learning curve](results/learning_curve.png)

- **Final validation loss: 1.589 → perplexity 4.90.** On average the model is about as uncertain as choosing between
  ~5 characters, down from 75 for random guessing.
- **Generated from the prompt "Once upon a time":**
  ```
  Once upon a time. We yold swais stree dog and said.
  Once upon. Then a said, "The Buscart inlon ove wadfas ey hall!
  Bon uts and her no smiled everis time your and muck on lite, ot laok. The whrown worry. They jush ani
  ```

**Step 10: model-size experiment** (5 epochs each, same seed)

| Model | Parameters | Validation loss | Perplexity | Training time |
|---|---|---|---|---|
| Baseline (2 layers, 2 heads, FFN 128) | 80,715 | 2.024 | 7.57 | 13 s |
| Deeper (4 layers) | 147,659 | 1.920 | 6.82 | 24 s |
| More heads (4 heads) | 80,715 | 2.089 | 8.08 | 14 s |
| **Wider feed-forward (FFN 512)** | 179,787 | **1.861** | **6.43** | 24 s |

**Gradio chat:** the last cell launches the chat interface at `http://127.0.0.1:7860` (output saved in the notebook).

## Observations

1. **It learned the *shape* of a story before the words.** The output has sentences, capital letters, full stops,
   speech in quotation marks, and real short words ("dog", "said", "smiled", "worry", "time"), but most longer words
   are invented ("swais", "Buscart"). A character-level model has to learn spelling letter by letter, and 80k
   parameters with 90k characters of text is not enough.
2. **No overfitting.** Validation loss fell steadily alongside training loss and was still dropping at epoch 15, so
   training longer would probably help more than anything else.
3. **Perplexity is easy to compute but hard to interpret.** 4.90 sounds good, yet the generated text is still mostly
   nonsense. It measures next-character uncertainty, not whether the text makes sense.
4. **Not all extra capacity helps equally.** For the same training budget, a wider feed-forward layer gave the
   biggest improvement (perplexity 7.57 → 6.43), and 2 more layers helped too (6.82), each at about twice the
   training time. Splitting the same 64 dimensions into 4 heads instead of 2 made it slightly *worse* (8.08) with no
   extra parameters: each head gets only 16 dimensions, too few to be useful on such a small model. This matches the
   lecture's point that the feed-forward layers hold most of a Transformer's processing capacity.
5. **The causal mask is what makes it a language model.** It uses `TransformerEncoderLayer` (the BERT-style block), and
   only the causal mask stops each position from seeing future characters, which makes it behave like a GPT-style
   decoder.

## Learning outcomes

- The full pipeline inside an LLM: tokenizer → embeddings + positions → Transformer blocks → LM head → next-token probabilities.
- What pre-training with a causal language-modelling objective means in code: predict the next token, measure cross-entropy, backpropagate.
- Autoregressive generation and sampling, and why generated text can look fluent at a small scale but be meaningless.
- How to read a learning curve and perplexity, and why the size of the model and data limits what it can learn.

## Resources (from lecturer)

- [Week 3.pdf](../Course-Notes/week-03-llm-internals-and-pretraining/resources/Week%203.pdf) — Lesson 3 slides: inside an LLM, pre-training objectives (MLM, CLM, span corruption), BERT vs GPT vs T5, the modern LLM family.
- [Lab sheet 3.pdf](../Course-Notes/week-03-llm-internals-and-pretraining/resources/Lab%20sheet%203.pdf) — Lab sheet: build, train and evaluate a tiny Transformer language model.
- [tiny_transformer_llm.ipynb](../Course-Notes/week-03-llm-internals-and-pretraining/resources/tiny_transformer_llm.ipynb) — Lecturer's reference notebook.

## Notes and reflection

- [notes.md](../Course-Notes/week-03-llm-internals-and-pretraining/notes.md) · [reflection.md](../Course-Notes/week-03-llm-internals-and-pretraining/reflection.md)

## AI use declaration

The code changes and documentation in this lab were written with help from Claude (Anthropic), an AI assistant. This
must be declared in the Generative AI Declaration submitted with the portfolio.
