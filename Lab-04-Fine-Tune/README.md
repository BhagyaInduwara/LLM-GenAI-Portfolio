# Lab 04 — Fine-Tuning an LLM with LoRA

## Laboratory session

**Lab 04:** Fine-tuning a generative model with LoRA / QLoRA · **Module:** PUSL3205 — Large Language Models and Generative AI · **Week 4:** Fine-tuning LLMs

## Objective

Adapt a pre-trained instruction model to one specific domain, the fictional university shop "Campus Essentials",
using **parameter-efficient fine-tuning (LoRA)**. Train only a small set of added weights instead of the whole model,
then compare the original and fine-tuned models on questions that were *not* in the training data.

## Tasks and implementation

Notebook: [notebooks/fine_tuning_lora_qlora_complete.ipynb](notebooks/fine_tuning_lora_qlora_complete.ipynb). It covers all 8 lab-sheet steps:

| Step | Implementation |
|---|---|
| 1. Install | `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes` |
| 2. GPU check | No GPU on this laptop, so training ran on the CPU in float32. QLoRA's 4-bit quantisation (`bitsandbytes`) needs a CUDA GPU, so plain LoRA was used. |
| 3. Model | `Qwen/Qwen2.5-0.5B-Instruct`: 494M parameters, small enough to train on a CPU |
| 4. Dataset | **30** question/answer pairs about Campus Essentials (products, prices, opening hours, discounts, exchanges, reservations). The lecturer's reference had 10; the lab sheet asks for at least 30. |
| 5. Format | Each pair wrapped in the model's chat template (`<\|im_start\|>user … <\|im_end\|>`) |
| 6. LoRA | `LoraConfig(r=8, lora_alpha=16, dropout=0.05)` on the attention (`q/k/v/o_proj`) and feed-forward (`gate/up/down_proj`) layers |
| 7. Train | TRL `SFTTrainer`: 3 epochs, batch 2 × gradient accumulation 4, learning rate 2e-4, gradient checkpointing |
| 8. Compare | Original vs fine-tuned model on 4 held-out questions, plus BLEU against reference answers |

**Bugs I fixed:**
- **The comparison was not a real before/after.** `PeftModel.from_pretrained(base_model, …)` injects the LoRA layers
  into `base_model` *itself*, so when the "original" answers were generated afterwards, they came from the fine-tuned
  model too. The lecturer's reference notebook has the same order. The original answers are now generated *before*
  the adapter is loaded.
- **The reload crashed on CPU.** The trainer still held the training model in memory, and reloading with
  `device_map="auto"` on a CPU with little free RAM left some weights as empty "meta" tensors ("Cannot copy out of
  meta tensor"). The trainer is now deleted first, and `device_map="auto"` is used only on a GPU.

## Results and evidence

**Training** (outputs saved in the notebook)
- Trainable parameters: **4,399,104 of 498,431,872 (0.88%)**. LoRA trains less than 1% of the model.
- 12 optimisation steps (30 examples × 3 epochs ÷ effective batch 8); **training loss 2.04**; about 3–4 minutes on CPU.
- The saved adapter is a few MB, compared with about 1 GB for the full model.

**Original vs fine-tuned** on held-out questions (none of these are in the training data):

| Question | Original model | Fine-tuned model | Correct? |
|---|---|---|---|
| Do you sell laptop chargers? | "As an AI language model, I don't have the ability to sell physical products…" | "Yes, we sell laptop chargers." | ❌ Invented. The data only mentions laptop *bags and sleeves*. |
| Can I buy stationery and textbooks from the same shop? | "Yes… Stationery and textbooks are typically sold in the same store…" (long, generic) | "Yes, you can buy stationery and textbooks from the same shop." | ✅ Both are sold at Campus Essentials |
| Is there parking available near the shop? | "…I don't have access to real-time information about parking…" | "Yes, there is parking available near the shop." | ❌ Invented. Parking isn't in the data. |
| Do you offer refunds, or only exchanges? | "As an AI language model, I don't offer refunds or exchanges…" | "We do not offer refunds." | ⚠️ Plausible (the data only mentions exchanges) but never stated |

**BLEU** (first two questions vs reference answers): original **1.83** → fine-tuned **9.99**.

## Observations

1. **Fine-tuning changed the model's *behaviour* more than its *knowledge*.** After only 12 steps, it stopped
   answering as "an AI language model" and replied briefly and confidently as the shop, matching the style of the
   training answers.
2. **It also learned to be confident about things it doesn't know.** Every training answer was a short, confident
   shop answer, so it answered "Yes" to chargers and parking, which aren't in the data. The original model's "I don't
   know" was more honest. In a real shop, these hallucinations would mislead customers. Questions the model can't
   answer need examples in the training data showing it saying so, or a RAG system (Lab 05) that grounds answers in
   real documents.
3. **BLEU went up even though one of the two scored answers is factually wrong.** "Yes, we sell laptop chargers" shares
   more words with the reference ("Laptop chargers are not currently stocked…") than the original's long reply does.
   BLEU measures word overlap, not truth, so automatic metrics alone can't evaluate this task. It needs fact-checking
   or human evaluation.
4. **LoRA makes fine-tuning possible on a laptop.** Training 0.88% of the weights took about 4 minutes on a CPU, with
   no GPU, and the adapter is tiny. QLoRA would cut memory further, but its 4-bit quantisation needs a CUDA GPU.
5. **30 examples is very little data.** The model copied the answer *style* but couldn't learn the boundaries of what
   the shop does and doesn't offer.

## Learning outcomes

- The difference between pre-training and fine-tuning, and why parameter-efficient methods (LoRA, QLoRA) are used instead of full fine-tuning.
- How LoRA works in practice: frozen base weights plus small trainable low-rank matrices on the attention and feed-forward layers.
- Preparing instruction data with chat templates, and training with Hugging Face PEFT and TRL's `SFTTrainer`.
- Evaluating on held-out questions, and seeing why a metric like BLEU can reward a wrong answer.
- That fine-tuning on a small dataset mainly teaches style and format. For factual knowledge, RAG is the more reliable tool.

## Resources (from lecturer)

- [Week 4.pdf](../Course-Notes/week-04-fine-tuning-lora-qlora/resources/Week%204.pdf) — Lesson 4 slides: foundation models, prompt engineering, and adapting LLMs with fine-tuning.
- [Lab sheet 4.pdf](../Course-Notes/week-04-fine-tuning-lora-qlora/resources/Lab%20sheet%204.pdf) — Lab sheet: fine-tune a small LLM with LoRA/QLoRA.
- [fine_tune_generative_models.ipynb](../Course-Notes/week-04-fine-tuning-lora-qlora/resources/fine_tune_generative_models.ipynb) — Lecturer's reference notebook.

## Notes and reflection

- [notes.md](../Course-Notes/week-04-fine-tuning-lora-qlora/notes.md) · [reflection.md](../Course-Notes/week-04-fine-tuning-lora-qlora/reflection.md)

## AI use declaration

The code changes and documentation in this lab were written with help from Claude (Anthropic), an AI assistant. This
must be declared in the Generative AI Declaration submitted with the portfolio.
