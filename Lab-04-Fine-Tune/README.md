# Lab 04: Fine-Tuning an LLM using LoRA / QLoRA

## Session
Week 4 practical: Parameter-efficient fine-tuning (PEFT) of a small instruction-tuned LLM.  
Notebook: [`notebooks/Lab-04-Fine-Tune.ipynb`](notebooks/Lab-04-Fine-Tune.ipynb), run on Google Colab with an NVIDIA Tesla T4 GPU (14.6 GB).

## Objective
Fine-tune a small instruction-tuned causal language model on a custom domain dataset using LoRA with 4-bit quantisation (QLoRA), then compare the original and fine-tuned models on the same questions, including questions that were not in the training data.

## Tasks & Implementation
1. **Libraries:** installed `transformers` (5.25.0), `datasets`, `peft` (0.22.0), `trl` (1.19.0), `accelerate` and `bitsandbytes`.
2. **GPU check:** confirmed a **Tesla T4 with 14.6 GB** of memory.
3. **Model:** `Qwen/Qwen2.5-0.5B-Instruct` (about 0.5B parameters, instruction-tuned, chat template, Apache 2.0 licence). It fits comfortably on a free T4.
4. **Dataset:** created **35 question-answer pairs** for a fictional computer shop, *TechZone* in Colombo (opening hours, location, delivery, payments, warranty, repairs, upgrades, recommendations, contact details). Each pair was converted to chat format with a fixed system prompt.
5. **QLoRA configuration:** base model loaded in 4-bit NF4 with double quantisation (`BitsAndBytesConfig`). LoRA adapters with `r=16`, `lora_alpha=32`, `lora_dropout=0.05` attached to all linear layers.
6. **Training:** TRL `SFTTrainer`, 8 epochs, batch size 4 with gradient accumulation 2 (effective batch 8), learning rate 2e-4 with cosine schedule, 40 optimisation steps in total.
7. **Evaluation:** asked the original model and the fine-tuned model the same 8 questions (3 seen in training, 5 unseen or reworded) with greedy decoding.
8. **Saved** the LoRA adapter (`techzone-qwen-lora-adapter`, 45 MB).

## Results & Evidence

| Metric | Value |
|---|---|
| Trainable parameters | **8,798,208 of 502,830,976 (1.75%)** |
| Training loss (step 5 → step 40) | **3.39 → 0.26** |
| Average training loss | 0.98 |
| Training time on T4 | 92 seconds |
| Saved adapter size | 45 MB |

**Selected comparison (same questions, both models):**

| Question | In training? | Original model | Fine-tuned model |
|---|---|---|---|
| What are your shop's opening hours? | Yes | Invented "09:00 to 21:00 (GMT) on weekdays…" | Correct: Mon–Sat 9.00 am–7.00 pm, Sun 10.00 am–4.00 pm |
| Which laptop is best for students? | Yes | Generic specs advice | Exact shop answer (Core i5 / Ryzen 5, 16 GB, 512 GB SSD, from Rs. 180,000) |
| What's your WhatsApp number? | No (reworded) | Invented 071-234-5678 | **Correct:** 077-123-4567 |
| Is it possible to pay in instalments for a gaming laptop? | No | Generic answer | Mostly correct (0%, 6 or 12 months), with a confused extra phrase |
| When does TechZone open on Sundays? | No | Vague guess | **Wrong:** "All weekdays from 9 am to 6 pm" |
| My laptop is overheating. Can you help? | No | Generic offer to help | Starts well, then invents unsafe advice ("running the laptop at 1.5 times its capacity") |
| Do you sell iPhones? | No (not in dataset) | Vague "we sell smartphones" | **Hallucinated:** "We stock iPhone models from 5th April 2019 onwards" |

**Screenshots**

*GPU check: Tesla T4, 14.6 GB*

![GPU check: Tesla T4, 14.6 GB](screenshots/gpu.png)

*Trainable parameters (1.75%)*

![Trainable parameters (1.75%)](screenshots/trainable_params.png)

*Training loss*

![Training loss](screenshots/loss.png)

*Original vs fine-tuned answers*

![Original vs fine-tuned answers](screenshots/comparison.png)

*BFloat16 error before the fix*

![BFloat16 error before the fix](screenshots/bf16_error.png)

## Observations
- **Efficiency:** LoRA trained only **1.75%** of the weights, and 4-bit quantisation let a 0.5B model train on a free T4 in about 1.5 minutes. The adapter is only 45 MB instead of a full copy of the model.
- **Training loss** fell smoothly from 3.39 to 0.26. A loss this low on 35 examples suggests the model is close to **memorising** the dataset.
- **Seen questions:** the fine-tuned model reproduced the shop's answers almost word for word, while the original model invented its own hours and phone number.
- **Unseen questions:** results were mixed. It generalised well to a reworded WhatsApp question, but it answered the Sunday question with weekday hours, and it **invented confident new facts** for things not in the data (iPhones "from 5th April 2019", overheating advice).
- **Key insight:** fine-tuning strongly changed the **style, tone and confidence** of the answers, but it did not reliably add knowledge. The tuned model's hallucinations sound *more* convincing because they use the shop's voice. For facts that change or must be accurate, **retrieval-augmented generation (RAG)** is more reliable than fine-tuning. This finding supports the recommendation in my C1 report.
- **Challenges:** with the latest TRL version, training first failed with `NotImplementedError: ... not implemented for 'BFloat16'` because the T4's fp16 gradient scaler clashed with bfloat16 parameters. I fixed it by turning off fp16 mixed precision and casting the trainable LoRA parameters to fp32, while the base model stayed in 4-bit.

## Learning Outcomes
- Configured QLoRA (4-bit NF4 quantisation + LoRA adapters) with PEFT and trained it with TRL's `SFTTrainer`.
- Understood why GPUs are essential for LLM fine-tuning (parallel matrix multiplication and high memory bandwidth) and how quantisation reduces memory needs.
- Learned to evaluate fine-tuning fairly by comparing base and tuned models on identical seen and unseen questions.
- Saw first-hand that fine-tuning teaches behaviour more than facts, and that small datasets lead to memorisation and confident hallucination.
