# Lab 03: Developing a Tiny Transformer Language Model

## Session
Week 3 practical: Building a decoder-only (GPT-style) Transformer from scratch in PyTorch.  
Notebook: [`notebooks/Lab-03-Tiny-Transformer.ipynb`](notebooks/Lab-03-Tiny-Transformer.ipynb), run on Google Colab (CPU runtime, because no free GPU was available at the time).

## Objective
Implement every component of a small Transformer language model, train it for next-token prediction on the TinyStories dataset, evaluate it with validation loss and perplexity, generate stories, and study how model settings affect performance.

## Tasks & Implementation
1. **Dataset:** streamed `roneneldan/TinyStories` from Hugging Face and took a subset of 20,000 stories. Explored example stories and their length distribution. The stories are short, simple English with a small vocabulary, which suits a very small model.
2. **Preprocessing:** character-level tokenisation, giving a vocabulary of **97 characters**. Stories were joined with a separator so the model learns where a story ends. As an extra, compared GPT-2 and Qwen subword tokenisers on the same sentence in English, Sinhala and Tamil.
3. **Training data:** 90/10 train/validation split. Each input is a random 128-character window, and the target is the same window shifted one character to the right (next-token prediction).
4. **Architecture (implemented from scratch):** token embeddings, learned positional embeddings, **masked multi-head self-attention** (scaled dot-product with a causal mask), GELU feed-forward layers, **residual connections**, **pre-layer normalisation**, dropout, and weight tying between the embedding and output layers.
5. **Initialisation:** 4 layers, 4 heads, 128-dimensional embeddings, context of 128 characters (about 0.8M parameters). Cross-entropy loss, AdamW optimiser with weight decay 0.1.
6. **Training:** forward pass → cross-entropy loss → backpropagation → gradient clipping → parameter update, with learning-rate warm-up and cosine decay. Because it ran on CPU, training used reduced settings (batch size 32, 10 epochs of 100 steps).
7. **Monitoring:** recorded training and validation loss after every epoch and plotted the curves.
8. **Evaluation:** validation loss and perplexity.
9. **Generation:** temperature and top-k sampling from prompts such as "Once upon a time", plus a comparison of temperatures 0.3, 0.8 and 1.3.
10. **Experiments:** compared 1, 4 and 6 layers and 1, 4 and 8 attention heads.
11. **Saved** the model weights, configuration and vocabulary (`tiny_transformer.pt`, `tiny_transformer_config.json`) and tested reloading.
12. **Optional:** built a Gradio story-generator interface with sliders for length and temperature.

## Results & Evidence

| Metric | Value |
|---|---|
| Vocabulary size | 97 characters |
| Final validation loss | **1.2829** |
| Perplexity | **3.61** (random guessing over 97 characters = 97) |
| Loss trend | fell steeply in the first 4 epochs, then flattened near 1.3 |

**Model settings experiment** (each trained for the same short budget of 6 epochs × 50 steps on CPU):

| Setting | Params (M) | Val loss | Perplexity | Time (s) |
|---|---|---|---|---|
| 1 layer, 4 heads | 0.23 | 1.9387 | 6.95 | 174 |
| **4 layers, 1 head** | 0.82 | **1.9066** | **6.73** | 545 |
| 4 layers, 4 heads | 0.82 | 1.9306 | 6.89 | 695 |
| 6 layers, 8 heads | 1.22 | 1.9315 | 6.90 | 1,375 |

**Tokenisation comparison (same sentence, "Hello, how are you? Where is the passport office?"):**

| Tokeniser | English (9 words) | Sinhala (7 words) | Tamil (7 words) |
|---|---|---|---|
| GPT-2 | 12 tokens (1.3 / word) | 131 tokens (18.7 / word) | 186 tokens (26.6 / word) |
| Qwen2.5-0.5B-Instruct | 12 tokens (1.3 / word) | 67 tokens (9.6 / word) | 74 tokens (10.6 / word) |

**Example generated text (Gradio, temperature 0.8):**
> Once upon a time, there was a little girl named Tom little girl named Lily. They is mom to time together to said, "I'm ear a said. "Max retter!" They lived to play she fish and they brave in they wished special a hould and wanted to rel to play trab other. They made to play with hearding and her mom smile.

**Screenshots**

*Loss curve, validation loss and perplexity*

![Loss curve, validation loss and perplexity](results/loss_perplexity.png)

*Generated stories*

![Generated stories](results/stories.png)

*Effect of layers and heads*

![Effect of layers and heads](results/experiments.png)

*Tokeniser comparison: English, Sinhala, Tamil*

![Tokeniser comparison: English, Sinhala, Tamil](results/tokenisation.png)

*Gradio story generator*

![Gradio story generator](results/gradio.png)

## Observations
- **Learning:** perplexity fell from 97 (random) to **3.61**, so on average the model is choosing between fewer than four likely next characters. Validation loss stayed very close to training loss throughout, so there was **no sign of overfitting**.
- **What it learned:** story structure ("Once upon a time", characters such as Lily, Tom and Mom, dialogue in quotation marks, phrases like "wanted to play"), correct spacing and punctuation, and mostly real English words.
- **What it did not learn:** grammar and meaning across a sentence. It produces errors such as "They is", contradictions such as "a little girl named Tom little girl named Lily", and invented words such as "hould", "clany" and "polbox". A character-level model of about 0.8M parameters, trained briefly on CPU, learns local spelling patterns but not long-range coherence.
- **Temperature:** low temperature gave repetitive but cleaner text; high temperature gave more varied text with more invented words.
- **Model settings:** with the same short training budget, all four settings ended with very similar validation loss (1.91–1.94, perplexity 6.7–7.0), and their samples were equally rough. The 6-layer, 8-head model has five times the parameters of the 1-layer model and took **eight times longer** (1,375 s vs 174 s), but did not do better. Bigger models need more training steps to use their extra capacity, so with limited compute a smaller model is the better trade-off. The main model, trained for longer (10 epochs × 100 steps), reached a much lower loss of 1.28, which shows that training time mattered more than size here.
- **Tokenisation:** the same sentence needed 12 tokens in English but **131 in Sinhala and 186 in Tamil** with GPT-2's English-centric tokeniser, roughly 11 and 15 times more. Qwen2.5's multilingual tokeniser roughly halved this (67 and 74), but that is still five to six times the English count. More tokens means higher cost, slower generation and less room in the context window for Sri Lankan languages.
- **Challenges:** no free GPU was available on Colab or Kaggle at the time, so I trained on CPU with fewer steps, which limited story quality.

## Mechanisms used to improve performance
- **Masked multi-head self-attention:** each head learns different relationships; the causal mask prevents looking at future tokens.
- **Scaled dot-product (÷√d):** keeps attention scores in a stable range so softmax does not saturate.
- **Residual connections:** let gradients flow through the stack and preserve earlier information.
- **Pre-layer normalisation:** stabilises activations and training.
- **Positional embeddings:** add word-order information that attention alone lacks.
- **Dropout and AdamW weight decay:** regularisation against overfitting.
- **Learning-rate warm-up, cosine decay and gradient clipping:** stable early training and smooth convergence.
- **Weight tying:** fewer parameters and better generalisation.
- **Temperature and top-k sampling:** control the trade-off between coherence and creativity during generation.

## Learning Outcomes
- Implemented every component of a decoder-only Transformer and understood how they fit together.
- Understood next-token prediction, cross-entropy loss and perplexity as an evaluation measure.
- Saw how depth, number of heads and training time trade off against quality and compute.
- Understood why real LLMs need subword tokenisation, far more parameters and far more training to produce coherent text, and why tokenisers trained mostly on English are inefficient for Sinhala and Tamil.
