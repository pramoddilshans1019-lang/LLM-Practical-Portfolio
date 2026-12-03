# LLM Practical Portfolio

**Module:** PUSL3205 Large Language Models and Generative AI  
**Student:** Pramod Dilshan Samarasinha (10967106)  
**Academic year:** 2026/27

This repository documents the practical laboratory work for PUSL3205. Each lab has its own folder with a README (session, objective, tasks and implementation, results and evidence, observations, learning outcomes), the Jupyter notebook with its outputs, and screenshots or result images.

## Contents

| Lab | Topic | Key techniques | Headline result |
|---|---|---|---|
| [Lab 01](Lab-01-Machine-Learning/) | Sentiment analysis with traditional ML | Text cleaning, Bag-of-Words, TF-IDF, Logistic Regression, Linear SVM | Best F1 **0.823** (TF-IDF + Logistic Regression) |
| [Lab 03](Lab-03-Tiny-Transformer/) | Tiny Transformer language model | Masked multi-head self-attention, positional embeddings, residuals, layer norm, next-token prediction | Validation perplexity **3.61** (vs 97 for random) |
| [Lab 04](Lab-04-Fine-Tune/) | Fine-tuning an LLM with LoRA / QLoRA | 4-bit NF4 quantisation, LoRA adapters, TRL `SFTTrainer`, base vs fine-tuned evaluation | **1.75%** of parameters trained; loss 3.39 → 0.26 |
| [Lab 05](Lab-05-RAG-Pipeline/) | RAG pipeline: University AI Assistant | LangChain, ChromaDB, Ollama (Llama 3.2 3B, Qwen3 Embedding), Streamlit, multi-PDF upload | 5 PDFs indexed; grounded answers with sources, no hallucinations |
| [Lab 06](Lab-06-AI-Agents/) | Tool-using AI agents with memory and RAG | LangChain `bind_tools`, Ollama, 6 desktop tools, SQLite long-term memory, agentic RAG | Correct tool chosen in every test; memory survives restart |

[Final reflection](Final-Reflection.md)

## Repository structure
```
LLM-Practical-Portfolio/
├── README.md
├── Lab-01-Machine-Learning/
│   ├── README.md
│   ├── notebook/
│   └── screenshots/
├── Lab-03-Tiny-Transformer/
│   ├── README.md
│   ├── notebooks/
│   └── results/
├── Lab-04-Fine-Tune/
│   ├── README.md
│   ├── notebooks/
│   └── screenshots/
├── Lab-05-RAG-Pipeline/
│   ├── README.md
│   ├── code/
│   └── screenshots/
├── Lab-06-AI-Agents/
│   ├── README.md
│   ├── code/
│   └── screenshots/
└── Final-Reflection.md
```

## Tools and environment
- Python, Jupyter notebooks on Google Colab (CPU and NVIDIA Tesla T4 GPU)
- pandas, NumPy, NLTK, scikit-learn, Matplotlib, seaborn
- PyTorch, Hugging Face `datasets`, `transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`
- Gradio (story-generator interface in Lab 03)
- LangChain, ChromaDB, Ollama and Streamlit (local RAG app in Lab 05)
- LangChain tool calling, SQLite, pyautogui and psutil (AI agents in Lab 06)

## How to run
Open any notebook in Google Colab (File → Upload notebook) and choose Runtime → Run all. Labs 03 and 04 run best on a GPU runtime (Runtime → Change runtime type → T4 GPU). Labs 05 and 06 run locally: follow `Lab-05-RAG-Pipeline/code/SETUP.md`, then `Lab-06-AI-Agents/code/RUN_LAB6.md`.
