# Lab 05: RAG Pipeline (University AI Assistant)

## Session
Week 5 practical: Retrieval-Augmented Generation (RAG) with LangChain, ChromaDB, Ollama and Streamlit.  
Code: [`code/`](code/) (`rag_core.py`, `ingest.py`, `rag_pipeline.py`, `app.py`, `requirements.txt`, `SETUP.md`). Run locally on a Windows laptop (CPU), fully offline once the models were downloaded.

## Objective
Build a document-grounded question-answering assistant that answers questions from university PDFs, first in the terminal and then in a Streamlit chat window, and extend it so that users can **upload their own PDFs at any time** and get answers from them.

## Tasks & Implementation
1. **Environment:** created a Python virtual environment (`rag_env`) and installed LangChain, `langchain-ollama`, `langchain-chroma`, ChromaDB, Streamlit and PyMuPDF. Saved the dependencies in `requirements.txt`.
2. **Models via Ollama:** `llama3.2:3b` as the LLM (2.0 GB) and `qwen3-embedding:0.6b` as the embedding model (639 MB), both running locally.
3. **Ingestion (`ingest.py`):** each PDF is read page by page with PyMuPDF (keeping the file name and page number as metadata), split into 1,000-character chunks with 200-character overlap (`RecursiveCharacterTextSplitter`), embedded with Qwen3 Embedding and stored in a persistent ChromaDB collection.
4. **RAG pipeline (`rag_pipeline.py`):** for each question, the top-k most similar chunks are retrieved and passed to Llama 3.2 with a grounded prompt: *answer only from the context, and say "I could not find this in the provided documents" otherwise*. Each answer lists its sources (file and page).
5. **Chat window (`app.py`):** a Streamlit "University AI Assistant" with chat history and an expandable **Sources** panel (file, page, text snippet and response time) under every answer.
6. **Lab task: multi-PDF upload.** The sidebar lets users upload **one or more PDFs at once**, at any time. Each file is saved, chunked, embedded and added to the existing knowledge base without restarting. Re-uploading a file replaces its old chunks (no duplicates), scanned PDFs without text are detected and skipped, and the sidebar lists all indexed documents.
7. **Extra features:** an optional filter to **search only selected documents**, and a **top-k slider** (1–10) to control how many chunks are retrieved.

## Results & Evidence

**Ingestion**

| Document | Pages | Chunks |
|---|---|---|
| Lab sheet 1 | 1 | 2 |
| Lab sheet 3 | 1 | 2 |
| Lab sheet 5 | 6 | 8 |
| PUSL3205 Assessment Brief | 15 | 40 |
| **Total (initial)** | 23 | **52** |
| Lab sheet 4 (**uploaded through the app**) | 1 | 2 (indexed in 0.6 s) |

**Question answering**

| Question | Answer | Correct? |
|---|---|---|
| What LLM and embedding model does the RAG lab use? | Llama 3.2 3B via Ollama; Qwen3 Embedding 0.6B (from Lab sheet 5) | ✅ |
| What should each lab README include? | All six required items (from the brief, p.9) | ✅ |
| Which models are suggested for fine-tuning with LoRA or QLoRA? | Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct (from the **uploaded** Lab sheet 4) | ✅ |
| Who won the cricket world cup? | "I could not find this in the provided documents." | ✅ correct refusal |
| Which model should be used for fine-tuning in lab 4? | "I could not find this…" although the correct Lab sheet 4 chunks **were retrieved** | ❌ false refusal |
| What is the word count for the C1 report? (top-k = 4 and 8) | "I could not find this…" although the brief's p.6 chunk containing "2,500 – 3,000 words" **was retrieved** | ❌ false refusal |

Measured response time: 6.6 s for one answer on CPU (shown in the Sources panel).

**Screenshots**

*Ingestion: 52 chunks stored*

![Ingestion: 52 chunks stored](screenshots/ingest.png)

*Terminal: first answers*

![Terminal: first answers](screenshots/first_answers.png)

*Terminal: README question and out-of-scope refusal*

![Terminal: README question and out-of-scope refusal](screenshots/terminal_answers.png)

*Uploading Lab sheet 4 in the app*

![Uploading Lab sheet 4 in the app](screenshots/upload.png)

*Correct answer from the uploaded PDF*

![Correct answer from the uploaded PDF](screenshots/app_answer_sources.png)

*False refusal with the correct chunks retrieved*

![False refusal with the correct chunks retrieved](screenshots/false_refusal.png)

*Refusals before rephrasing*

![Refusals before rephrasing](screenshots/refusals.png)

*Top-k = 8 sources*

![Top-k = 8 sources](screenshots/topk8.png)

## Observations
- **Grounding works:** every answer came with its source file and page, and the assistant refused an out-of-scope question instead of inventing an answer. It never hallucinated during testing.
- **Upload works without restarting:** a new PDF was indexed in under a second and was immediately used to answer questions, which is the main advantage of RAG over fine-tuning: knowledge can be added or updated instantly.
- **The main failure was false refusals, not wrong answers.** In both failed cases, the Sources panel showed that retrieval had found the right chunk. The question used a term that was not in the text ("lab 4" vs the title "Fine-Tuning an LLM using LoRA/QLoRA"; "C1 report" vs "report"), and the small 3B model, under a strict "answer only from context" prompt, chose to refuse. Rephrasing the question with the document's own words ("fine-tuning with LoRA or QLoRA") gave a correct answer.
- **Retrieving more chunks did not help** (top-k 4 → 8): the right chunk was already retrieved, so the bottleneck was the LLM's reading of the context, not retrieval. This shows why RAG systems must be evaluated at both stages separately (retrieval recall and answer correctness).
- **Trade-off:** a stricter prompt reduces hallucination but increases false refusals. A larger LLM, query rewriting, or adding document titles and metadata to each chunk could reduce this.
- **Challenges:** PowerShell blocked the virtual-environment activation script ("running scripts is disabled"), fixed with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. The brief was a Word file, so it was converted to PDF before ingestion.

## Learning Outcomes
- Built a complete RAG pipeline: loading → chunking → embedding → vector storage → retrieval → grounded generation.
- Ran an LLM and an embedding model locally with Ollama, keeping documents private and working offline.
- Extended a Streamlit app with multi-file upload and incremental indexing into ChromaDB.
- Learned to debug RAG by inspecting retrieved sources, and to separate retrieval failures from generation failures.
- Understood the trade-off between refusing to hallucinate and still answering answerable questions.
