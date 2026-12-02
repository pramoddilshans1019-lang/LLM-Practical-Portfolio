# Lab 05: RAG Pipeline: Setup and Run (Windows)

## Files
| File | What it does |
|---|---|
| `rag_core.py` | Shared logic: PDF loading, chunking, embeddings, ChromaDB, retrieval and the grounded prompt |
| `ingest.py` | Indexes every PDF in the `docs` folder into ChromaDB |
| `rag_pipeline.py` | Ask questions in the terminal |
| `app.py` | Streamlit chat app with **multi-PDF upload** (the lab task) |
| `requirements.txt` | Python libraries |

## 1. Install Ollama and the models (once)
1. Download and install Ollama from https://ollama.com/download (Windows).
2. Open **PowerShell** and run:
   ```powershell
   ollama pull llama3.2:3b
   ollama pull qwen3-embedding:0.6b
   ollama list
   ```
   You should see both models listed. (Downloads: about 2 GB + 640 MB.)

## 2. Set up Python (once)
Open PowerShell **inside this RAG_Lab folder** (Shift + right-click in the folder → "Open PowerShell window here"), then:
```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import chromadb; print('ChromaDB installed successfully')"
```
If activation fails with "running scripts is disabled", run this once, then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
If `py -3.12` is not found, install Python 3.12 from python.org (tick "Add to PATH"), or use `py -3.11`.

## 3. Index a PDF and test in the terminal
1. Create a folder called `docs` here and put a university PDF in it (for example your programme handbook).
2. Run:
   ```powershell
   python ingest.py
   python rag_pipeline.py
   ```
3. Ask a few questions, e.g. "What are the core modules in the Computer Science degree?". Type `exit` to stop.
4. **Screenshot** the ingestion output and two or three answers.

## 4. Run the chat app with PDF upload
```powershell
streamlit run app.py
```
Your browser opens at http://localhost:8501.
- In the sidebar, upload **two or more PDFs** at once and click **Add to knowledge base**.
- Ask questions that need different PDFs, and open **Sources** under each answer to see which file and page it used.
- Try **"Search only these documents"** to restrict the search to selected PDFs.
- Ask one question that is **not** in any PDF: the assistant should say it could not find it.
- **Screenshot** the upload messages, the indexed-documents list, answers with sources, and the "not found" answer.

## Tips
- Every time you start a new PowerShell window, activate the environment again: `.\rag_env\Scripts\Activate.ps1`
- The first answer is slower while Ollama loads the model. On a laptop without a GPU, expect 10 to 60 seconds per answer.
- Scanned PDFs (images only) have no text, so the app warns you and skips them.
- To start again with an empty database, close the app and delete the `chroma_db` folder.
